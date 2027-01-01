"""Bounded multi-root contraction e-graph search for TensorIR.

Searches shared multi-output tensor contraction DAGs across requested roots
using bounded equality saturation (contraction associativity, commutativity,
legal index renaming, transpose absorption, and rational coefficient lifting)
followed by joint multi-root DAG extraction and static schedule estimation.

Design invariants:
- Strictly opt-in: floating-point reduction order is never changed unless
  ``allow_fp_reassociation=True`` is explicitly requested.
- Pure Python / NumPy-free at import and compile time.
- Preserves exact TensorIR semantics: ordered output axes, index domains and
  ranges/selections, dtypes, exact rational coefficients, explicit precision
  contracts, and AD / opaque / non-pure boundaries (``stop_gradient``,
  ``where``, side-effecting or non-contraction ops).
- Hard deterministic budgets cap region size, e-classes, e-nodes, rewrites,
  iterations, and shortlist size; budget exhaustion deterministically falls
  back to the best verified candidate or the incumbent without hanging.
"""

from __future__ import annotations

import time
import typing
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import combinations, product
from math import isfinite, prod
from struct import pack, unpack

from generative_compiler.common.arena_pack import ArenaInterval, pack_arena_intervals
from generative_compiler.common.cuda_target import CudaTargetInfo, cuda_target_info
from generative_compiler.common.provenance import canonical_hash

from .complexity import _einsum_domains, node_complexity
from .cuda_gemm import gemm_contract
from .ir import Node, _infer
from .precision import precision_execution_contracts, remap_precision_execution
from .program import Program
from .types import MAX_ELEMENTS, SPACE_KINDS, Index

if typing.TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

CONTRACTION_EGRAPH_SCHEMA = "generativeqc.tensor.contraction-egraph.v1"
_MAX_RATIONAL_COMPONENT = 10**12


# ---------------------------------------------------------------------------
# Budgets, Policy, and Cache Identity
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContractionSearchBudget:
    """Explicit deterministic compile-work limits for bounded e-graph search."""

    max_region_nodes: int = 64
    max_region_operands: int = 8
    max_eclasses: int = 2048
    max_enodes: int = 8192
    max_rewrites: int = 4096
    max_iterations: int = 16
    max_shortlist: int = 8
    max_exhaustive_candidates: int = 512

    def __post_init__(self) -> None:
        for field_name in (
            "max_region_nodes",
            "max_region_operands",
            "max_eclasses",
            "max_enodes",
            "max_rewrites",
            "max_iterations",
            "max_shortlist",
            "max_exhaustive_candidates",
        ):
            val = getattr(self, field_name)
            if type(val) is not int or val < 1:
                raise ValueError(
                    f"ContractionSearchBudget.{field_name} must be a positive int"
                )
        if self.max_region_operands < 2:
            raise ValueError("ContractionSearchBudget.max_region_operands must be >= 2")

    def to_payload(self) -> dict[str, int]:
        return {
            "max_region_nodes": self.max_region_nodes,
            "max_region_operands": self.max_region_operands,
            "max_eclasses": self.max_eclasses,
            "max_enodes": self.max_enodes,
            "max_rewrites": self.max_rewrites,
            "max_iterations": self.max_iterations,
            "max_shortlist": self.max_shortlist,
            "max_exhaustive_candidates": self.max_exhaustive_candidates,
        }


DEFAULT_CONTRACTION_SEARCH_BUDGET = ContractionSearchBudget()


def _normalize_axis_limits(
    limits: Mapping[str, int] | Sequence[tuple[str, int]] | None,
) -> tuple[tuple[str, int], ...]:
    if not limits:
        return ()
    items = limits.items() if isinstance(limits, typing.Mapping) else limits
    out: dict[str, int] = {}
    for kind, limit in items:
        if (
            not isinstance(kind, str)
            or kind not in SPACE_KINDS
            or type(limit) is not int
            or limit < 0
        ):
            raise ValueError(
                "max_intermediate_axes requires known space kinds and nonnegative ints"
            )
        out[kind] = limit
    return tuple(sorted(out.items()))


def _normalize_extents(
    extents: Mapping[str, int] | Sequence[tuple[str, int]] | None,
) -> tuple[tuple[str, int], ...]:
    if not extents:
        return ()
    items = extents.items() if isinstance(extents, typing.Mapping) else extents
    out: dict[str, int] = {}
    for key, val in items:
        if type(key) is not str or not key or type(val) is not int or val < 1:
            raise ValueError(
                "evaluation_extents requires nonempty string keys and positive ints"
            )
        out[key] = val
    return tuple(sorted(out.items()))


@dataclass(frozen=True)
class ContractionSearchPolicy:
    """Opt-in policy governing shared multi-root contraction DAG search.

    Strict floating-point execution is preserved by default
    (``allow_fp_reassociation=False``). Callers must explicitly enable
    ``allow_fp_reassociation=True`` to admit reassociated contraction DAGs.
    """

    allow_fp_reassociation: bool = False
    max_scratch_bytes: int | None = None
    max_total_bytes: int | None = None
    max_intermediate_axes: tuple[tuple[str, int], ...] = ()
    evaluation_extents: tuple[tuple[str, int], ...] = ()
    target: str = "cpu"
    allow_duplication: bool = True
    require_work_improvement: bool = False
    use_schedule_estimator: bool = True
    budget: ContractionSearchBudget = DEFAULT_CONTRACTION_SEARCH_BUDGET

    def __post_init__(self) -> None:
        for flag in (
            "allow_fp_reassociation",
            "allow_duplication",
            "require_work_improvement",
            "use_schedule_estimator",
        ):
            if type(getattr(self, flag)) is not bool:
                raise TypeError(f"ContractionSearchPolicy.{flag} must be a bool")
        for opt_int in ("max_scratch_bytes", "max_total_bytes"):
            val = getattr(self, opt_int)
            if val is not None and (type(val) is not int or val < 0):
                raise ValueError(
                    f"ContractionSearchPolicy.{opt_int} must be a nonnegative int or None"
                )
        if type(self.target) is not str or not self.target.strip():
            raise ValueError("ContractionSearchPolicy.target must be a nonempty string")
        if not isinstance(self.budget, ContractionSearchBudget):
            raise TypeError(
                "ContractionSearchPolicy.budget must be a ContractionSearchBudget"
            )
        object.__setattr__(
            self,
            "max_intermediate_axes",
            _normalize_axis_limits(self.max_intermediate_axes),
        )
        object.__setattr__(
            self,
            "evaluation_extents",
            _normalize_extents(self.evaluation_extents),
        )

    @classmethod
    def disabled(cls) -> ContractionSearchPolicy:
        """Return the strict-FP policy with contraction reassociation disabled."""
        return cls(allow_fp_reassociation=False)

    @classmethod
    def enabled(
        cls,
        *,
        max_scratch_bytes: int | None = None,
        max_total_bytes: int | None = None,
        max_intermediate_axes: Mapping[str, int] | None = None,
        evaluation_extents: Mapping[str, int] | None = None,
        target: str = "cpu",
        allow_duplication: bool = True,
        require_work_improvement: bool = False,
        use_schedule_estimator: bool = True,
        budget: ContractionSearchBudget = DEFAULT_CONTRACTION_SEARCH_BUDGET,
    ) -> ContractionSearchPolicy:
        """Construct an explicit opt-in shared contraction DAG search policy."""
        return cls(
            allow_fp_reassociation=True,
            max_scratch_bytes=max_scratch_bytes,
            max_total_bytes=max_total_bytes,
            max_intermediate_axes=_normalize_axis_limits(max_intermediate_axes),
            evaluation_extents=_normalize_extents(evaluation_extents),
            target=target,
            allow_duplication=allow_duplication,
            require_work_improvement=require_work_improvement,
            use_schedule_estimator=use_schedule_estimator,
            budget=budget,
        )

    def to_payload(self) -> dict[str, typing.Any]:
        return {
            "allow_fp_reassociation": self.allow_fp_reassociation,
            "max_scratch_bytes": self.max_scratch_bytes,
            "max_total_bytes": self.max_total_bytes,
            "max_intermediate_axes": dict(self.max_intermediate_axes),
            "evaluation_extents": dict(self.evaluation_extents),
            "target": self.target,
            "allow_duplication": self.allow_duplication,
            "require_work_improvement": self.require_work_improvement,
            "use_schedule_estimator": self.use_schedule_estimator,
            "budget": self.budget.to_payload(),
        }

    @property
    def digest(self) -> str:
        return canonical_hash(self.to_payload())


def _target_identity_payload(target: str | CudaTargetInfo | None) -> typing.Any:
    if isinstance(target, CudaTargetInfo):
        return target.to_payload()
    if target is None:
        return "cpu"
    if type(target) is not str or not target.strip():
        raise ValueError("target must be a nonempty string, CudaTargetInfo, or None")
    return target.strip()


def _search_effective_extent(
    index: Index,
    evaluation_extents: Mapping[str, int] | None = None,
) -> int:
    """Return concrete extent, or an explicit override by space name or kind."""
    if (
        evaluation_extents is not None
        and index.selection is None
        and index.start == 0
        and index.stop == index.space.size
    ):
        if index.space.name in evaluation_extents:
            return evaluation_extents[index.space.name]
        if index.space.kind in evaluation_extents:
            return evaluation_extents[index.space.kind]
    return index.extent


def _program_bound_extents(
    program: Program,
    overrides: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Extract deterministic bound space extents from a program plus overrides."""
    extents: dict[str, int] = {}
    for node in program.live_nodes:
        for idx in node.spec.indices:
            key = f"{idx.space.name}:{idx.space.kind}:{idx.space.spin or 'none'}"
            eff = _search_effective_extent(idx, overrides)
            extents[key] = max(extents.get(key, 0), eff)
    if overrides:
        for key, value in sorted(overrides.items()):
            extents[f"override:{key}"] = value
    return dict(sorted(extents.items()))


def contraction_search_cache_identity(
    policy: ContractionSearchPolicy | None,
    *,
    bound_extents: Mapping[str, int] | None = None,
    target: str | CudaTargetInfo | None = None,
    requested_outputs: Sequence[str] | None = None,
) -> str:
    """Return a deterministic SHA-256 cache key fragment for contraction search.

    Incorporates numeric/reassociation policy, hard memory limits, compile
    budgets, bound shape extents, target architecture/device identity, and
    requested output projection.
    """
    eff_policy = ContractionSearchPolicy.disabled() if policy is None else policy
    if not isinstance(eff_policy, ContractionSearchPolicy):
        raise TypeError("policy must be a ContractionSearchPolicy or None")
    eff_target = (
        _target_identity_payload(eff_policy.target)
        if target is None
        else _target_identity_payload(target)
    )
    normalized_extents: dict[str, int] = {}
    if bound_extents is not None:
        for key, val in sorted(bound_extents.items()):
            if type(key) is not str or type(val) is not int or val < 0:
                raise ValueError(
                    "bound_extents must map strings to nonnegative integers"
                )
            normalized_extents[key] = val
    outputs_payload = (
        None if requested_outputs is None else list(sorted(requested_outputs))
    )
    return canonical_hash(
        {
            "schema": CONTRACTION_EGRAPH_SCHEMA,
            "policy": eff_policy.to_payload(),
            "target": eff_target,
            "bound_extents": normalized_extents,
            "requested_outputs": outputs_payload,
        }
    )


# ---------------------------------------------------------------------------
# Provenance and Cost Breakdown Records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EGraphStats:
    """Bounded equality-saturation telemetry."""

    eclasses: int
    enodes: int
    rewrites_applied: int
    iterations: int
    saturated: bool
    budget_exhausted: bool
    budget_reason: str | None
    regions_analyzed: int
    regions_skipped: int

    def to_payload(self) -> dict[str, typing.Any]:
        return {
            "eclasses": self.eclasses,
            "enodes": self.enodes,
            "rewrites_applied": self.rewrites_applied,
            "iterations": self.iterations,
            "saturated": self.saturated,
            "budget_exhausted": self.budget_exhausted,
            "budget_reason": self.budget_reason,
            "regions_analyzed": self.regions_analyzed,
            "regions_skipped": self.regions_skipped,
        }


@dataclass(frozen=True)
class CandidateCostBreakdown:
    """Complete work, lifetime-packed memory, and schedule-estimator cost."""

    macs: int
    flops: int
    einsum_count: int
    binary_einsum_count: int
    shared_intermediates: int
    duplicated_intermediates: int
    peak_scratch_bytes: int
    aligned_scratch_bytes: int
    materialized_bytes: int
    total_live_bytes: int
    max_work_degree: int
    feasible: bool
    rejection_reasons: tuple[str, ...] = ()
    estimated_registers_per_thread: int | None = None
    estimated_shared_bytes: int | None = None
    estimated_traffic_bytes: int | None = None
    estimated_kernel_launches: int | None = None
    schedule_estimator_status: str = "not_run"
    schedule_estimate: dict[str, typing.Any] | None = None

    def ranking_key(self) -> tuple[typing.Any, ...]:
        """Lexicographic key: feasible first, then joint MACs, memory, schedule."""
        return (
            0 if self.feasible else 1,
            self.macs,
            self.max_work_degree,
            self.peak_scratch_bytes,
            self.aligned_scratch_bytes,
            self.materialized_bytes,
            self.estimated_traffic_bytes
            if self.estimated_traffic_bytes is not None
            else self.materialized_bytes,
            self.estimated_kernel_launches
            if self.estimated_kernel_launches is not None
            else self.einsum_count,
            self.einsum_count,
        )

    def to_payload(self) -> dict[str, typing.Any]:
        payload: dict[str, typing.Any] = {
            "macs": self.macs,
            "flops": self.flops,
            "einsum_count": self.einsum_count,
            "binary_einsum_count": self.binary_einsum_count,
            "shared_intermediates": self.shared_intermediates,
            "duplicated_intermediates": self.duplicated_intermediates,
            "peak_scratch_bytes": self.peak_scratch_bytes,
            "aligned_scratch_bytes": self.aligned_scratch_bytes,
            "materialized_bytes": self.materialized_bytes,
            "total_live_bytes": self.total_live_bytes,
            "max_work_degree": self.max_work_degree,
            "feasible": self.feasible,
            "rejection_reasons": list(self.rejection_reasons),
            "estimated_registers_per_thread": self.estimated_registers_per_thread,
            "estimated_shared_bytes": self.estimated_shared_bytes,
            "estimated_traffic_bytes": self.estimated_traffic_bytes,
            "estimated_kernel_launches": self.estimated_kernel_launches,
            "schedule_estimator_status": self.schedule_estimator_status,
        }
        if self.schedule_estimate is not None:
            payload["schedule_estimate_summary"] = {
                "schema": self.schedule_estimate.get("schema"),
                "peak_numeric_bytes": self.schedule_estimate.get("peak_numeric_bytes"),
                "materialization_bytes": self.schedule_estimate.get(
                    "materialization_bytes"
                ),
                "estimated_flops": self.schedule_estimate.get("estimated_flops"),
                "estimated_effective_flops": self.schedule_estimate.get(
                    "estimated_effective_flops"
                ),
                "estimated_endpoint_semantic_traffic_bytes": self.schedule_estimate.get(
                    "estimated_endpoint_semantic_traffic_bytes"
                ),
                "estimated_registers_per_thread": self.schedule_estimate.get(
                    "estimated_registers_per_thread"
                ),
                "estimated_shared_bytes": self.schedule_estimate.get(
                    "estimated_shared_bytes"
                ),
                "estimated_kernel_launches": self.schedule_estimate.get(
                    "estimated_kernel_launches"
                ),
            }
        return payload


@dataclass(frozen=True)
class CandidateRecord:
    """Provenance record for one evaluated contraction DAG candidate."""

    candidate_id: str
    label: str
    logical_hash: str
    cost: CandidateCostBreakdown
    selected: bool
    rejected: bool
    rejection_reasons: tuple[str, ...]
    applied_rewrites: tuple[str, ...]

    def to_payload(self) -> dict[str, typing.Any]:
        return {
            "candidate_id": self.candidate_id,
            "label": self.label,
            "logical_hash": self.logical_hash,
            "selected": self.selected,
            "rejected": self.rejected,
            "rejection_reasons": list(self.rejection_reasons),
            "applied_rewrites": list(self.applied_rewrites),
            "cost": self.cost.to_payload(),
        }


@dataclass(frozen=True)
class ContractionSearchReport:
    """Structured provenance for one shared contraction DAG search."""

    changed: bool
    mode: str
    selected_candidate: str
    selected_logical_hash: str
    incumbent_logical_hash: str
    policy: ContractionSearchPolicy
    cache_identity: str
    egraph_stats: EGraphStats
    applied_rewrites: tuple[str, ...]
    candidates: tuple[CandidateRecord, ...]
    rejected_candidates: tuple[CandidateRecord, ...]
    cost_before: CandidateCostBreakdown
    cost_after: CandidateCostBreakdown
    fallback_reason: str | None
    compile_time_seconds: float
    total_candidates_explored: int

    def to_payload(self) -> dict[str, typing.Any]:
        return {
            "schema": CONTRACTION_EGRAPH_SCHEMA,
            "mode": self.mode,
            "changed": self.changed,
            "selected_candidate": self.selected_candidate,
            "selected_logical_hash": self.selected_logical_hash,
            "incumbent_logical_hash": self.incumbent_logical_hash,
            "cache_identity": self.cache_identity,
            "policy": self.policy.to_payload(),
            "egraph_stats": self.egraph_stats.to_payload(),
            "applied_rewrites": list(self.applied_rewrites),
            "candidates": [c.to_payload() for c in self.candidates],
            "rejected_candidates": [c.to_payload() for c in self.rejected_candidates],
            "cost_before": self.cost_before.to_payload(),
            "cost_after": self.cost_after.to_payload(),
            "fallback_reason": self.fallback_reason,
            "compile_time_seconds": round(self.compile_time_seconds, 9),
            "total_candidates_explored": self.total_candidates_explored,
        }


@dataclass(frozen=True)
class ContractionSearchResult:
    """Selected TensorIR Program paired with its full search provenance report."""

    program: Program
    report: ContractionSearchReport


# ---------------------------------------------------------------------------
# E-Graph Core Data Structures (Union-Find + Hashcons + Congruence Rebuild)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _EClassMeta:
    """Exact TensorIR semantic signature shared by every e-node in an e-class."""

    indices: tuple[Index, ...]
    dtype: str
    representation: str
    differentiable: bool
    precision_contract: tuple[str, str, str, str] | None = None

    @property
    def domain_key(self) -> tuple[typing.Any, ...]:
        return (
            tuple(idx.domain for idx in self.indices),
            self.dtype,
            self.representation,
            self.differentiable,
            self.precision_contract,
        )

    @property
    def itemsize(self) -> int:
        if self.dtype == "float32":
            return 4
        if self.dtype in ("float64", "complex64"):
            return 8
        if self.dtype == "complex128":
            return 16
        return 8

    def effective_bytes(self, evaluation_extents: Mapping[str, int] | None) -> int:
        elems = prod(
            (_search_effective_extent(idx, evaluation_extents) for idx in self.indices),
            start=1,
        )
        return elems * self.itemsize


@dataclass(frozen=True, order=True)
class _LeafENode:
    leaf_id: int

    def children_ids(self) -> tuple[int, ...]:
        return ()


@dataclass(frozen=True, order=True)
class _TransposeENode:
    child: int
    axes: tuple[int, ...]

    def children_ids(self) -> tuple[int, ...]:
        return (self.child,)


@dataclass(frozen=True, order=True)
class _ContractionENode:
    children: tuple[int, ...]
    labels: tuple[tuple[int, ...], ...]
    output: tuple[int, ...]
    coefficient: tuple[int, int]

    def children_ids(self) -> tuple[int, ...]:
        return self.children


_ENode = _LeafENode | _TransposeENode | _ContractionENode


def _normalize_labels(
    labels: tuple[tuple[int, ...], ...],
    output: tuple[int, ...],
) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
    """Alpha-normalize contraction labels by first occurrence across operands."""
    encountered = dict.fromkeys(lbl for grp in labels for lbl in grp)
    remap = {old: new for new, old in enumerate(encountered)}
    norm_labels = tuple(tuple(remap[lbl] for lbl in grp) for grp in labels)
    norm_output = tuple(remap[lbl] for lbl in output)
    return norm_labels, norm_output


def _safe_multiply_coeff(
    c1: tuple[int, int], c2: tuple[int, int], dtype: str
) -> tuple[int, int] | None:
    """Multiply two reduced rational coefficients if representable in ``dtype``."""
    f = Fraction(*c1) * Fraction(*c2)
    if (
        f.numerator == 0
        or abs(f.numerator) > _MAX_RATIONAL_COMPONENT
        or f.denominator > _MAX_RATIONAL_COMPONENT
    ):
        return None
    try:
        flt = float(f)
        if dtype in ("float32", "complex64"):
            flt = unpack("f", pack("f", flt))[0]
    except (OverflowError, ValueError):
        return None
    if not isfinite(flt) or flt == 0.0:
        return None
    return (f.numerator, f.denominator)


def _canonical_binary_pair(
    c0: int,
    l0: tuple[int, ...],
    c1: int,
    l1: tuple[int, ...],
    retained_set: set[int],
) -> tuple[tuple[int, int], tuple[tuple[int, ...], tuple[int, ...]], tuple[int, ...]]:
    """Order a binary contraction pair and its retained output axes canonically.

    Guarantees that two independent roots containing the same sub-contraction
    with different operand orders or dummy index spellings produce the exact
    same canonical ``_ContractionENode`` and hashcons to the same e-class.
    """

    def _role_sig(
        own: tuple[int, ...], other: tuple[int, ...]
    ) -> tuple[tuple[int, int], ...]:
        other_pos = {lbl: pos for pos, lbl in enumerate(other)}
        return tuple(
            (1 if lbl in retained_set else 0, other_pos.get(lbl, -1)) for lbl in own
        )

    k0 = (c0, _role_sig(l0, l1))
    k1 = (c1, _role_sig(l1, l0))
    if k0 <= k1:
        ordered_children = (c0, c1)
        ordered_labels = (l0, l1)
    else:
        ordered_children = (c1, c0)
        ordered_labels = (l1, l0)

    # Retained labels ordered by first occurrence in canonical operand order.
    raw_out = tuple(
        dict.fromkeys(
            lbl for grp in ordered_labels for lbl in grp if lbl in retained_set
        )
    )
    return ordered_children, ordered_labels, raw_out


class ContractionEGraph:
    """Bounded e-graph with union-find, hashconsing, and congruence rebuild."""

    def __init__(self, budget: ContractionSearchBudget) -> None:
        self.budget = budget
        self._parent: list[int] = []
        self._meta: dict[int, _EClassMeta] = {}
        self._eclasses: dict[int, set[_ENode]] = {}
        self._parents_map: dict[int, list[tuple[_ENode, int]]] = {}
        self._hashcons: dict[tuple[_ENode, tuple[typing.Any, ...]], int] = {}
        self._pending: list[int] = []
        self.enode_count: int = 0
        self.rewrites_applied: int = 0
        self.iterations: int = 0
        self.saturated: bool = False
        self.budget_exhausted: bool = False
        self.budget_reason: str | None = None
        self.applied_rule_names: set[str] = set()

    @property
    def live_eclass_count(self) -> int:
        return len(self._eclasses)

    def find(self, eclass: int) -> int:
        root = eclass
        while self._parent[root] != root:
            root = self._parent[root]
        curr = eclass
        while self._parent[curr] != root:
            nxt = self._parent[curr]
            self._parent[curr] = root
            curr = nxt
        return root

    def meta(self, eclass: int) -> _EClassMeta:
        return self._meta[self.find(eclass)]

    def nodes(self, eclass: int) -> tuple[_ENode, ...]:
        return tuple(sorted(self._eclasses[self.find(eclass)], key=_enode_sort_key))

    def live_eclasses(self) -> tuple[int, ...]:
        return tuple(sorted(self._eclasses))

    def _canonicalize(self, enode: _ENode) -> _ENode:
        if isinstance(enode, _LeafENode):
            return enode
        if isinstance(enode, _TransposeENode):
            return _TransposeENode(self.find(enode.child), enode.axes)
        children = tuple(self.find(c) for c in enode.children)
        norm_labels, norm_output = _normalize_labels(enode.labels, enode.output)
        return _ContractionENode(children, norm_labels, norm_output, enode.coefficient)

    def _check_budget_for_add(self, *, new_class: bool) -> bool:
        if self.budget_exhausted:
            return False
        if new_class and len(self._parent) >= self.budget.max_eclasses:
            self.budget_exhausted = True
            self.budget_reason = "max_eclasses budget exhausted"
            return False
        if self.enode_count >= self.budget.max_enodes:
            self.budget_exhausted = True
            self.budget_reason = "max_enodes budget exhausted"
            return False
        return True

    def add(
        self, enode: _ENode, meta: _EClassMeta, *, enforce_budget: bool = True
    ) -> int | None:
        """Insert a canonicalized e-node; return its e-class ID or None on budget cap."""
        canon = self._canonicalize(enode)
        # Identity transpose collapses directly to its child e-class only when
        # full TensorIR semantics (including precision contracts) match.
        if (
            isinstance(canon, _TransposeENode)
            and canon.axes == tuple(range(len(canon.axes)))
            and self._meta[self.find(canon.child)].domain_key == meta.domain_key
        ):
            return self.find(canon.child)

        key = (canon, meta.domain_key)
        existing = self._hashcons.get(key)
        if existing is not None:
            return self.find(existing)

        if enforce_budget and not self._check_budget_for_add(new_class=True):
            return None

        cid = len(self._parent)
        self._parent.append(cid)
        self._meta[cid] = meta
        self._eclasses[cid] = {canon}
        self._parents_map[cid] = []
        self._hashcons[key] = cid
        self.enode_count += 1
        for child in canon.children_ids():
            self._parents_map[self.find(child)].append((canon, cid))
        return cid

    def union(self, a: int, b: int) -> int:
        """Merge two semantically compatible e-classes; preserve smaller canonical ID."""
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return ra
        meta_a = self._meta[ra]
        meta_b = self._meta[rb]
        if meta_a.domain_key != meta_b.domain_key:
            raise ValueError(
                "attempted to union e-classes with incompatible TensorIR semantics"
            )
        # Deterministic canonical representative: always keep the smaller ID.
        if ra > rb:
            ra, rb = rb, ra
        self._parent[rb] = ra
        self._eclasses[ra].update(self._eclasses.pop(rb))
        self._parents_map[ra].extend(self._parents_map.pop(rb))
        self._pending.append(ra)
        return ra

    def rebuild(self) -> None:
        """Restore hashcons and congruence invariants after a batch of unions."""
        while self._pending:
            todo = sorted({self.find(c) for c in self._pending})
            self._pending.clear()
            for cid in todo:
                self._repair(cid)

    def _repair(self, cid: int) -> None:
        cid = self.find(cid)
        if cid not in self._eclasses:
            return
        # Deduplicate and re-canonicalize parents pointing into this e-class.
        old_parents = self._parents_map[cid]
        self._parents_map[cid] = []
        new_parents: dict[tuple[_ENode, tuple[typing.Any, ...]], int] = {}

        for p_node, raw_p_class in old_parents:
            p_class = self.find(raw_p_class)
            if p_class not in self._eclasses:
                continue
            p_meta = self._meta[p_class]
            old_key = (p_node, p_meta.domain_key)
            if self._hashcons.get(old_key) == p_class:
                self._hashcons.pop(old_key, None)

            canon = self._canonicalize(p_node)
            if p_node != canon and p_node in self._eclasses[p_class]:
                self._eclasses[p_class].discard(p_node)
                if canon not in self._eclasses[p_class]:
                    self._eclasses[p_class].add(canon)
                else:
                    self.enode_count = max(0, self.enode_count - 1)

            if (
                isinstance(canon, _TransposeENode)
                and canon.axes == tuple(range(len(canon.axes)))
                and self._meta[self.find(canon.child)].domain_key == p_meta.domain_key
            ):
                if self.find(canon.child) != self.find(p_class):
                    self.union(canon.child, p_class)
                continue

            new_key = (canon, p_meta.domain_key)
            existing_hc = self._hashcons.get(new_key)
            if existing_hc is not None and self.find(existing_hc) != self.find(p_class):
                self.union(existing_hc, p_class)
            p_class = self.find(p_class)
            self._hashcons[new_key] = p_class

            prev = new_parents.get(new_key)
            if prev is not None and self.find(prev) != p_class:
                self.union(prev, p_class)
            new_parents[new_key] = self.find(p_class)

        # Merge rather than overwrite so any parents added by mid-loop unions
        # into `self.find(cid)` are preserved and deduplicated.
        root_cid = self.find(cid)
        merged: dict[tuple[_ENode, int], None] = {}
        for p_node, cls_id in self._parents_map[root_cid]:
            merged[(p_node, self.find(cls_id))] = None
        for (p_node, _), cls_id in new_parents.items():
            merged[(p_node, self.find(cls_id))] = None
        self._parents_map[root_cid] = list(merged)

    def _record_rewrite(self, rule_name: str, target_cid: int, new_cid: int) -> bool:
        ra = self.find(target_cid)
        rb = self.find(new_cid)
        if ra == rb:
            return False
        if self._meta[ra].domain_key != self._meta[rb].domain_key:
            return False
        if self.rewrites_applied >= self.budget.max_rewrites:
            self.budget_exhausted = True
            self.budget_reason = "max_rewrites budget exhausted"
            return False
        self.union(ra, rb)
        self.rewrites_applied += 1
        self.applied_rule_names.add(rule_name)
        return True

    def _contraction_domains(self, enode: _ContractionENode) -> dict[int, Index]:
        domains: dict[int, Index] = {}
        for child, grp in zip(enode.children, enode.labels, strict=True):
            c_meta = self.meta(child)
            for lbl, idx in zip(grp, c_meta.indices, strict=True):
                domains.setdefault(lbl, idx)
        return domains

    def _build_intermediate_meta(
        self,
        parent_meta: _EClassMeta,
        child_ids: Sequence[int],
        output_labels: tuple[int, ...],
        domains: Mapping[int, Index],
    ) -> _EClassMeta | None:
        # Guard against unaddressable TensorSpec sizes.
        elems = prod((domains[lbl].extent for lbl in output_labels), start=1)
        if elems > MAX_ELEMENTS // parent_meta.itemsize:
            return None
        indices = tuple(
            replace(domains[lbl], name=f"e{pos}")
            for pos, lbl in enumerate(output_labels)
        )
        diff = any(self.meta(cid).differentiable for cid in child_ids)
        return _EClassMeta(
            indices=indices,
            dtype=parent_meta.dtype,
            representation=parent_meta.representation,
            differentiable=diff,
            precision_contract=parent_meta.precision_contract,
        )

    def saturate(self) -> None:
        """Run bounded equality saturation with deterministic match-then-apply epochs."""
        for _ in range(self.budget.max_iterations):
            if self.budget_exhausted:
                break
            self.iterations += 1
            before_rewrites = self.rewrites_applied
            before_enodes = self.enode_count
            before_classes = self.live_eclass_count

            # Deterministically cap match collection per epoch so large e-classes
            # cannot allocate O(max_enodes^2) pending tuples.
            remaining_rewrites = max(
                1, self.budget.max_rewrites - self.rewrites_applied
            )
            action_cap = max(
                64, min(remaining_rewrites * 4, self.budget.max_enodes * 2)
            )

            # Snapshot deterministic matches before mutating the e-graph.
            pending_actions: list[tuple[str, int, typing.Any]] = []
            match_capped = False
            for cid in self.live_eclasses():
                if len(pending_actions) >= action_cap:
                    match_capped = True
                    break
                enodes = self.nodes(cid)
                for enode in enodes:
                    if len(pending_actions) >= action_cap:
                        match_capped = True
                        break
                    if isinstance(enode, _TransposeENode):
                        # Compose Transpose(Transpose(X, p1), p2) -> Transpose(X, p1 o p2)
                        for inner in self.nodes(enode.child):
                            if len(pending_actions) >= action_cap:
                                match_capped = True
                                break
                            if isinstance(inner, _TransposeENode):
                                composed = tuple(inner.axes[i] for i in enode.axes)
                                pending_actions.append(
                                    (
                                        "compose_transpose",
                                        cid,
                                        (inner.child, composed),
                                    )
                                )
                    elif isinstance(enode, _ContractionENode):
                        self._collect_contraction_matches(
                            cid, enode, pending_actions, action_cap
                        )

            # Apply collected rewrites deterministically under budget caps.
            for rule, cid, payload in pending_actions:
                if self.budget_exhausted:
                    break
                self._apply_action(rule, cid, payload)

            self.rebuild()

            if (
                self.rewrites_applied == before_rewrites
                and self.enode_count == before_enodes
                and self.live_eclass_count == before_classes
            ):
                if match_capped:
                    self.budget_exhausted = True
                    self.budget_reason = "epoch match collection cap reached"
                else:
                    self.saturated = True
                break

    def _collect_contraction_matches(
        self,
        cid: int,
        enode: _ContractionENode,
        actions: list[tuple[str, int, typing.Any]],
        action_cap: int,
    ) -> None:
        if len(actions) >= action_cap:
            return
        k = len(enode.children)
        if k < 2:
            return

        # 1. Binary commutativity.
        if k == 2:
            c0, c1 = enode.children
            l0, l1 = enode.labels
            swapped = _ContractionENode(
                (c1, c0),
                *_normalize_labels((l1, l0), enode.output),
                enode.coefficient,
            )
            if swapped != enode:
                actions.append(("commute_binary", cid, swapped))
                if len(actions) >= action_cap:
                    return

            # 1b. Canonical output axis normalization via Transpose(canon, perm).
            if len(enode.output) >= 2:
                retained = set(enode.output)
                canon_children, canon_labels, canon_raw_out = _canonical_binary_pair(
                    c0, l0, c1, l1, retained
                )
                if canon_raw_out != enode.output:
                    perm = tuple(canon_raw_out.index(lbl) for lbl in enode.output)
                    actions.append(
                        (
                            "normalize_output_order",
                            cid,
                            (
                                enode,
                                canon_children,
                                canon_labels,
                                canon_raw_out,
                                perm,
                            ),
                        )
                    )
                    if len(actions) >= action_cap:
                        return

        # 2. Transpose absorption into any operand of a contraction.
        for pos, child in enumerate(enode.children):
            for inner in self.nodes(child):
                if len(actions) >= action_cap:
                    return
                if isinstance(inner, _TransposeENode):
                    actions.append(
                        (
                            "absorb_transpose",
                            cid,
                            (enode, pos, inner.child, inner.axes),
                        )
                    )

        # 3. N-ary contraction binary splitting (|S| == 2 inductively covers all trees).
        if 3 <= k <= self.budget.max_region_operands:
            for i, j in combinations(range(k), 2):
                if len(actions) >= action_cap:
                    return
                actions.append(("decompose_nary", cid, (enode, i, j)))

        # 4. Binary associativity and inner coefficient lifting.
        if k == 2:
            for pos in (0, 1):
                child = enode.children[pos]
                other_pos = 1 - pos
                for inner in self.nodes(child):
                    if len(actions) >= action_cap:
                        return
                    if (
                        isinstance(inner, _ContractionENode)
                        and len(inner.children) == 2
                    ):
                        actions.append(
                            (
                                "reassociate_binary",
                                cid,
                                (enode, pos, other_pos, inner),
                            )
                        )
                        if len(actions) >= action_cap:
                            return
                        if inner.coefficient != (1, 1) and inner.coefficient != (0, 1):
                            actions.append(
                                (
                                    "factor_coefficient",
                                    cid,
                                    (enode, pos, inner),
                                )
                            )

    def _apply_action(self, rule: str, cid: int, payload: typing.Any) -> None:
        cid = self.find(cid)
        c_meta = self._meta[cid]

        if rule == "compose_transpose":
            inner_child, composed = payload
            inner_root = self.find(inner_child)
            if (
                composed == tuple(range(len(composed)))
                and self._meta[inner_root].domain_key != c_meta.domain_key
            ):
                return
            new_cid = self.add(_TransposeENode(inner_root, composed), c_meta)
            if new_cid is not None:
                self._record_rewrite(rule, cid, new_cid)
            return

        if rule == "commute_binary":
            swapped: _ContractionENode = payload
            new_cid = self.add(swapped, c_meta)
            if new_cid is not None:
                self._record_rewrite(rule, cid, new_cid)
            return

        if rule == "absorb_transpose":
            enode, pos, inner_child, axes = payload
            old_grp = enode.labels[pos]
            new_grp_list = [0] * len(old_grp)
            for j, lbl in enumerate(old_grp):
                new_grp_list[axes[j]] = lbl
            new_children = list(enode.children)
            new_children[pos] = self.find(inner_child)
            new_labels = list(enode.labels)
            new_labels[pos] = tuple(new_grp_list)
            norm_labels, norm_out = _normalize_labels(tuple(new_labels), enode.output)
            absorbed = _ContractionENode(
                tuple(new_children), norm_labels, norm_out, enode.coefficient
            )
            new_cid = self.add(absorbed, c_meta)
            if new_cid is not None:
                self._record_rewrite(rule, cid, new_cid)
            return

        if rule == "normalize_output_order":
            enode, canon_children, canon_labels, canon_raw_out, perm = payload
            domains = self._contraction_domains(enode)
            canon_meta = self._build_intermediate_meta(
                c_meta, canon_children, canon_raw_out, domains
            )
            if canon_meta is None:
                return
            norm_l, norm_o = _normalize_labels(canon_labels, canon_raw_out)
            canon_enode = _ContractionENode(
                canon_children, norm_l, norm_o, enode.coefficient
            )
            canon_cid = self.add(canon_enode, canon_meta)
            if canon_cid is None:
                return
            transposed_cid = self.add(_TransposeENode(canon_cid, perm), c_meta)
            if transposed_cid is not None:
                self._record_rewrite(rule, cid, transposed_cid)
            return

        if rule == "decompose_nary":
            enode, i, j = payload
            domains = self._contraction_domains(enode)
            k = len(enode.children)
            rem_indices = tuple(idx for idx in range(k) if idx not in (i, j))
            outer_present = set(enode.output)
            for r in rem_indices:
                outer_present.update(enode.labels[r])
            inner_present = set(enode.labels[i]) | set(enode.labels[j])
            retained = inner_present & outer_present

            c_pair, l_pair, raw_inner_out = _canonical_binary_pair(
                self.find(enode.children[i]),
                enode.labels[i],
                self.find(enode.children[j]),
                enode.labels[j],
                retained,
            )
            inner_meta = self._build_intermediate_meta(
                c_meta, c_pair, raw_inner_out, domains
            )
            if inner_meta is None:
                return
            inner_norm_l, inner_norm_o = _normalize_labels(l_pair, raw_inner_out)
            inner_enode = _ContractionENode(c_pair, inner_norm_l, inner_norm_o, (1, 1))
            inner_cid = self.add(inner_enode, inner_meta)
            if inner_cid is None:
                return

            new_children = (inner_cid,) + tuple(
                self.find(enode.children[r]) for r in rem_indices
            )
            new_labels = (raw_inner_out,) + tuple(enode.labels[r] for r in rem_indices)
            outer_norm_l, outer_norm_o = _normalize_labels(new_labels, enode.output)
            outer_enode = _ContractionENode(
                new_children, outer_norm_l, outer_norm_o, enode.coefficient
            )
            new_cid = self.add(outer_enode, c_meta)
            if new_cid is not None:
                self._record_rewrite(rule, cid, new_cid)
            return

        if rule == "reassociate_binary":
            outer, pos, other_pos, inner = payload
            total_coeff = _safe_multiply_coeff(
                inner.coefficient, outer.coefficient, c_meta.dtype
            )
            if total_coeff is None:
                return

            # Unify inner's labels into outer's namespace while keeping inner's
            # contracted dummy indices fresh and disjoint from outer's labels.
            max_outer_lbl = max(
                (lbl for grp in outer.labels for lbl in grp), default=-1
            )
            next_fresh = max_outer_lbl + 1
            inner_to_unified: dict[int, int] = {}
            outer_child_labels = outer.labels[pos]
            for inner_out_lbl, outer_lbl in zip(
                inner.output, outer_child_labels, strict=True
            ):
                inner_to_unified[inner_out_lbl] = outer_lbl
            for grp in inner.labels:
                for lbl in grp:
                    if lbl not in inner_to_unified:
                        inner_to_unified[lbl] = next_fresh
                        next_fresh += 1

            c_a = self.find(inner.children[0])
            c_b = self.find(inner.children[1])
            c_c = self.find(outer.children[other_pos])
            if cid in (c_a, c_b, c_c):
                return
            l_a = tuple(inner_to_unified[lbl] for lbl in inner.labels[0])
            l_b = tuple(inner_to_unified[lbl] for lbl in inner.labels[1])
            l_c = outer.labels[other_pos]
            u_out = outer.output

            domains: dict[int, Index] = {}
            for ch, grp in ((c_a, l_a), (c_b, l_b), (c_c, l_c)):
                ch_meta = self.meta(ch)
                for lbl, idx in zip(grp, ch_meta.indices, strict=True):
                    domains.setdefault(lbl, idx)

            # Form both alternative associations: A * (B * C) and B * (A * C).
            for keep_c, keep_l, pair0_c, pair0_l, pair1_c, pair1_l in (
                (c_a, l_a, c_b, l_b, c_c, l_c),
                (c_b, l_b, c_a, l_a, c_c, l_c),
            ):
                if self.budget_exhausted:
                    break
                outer_present = set(u_out) | set(keep_l)
                pair_present = set(pair0_l) | set(pair1_l)
                retained = pair_present & outer_present
                p_children, p_labels, raw_p_out = _canonical_binary_pair(
                    pair0_c, pair0_l, pair1_c, pair1_l, retained
                )
                p_meta = self._build_intermediate_meta(
                    c_meta, p_children, raw_p_out, domains
                )
                if p_meta is None:
                    continue
                p_norm_l, p_norm_o = _normalize_labels(p_labels, raw_p_out)
                p_cid = self.add(
                    _ContractionENode(p_children, p_norm_l, p_norm_o, (1, 1)),
                    p_meta,
                )
                if p_cid is None:
                    break
                new_outer_l, new_outer_o = _normalize_labels((keep_l, raw_p_out), u_out)
                new_outer_cid = self.add(
                    _ContractionENode(
                        (keep_c, p_cid), new_outer_l, new_outer_o, total_coeff
                    ),
                    c_meta,
                )
                if new_outer_cid is not None:
                    self._record_rewrite(rule, cid, new_outer_cid)
            return

        if rule == "factor_coefficient":
            outer, pos, inner = payload
            total_coeff = _safe_multiply_coeff(
                inner.coefficient, outer.coefficient, c_meta.dtype
            )
            if total_coeff is None:
                return
            inner_meta = self.meta(outer.children[pos])
            unit_inner = _ContractionENode(
                inner.children, inner.labels, inner.output, (1, 1)
            )
            unit_cid = self.add(unit_inner, inner_meta)
            if unit_cid is None:
                return
            new_children = list(outer.children)
            new_children[pos] = unit_cid
            new_outer = _ContractionENode(
                tuple(new_children), outer.labels, outer.output, total_coeff
            )
            new_cid = self.add(new_outer, c_meta)
            if new_cid is not None:
                self._record_rewrite(rule, cid, new_cid)
            return


def _enode_sort_key(enode: _ENode) -> tuple[typing.Any, ...]:
    if isinstance(enode, _LeafENode):
        return (0, enode.leaf_id)
    if isinstance(enode, _ContractionENode):
        return (
            1,
            len(enode.children),
            enode.children,
            enode.labels,
            enode.output,
            enode.coefficient,
        )
    return (2, enode.child, enode.axes)


# ---------------------------------------------------------------------------
# Program Region Analysis, Costing, and Schedule Estimator Integration
# ---------------------------------------------------------------------------


def _is_pure_contraction(
    node: Node,
    precision_contracts: Mapping[Node, tuple[str, str, str, str]],
) -> bool:
    if node.op != "einsum" or len(node.inputs) < 2:
        return False
    if node in precision_contracts:
        return False
    if node.spec.dtype not in ("float32", "float64", "complex64", "complex128"):
        return False
    if node.spec.symmetries:
        return False
    # Exclude diagonal extractions (repeated labels within a single operand).
    if any(len(grp) != len(set(grp)) for grp in node.attrs["labels"]):
        return False
    return True


def _is_pure_transpose(
    node: Node,
    precision_contracts: Mapping[Node, tuple[str, str, str, str]],
) -> bool:
    if node.op != "transpose":
        return False
    if node in precision_contracts:
        return False
    if node.spec.dtype not in ("float32", "float64", "complex64", "complex128"):
        return False
    if node.spec.symmetries or node.inputs[0].spec.symmetries:
        return False
    return True


def _node_macs_and_flops(
    node: Node, evaluation_extents: Mapping[str, int] | None = None
) -> tuple[int, int]:
    """Return exact (MACs, FLOPs) for one TensorIR einsum node."""
    if node.op != "einsum":
        return 0, 0
    domains = _einsum_domains(node)
    elements = prod(
        (_search_effective_extent(idx, evaluation_extents) for idx in domains.values()),
        start=1,
    )
    k = len(node.inputs)
    if k <= 1:
        # Unary reduction or copy.
        if len(node.attrs["output"]) < len(domains):
            return elements, elements
        return 0, 0
    macs = (k - 1) * elements
    flops = k * elements
    return macs, flops


def _effective_node_bytes(
    node: Node, evaluation_extents: Mapping[str, int] | None = None
) -> int:
    elems = prod(
        (
            _search_effective_extent(idx, evaluation_extents)
            for idx in node.spec.indices
        ),
        start=1,
    )
    return elems * node.spec.itemsize


def _enode_macs(
    egraph: ContractionEGraph,
    enode: _ENode,
    evaluation_extents: Mapping[str, int] | None,
) -> int:
    if not isinstance(enode, _ContractionENode):
        return 0
    domains = egraph._contraction_domains(enode)
    elems = prod(
        (_search_effective_extent(idx, evaluation_extents) for idx in domains.values()),
        start=1,
    )
    k = len(enode.children)
    if k <= 1:
        return 0
    return (k - 1) * elems


def _scratch_pack_for_order(
    steps: tuple[Node, ...],
    output_set: set[Node],
    evaluation_extents: Mapping[str, int] | None,
) -> tuple[int, int, int, int]:
    """Return (peak_scratch, aligned_scratch, materialized_bytes, total_live_bytes)."""
    pos_by_node = {node: idx for idx, node in enumerate(steps)}
    last_use: dict[Node, int] = {}
    for idx, node in enumerate(steps):
        for child in node.inputs:
            last_use[child] = idx
    n_steps = len(steps)

    scratch_exact: list[ArenaInterval[int]] = []
    scratch_aligned: list[ArenaInterval[int]] = []
    total_intervals: list[ArenaInterval[int]] = []
    materialized = 0

    for idx, node in enumerate(steps):
        nbytes = _effective_node_bytes(node, evaluation_extents)
        if node.op in ("input", "constant"):
            end = last_use.get(node, idx)
            if node in output_set:
                end = n_steps - 1
            total_intervals.append(ArenaInterval(idx, nbytes, 0, end))
            continue

        materialized += nbytes
        if node in output_set:
            total_intervals.append(ArenaInterval(idx, nbytes, idx, n_steps - 1))
            continue

        end = max(idx, last_use.get(node, idx))
        scratch_exact.append(ArenaInterval(idx, nbytes, idx, end))
        aligned_b = ((nbytes + 255) // 256) * 256 if nbytes > 0 else 0
        scratch_aligned.append(ArenaInterval(idx, aligned_b, idx, end))
        total_intervals.append(ArenaInterval(idx, nbytes, idx, end))

    peak_scratch = (
        pack_arena_intervals(scratch_exact, alignment=1).total_bytes
        if scratch_exact
        else 0
    )
    aligned_scratch = (
        pack_arena_intervals(scratch_aligned, alignment=256).total_bytes
        if scratch_aligned
        else 0
    )
    total_live = (
        pack_arena_intervals(total_intervals, alignment=1).total_bytes
        if total_intervals
        else 0
    )
    _ = pos_by_node
    return peak_scratch, aligned_scratch, materialized, total_live


def _dependency_order_memory_metrics(
    program: Program, evaluation_extents: Mapping[str, int] | None
) -> tuple[int, int, int, int]:
    """Compute exact lifetime-packed memory metrics for ``program.dependency_order``."""
    return _scratch_pack_for_order(
        program.dependency_order,
        set(program.outputs.values()),
        evaluation_extents,
    )


def _resolve_estimator_target(
    target: str | CudaTargetInfo,
) -> tuple[CudaTargetInfo, bool]:
    """Return (CudaTargetInfo, is_cuda_target) for static schedule estimation."""
    if isinstance(target, CudaTargetInfo):
        return target, True
    norm = target.strip().lower()
    if norm.startswith(("sm_", "compute_")) or norm.isdigit():
        return cuda_target_info(target), True
    # CPU / portable targets use sm_80 static resource proxy for non-binding
    # traffic/register/materialization estimates.
    return cuda_target_info("sm_80"), False


def _estimate_with_cuda_search(
    program: Program,
    *,
    target: str | CudaTargetInfo,
    duplicated: bool,
    max_total_bytes: int | None,
) -> tuple[dict[str, typing.Any] | None, str, tuple[str, ...]]:
    """Invoke ``plan_cuda`` + ``cuda_search.estimate_schedule`` without touching any GPU."""
    from .cuda_plan import (
        MIN_PROVIDER_BYTES,
        VALIDATION_BYTES,
        TensorSchedule,
        plan_cuda,
    )
    from .cuda_search import estimate_schedule

    cuda_target, is_cuda_target = _resolve_estimator_target(target)
    schedule = TensorSchedule(recompute=duplicated)

    # Give plan_cuda either the explicit total-byte limit (plus host validation
    # scratch and mandatory provider/library headroom) or a generous static cap
    # so resource estimates are obtained cleanly for shortlist ranking.
    library_bytes = 4 * 1024**2
    provider_bytes = MIN_PROVIDER_BYTES
    min_required = provider_bytes + library_bytes + VALIDATION_BYTES + 16 * 1024**2
    if max_total_bytes is not None:
        max_bytes = max(max_total_bytes + min_required, 256 * 1024**2)
    else:
        max_bytes = max(256 * 1024**2, min_required)

    try:
        plan = plan_cuda(
            program,
            cuda_target,
            max_bytes=max_bytes,
            schedule=schedule,
            library_bytes=library_bytes,
            provider_bytes=provider_bytes,
            reassociate_contractions=False,
        )
        estimates = estimate_schedule(plan)
    except (ValueError, TypeError, KeyError) as exc:
        if is_cuda_target:
            return None, "rejected", (f"schedule estimator rejected plan: {exc}",)
        return None, f"analytical_fallback: {exc}", ()

    rejections: list[str] = []
    if is_cuda_target:
        regs = estimates.get("estimated_registers_per_thread")
        reg_limit = min(
            cuda_target.tuning_maximum_registers,
            cuda_target.maximum_registers_per_thread,
        )
        if type(regs) is int and regs > reg_limit:
            rejections.append(
                f"estimated registers ({regs}) exceeds target limit ({reg_limit})"
            )
        shared = estimates.get("estimated_shared_bytes")
        if type(shared) is int and shared > cuda_target.shared_memory_per_block:
            rejections.append(
                f"estimated shared bytes ({shared}) exceeds block limit "
                f"({cuda_target.shared_memory_per_block})"
            )
    return estimates, "ok", tuple(rejections)


def _evaluate_candidate_cost(
    program: Program,
    *,
    policy: ContractionSearchPolicy,
    target: str | CudaTargetInfo,
    evaluation_extents: Mapping[str, int] | None,
    duplicated_intermediates: int = 0,
    run_schedule_estimator: bool = False,
) -> CandidateCostBreakdown:
    """Compute complete exact DAG work, packed scratch memory, and optional schedule cost."""
    live = program.live_nodes
    outputs = set(program.outputs.values())
    use_counts: dict[Node, int] = {}
    for node in live:
        for child in node.inputs:
            use_counts[child] = use_counts.get(child, 0) + 1

    total_macs = 0
    total_flops = 0
    einsum_count = 0
    binary_einsum_count = 0
    shared_intermediates = 0
    max_work_degree = 0

    axis_limits = dict(policy.max_intermediate_axes)
    reasons: list[str] = []

    for node in live:
        comp = node_complexity(node)
        max_work_degree = max(max_work_degree, comp.work.degree)
        if node.op == "einsum":
            einsum_count += 1
            if len(node.inputs) == 2:
                binary_einsum_count += 1
            m, f = _node_macs_and_flops(node, evaluation_extents)
            total_macs += m
            total_flops += f
        if node.op not in ("input", "constant") and node not in outputs:
            if use_counts.get(node, 0) >= 2:
                shared_intermediates += 1
            if axis_limits:
                for kind, limit in axis_limits.items():
                    count = sum(idx.space.kind == kind for idx in node.spec.indices)
                    if count > limit:
                        reasons.append(
                            f"intermediate exceeds max_intermediate_axes[{kind!r}] "
                            f"({count} > {limit})"
                        )

    peak_scratch, aligned_scratch, materialized, total_live = (
        _dependency_order_memory_metrics(program, evaluation_extents)
    )

    if policy.max_scratch_bytes is not None and peak_scratch > policy.max_scratch_bytes:
        reasons.append(
            f"peak_scratch_bytes ({peak_scratch}) exceeds "
            f"max_scratch_bytes ({policy.max_scratch_bytes})"
        )
    if policy.max_total_bytes is not None and total_live > policy.max_total_bytes:
        reasons.append(
            f"total_live_bytes ({total_live}) exceeds "
            f"max_total_bytes ({policy.max_total_bytes})"
        )

    schedule_estimate: dict[str, typing.Any] | None = None
    est_status = "not_run"
    est_regs: int | None = None
    est_shared: int | None = None
    est_traffic: int | None = None
    est_launches: int | None = None

    if run_schedule_estimator and policy.use_schedule_estimator:
        # Only invoke CUDA static planner when concrete extents are not overridden.
        if not evaluation_extents:
            schedule_estimate, est_status, sched_rejections = (
                _estimate_with_cuda_search(
                    program,
                    target=target,
                    duplicated=duplicated_intermediates > 0,
                    max_total_bytes=policy.max_total_bytes,
                )
            )
            reasons.extend(sched_rejections)
            if schedule_estimate is not None:
                est_regs = typing.cast(
                    "int | None",
                    schedule_estimate.get("estimated_registers_per_thread"),
                )
                est_shared = typing.cast(
                    "int | None", schedule_estimate.get("estimated_shared_bytes")
                )
                est_traffic = typing.cast(
                    "int | None",
                    schedule_estimate.get("estimated_endpoint_semantic_traffic_bytes"),
                )
                est_launches = typing.cast(
                    "int | None", schedule_estimate.get("estimated_kernel_launches")
                )
        else:
            est_status = "analytical_override_extents"

    dedup_reasons = tuple(dict.fromkeys(reasons))
    return CandidateCostBreakdown(
        macs=total_macs,
        flops=total_flops,
        einsum_count=einsum_count,
        binary_einsum_count=binary_einsum_count,
        shared_intermediates=shared_intermediates,
        duplicated_intermediates=duplicated_intermediates,
        peak_scratch_bytes=peak_scratch,
        aligned_scratch_bytes=aligned_scratch,
        materialized_bytes=materialized,
        total_live_bytes=total_live,
        max_work_degree=max_work_degree,
        feasible=not dedup_reasons,
        rejection_reasons=dedup_reasons,
        estimated_registers_per_thread=est_regs,
        estimated_shared_bytes=est_shared,
        estimated_traffic_bytes=est_traffic,
        estimated_kernel_launches=est_launches,
        schedule_estimator_status=est_status,
        schedule_estimate=schedule_estimate,
    )


# ---------------------------------------------------------------------------
# Materialization of Extracted E-Graph Choices Back to TensorIR Program
# ---------------------------------------------------------------------------


def _make_einsum_node(
    inputs: tuple[Node, ...],
    labels: tuple[tuple[int, ...], ...],
    output: tuple[int, ...],
    coefficient: tuple[int, int],
    *,
    final_spec: typing.Any = None,
) -> Node:
    norm_labels, norm_output = _normalize_labels(labels, output)
    attrs = {
        "labels": norm_labels,
        "output": norm_output,
        "coefficient": coefficient,
    }
    if final_spec is None:
        domains: dict[int, Index] = {}
        for child, grp in zip(inputs, norm_labels, strict=True):
            for lbl, idx in zip(grp, child.spec.indices, strict=True):
                domains.setdefault(lbl, idx)
        indices = tuple(
            replace(domains[lbl], name=f"c{pos}") for pos, lbl in enumerate(norm_output)
        )
        declared = inputs[0].spec.result(
            indices=indices,
            differentiable=any(ch.spec.differentiable for ch in inputs),
        )
    else:
        declared = final_spec
    spec = _infer("einsum", inputs, attrs, declared)
    return Node("einsum", inputs, spec, tuple(attrs.items()))


def _make_best_binary_einsum(
    left: Node,
    right: Node,
    labels: tuple[tuple[int, ...], tuple[int, ...]],
    output: tuple[int, ...],
    coefficient: tuple[int, int],
    *,
    final_spec: typing.Any = None,
) -> Node:
    """Prefer an operand order admitted by direct GEMM lowering when available."""
    primary = _make_einsum_node(
        (left, right), labels, output, coefficient, final_spec=final_spec
    )
    if gemm_contract(primary) is not None:
        return primary
    swapped = _make_einsum_node(
        (right, left),
        (labels[1], labels[0]),
        output,
        coefficient,
        final_spec=final_spec,
    )
    if gemm_contract(swapped) is not None:
        return swapped
    return primary


def _make_transpose_node(child: Node, axes: tuple[int, ...]) -> Node:
    attrs = {"axes": axes}
    spec = _infer("transpose", (child,), attrs, child.spec)
    return Node("transpose", (child,), spec, tuple(attrs.items()))


@dataclass(frozen=True)
class _RegionContext:
    """Mapping between a Program's contraction regions and its ContractionEGraph."""

    program: Program
    egraph: ContractionEGraph
    region_nodes: frozenset[Node]
    region_roots: tuple[Node, ...]
    root_eclasses: dict[Node, int]
    leaf_nodes: tuple[Node, ...]
    leaf_id_by_node: dict[Node, int]


def _ingest_program_into_egraph(
    program: Program,
    budget: ContractionSearchBudget,
) -> tuple[_RegionContext | None, int, int, str | None]:
    """Identify pure contraction regions and ingest them into a bounded e-graph.

    Returns ``(context, regions_analyzed, regions_skipped, skip_reason)``.
    """
    precision_contracts = precision_execution_contracts(program)
    live = program.live_nodes
    outputs = set(program.outputs.values())

    region_set: set[Node] = set()
    for node in live:
        if _is_pure_contraction(node, precision_contracts) or _is_pure_transpose(
            node, precision_contracts
        ):
            region_set.add(node)

    # Pure transposes that are not connected to any pure contraction add no
    # contraction rewrite opportunities; keep only pure contractions and
    # transposes adjacent to them.
    pure_contractions = {
        n for n in region_set if _is_pure_contraction(n, precision_contracts)
    }
    if not pure_contractions:
        return None, 0, 0, None

    consumers_by_node: dict[Node, list[Node]] = {n: [] for n in live}
    for n in live:
        for child in n.inputs:
            consumers_by_node[child].append(n)

    def _adjacent_to_contraction(t_node: Node) -> bool:
        if any(c in pure_contractions for c in consumers_by_node[t_node]):
            return True
        return t_node.inputs[0] in pure_contractions

    region_set = {
        n for n in region_set if n in pure_contractions or _adjacent_to_contraction(n)
    }

    if len(region_set) > budget.max_region_nodes:
        return None, 0, 1, "max_region_nodes budget exceeded"

    # Region roots: region nodes that are program outputs or consumed by a
    # boundary/non-region node.
    region_roots = tuple(
        n
        for n in live
        if n in region_set
        and (n in outputs or any(c not in region_set for c in consumers_by_node[n]))
    )
    if not region_roots:
        return None, 0, 0, None

    egraph = ContractionEGraph(budget)
    leaf_nodes: list[Node] = []
    leaf_id_by_node: dict[Node, int] = {}
    node_to_eclass: dict[Node, int] = {}

    def _meta_for_node(node: Node) -> _EClassMeta:
        return _EClassMeta(
            indices=node.spec.indices,
            dtype=node.spec.dtype,
            representation=node.spec.representation,
            differentiable=node.spec.differentiable,
            precision_contract=precision_contracts.get(node),
        )

    def _ensure_leaf(node: Node) -> int:
        existing = node_to_eclass.get(node)
        if existing is not None:
            return existing
        lid = len(leaf_nodes)
        leaf_nodes.append(node)
        leaf_id_by_node[node] = lid
        cid = egraph.add(_LeafENode(lid), _meta_for_node(node), enforce_budget=False)
        assert cid is not None
        node_to_eclass[node] = cid
        return cid

    for node in live:
        if node not in region_set:
            continue
        child_cids = tuple(
            node_to_eclass[ch] if ch in region_set else _ensure_leaf(ch)
            for ch in node.inputs
        )
        if node.op == "transpose":
            enode: _ENode = _TransposeENode(child_cids[0], tuple(node.attrs["axes"]))
        else:
            enode = _ContractionENode(
                child_cids,
                tuple(tuple(grp) for grp in node.attrs["labels"]),
                tuple(node.attrs["output"]),
                tuple(node.attrs["coefficient"]),
            )
        cid = egraph.add(enode, _meta_for_node(node), enforce_budget=False)
        assert cid is not None
        node_to_eclass[node] = cid

    root_eclasses = {root: egraph.find(node_to_eclass[root]) for root in region_roots}
    ctx = _RegionContext(
        program=program,
        egraph=egraph,
        region_nodes=frozenset(region_set),
        region_roots=region_roots,
        root_eclasses=root_eclasses,
        leaf_nodes=tuple(leaf_nodes),
        leaf_id_by_node=leaf_id_by_node,
    )
    return ctx, 1, 0, None


def _rebuild_program_from_choices(
    ctx: _RegionContext,
    choices: Mapping[int, _ENode],
    *,
    duplicate_shared: bool = False,
) -> tuple[Program, int]:
    """Materialize a valid TensorIR ``Program`` from chosen e-graph e-nodes.

    Returns ``(program, duplicated_intermediate_count)``.
    """
    program = ctx.program
    egraph = ctx.egraph
    replacements: dict[Node, Node] = {}
    duplicated_count = 0

    # Cache materialized e-classes so shared producers become one SSA Node
    # across all roots (unless `duplicate_shared=True` clones cross-root
    # intermediates to break long lifetimes).
    shared_cache: dict[int, Node] = {}

    def _materialize_eclass(
        cid: int,
        *,
        final_spec: typing.Any = None,
        local_cache: dict[int, Node] | None = None,
    ) -> Node:
        nonlocal duplicated_count
        cid = egraph.find(cid)
        if local_cache is not None and cid in local_cache:
            cached_local = local_cache[cid]
            if final_spec is None or cached_local.spec == final_spec:
                return cached_local
        if not duplicate_shared and cid in shared_cache:
            cached_shared = shared_cache[cid]
            if final_spec is None or cached_shared.spec == final_spec:
                return cached_shared

        enode = choices[cid]
        if isinstance(enode, _LeafENode):
            leaf_orig = ctx.leaf_nodes[enode.leaf_id]
            res = replacements[leaf_orig]
        elif isinstance(enode, _TransposeENode):
            child_node = _materialize_eclass(enode.child, local_cache=local_cache)
            res = _make_transpose_node(child_node, enode.axes)
        else:
            child_nodes = tuple(
                _materialize_eclass(ch, local_cache=local_cache)
                for ch in enode.children
            )
            if len(child_nodes) == 2:
                res = _make_best_binary_einsum(
                    child_nodes[0],
                    child_nodes[1],
                    (enode.labels[0], enode.labels[1]),
                    enode.output,
                    enode.coefficient,
                    final_spec=final_spec,
                )
            else:
                res = _make_einsum_node(
                    child_nodes,
                    enode.labels,
                    enode.output,
                    enode.coefficient,
                    final_spec=final_spec,
                )

        if local_cache is not None:
            if (
                duplicate_shared
                and cid in shared_cache
                and not isinstance(enode, _LeafENode)
            ):
                duplicated_count += 1
            local_cache[cid] = res
        if cid not in shared_cache or final_spec is not None:
            shared_cache[cid] = res
        return res

    # Reconstruct full program in original topological order so non-region
    # boundaries (e.g., stop_gradient, where, add) between strata stay intact.
    for node in program.live_nodes:
        if node in ctx.region_nodes:
            if node in ctx.root_eclasses:
                root_cid = egraph.find(ctx.root_eclasses[node])
                local_cache = {} if duplicate_shared else None
                replacements[node] = _materialize_eclass(
                    root_cid,
                    final_spec=node.spec if node.op == "einsum" else None,
                    local_cache=local_cache,
                )
            continue
        new_inputs = tuple(replacements[ch] for ch in node.inputs)
        if new_inputs == node.inputs:
            replacements[node] = node
        else:
            spec = _infer(node.op, new_inputs, node.attrs, node.spec)
            replacements[node] = Node(node.op, new_inputs, spec, node.attributes)

    outputs = {name: replacements[n] for name, n in program.outputs.items()}
    definitions = tuple(replacements.get(d, d) for d in program.definitions)
    provenance = remap_precision_execution(
        program,
        {n: replacements[n] for n in program.live_nodes if n in replacements},
        outputs,
        definitions,
        allow_pruned=True,
    )
    return Program(
        outputs, definitions=definitions, provenance=provenance
    ), duplicated_count


# ---------------------------------------------------------------------------
# Joint Multi-Root DAG Extraction (Exact Branch-and-Bound + Portfolio)
# ---------------------------------------------------------------------------


def _representative_enodes(egraph: ContractionEGraph, cid: int) -> tuple[_ENode, ...]:
    """Deduplicate commuted binary e-nodes that share the same unordered child pair."""
    cid = egraph.find(cid)
    selected: list[_ENode] = []
    seen_binary: set[tuple[tuple[int, ...], tuple[int, int], tuple[int, ...]]] = set()
    for enode in egraph.nodes(cid):
        if isinstance(enode, _LeafENode):
            return (enode,)
        if isinstance(enode, _TransposeENode):
            if egraph.find(enode.child) == cid:
                continue
            selected.append(enode)
            continue
        if len(enode.children) == 2:
            # Canonical unordered child pair + output domains.
            sig = (
                tuple(sorted(egraph.find(c) for c in enode.children)),
                enode.coefficient,
                tuple(len(grp) for grp in enode.labels)
                if enode.children[0] == enode.children[1]
                else (),
            )
            # Keep distinct contractions when the same child pair contracts on
            # different axes (e.g. A @ A vs A @ A^T): include canonical label key.
            c0, c1 = egraph.find(enode.children[0]), egraph.find(enode.children[1])
            l0, l1 = enode.labels
            if c0 > c1:
                c0, c1, l0, l1 = c1, c0, l1, l0
            nl, no = _normalize_labels((l0, l1), enode.output)
            full_sig = ((c0, c1), enode.coefficient, (*nl[0], -1, *nl[1], -2, *no))
            _ = sig
            if full_sig in seen_binary:
                continue
            seen_binary.add(full_sig)
        selected.append(enode)
    return tuple(selected)


def _violates_axis_limits(meta: _EClassMeta, axis_limits: Mapping[str, int]) -> bool:
    if not axis_limits:
        return False
    return any(
        sum(idx.space.kind == kind for idx in meta.indices) > limit
        for kind, limit in axis_limits.items()
    )


def _bottom_up_tree_costs(
    egraph: ContractionEGraph,
    evaluation_extents: Mapping[str, int] | None,
    *,
    amortize: Mapping[int, int] | None = None,
    memory_first: bool = False,
    root_set: set[int] | None = None,
    axis_limits: Mapping[str, int] | None = None,
) -> tuple[dict[int, tuple[float, int, int, _ENode]], dict[int, int]]:
    """Standard fixed-point bottom-up tree DP (returns best e-node + lower bound)."""
    # Value tuple: (amortized_macs, transpose_count, peak_intermediate_bytes, enode)
    best: dict[int, tuple[float, int, int, _ENode]] = {}
    min_own: dict[int, int] = {}
    limits = axis_limits or {}
    roots = root_set or set()

    for cid in egraph.live_eclasses():
        reps = _representative_enodes(egraph, cid)
        min_own[cid] = min(
            (_enode_macs(egraph, en, evaluation_extents) for en in reps),
            default=0,
        )
        for en in reps:
            if isinstance(en, _LeafENode):
                best[cid] = (0.0, 0, 0, en)

    changed = True
    max_rounds = len(egraph.live_eclasses()) + 4
    rounds = 0
    while changed and rounds < max_rounds:
        changed = False
        rounds += 1
        for cid in egraph.live_eclasses():
            if (
                limits
                and cid not in roots
                and not any(
                    isinstance(en, _LeafENode)
                    for en in _representative_enodes(egraph, cid)
                )
                and _violates_axis_limits(egraph.meta(cid), limits)
            ):
                continue
            for en in _representative_enodes(egraph, cid):
                children = tuple(egraph.find(c) for c in en.children_ids())
                if cid in children:
                    continue
                if any(ch not in best for ch in children):
                    continue
                own_macs = _enode_macs(egraph, en, evaluation_extents)
                divisor = float(amortize.get(cid, 1)) if amortize else 1.0
                node_bytes = (
                    0
                    if cid in roots or isinstance(en, _LeafENode)
                    else egraph.meta(cid).effective_bytes(evaluation_extents)
                )
                child_macs = sum(best[ch][0] for ch in children)
                child_transposes = sum(best[ch][1] for ch in children) + (
                    1 if isinstance(en, _TransposeENode) else 0
                )
                child_peak = max((best[ch][2] for ch in children), default=0)
                total_macs = own_macs / divisor + child_macs
                peak_b = max(node_bytes, child_peak)

                cur = best.get(cid)
                if memory_first:
                    better = cur is None or (peak_b, total_macs, child_transposes) < (
                        cur[2],
                        cur[0],
                        cur[1],
                    )
                else:
                    better = cur is None or (total_macs, child_transposes, peak_b) < (
                        cur[0],
                        cur[1],
                        cur[2],
                    )
                if better:
                    best[cid] = (total_macs, child_transposes, peak_b, en)
                    changed = True

    return best, min_own


def _root_reach_counts(
    egraph: ContractionEGraph, root_cids: Sequence[int]
) -> dict[int, int]:
    """Count how many distinct roots can reach each e-class in the e-graph."""
    counts: dict[int, int] = {}
    for root in root_cids:
        seen: set[int] = set()
        stack = [egraph.find(root)]
        while stack:
            cid = stack.pop()
            if cid in seen:
                continue
            seen.add(cid)
            for en in _representative_enodes(egraph, cid):
                for raw_ch in en.children_ids():
                    ch = egraph.find(raw_ch)
                    if ch not in seen:
                        stack.append(ch)
        for cid in seen:
            counts[cid] = counts.get(cid, 0) + 1
    return counts


def _dag_choice_macs(
    egraph: ContractionEGraph,
    root_cids: Sequence[int],
    choices: Mapping[int, _ENode],
    evaluation_extents: Mapping[str, int] | None,
    *,
    axis_limits: Mapping[str, int] | None = None,
) -> tuple[int, int, int] | None:
    """Return exact (joint DAG MACs, transpose count, max inter bytes), or None if invalid."""
    visited: dict[int, int] = {}
    root_set = {egraph.find(r) for r in root_cids}
    limits = axis_limits or {}
    total_macs = 0
    transpose_count = 0
    max_inter_bytes = 0

    def _visit(cid: int) -> bool:
        nonlocal total_macs, transpose_count, max_inter_bytes
        cid = egraph.find(cid)
        state = visited.get(cid, 0)
        if state == 2:
            return True
        if state == 1:
            return False
        visited[cid] = 1
        en = choices.get(cid)
        if en is None:
            return False
        for ch in en.children_ids():
            if not _visit(ch):
                return False
        visited[cid] = 2
        total_macs += _enode_macs(egraph, en, evaluation_extents)
        if isinstance(en, _TransposeENode):
            transpose_count += 1
        if cid not in root_set and not isinstance(en, _LeafENode):
            c_meta = egraph.meta(cid)
            if _violates_axis_limits(c_meta, limits):
                return False
            max_inter_bytes = max(
                max_inter_bytes, c_meta.effective_bytes(evaluation_extents)
            )
        return True

    for r in root_cids:
        if not _visit(r):
            return None
    return total_macs, transpose_count, max_inter_bytes


def _extract_joint_dags_bnb(
    ctx: _RegionContext,
    root_cids: tuple[int, ...],
    *,
    policy: ContractionSearchPolicy,
    evaluation_extents: Mapping[str, int] | None,
    max_results: int,
    state_budget: int,
) -> tuple[list[tuple[str, dict[int, _ENode]]], bool]:
    """Exact joint multi-root DAG branch-and-bound charging shared nodes ONCE."""
    egraph = ctx.egraph
    root_set = set(root_cids)
    axis_limits = dict(policy.max_intermediate_axes)
    reps_by_cid = {
        cid: _representative_enodes(egraph, cid) for cid in egraph.live_eclasses()
    }
    tree_best, _ = _bottom_up_tree_costs(
        egraph, evaluation_extents, root_set=root_set, axis_limits=axis_limits
    )

    # Track verified-feasible solutions separately from unverified/infeasible ones:
    # only solutions verified against full dependency-order memory limits may
    # tighten the branch-and-bound cutoff, preventing infeasible overlapping
    # schedules from pruning genuinely feasible DAGs.
    feasible_solutions: dict[
        tuple[tuple[int, _ENode], ...], tuple[int, int, int, dict[int, _ENode]]
    ] = {}
    fallback_solutions: dict[
        tuple[tuple[int, _ENode], ...], tuple[int, int, int, dict[int, _ENode]]
    ] = {}
    has_mem_cap = (
        policy.max_scratch_bytes is not None or policy.max_total_bytes is not None
    )
    states_visited = 0
    capped = False

    chosen: dict[int, _ENode] = {}

    def _creates_cycle(start_cid: int, child_ids: tuple[int, ...]) -> bool:
        stack = [c for c in child_ids if c == start_cid or c in chosen]
        seen: set[int] = set()
        while stack:
            curr = stack.pop()
            if curr == start_cid:
                return True
            if curr in seen:
                continue
            seen.add(curr)
            en_c = chosen.get(curr)
            if en_c is not None:
                for raw_nxt in en_c.children_ids():
                    nxt = egraph.find(raw_nxt)
                    if nxt == start_cid or nxt in chosen:
                        stack.append(nxt)
        return False

    def _is_memory_feasible(reachable: Mapping[int, _ENode]) -> bool:
        if not has_mem_cap:
            return True
        prog_cand, _ = _rebuild_program_from_choices(ctx, reachable)
        peak_s, _, _, total_live = _dependency_order_memory_metrics(
            prog_cand, evaluation_extents
        )
        if policy.max_scratch_bytes is not None and peak_s > policy.max_scratch_bytes:
            return False
        if policy.max_total_bytes is not None and total_live > policy.max_total_bytes:
            return False
        return True

    def _collect_solution(
        total_macs: int, total_transposes: int, max_inter_b: int
    ) -> None:
        # Restrict choice dict strictly to reachable e-classes from root_cids.
        reachable: dict[int, _ENode] = {}
        stack = list(root_cids)
        while stack:
            c = stack.pop()
            if c in reachable:
                continue
            en = chosen[c]
            reachable[c] = en
            for ch in en.children_ids():
                stack.append(egraph.find(ch))
        key = tuple(sorted(reachable.items()))
        if key in feasible_solutions or key in fallback_solutions:
            return
        if _is_memory_feasible(reachable):
            feasible_solutions[key] = (
                total_macs,
                total_transposes,
                max_inter_b,
                reachable,
            )
        else:
            fallback_solutions[key] = (
                total_macs,
                total_transposes,
                max_inter_b,
                reachable,
            )

    # Dynamic upper bound only tightens once we have >= max_results verified
    # feasible solutions.
    def _current_cutoff() -> tuple[int, int] | None:
        if len(feasible_solutions) < max_results:
            return None
        ordered = sorted(feasible_solutions.values(), key=lambda x: (x[0], x[1], x[2]))
        top = ordered[max_results - 1]
        return (top[0], top[1])

    def _dfs(
        pending: tuple[int, ...],
        cur_macs: int,
        cur_transposes: int,
        cur_max_inter: int,
    ) -> None:
        nonlocal states_visited, capped
        if states_visited >= state_budget:
            capped = True
            return
        states_visited += 1

        # Skip already-chosen e-classes at the front of the worklist.
        idx = 0
        while idx < len(pending) and pending[idx] in chosen:
            idx += 1
        if idx == len(pending):
            _collect_solution(cur_macs, cur_transposes, cur_max_inter)
            return

        cid = pending[idx]
        rest = pending[idx + 1 :]

        cutoff = _current_cutoff()
        if cutoff is not None and (cur_macs, cur_transposes) > cutoff:
            return

        is_leaf_class = any(isinstance(en, _LeafENode) for en in reps_by_cid[cid])
        c_meta = egraph.meta(cid)
        if cid not in root_set and not is_leaf_class:
            if _violates_axis_limits(c_meta, axis_limits):
                return
            node_bytes = c_meta.effective_bytes(evaluation_extents)
            if (
                policy.max_scratch_bytes is not None
                and node_bytes > policy.max_scratch_bytes
            ):
                return
        else:
            node_bytes = 0

        # Order candidate e-nodes to explore already-shared children, direct
        # contractions (over extra transposes), and low incremental cost first.
        def _choice_priority(en: _ENode) -> tuple[typing.Any, ...]:
            ch_ids = tuple(egraph.find(c) for c in en.children_ids())
            unmaterialized = tuple(c for c in ch_ids if c not in chosen)
            own_m = _enode_macs(egraph, en, evaluation_extents)
            est_child = sum(
                tree_best[c][0] if c in tree_best else 0.0 for c in unmaterialized
            )
            is_transpose = 1 if isinstance(en, _TransposeENode) else 0
            return (
                0 if not unmaterialized else 1,
                own_m + est_child,
                is_transpose,
                len(en.children_ids()),
                _enode_sort_key(en),
            )

        candidates = sorted(reps_by_cid[cid], key=_choice_priority)
        for en in candidates:
            if states_visited >= state_budget:
                capped = True
                break
            ch_ids = tuple(egraph.find(c) for c in en.children_ids())
            if _creates_cycle(cid, ch_ids):
                continue
            own_m = _enode_macs(egraph, en, evaluation_extents)
            new_macs = cur_macs + own_m
            new_transposes = cur_transposes + (
                1 if isinstance(en, _TransposeENode) else 0
            )
            cutoff = _current_cutoff()
            if cutoff is not None and (new_macs, new_transposes) > cutoff:
                continue
            en_inter = 0 if isinstance(en, _LeafENode) else node_bytes
            new_max_inter = max(cur_max_inter, en_inter)

            chosen[cid] = en
            next_pending = tuple(c for c in ch_ids if c not in chosen) + rest
            _dfs(next_pending, new_macs, new_transposes, new_max_inter)
            del chosen[cid]

    _dfs(root_cids, 0, 0, 0)

    ranked_feasible = sorted(
        feasible_solutions.values(), key=lambda x: (x[0], x[1], x[2])
    )
    ranked_fallback = sorted(
        fallback_solutions.values(), key=lambda x: (x[0], x[1], x[2])
    )
    combined = (ranked_feasible + ranked_fallback)[:max_results]
    results = [(f"egraph_shared_dag_{i}", sol[3]) for i, sol in enumerate(combined)]
    return results, capped


def _coordinate_descent_extract(
    egraph: ContractionEGraph,
    root_cids: tuple[int, ...],
    initial_choices: dict[int, _ENode],
    *,
    policy: ContractionSearchPolicy,
    evaluation_extents: Mapping[str, int] | None,
) -> dict[int, _ENode]:
    """Iteratively swap per-e-class choices to improve true joint DAG MACs."""
    choices = dict(initial_choices)
    axis_limits = dict(policy.max_intermediate_axes)
    cur_eval = _dag_choice_macs(
        egraph, root_cids, choices, evaluation_extents, axis_limits=axis_limits
    )
    if cur_eval is None:
        return choices

    for _ in range(4):
        improved = False
        # Collect currently reachable e-classes.
        reachable: list[int] = []
        seen: set[int] = set()
        stack = list(root_cids)
        while stack:
            c = stack.pop()
            if c in seen:
                continue
            seen.add(c)
            reachable.append(c)
            for ch in choices[c].children_ids():
                stack.append(egraph.find(ch))

        for cid in reachable:
            orig = choices[cid]
            for alt in _representative_enodes(egraph, cid):
                if alt == orig:
                    continue
                choices[cid] = alt
                # Ensure all newly referenced children have choices.
                trial = dict(choices)
                ev = _dag_choice_macs(
                    egraph,
                    root_cids,
                    trial,
                    evaluation_extents,
                    axis_limits=axis_limits,
                )
                if ev is None:
                    choices[cid] = orig
                    continue
                if (
                    policy.max_scratch_bytes is not None
                    and ev[2] > policy.max_scratch_bytes
                ):
                    choices[cid] = orig
                    continue
                if ev < cur_eval:
                    cur_eval = ev
                    orig = alt
                    improved = True
                else:
                    choices[cid] = orig
        if not improved:
            break
    return choices


def _binary_association_baseline(
    program: Program, *, left_assoc: bool
) -> Program | None:
    """Build a pure left- or right-associative binary tree baseline for n-ary einsums."""
    precision_contracts = precision_execution_contracts(program)
    replacements: dict[Node, Node] = {}
    changed = False

    for node in program.live_nodes:
        inputs = tuple(replacements[ch] for ch in node.inputs)
        if _is_pure_contraction(node, precision_contracts) and len(inputs) >= 3:
            changed = True
            cur_inputs = list(inputs)
            cur_labels = [tuple(grp) for grp in node.attrs["labels"]]
            final_out = tuple(node.attrs["output"])
            coeff = tuple(node.attrs["coefficient"])
            while len(cur_inputs) > 2:
                if left_assoc:
                    i, j = 0, 1
                else:
                    i, j = len(cur_inputs) - 2, len(cur_inputs) - 1
                rem_labels = set(final_out)
                for idx, grp in enumerate(cur_labels):
                    if idx not in (i, j):
                        rem_labels.update(grp)
                pair_labels = tuple(dict.fromkeys(cur_labels[i] + cur_labels[j]))
                retained = tuple(lbl for lbl in pair_labels if lbl in rem_labels)
                mid = _make_best_binary_einsum(
                    cur_inputs[i],
                    cur_inputs[j],
                    (cur_labels[i], cur_labels[j]),
                    retained,
                    (1, 1),
                )
                cur_inputs[i : j + 1] = [mid]
                cur_labels[i : j + 1] = [retained]
            replacements[node] = _make_best_binary_einsum(
                cur_inputs[0],
                cur_inputs[1],
                (cur_labels[0], cur_labels[1]),
                final_out,
                coeff,
                final_spec=node.spec,
            )
        else:
            if inputs == node.inputs:
                replacements[node] = node
            else:
                spec = _infer(node.op, inputs, node.attrs, node.spec)
                replacements[node] = Node(node.op, inputs, spec, node.attributes)

    if not changed:
        return None
    outputs = {name: replacements[n] for name, n in program.outputs.items()}
    definitions = tuple(replacements.get(d, d) for d in program.definitions)
    provenance = remap_precision_execution(
        program, replacements, outputs, definitions, allow_pruned=True
    )
    return Program(outputs, definitions=definitions, provenance=provenance)


# ---------------------------------------------------------------------------
# Candidate Deduplication, Shortlist Selection, and Provenance Attachment
# ---------------------------------------------------------------------------


def _program_structure_key(
    program: Program, evaluation_extents: Mapping[str, int] | None
) -> tuple[typing.Any, ...]:
    """Distinguish structurally identical graphs with different SSA sharing."""
    macs = 0
    for n in program.live_nodes:
        m, _ = _node_macs_and_flops(n, evaluation_extents)
        macs += m
    peak_s, _, _, _ = _dependency_order_memory_metrics(program, evaluation_extents)
    return (program.logical_hash, len(program.live_nodes), macs, peak_s)


def _select_and_build_result(
    incumbent: Program,
    raw_candidates: list[tuple[str, Program, int, tuple[str, ...]]],
    *,
    mode: str,
    policy: ContractionSearchPolicy,
    target: str | CudaTargetInfo,
    evaluation_extents: Mapping[str, int] | None,
    cache_identity: str,
    egraph_stats: EGraphStats,
    fallback_reason: str | None,
    start_time: float,
    total_explored: int,
) -> ContractionSearchResult:
    """Evaluate, shortlist, run schedule estimator, rank, and emit provenance."""
    # Deduplicate candidates while always keeping the incumbent first.
    deduped: list[tuple[str, Program, int, tuple[str, ...]]] = []
    seen_keys: set[tuple[typing.Any, ...]] = set()
    for label, prog, dup_cnt, rules in raw_candidates:
        key = _program_structure_key(prog, evaluation_extents)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append((label, prog, dup_cnt, rules))

    # Pass 1: fast analytical DAG + packed-lifetime evaluation on all candidates.
    prelim: list[
        tuple[int, str, Program, int, tuple[str, ...], CandidateCostBreakdown]
    ] = []
    for idx, (label, prog, dup_cnt, rules) in enumerate(deduped):
        cost = _evaluate_candidate_cost(
            prog,
            policy=policy,
            target=target,
            evaluation_extents=evaluation_extents,
            duplicated_intermediates=dup_cnt,
            run_schedule_estimator=False,
        )
        prelim.append((idx, label, prog, dup_cnt, rules, cost))

    # Always shortlist incumbent + top-(K-1) candidates by analytical ranking key.
    incumbent_entry = prelim[0]
    others_sorted = sorted(prelim[1:], key=lambda row: (row[5].ranking_key(), row[0]))
    shortlist_limit = max(1, policy.budget.max_shortlist)
    shortlist_indices = {incumbent_entry[0]} | {
        row[0] for row in others_sorted[: max(0, shortlist_limit - 1)]
    }

    # Pass 2: run schedule estimator on the shortlisted top-K candidates.
    evaluated: list[
        tuple[int, str, Program, int, tuple[str, ...], CandidateCostBreakdown]
    ] = []
    for idx, label, prog, dup_cnt, rules, prelim_cost in prelim:
        cost = prelim_cost
        if idx in shortlist_indices and policy.use_schedule_estimator:
            cost = _evaluate_candidate_cost(
                prog,
                policy=policy,
                target=target,
                evaluation_extents=evaluation_extents,
                duplicated_intermediates=dup_cnt,
                run_schedule_estimator=True,
            )
        evaluated.append((idx, label, prog, dup_cnt, rules, cost))

    incumbent_cost = evaluated[0][5]

    # Pick the best feasible candidate; fall back cleanly to incumbent if none
    # is feasible or if policy requires strict work improvement and none improves.
    feasible_rows = [row for row in evaluated if row[5].feasible]
    final_fallback = fallback_reason

    if not feasible_rows:
        winner = evaluated[0]
        final_fallback = (
            final_fallback or "no feasible candidate satisfies memory/resource limits"
        )
    else:
        best_feasible = min(
            feasible_rows, key=lambda row: (row[5].ranking_key(), row[0])
        )
        if (
            policy.require_work_improvement
            and incumbent_cost.feasible
            and best_feasible[5].macs >= incumbent_cost.macs
        ):
            winner = evaluated[0]
        elif (
            incumbent_cost.feasible
            and best_feasible[5].ranking_key() >= incumbent_cost.ranking_key()
        ):
            winner = evaluated[0]
        else:
            winner = best_feasible

    winner_idx, winner_label, winner_prog, _, winner_rules, winner_cost = winner
    changed = winner_idx != 0 and (
        winner_prog.logical_hash != incumbent.logical_hash
        or len(winner_prog.live_nodes) != len(incumbent.live_nodes)
    )
    if not changed:
        winner_prog = incumbent
        winner_idx = 0
        winner_label = "incumbent"
        winner_cost = incumbent_cost
        winner_rules = ()

    records: list[CandidateRecord] = []
    rejected_records: list[CandidateRecord] = []
    for idx, label, prog, _, rules, cost in evaluated:
        is_sel = idx == winner_idx
        if not cost.feasible:
            is_rej = True
            rej_reasons = cost.rejection_reasons
        elif not is_sel:
            is_rej = True
            if cost.macs > winner_cost.macs:
                rej_reasons = (
                    f"higher MACs ({cost.macs}) than selected ({winner_cost.macs})",
                )
            elif cost.peak_scratch_bytes > winner_cost.peak_scratch_bytes:
                rej_reasons = (
                    f"higher peak_scratch_bytes ({cost.peak_scratch_bytes}) "
                    f"than selected ({winner_cost.peak_scratch_bytes})",
                )
            else:
                rej_reasons = ("dominated by selected candidate",)
        else:
            is_rej = False
            rej_reasons = ()

        rec = CandidateRecord(
            candidate_id=f"cand_{idx}",
            label=label,
            logical_hash=prog.logical_hash,
            cost=cost,
            selected=is_sel,
            rejected=is_rej,
            rejection_reasons=rej_reasons,
            applied_rewrites=rules,
        )
        records.append(rec)
        if is_rej:
            rejected_records.append(rec)

    elapsed = time.perf_counter() - start_time
    report = ContractionSearchReport(
        changed=changed,
        mode=mode,
        selected_candidate=winner_label,
        selected_logical_hash=winner_prog.logical_hash,
        incumbent_logical_hash=incumbent.logical_hash,
        policy=policy,
        cache_identity=cache_identity,
        egraph_stats=egraph_stats,
        applied_rewrites=winner_rules if changed else (),
        candidates=tuple(records),
        rejected_candidates=tuple(rejected_records),
        cost_before=incumbent_cost,
        cost_after=winner_cost,
        fallback_reason=final_fallback,
        compile_time_seconds=elapsed,
        total_candidates_explored=total_explored,
    )

    out_prog = Program(
        winner_prog.outputs,
        definitions=winner_prog.definitions,
        provenance={
            **winner_prog.provenance,
            "contraction_egraph": report.to_payload(),
        },
    )
    return ContractionSearchResult(program=out_prog, report=report)


def _resolve_policy_and_inputs(
    program: Program,
    *,
    policy: ContractionSearchPolicy | None,
    allow_fp_reassociation: bool | None,
    max_scratch_bytes: int | None,
    max_total_bytes: int | None,
    max_intermediate_axes: Mapping[str, int] | None,
    evaluation_extents: Mapping[str, int] | None,
    target: str | CudaTargetInfo | None,
    budget: ContractionSearchBudget | None,
    requested_outputs: Sequence[str] | None,
) -> tuple[
    Program,
    ContractionSearchPolicy,
    str | CudaTargetInfo,
    dict[str, int] | None,
    str,
]:
    if not isinstance(program, Program):
        raise TypeError("contraction search requires a TensorIR Program")
    if policy is not None and not isinstance(policy, ContractionSearchPolicy):
        raise TypeError("policy must be a ContractionSearchPolicy or None")
    if allow_fp_reassociation is not None and type(allow_fp_reassociation) is not bool:
        raise TypeError("allow_fp_reassociation must be a bool or None")

    eff_policy = ContractionSearchPolicy.disabled() if policy is None else policy
    overrides: dict[str, typing.Any] = {}
    if allow_fp_reassociation is not None:
        overrides["allow_fp_reassociation"] = allow_fp_reassociation
    if max_scratch_bytes is not None:
        overrides["max_scratch_bytes"] = max_scratch_bytes
    if max_total_bytes is not None:
        overrides["max_total_bytes"] = max_total_bytes
    if max_intermediate_axes is not None:
        overrides["max_intermediate_axes"] = _normalize_axis_limits(
            max_intermediate_axes
        )
    if evaluation_extents is not None:
        overrides["evaluation_extents"] = _normalize_extents(evaluation_extents)
    if isinstance(target, str):
        overrides["target"] = target
    elif isinstance(target, CudaTargetInfo):
        overrides["target"] = target.architecture
    elif target is not None:
        raise TypeError("target must be a str, CudaTargetInfo, or None")
    if budget is not None:
        overrides["budget"] = budget

    if overrides:
        eff_policy = replace(eff_policy, **overrides)

    # Project requested outputs if provided.
    working = program
    if requested_outputs is not None:
        if isinstance(requested_outputs, str):
            raise TypeError("requested_outputs must be a sequence of output names")
        req = tuple(requested_outputs)
        if not req:
            raise ValueError("requested_outputs must not be empty")
        if len(set(req)) != len(req):
            raise ValueError("requested_outputs contains duplicates")
        missing = [name for name in req if name not in program.outputs]
        if missing:
            raise ValueError(f"unknown requested outputs: {', '.join(sorted(missing))}")
        if set(req) != set(program.outputs):
            sub_out = {name: program.outputs[name] for name in req}
            cand = Program(sub_out, definitions=program.definitions)
            prov = remap_precision_execution(
                program,
                {n: n for n in cand.live_nodes},
                sub_out,
                program.definitions,
                allow_pruned=True,
            )
            working = Program(sub_out, definitions=program.definitions, provenance=prov)

    eff_target: str | CudaTargetInfo = (
        target if target is not None else eff_policy.target
    )
    ext_map = (
        dict(eff_policy.evaluation_extents) if eff_policy.evaluation_extents else None
    )
    bound_extents = _program_bound_extents(working, ext_map)
    cache_id = contraction_search_cache_identity(
        eff_policy,
        bound_extents=bound_extents,
        target=eff_target,
        requested_outputs=tuple(working.outputs),
    )
    return working, eff_policy, eff_target, ext_map, cache_id


# ---------------------------------------------------------------------------
# Public Entry Point 1: Bounded E-Graph Multi-Root DAG Search
# ---------------------------------------------------------------------------


def search_shared_contraction_dags(
    program: Program,
    *,
    policy: ContractionSearchPolicy | None = None,
    allow_fp_reassociation: bool | None = None,
    max_scratch_bytes: int | None = None,
    max_total_bytes: int | None = None,
    max_intermediate_axes: Mapping[str, int] | None = None,
    evaluation_extents: Mapping[str, int] | None = None,
    target: str | CudaTargetInfo | None = None,
    budget: ContractionSearchBudget | None = None,
    requested_outputs: Sequence[str] | None = None,
) -> ContractionSearchResult:
    """Search shared multi-output TensorIR contraction DAGs via bounded e-graphs.

    Strict floating-point execution is preserved unless
    ``allow_fp_reassociation=True`` is set either directly or in ``policy``.
    """
    t0 = time.perf_counter()
    working, eff_policy, eff_target, ext_map, cache_id = _resolve_policy_and_inputs(
        program,
        policy=policy,
        allow_fp_reassociation=allow_fp_reassociation,
        max_scratch_bytes=max_scratch_bytes,
        max_total_bytes=max_total_bytes,
        max_intermediate_axes=max_intermediate_axes,
        evaluation_extents=evaluation_extents,
        target=target,
        budget=budget,
        requested_outputs=requested_outputs,
    )

    # Strict FP default: leave incumbent untouched.
    if not eff_policy.allow_fp_reassociation:
        empty_stats = EGraphStats(
            eclasses=0,
            enodes=0,
            rewrites_applied=0,
            iterations=0,
            saturated=True,
            budget_exhausted=False,
            budget_reason=None,
            regions_analyzed=0,
            regions_skipped=0,
        )
        return _select_and_build_result(
            working,
            [("incumbent", working, 0, ())],
            mode="egraph",
            policy=eff_policy,
            target=eff_target,
            evaluation_extents=ext_map,
            cache_identity=cache_id,
            egraph_stats=empty_stats,
            fallback_reason="allow_fp_reassociation is False (strict FP mode)",
            start_time=t0,
            total_explored=1,
        )

    ctx, regions_analyzed, regions_skipped, skip_reason = _ingest_program_into_egraph(
        working, eff_policy.budget
    )
    if ctx is None:
        empty_stats = EGraphStats(
            eclasses=0,
            enodes=0,
            rewrites_applied=0,
            iterations=0,
            saturated=skip_reason is None,
            budget_exhausted=skip_reason is not None,
            budget_reason=skip_reason,
            regions_analyzed=regions_analyzed,
            regions_skipped=regions_skipped,
        )
        return _select_and_build_result(
            working,
            [("incumbent", working, 0, ())],
            mode="egraph",
            policy=eff_policy,
            target=eff_target,
            evaluation_extents=ext_map,
            cache_identity=cache_id,
            egraph_stats=empty_stats,
            fallback_reason=skip_reason,
            start_time=t0,
            total_explored=1,
        )

    egraph = ctx.egraph
    egraph.saturate()
    applied_rules = tuple(sorted(egraph.applied_rule_names))

    root_cids = tuple(
        dict.fromkeys(egraph.find(ctx.root_eclasses[r]) for r in ctx.region_roots)
    )
    root_set = set(root_cids)

    raw_candidates: list[tuple[str, Program, int, tuple[str, ...]]] = [
        ("incumbent", working, 0, ())
    ]

    # Mandatory binary association baselines (left- and right-associative).
    left_prog = _binary_association_baseline(working, left_assoc=True)
    if left_prog is not None:
        raw_candidates.append(("left_assoc", left_prog, 0, ("decompose_nary",)))
    right_prog = _binary_association_baseline(working, left_assoc=False)
    if right_prog is not None:
        raw_candidates.append(("right_assoc", right_prog, 0, ("decompose_nary",)))

    axis_limits = dict(eff_policy.max_intermediate_axes)

    # Portfolio extractor 1: local-min-MACs and local-min-scratch baselines.
    tree_macs, _ = _bottom_up_tree_costs(
        egraph, ext_map, memory_first=False, root_set=root_set, axis_limits=axis_limits
    )
    local_mac_choices = {cid: row[3] for cid, row in tree_macs.items()}
    if all(r in local_mac_choices for r in root_cids):
        prog_lm, dup_lm = _rebuild_program_from_choices(ctx, local_mac_choices)
        raw_candidates.append(("local_min_macs", prog_lm, dup_lm, applied_rules))

    tree_mem, _ = _bottom_up_tree_costs(
        egraph, ext_map, memory_first=True, root_set=root_set, axis_limits=axis_limits
    )
    local_mem_choices = {cid: row[3] for cid, row in tree_mem.items()}
    if all(r in local_mem_choices for r in root_cids):
        prog_mm, dup_mm = _rebuild_program_from_choices(ctx, local_mem_choices)
        raw_candidates.append(("local_min_scratch", prog_mm, dup_mm, applied_rules))

    # Portfolio extractor 2: amortized-sharing + coordinate descent (scales to
    # large multi-root graphs even when branch-and-bound hits its state cap).
    reach = _root_reach_counts(egraph, root_cids)
    tree_shared, _ = _bottom_up_tree_costs(
        egraph,
        ext_map,
        amortize=reach,
        memory_first=False,
        root_set=root_set,
        axis_limits=axis_limits,
    )
    amortized_choices = {cid: row[3] for cid, row in tree_shared.items()}
    if all(r in amortized_choices for r in root_cids):
        refined = _coordinate_descent_extract(
            egraph,
            root_cids,
            amortized_choices,
            policy=eff_policy,
            evaluation_extents=ext_map,
        )
        prog_cd, dup_cd = _rebuild_program_from_choices(ctx, refined)
        raw_candidates.append(("egraph_shared_greedy", prog_cd, dup_cd, applied_rules))

    # Portfolio extractor 3: exact joint multi-root DAG branch-and-bound.
    bnb_state_budget = max(256, eff_policy.budget.max_shortlist * 64)
    bnb_solutions, bnb_capped = _extract_joint_dags_bnb(
        ctx,
        root_cids,
        policy=eff_policy,
        evaluation_extents=ext_map,
        max_results=max(4, eff_policy.budget.max_shortlist),
        state_budget=bnb_state_budget,
    )
    top_choices_for_dup: list[tuple[str, dict[int, _ENode]]] = []
    for label, choices in bnb_solutions:
        prog_b, dup_b = _rebuild_program_from_choices(ctx, choices)
        raw_candidates.append((label, prog_b, dup_b, applied_rules))
        if len(top_choices_for_dup) < 2:
            top_choices_for_dup.append((label, choices))
    if not top_choices_for_dup and all(r in local_mac_choices for r in root_cids):
        top_choices_for_dup.append(("local_min_macs", local_mac_choices))

    # Portfolio extractor 4: intentional per-root duplication variants (to price
    # recomputation when duplicating a cheap shared node lowers peak memory).
    if eff_policy.allow_duplication:
        for base_label, choices in top_choices_for_dup:
            prog_dup, dup_cnt = _rebuild_program_from_choices(
                ctx, choices, duplicate_shared=True
            )
            if dup_cnt > 0:
                raw_candidates.append(
                    (
                        f"{base_label}_duplicated",
                        prog_dup,
                        dup_cnt,
                        applied_rules + ("duplicate_shared",),
                    )
                )

    stats = EGraphStats(
        eclasses=egraph.live_eclass_count,
        enodes=egraph.enode_count,
        rewrites_applied=egraph.rewrites_applied,
        iterations=egraph.iterations,
        saturated=egraph.saturated,
        budget_exhausted=egraph.budget_exhausted or bnb_capped,
        budget_reason=egraph.budget_reason
        or ("branch-and-bound extraction cap reached" if bnb_capped else None),
        regions_analyzed=regions_analyzed,
        regions_skipped=regions_skipped,
    )

    return _select_and_build_result(
        working,
        raw_candidates,
        mode="egraph",
        policy=eff_policy,
        target=eff_target,
        evaluation_extents=ext_map,
        cache_identity=cache_id,
        egraph_stats=stats,
        fallback_reason=stats.budget_reason if stats.budget_exhausted else None,
        start_time=t0,
        total_explored=len(raw_candidates),
    )


# ---------------------------------------------------------------------------
# Public Entry Point 2: Independent Exhaustive Reference Enumerator (Oracle)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FlatContraction:
    """Flattened hypergraph representation of one contraction root."""

    operands: tuple[Node, ...]
    labels: tuple[tuple[int, ...], ...]
    output: tuple[int, ...]
    coefficient: tuple[int, int]
    root_spec: typing.Any


def _flatten_contraction_root(
    node: Node,
    region_set: frozenset[Node],
    precision_contracts: Mapping[Node, tuple[str, str, str, str]],
) -> _FlatContraction | None:
    """Flatten a contraction tree into its leaf hypergraph for oracle enumeration."""
    if not _is_pure_contraction(node, precision_contracts):
        return None
    operands: list[Node] = list(node.inputs)
    labels: list[tuple[int, ...]] = [tuple(grp) for grp in node.attrs["labels"]]
    output = tuple(node.attrs["output"])
    coeff = Fraction(*node.attrs["coefficient"])
    next_lbl = max((lbl for grp in labels for lbl in grp), default=-1) + 1

    # Expand pure binary/n-ary einsum and pure transpose children inside region.
    expanded = True
    while expanded:
        expanded = False
        new_ops: list[Node] = []
        new_lbls: list[tuple[int, ...]] = []
        for op_node, grp in zip(operands, labels, strict=True):
            if op_node in region_set and _is_pure_transpose(
                op_node, precision_contracts
            ):
                axes = tuple(op_node.attrs["axes"])
                remapped = [0] * len(grp)
                for j, lbl in enumerate(grp):
                    remapped[axes[j]] = lbl
                new_ops.append(op_node.inputs[0])
                new_lbls.append(tuple(remapped))
                expanded = True
            elif op_node in region_set and _is_pure_contraction(
                op_node, precision_contracts
            ):
                sub_coeff = Fraction(*op_node.attrs["coefficient"])
                prod_c = coeff * sub_coeff
                if (
                    prod_c.numerator == 0
                    or abs(prod_c.numerator) > _MAX_RATIONAL_COMPONENT
                    or prod_c.denominator > _MAX_RATIONAL_COMPONENT
                ):
                    new_ops.append(op_node)
                    new_lbls.append(grp)
                    continue
                coeff = prod_c
                sub_out = tuple(op_node.attrs["output"])
                sub_lbls = tuple(tuple(g) for g in op_node.attrs["labels"])
                sub_map: dict[int, int] = {
                    s_lbl: o_lbl for s_lbl, o_lbl in zip(sub_out, grp, strict=True)
                }
                for s_grp in sub_lbls:
                    for s_lbl in s_grp:
                        if s_lbl not in sub_map:
                            sub_map[s_lbl] = next_lbl
                            next_lbl += 1
                for ch, s_grp in zip(op_node.inputs, sub_lbls, strict=True):
                    new_ops.append(ch)
                    new_lbls.append(tuple(sub_map[s_lbl] for s_lbl in s_grp))
                expanded = True
            else:
                new_ops.append(op_node)
                new_lbls.append(grp)
        operands, labels = new_ops, new_lbls

    norm_l, norm_o = _normalize_labels(tuple(labels), output)
    return _FlatContraction(
        operands=tuple(operands),
        labels=norm_l,
        output=norm_o,
        coefficient=(coeff.numerator, coeff.denominator),
        root_spec=node.spec,
    )


# A binary tree blueprint over leaf indices: either int (leaf position) or
# tuple of two sub-blueprints.
_TreeBlueprint = int | tuple["_TreeBlueprint", "_TreeBlueprint"]


def _enumerate_binary_blueprints(
    items: tuple[_TreeBlueprint, ...],
) -> list[_TreeBlueprint]:
    """Exhaustively enumerate all unordered binary contraction trees over ``items``."""
    n = len(items)
    if n == 1:
        return [items[0]]
    if n == 2:
        return [(items[0], items[1])]
    results: list[_TreeBlueprint] = []
    seen: set[_TreeBlueprint] = set()
    # Partition indices into unordered bipartitions (left contains item 0 to
    # avoid symmetric duplicate trees).
    for r in range(1, n):
        for rest_left in combinations(range(1, n), r - 1):
            left_idx = (0,) + rest_left
            left_set = set(left_idx)
            right_idx = tuple(i for i in range(n) if i not in left_set)
            left_trees = _enumerate_binary_blueprints(tuple(items[i] for i in left_idx))
            right_trees = _enumerate_binary_blueprints(
                tuple(items[i] for i in right_idx)
            )
            for lt in left_trees:
                for rt in right_trees:
                    tree: _TreeBlueprint = (lt, rt)
                    if tree not in seen:
                        seen.add(tree)
                        results.append(tree)
    return results


def _materialize_blueprint(
    flat: _FlatContraction,
    blueprint: _TreeBlueprint,
    replacements: Mapping[Node, Node],
    shared_nodes: dict[tuple[typing.Any, ...], Node],
    *,
    is_root: bool,
) -> tuple[Node, tuple[int, ...]]:
    """Materialize one binary tree blueprint with canonical cross-root sharing."""
    if isinstance(blueprint, int):
        return replacements[flat.operands[blueprint]], flat.labels[blueprint]

    lt, rt = blueprint

    def _leaf_set(bp: _TreeBlueprint) -> set[int]:
        if isinstance(bp, int):
            return {bp}
        return _leaf_set(bp[0]) | _leaf_set(bp[1])

    all_leaves = set(range(len(flat.operands)))
    sub_leaves = _leaf_set(blueprint)
    outside_leaves = all_leaves - sub_leaves

    left_node, left_lbls = _materialize_blueprint(
        flat, lt, replacements, shared_nodes, is_root=False
    )
    right_node, right_lbls = _materialize_blueprint(
        flat, rt, replacements, shared_nodes, is_root=False
    )

    if is_root:
        out_lbls = flat.output
        coeff = flat.coefficient
        id_l, id_r = id(left_node), id(right_node)
        if id_l <= id_r:
            c0, l0, c1, l1 = left_node, left_lbls, right_node, right_lbls
        else:
            c0, l0, c1, l1 = right_node, right_lbls, left_node, left_lbls
        norm_l, norm_o = _normalize_labels((l0, l1), out_lbls)
        share_key = (id(c0), id(c1), norm_l, norm_o, coeff)
        cached = shared_nodes.get(share_key)
        if cached is not None and cached.spec == flat.root_spec:
            return cached, out_lbls
        node = _make_best_binary_einsum(
            left_node,
            right_node,
            (left_lbls, right_lbls),
            out_lbls,
            coeff,
            final_spec=flat.root_spec,
        )
        shared_nodes.setdefault(share_key, node)
        return node, out_lbls

    outer_present = set(flat.output)
    for idx in outside_leaves:
        outer_present.update(flat.labels[idx])
    retained_set = (set(left_lbls) | set(right_lbls)) & outer_present

    # Canonical operand ordering & retained output ordering for cross-root sharing.
    id_l, id_r = id(left_node), id(right_node)
    if id_l <= id_r:
        c0, l0, c1, l1 = left_node, left_lbls, right_node, right_lbls
    else:
        c0, l0, c1, l1 = right_node, right_lbls, left_node, left_lbls

    raw_out = tuple(
        dict.fromkeys(lbl for grp in (l0, l1) for lbl in grp if lbl in retained_set)
    )
    norm_l, norm_o = _normalize_labels((l0, l1), raw_out)
    share_key = (id(c0), id(c1), norm_l, norm_o, (1, 1))
    cached = shared_nodes.get(share_key)
    if cached is None:
        cached = _make_best_binary_einsum(c0, c1, (l0, l1), raw_out, (1, 1))
        shared_nodes[share_key] = cached
    return cached, raw_out


def enumerate_shared_contraction_dags(
    program: Program,
    *,
    policy: ContractionSearchPolicy | None = None,
    allow_fp_reassociation: bool | None = None,
    max_scratch_bytes: int | None = None,
    max_total_bytes: int | None = None,
    max_intermediate_axes: Mapping[str, int] | None = None,
    evaluation_extents: Mapping[str, int] | None = None,
    target: str | CudaTargetInfo | None = None,
    budget: ContractionSearchBudget | None = None,
    requested_outputs: Sequence[str] | None = None,
) -> ContractionSearchResult:
    """Exhaustive reference oracle enumerating all binary tree combinations across roots.

    Intentionally independent of ``ContractionEGraph`` so unit tests can verify
    e-graph optimality (work-only and memory-constrained) and compare candidate
    counts and compile times directly against the exact exhaustive optimum.
    """
    t0 = time.perf_counter()
    working, eff_policy, eff_target, ext_map, cache_id = _resolve_policy_and_inputs(
        program,
        policy=policy,
        allow_fp_reassociation=allow_fp_reassociation,
        max_scratch_bytes=max_scratch_bytes,
        max_total_bytes=max_total_bytes,
        max_intermediate_axes=max_intermediate_axes,
        evaluation_extents=evaluation_extents,
        target=target,
        budget=budget,
        requested_outputs=requested_outputs,
    )

    zero_stats = EGraphStats(
        eclasses=0,
        enodes=0,
        rewrites_applied=0,
        iterations=0,
        saturated=True,
        budget_exhausted=False,
        budget_reason=None,
        regions_analyzed=0,
        regions_skipped=0,
    )

    if not eff_policy.allow_fp_reassociation:
        return _select_and_build_result(
            working,
            [("incumbent", working, 0, ())],
            mode="exhaustive_oracle",
            policy=eff_policy,
            target=eff_target,
            evaluation_extents=ext_map,
            cache_identity=cache_id,
            egraph_stats=zero_stats,
            fallback_reason="allow_fp_reassociation is False (strict FP mode)",
            start_time=t0,
            total_explored=1,
        )

    precision_contracts = precision_execution_contracts(working)
    live = working.live_nodes
    outputs = set(working.outputs.values())
    consumers: dict[Node, list[Node]] = {n: [] for n in live}
    for n in live:
        for ch in n.inputs:
            consumers[ch].append(n)

    pure_contractions = frozenset(
        n for n in live if _is_pure_contraction(n, precision_contracts)
    )
    # Only transposes that are non-outputs and solely consumed by pure
    # contractions (or other internal transposes) are internal to a flattened
    # contraction root; transposed outputs or transposes consumed by boundary
    # ops remain materialized outside the flattened roots.
    internal_transposes: set[Node] = {
        n
        for n in live
        if _is_pure_transpose(n, precision_contracts) and n not in outputs
    }
    pruning = True
    while pruning:
        pruning = False
        allowed_consumers = pure_contractions | internal_transposes
        for t_node in list(internal_transposes):
            if not consumers[t_node] or any(
                c not in allowed_consumers for c in consumers[t_node]
            ):
                internal_transposes.remove(t_node)
                pruning = True

    region_set = pure_contractions | frozenset(internal_transposes)
    roots = tuple(
        n
        for n in live
        if n in pure_contractions
        and (n in outputs or any(c not in region_set for c in consumers[n]))
    )
    if not roots:
        return _select_and_build_result(
            working,
            [("incumbent", working, 0, ())],
            mode="exhaustive_oracle",
            policy=eff_policy,
            target=eff_target,
            evaluation_extents=ext_map,
            cache_identity=cache_id,
            egraph_stats=zero_stats,
            fallback_reason=None,
            start_time=t0,
            total_explored=1,
        )

    # Nodes strictly internal to the flattened roots: safe to skip rebuilding
    # because no non-region node or output references them directly.
    root_set_nodes = frozenset(roots)
    strictly_internal = frozenset(
        n
        for n in region_set
        if n not in root_set_nodes
        and n not in outputs
        and all(c in region_set for c in consumers[n])
    )

    flats: dict[Node, _FlatContraction] = {}
    per_root_trees: list[list[_TreeBlueprint]] = []
    for r in roots:
        flat = _flatten_contraction_root(r, region_set, precision_contracts)
        if flat is None or len(flat.operands) > eff_policy.budget.max_region_operands:
            return _select_and_build_result(
                working,
                [("incumbent", working, 0, ())],
                mode="exhaustive_oracle",
                policy=eff_policy,
                target=eff_target,
                evaluation_extents=ext_map,
                cache_identity=cache_id,
                egraph_stats=replace(
                    zero_stats,
                    budget_exhausted=True,
                    budget_reason="operand count exceeds max_region_operands",
                    regions_skipped=1,
                ),
                fallback_reason="operand count exceeds max_region_operands",
                start_time=t0,
                total_explored=1,
            )
        flats[r] = flat
        trees = _enumerate_binary_blueprints(tuple(range(len(flat.operands))))
        per_root_trees.append(trees)

    raw_candidates: list[tuple[str, Program, int, tuple[str, ...]]] = [
        ("incumbent", working, 0, ())
    ]
    total_combos = prod(len(ts) for ts in per_root_trees)
    capped = total_combos > eff_policy.budget.max_exhaustive_candidates
    explored = 1

    for combo_idx, combo in enumerate(product(*per_root_trees)):
        if combo_idx >= eff_policy.budget.max_exhaustive_candidates:
            break
        explored += 1
        shared_nodes: dict[tuple[typing.Any, ...], Node] = {}
        replacements: dict[Node, Node] = {}
        root_tree_map = dict(zip(roots, combo, strict=True))
        for node in live:
            if node in root_tree_map:
                flat = flats[node]
                mat, _ = _materialize_blueprint(
                    flat,
                    root_tree_map[node],
                    replacements,
                    shared_nodes,
                    is_root=True,
                )
                replacements[node] = mat
            elif node in strictly_internal:
                continue
            else:
                new_inputs = tuple(replacements[ch] for ch in node.inputs)
                if new_inputs == node.inputs:
                    replacements[node] = node
                else:
                    spec = _infer(node.op, new_inputs, node.attrs, node.spec)
                    replacements[node] = Node(
                        node.op, new_inputs, spec, node.attributes
                    )
        out_map = {name: replacements[n] for name, n in working.outputs.items()}
        definitions = tuple(replacements.get(d, d) for d in working.definitions)
        prov = remap_precision_execution(
            working,
            {n: replacements[n] for n in live if n in replacements},
            out_map,
            definitions,
            allow_pruned=True,
        )
        cand_prog = Program(out_map, definitions=definitions, provenance=prov)
        raw_candidates.append(
            (f"oracle_combo_{combo_idx}", cand_prog, 0, ("exhaustive_reassociate",))
        )

    oracle_stats = EGraphStats(
        eclasses=0,
        enodes=0,
        rewrites_applied=0,
        iterations=0,
        saturated=not capped,
        budget_exhausted=capped,
        budget_reason="max_exhaustive_candidates reached" if capped else None,
        regions_analyzed=1,
        regions_skipped=0,
    )
    return _select_and_build_result(
        working,
        raw_candidates,
        mode="exhaustive_oracle",
        policy=eff_policy,
        target=eff_target,
        evaluation_extents=ext_map,
        cache_identity=cache_id,
        egraph_stats=oracle_stats,
        fallback_reason=oracle_stats.budget_reason if capped else None,
        start_time=t0,
        total_explored=explored,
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
