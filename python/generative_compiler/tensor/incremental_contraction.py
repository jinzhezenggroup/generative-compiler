"""Generic incremental TensorIR contraction analysis, lowering, and stateful runtime.

Extends :mod:`generative_compiler.tensor.iteration_reuse` from whole-value
epoch invariance to **sparse finite updates** along contracted axes of a
changing input tensor.

For any pure binary linear contraction ``Y = C(A, X)`` where ``A`` is proven
epoch-invariant (an invariant input or pure invariant intermediate) and ``X`` is
a sparse-changing input along contracted axes ``S``:

    Y' = Y + C_S(A_S, X'_S - X_S)

where ``A_S`` is gathered at the changed coordinates ``S`` via
:func:`~generative_compiler.tensor.ir.runtime_indexed_select`.

Key invariants enforced by this module:
- **Strict linearity**: bilinear, quadratic, or nonlinear dependence on changing
  inputs (e.g. ``X * X`` or ``einsum(..., X, X)``, which introduces a
  ``Delta A * Delta B`` cross term) is explicitly rejected rather than silently
  linearized.
- **Effect & epoch contract**: inherits the conservative purity contract from
  :func:`~generative_compiler.tensor.iteration_reuse.analyze_iteration_reuse`;
  any effectful/opaque primitive blocks reuse and incrementalization, and any
  change in an invariant input ends or resets the execution epoch.
- **Dead-output pruning**: callers may request a subset of outputs (e.g. only
  an intermediate contraction), pruning unused downstream dense work from both
  generated programs and the cost model.
- **Atomic failure preservation**: invalid patches (stale version, out-of-bounds
  or duplicate coordinates, shape/dtype/finiteness errors, or ``old_values``
  mismatches) fail without mutating the last valid retained state, version, or
  outputs.
- **Bitwise safety & drift control**: supports ``strict_bitwise=True`` (always
  replaying the full contraction order), cost-model dense fallback above the
  crossover update fraction, and ``rebuild_interval`` periodic full rebuilds to
  bound accumulated floating-point rounding drift.

This module is completely independent of SCF, density fitting, and chemistry
tensor naming or packing conventions. Analysis and TensorIR program generation
are NumPy-free; NumPy is imported lazily only inside runtime execution helpers.
"""

from __future__ import annotations

import contextlib
import math
import string
import typing
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from math import prod
from types import MappingProxyType

from generative_compiler.common.liveness import EffectKind
from generative_compiler.common.provenance import canonical_hash
from generative_compiler.common.resources import checked_bytes

from .ir import (
    Node,
    _infer,
    add,
    einsum,
    input_tensor,
    runtime_indexed_select,
)
from .iteration_reuse import (
    IterationReusePlan,
    analyze_iteration_reuse,
    invariant_frontier,
)
from .optimize import _tensor_effect
from .program import Program, node_hashes
from .types import Index, IndexSpace, TensorSpec

if typing.TYPE_CHECKING:
    from pathlib import Path

    import numpy as np  # noqa: TID251

INCREMENTAL_CONTRACTION_SCHEMA = "generativeqc.tensor.incremental-contraction.v1"

_EINSUM_ALPHABET = string.ascii_lowercase + string.ascii_uppercase
_SUPPORTED_DTYPES = frozenset({"float32", "float64"})
_CANDIDATE_NONLINEAR_OPS = frozenset(
    {
        "einsum",
        "multiply",
        "reduce",
        "scaled_bilinear",
        "grouped_einsum",
        "divide",
        "power",
        "exp",
        "log",
        "sqrt",
        "sin",
        "cos",
        "tanh",
        "atan2",
    }
)


class EpochInvalidatedError(RuntimeError):
    """Raised when an incremental session is used without an active valid epoch."""


class StalePatchVersionError(ValueError):
    """Raised when a sparse patch targets a version other than the current state."""


@dataclass(frozen=True)
class SparseInputContract:
    """Canonical sparse-update coordinate and value layout for one input tensor.

    Coordinates are specified over ``contracted_axes``:
    - When ``len(contracted_axes) == 1``: ``indices`` has shape ``(K,)`` (or
      ``(K, 1)``).
    - When ``len(contracted_axes) > 1``: ``indices`` has shape ``(K, m)`` where
      column ``t`` indexes ``contracted_axes[t]``.

    ``new_values`` (and optional ``old_values``) follow NumPy's advanced
    indexing layout: when ``contracted_axes`` is contiguous starting at ``c0``,
    the patch axis ``K`` replaces those axes at position ``c0``; otherwise ``K``
    is placed at axis ``0`` followed by ``free_axes``.
    """

    name: str
    full_shape: tuple[int, ...]
    dtype: str
    contracted_axes: tuple[int, ...]
    contracted_extents: tuple[int, ...]
    total_contracted_entries: int
    free_axes: tuple[int, ...]
    free_shape: tuple[int, ...]
    patch_axis_position: int
    index_input_names: tuple[str, ...]
    delta_input_name: str
    symbol_name: str

    def patch_value_shape(self, patch_size: int) -> tuple[int, ...]:
        """Return the expected ``new_values``/``delta`` shape for ``patch_size`` entries."""
        if type(patch_size) is not int or patch_size < 0:
            raise ValueError("patch_size must be a nonnegative integer")
        pos = self.patch_axis_position
        return (*self.free_shape[:pos], patch_size, *self.free_shape[pos:])


@dataclass(frozen=True)
class IncrementalContractionSpec:
    """One proven pure binary linear contraction eligible for sparse incremental updates."""

    node: Node
    source_op: str
    sparse_input: str
    invariant_node: Node
    invariant_feed_name: str
    state_name: str
    state_input_name: str
    contracted_sparse_axes: tuple[int, ...]
    contracted_invariant_axes: tuple[int, ...]
    output_shape: tuple[int, ...]
    dtype: str
    full_flops: int
    flops_per_changed_entry: int
    state_update_flops: int
    full_bytes: int
    gather_bytes_per_changed_entry: int
    delta_bytes_per_changed_entry: int
    state_bytes: int


@dataclass(frozen=True)
class RejectedIncrementalNode:
    """Diagnostic record explaining why a dynamic node was not incrementalized."""

    node: Node
    op: str
    reason: str


@dataclass(frozen=True)
class IncrementalCostModelConfig:
    """Tunable analytical cost-model parameters for incremental vs full replay."""

    gather_bandwidth_penalty: float = 3.0
    bytes_per_flop_weight: float = 0.25
    validation_cost_per_entry: float = 16.0
    fixed_dispatch_overhead: float = 32.0
    min_speedup_ratio: float = 1.20
    max_update_fraction: float | None = None

    def __post_init__(self) -> None:
        if self.gather_bandwidth_penalty <= 0 or not math.isfinite(
            self.gather_bandwidth_penalty
        ):
            raise ValueError("gather_bandwidth_penalty must be finite and positive")
        if self.bytes_per_flop_weight < 0 or not math.isfinite(
            self.bytes_per_flop_weight
        ):
            raise ValueError("bytes_per_flop_weight must be finite and nonnegative")
        if self.validation_cost_per_entry < 0 or not math.isfinite(
            self.validation_cost_per_entry
        ):
            raise ValueError("validation_cost_per_entry must be finite and nonnegative")
        if self.fixed_dispatch_overhead < 0 or not math.isfinite(
            self.fixed_dispatch_overhead
        ):
            raise ValueError("fixed_dispatch_overhead must be finite and nonnegative")
        if self.min_speedup_ratio < 1.0 or not math.isfinite(self.min_speedup_ratio):
            raise ValueError("min_speedup_ratio must be finite and >= 1.0")
        if self.max_update_fraction is not None and (
            not math.isfinite(self.max_update_fraction)
            or not 0.0 < self.max_update_fraction <= 1.0
        ):
            raise ValueError("max_update_fraction must lie in (0, 1]")


DEFAULT_COST_MODEL_CONFIG = IncrementalCostModelConfig()


@dataclass(frozen=True)
class IncrementalCostEstimate:
    """Analytical comparison of incremental sparse update vs full dense replay."""

    update_fraction: float
    changed_entries: int
    total_entries: int
    full_flops: int
    incremental_flops: int
    downstream_dense_flops: int
    full_bytes: int
    incremental_bytes: int
    retained_state_bytes: int
    full_cost: float
    incremental_cost: float
    estimated_speedup: float
    crossover_fraction: float
    prefer_incremental: bool
    reason: str


@dataclass(frozen=True)
class SparsePatch:
    """Versioned sparse coordinate update targeting one sparse input tensor.

    ``base_version`` must match the session's active version. ``old_values`` is
    optional: when omitted, the session reads prior entries from its retained
    state; when supplied, the session verifies exact equality against the
    retained state before applying any update.
    """

    base_version: int
    indices: typing.Any
    new_values: typing.Any
    input_name: str | None = None
    old_values: typing.Any | None = None


@dataclass(frozen=True)
class IncrementalStepDiagnostics:
    """Per-step observability record returned by :class:`IncrementalContractionSession`."""

    mode: typing.Literal[
        "initial", "incremental", "full_replay", "periodic_rebuild", "noop"
    ]
    reason: str
    epoch: int
    version: int
    steps_since_rebuild: int
    drift_rebuild_count: int
    update_fraction: float
    changed_entries: int
    total_entries: int
    estimated_full_flops: int
    estimated_executed_flops: int
    estimated_full_bytes: int
    estimated_executed_bytes: int
    crossover_fraction: float
    backend: str


@dataclass(frozen=True)
class IncrementalExecutionResult:
    """Outputs and diagnostics from an initialization or sparse update step."""

    outputs: dict[str, typing.Any]
    diagnostics: IncrementalStepDiagnostics


@dataclass(frozen=True)
class _ParsedContraction:
    """Internal canonical representation of a recognized binary linear contraction."""

    node: Node
    source_op: str
    consumed_multiply: Node | None
    sparse_node: Node
    invariant_node: Node
    labels_inv: tuple[int, ...]
    labels_sparse: tuple[int, ...]
    labels_out: tuple[int, ...]
    contracted_sparse_axes: tuple[int, ...]
    contracted_inv_axes: tuple[int, ...]
    coefficient: Fraction
    loop_space: int


def _is_contiguous(axes: tuple[int, ...]) -> bool:
    return bool(axes) and axes == tuple(range(axes[0], axes[0] + len(axes)))


def _fresh_identifier(base: str, used: set[str]) -> str:
    candidate = base
    suffix = 0
    while candidate in used:
        suffix += 1
        candidate = f"{base}_{suffix}"
    used.add(candidate)
    return candidate


def _validate_name_sequence(names: Sequence[str], label: str) -> tuple[str, ...]:
    if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
        raise TypeError(f"{label} must be a sequence of names")
    result = tuple(names)
    if any(not isinstance(name, str) or not name for name in result):
        raise ValueError(f"{label} names must be nonempty strings")
    if len(set(result)) != len(result):
        raise ValueError(f"duplicate name in {label}")
    return result


def _estimate_node_flops_and_bytes(node: Node) -> tuple[int, int]:
    """Estimate logical FLOPs and dense streaming bytes for one TensorIR node."""
    op = node.op
    out_size = node.spec.size
    out_bytes = out_size * node.spec.itemsize
    in_bytes = sum(child.spec.size * child.spec.itemsize for child in node.inputs)
    if op in ("input", "constant"):
        return 0, 0
    if op in ("transpose", "reshape", "slice", "broadcast", "stop_gradient"):
        return 0, 0
    if op == "einsum":
        labels = node.attrs["labels"]
        label_extents: dict[int, int] = {}
        for operand, op_labels in zip(node.inputs, labels, strict=True):
            for lbl, extent in zip(op_labels, operand.spec.shape, strict=True):
                label_extents[lbl] = extent
        loop_space = prod(label_extents.values()) if label_extents else 1
        coeff = Fraction(*node.attrs["coefficient"])
        flops = 2 * loop_space + (out_size if coeff != 1 else 0)
        return flops, in_bytes + out_bytes
    if op == "reduce":
        return node.inputs[0].spec.size, in_bytes + out_bytes
    if op in ("add", "multiply", "divide", "scaled_bilinear"):
        return out_size * max(1, len(node.inputs)), in_bytes + out_bytes
    if op in (
        "exp",
        "log",
        "sqrt",
        "power",
        "sin",
        "cos",
        "tanh",
        "atan2",
        "where",
        "compare",
        "cast",
        "floor",
        "round",
    ):
        return out_size, in_bytes + out_bytes
    return out_size, in_bytes + out_bytes


def _try_parse_einsum_contraction(
    node: Node,
    *,
    invariant_nodes: set[Node],
    sparse_input_nodes: set[Node],
    deps_by_node: Mapping[Node, frozenset[str]],
    sparse_names: set[str],
    invariant_names: set[str],
) -> tuple[_ParsedContraction | None, str | None]:
    """Recognize a pure binary linear ``einsum`` with one invariant and one sparse operand."""
    if len(node.inputs) != 2:
        if any(deps_by_node[c] & sparse_names for c in node.inputs):
            return None, "non_binary_contraction"
        return None, None
    lhs, rhs = node.inputs
    lhs_inv = lhs in invariant_nodes
    rhs_inv = rhs in invariant_nodes
    lhs_sparse = lhs in sparse_input_nodes
    rhs_sparse = rhs in sparse_input_nodes

    if lhs_inv and rhs_sparse:
        inv_node, sparse_node = lhs, rhs
        inv_pos, sparse_pos = 0, 1
    elif rhs_inv and lhs_sparse:
        inv_node, sparse_node = rhs, lhs
        inv_pos, sparse_pos = 1, 0
    else:
        # Check if this node depends on any sparse input (nonlinear/bilinear/chained).
        lhs_uses_sparse = bool(deps_by_node[lhs] & sparse_names)
        rhs_uses_sparse = bool(deps_by_node[rhs] & sparse_names)
        if lhs_uses_sparse and rhs_uses_sparse:
            return None, "bilinear_or_nonlinear_dependence"
        if (lhs_uses_sparse and not rhs_inv) or (rhs_uses_sparse and not lhs_inv):
            # Both operands vary in the epoch (e.g. changing * sparse -> ΔA ΔB).
            return None, "bilinear_or_nonlinear_dependence"
        if (lhs_uses_sparse and lhs not in sparse_input_nodes) or (
            rhs_uses_sparse and rhs not in sparse_input_nodes
        ):
            # Downstream or nonlinear transform of sparse input (e.g. B * (d*d) or B * q).
            return None, None
        return None, None

    if (
        inv_node.spec.dtype not in _SUPPORTED_DTYPES
        or sparse_node.spec.dtype != inv_node.spec.dtype
    ):
        return None, "unsupported_dtype"

    labels = node.attrs["labels"]
    labels_inv = tuple(labels[inv_pos])
    labels_sparse = tuple(labels[sparse_pos])
    labels_out = tuple(node.attrs["output"])

    # Reject diagonal / repeated labels inside the sparse operand so each
    # coordinate tuple maps bijectively onto contracted sparse axes.
    if len(set(labels_sparse)) != len(labels_sparse):
        return None, "repeated_sparse_label"

    out_set = set(labels_out)
    inv_set = set(labels_inv)
    contracted_labels = [
        lbl for lbl in labels_sparse if lbl in inv_set and lbl not in out_set
    ]
    if not contracted_labels:
        return None, "no_contracted_axis"

    # Require each contracted label to appear exactly once in the invariant operand
    # so runtime_indexed_select gathers each axis unambiguously.
    if any(labels_inv.count(lbl) != 1 for lbl in contracted_labels):
        return None, "repeated_invariant_contracted_label"

    contracted_sparse_axes = tuple(
        ax for ax, lbl in enumerate(labels_sparse) if lbl in contracted_labels
    )
    contracted_inv_axes = tuple(
        labels_inv.index(lbl)
        for lbl in (labels_sparse[ax] for ax in contracted_sparse_axes)
    )
    contracted_extents = tuple(
        sparse_node.spec.shape[ax] for ax in contracted_sparse_axes
    )
    if (
        prod(contracted_extents) == 0
        or node.spec.size == 0
        or sparse_node.spec.size == 0
    ):
        return None, "zero_contracted_extent"

    # Compute exact loop space for cost estimation.
    label_extents: dict[int, int] = {}
    for lbl, ext in zip(labels_inv, inv_node.spec.shape, strict=True):
        label_extents[lbl] = ext
    for lbl, ext in zip(labels_sparse, sparse_node.spec.shape, strict=True):
        label_extents[lbl] = ext
    loop_space = prod(label_extents.values()) if label_extents else 1

    # Ensure no non-invariant input leaked into inv_node (double check against reuse plan).
    if deps_by_node[inv_node] - invariant_names:
        return None, "bilinear_or_nonlinear_dependence"

    return (
        _ParsedContraction(
            node=node,
            source_op="einsum",
            consumed_multiply=None,
            sparse_node=sparse_node,
            invariant_node=inv_node,
            labels_inv=labels_inv,
            labels_sparse=labels_sparse,
            labels_out=labels_out,
            contracted_sparse_axes=contracted_sparse_axes,
            contracted_inv_axes=contracted_inv_axes,
            coefficient=Fraction(*node.attrs["coefficient"]),
            loop_space=loop_space,
        ),
        None,
    )


def _unwrap_sparse_broadcast(
    node: Node,
    *,
    sparse_input_nodes: set[Node],
    pure_nodes: set[Node],
) -> tuple[Node, tuple[int, ...]] | None:
    """Unwrap either a direct sparse input or a pure ``broadcast`` of one."""
    if node in sparse_input_nodes:
        return node, tuple(range(len(node.spec.indices)))
    if (
        node.op == "broadcast"
        and node in pure_nodes
        and len(node.inputs) == 1
        and node.inputs[0] in sparse_input_nodes
    ):
        return node.inputs[0], tuple(node.attrs["axes"])
    return None


def _is_impure_sparse_broadcast(
    node: Node,
    *,
    sparse_input_nodes: set[Node],
    pure_nodes: set[Node],
) -> bool:
    """Return True when ``node`` is an effectful/opaque ``broadcast`` of a sparse input."""
    return (
        node.op == "broadcast"
        and node not in pure_nodes
        and len(node.inputs) == 1
        and node.inputs[0] in sparse_input_nodes
    )


def _try_parse_reduce_multiply_contraction(
    node: Node,
    *,
    invariant_nodes: set[Node],
    sparse_input_nodes: set[Node],
    pure_nodes: set[Node],
    deps_by_node: Mapping[Node, frozenset[str]],
    sparse_names: set[str],
) -> tuple[_ParsedContraction | None, str | None]:
    """Recognize ``reduce_sum(multiply(invariant, sparse_or_broadcast), axes)``."""
    child = node.inputs[0]
    if child.op != "multiply":
        return None, None
    if child not in pure_nodes:
        return None, "effectful_operation"
    lhs, rhs = child.inputs
    lhs_inv = lhs in invariant_nodes
    rhs_inv = rhs in invariant_nodes
    lhs_sparse_unwrapped = _unwrap_sparse_broadcast(
        lhs, sparse_input_nodes=sparse_input_nodes, pure_nodes=pure_nodes
    )
    rhs_sparse_unwrapped = _unwrap_sparse_broadcast(
        rhs, sparse_input_nodes=sparse_input_nodes, pure_nodes=pure_nodes
    )

    if lhs_inv and rhs_sparse_unwrapped is not None:
        inv_node = lhs
        sparse_node, sparse_to_prod_axes = rhs_sparse_unwrapped
    elif rhs_inv and lhs_sparse_unwrapped is not None:
        inv_node = rhs
        sparse_node, sparse_to_prod_axes = lhs_sparse_unwrapped
    else:
        if (
            lhs_inv
            and _is_impure_sparse_broadcast(
                rhs, sparse_input_nodes=sparse_input_nodes, pure_nodes=pure_nodes
            )
        ) or (
            rhs_inv
            and _is_impure_sparse_broadcast(
                lhs, sparse_input_nodes=sparse_input_nodes, pure_nodes=pure_nodes
            )
        ):
            return None, "effectful_operation"
        lhs_uses_sparse = bool(deps_by_node[lhs] & sparse_names)
        rhs_uses_sparse = bool(deps_by_node[rhs] & sparse_names)
        if (
            (lhs_uses_sparse and rhs_uses_sparse)
            or (lhs_uses_sparse and not rhs_inv)
            or (rhs_uses_sparse and not lhs_inv)
        ):
            return None, "bilinear_or_nonlinear_dependence"
        return None, None

    if (
        inv_node.spec.dtype not in _SUPPORTED_DTYPES
        or sparse_node.spec.dtype != inv_node.spec.dtype
    ):
        return None, "unsupported_dtype"

    rank = len(child.spec.indices)
    reduce_axes = set(node.attrs["axes"])
    # Each axis of the elementwise product gets a unique label 0..rank-1.
    labels_inv = tuple(range(rank))
    labels_sparse = sparse_to_prod_axes
    labels_out = tuple(ax for ax in range(rank) if ax not in reduce_axes)

    contracted_sparse_axes = tuple(
        ax for ax, prod_ax in enumerate(labels_sparse) if prod_ax in reduce_axes
    )
    if not contracted_sparse_axes:
        return None, "no_contracted_axis"
    contracted_inv_axes = tuple(labels_sparse[ax] for ax in contracted_sparse_axes)
    contracted_extents = tuple(
        sparse_node.spec.shape[ax] for ax in contracted_sparse_axes
    )
    if (
        prod(contracted_extents) == 0
        or node.spec.size == 0
        or sparse_node.spec.size == 0
    ):
        return None, "zero_contracted_extent"

    return (
        _ParsedContraction(
            node=node,
            source_op="reduce_multiply",
            consumed_multiply=child,
            sparse_node=sparse_node,
            invariant_node=inv_node,
            labels_inv=labels_inv,
            labels_sparse=labels_sparse,
            labels_out=labels_out,
            contracted_sparse_axes=contracted_sparse_axes,
            contracted_inv_axes=contracted_inv_axes,
            coefficient=Fraction(1),
            loop_space=child.spec.size,
        ),
        None,
    )


@dataclass(frozen=True)
class IncrementalContractionPlan:
    """Analyzed incremental contraction schedule, generated IR programs, and cost model."""

    original_program: Program
    pruned_program: Program
    requested_outputs: tuple[str, ...]
    invariant_inputs: tuple[str, ...]
    sparse_inputs: tuple[str, ...]
    reuse_plan: IterationReusePlan
    invariant_frontier_outputs: tuple[tuple[str, Node], ...]
    sparse_contracts: Mapping[str, SparseInputContract]
    contractions: tuple[IncrementalContractionSpec, ...]
    rejected_nodes: tuple[RejectedIncrementalNode, ...]
    initial_program: Program
    update_program: Program | None
    update_dynamic_axes: Mapping[str, Mapping[int, str]]
    update_symbol_order: tuple[str, ...]
    retained_state_bytes: int
    full_replay_flops: int
    full_replay_bytes: int
    downstream_dense_flops: int
    downstream_dense_bytes: int
    identity: str
    _parsed_contractions: tuple[_ParsedContraction, ...]
    _state_output_names: Mapping[Node, str]
    _frontier_input_names: Mapping[Node, str]
    _frontier_output_to_input: tuple[tuple[str, str], ...]
    _used_space_names: frozenset[str]
    _update_reads_dense_sparse: frozenset[str]

    @property
    def is_incremental(self) -> bool:
        """Return True when at least one pure binary linear contraction was incrementalized."""
        return bool(self.contractions)

    def build_update_program(
        self,
        patch_sizes: int | Mapping[str, int] = 1,
    ) -> Program:
        """Materialize a statically sized incremental update :class:`Program` for ``patch_sizes``.

        Accepts either a single ``int`` (when there is one incrementalized
        sparse input) or a mapping ``{sparse_input_name: patch_size}``.
        """
        if not self.is_incremental:
            raise ValueError(
                "cannot build an incremental update program when no linear contraction was incrementalized"
            )
        if isinstance(patch_sizes, int) and type(patch_sizes) is int:
            if len(self.sparse_contracts) != 1:
                raise ValueError(
                    "scalar patch_sizes requires exactly one incrementalized sparse input"
                )
            only_name = next(iter(self.sparse_contracts))
            size_map = {only_name: patch_sizes}
        elif isinstance(patch_sizes, Mapping):
            size_map = {}
            for name, value in patch_sizes.items():
                if name not in self.sparse_contracts:
                    raise ValueError(f"unknown incrementalized sparse input {name!r}")
                if type(value) is not int or value < 0:
                    raise ValueError(
                        f"patch size for {name!r} must be a nonnegative integer"
                    )
                size_map[name] = value
            missing = set(self.sparse_contracts) - set(size_map)
            if missing:
                raise ValueError(
                    f"missing patch sizes for sparse inputs: {sorted(missing)}"
                )
        else:
            raise TypeError(
                "patch_sizes must be an int or a mapping from sparse input name to int"
            )
        if any(type(v) is not int or v < 0 for v in size_map.values()):
            raise ValueError("patch sizes must be nonnegative integers")

        return _build_update_program_impl(
            pruned_program=self.pruned_program,
            requested_outputs=self.requested_outputs,
            parsed_contractions=self._parsed_contractions,
            contraction_specs=self.contractions,
            sparse_contracts=self.sparse_contracts,
            state_output_names=self._state_output_names,
            frontier_input_names=self._frontier_input_names,
            used_space_names=self._used_space_names,
            patch_sizes=size_map,
        )

    def _cost_components(
        self,
        config: IncrementalCostModelConfig,
    ) -> tuple[float, float, float, int]:
        """Return ``(full_cost, fixed_inc_cost, weighted_per_entry_cost, total_entries)``."""
        w_bytes = config.bytes_per_flop_weight
        full_cost = float(self.full_replay_flops) + w_bytes * float(
            self.full_replay_bytes
        )
        downstream_cost = float(self.downstream_dense_flops) + w_bytes * float(
            self.downstream_dense_bytes
        )
        state_update_flops = sum(c.state_update_flops for c in self.contractions)
        state_rw_bytes = sum(2 * c.state_bytes for c in self.contractions)
        fixed_inc_cost = (
            downstream_cost
            + float(state_update_flops)
            + w_bytes * float(state_rw_bytes)
            + config.fixed_dispatch_overhead
        )

        # Aggregate per-entry incremental cost weighted by sparse input sizes.
        total_entries = sum(
            contract.total_contracted_entries
            for contract in self.sparse_contracts.values()
        )
        per_entry_by_input: dict[str, float] = {
            name: config.validation_cost_per_entry for name in self.sparse_contracts
        }
        for spec in self.contractions:
            eff_bytes = config.gather_bandwidth_penalty * float(
                spec.gather_bytes_per_changed_entry
            ) + float(spec.delta_bytes_per_changed_entry)
            per_entry_by_input[spec.sparse_input] += (
                float(spec.flops_per_changed_entry) + w_bytes * eff_bytes
            )

        if total_entries == 0:
            return full_cost, fixed_inc_cost, 0.0, 0
        weighted_per_entry = sum(
            per_entry_by_input[name]
            * (contract.total_contracted_entries / total_entries)
            for name, contract in self.sparse_contracts.items()
        )
        return full_cost, fixed_inc_cost, weighted_per_entry, total_entries

    def crossover_fraction(
        self,
        config: IncrementalCostModelConfig | None = None,
    ) -> float:
        """Compute the analytical update fraction ``k* / P`` where incremental equals full replay."""
        if not self.is_incremental:
            return 0.0
        cfg = DEFAULT_COST_MODEL_CONFIG if config is None else config
        full_cost, fixed_inc_cost, per_entry_cost, total_entries = (
            self._cost_components(cfg)
        )
        if total_entries <= 0 or per_entry_cost <= 0.0:
            return 0.0
        budget = (full_cost / cfg.min_speedup_ratio) - fixed_inc_cost
        if budget <= 0.0:
            return 0.0
        frac = budget / (per_entry_cost * float(total_entries))
        if cfg.max_update_fraction is not None:
            frac = min(frac, cfg.max_update_fraction)
        return max(0.0, min(1.0, frac))

    def estimate_cost(
        self,
        changed_entries: int | Mapping[str, int],
        *,
        config: IncrementalCostModelConfig | None = None,
    ) -> IncrementalCostEstimate:
        """Estimate incremental vs full replay cost for a given sparse update size."""
        cfg = DEFAULT_COST_MODEL_CONFIG if config is None else config
        valid_keys = (
            set(self.sparse_contracts)
            if self.is_incremental
            else set(self.sparse_inputs)
        )
        if type(changed_entries) is int:
            if changed_entries < 0:
                raise ValueError("changed_entries must be nonnegative")
            if self.is_incremental:
                if len(self.sparse_contracts) != 1:
                    raise ValueError(
                        "scalar changed_entries requires exactly one incrementalized sparse input"
                    )
                counts = {next(iter(self.sparse_contracts)): changed_entries}
            else:
                if len(self.sparse_inputs) != 1:
                    raise ValueError(
                        "scalar changed_entries requires exactly one sparse input"
                    )
                counts = {self.sparse_inputs[0]: changed_entries}
        elif isinstance(changed_entries, Mapping):
            unknown = set(changed_entries) - valid_keys
            if unknown:
                raise ValueError(
                    f"unknown sparse inputs in changed_entries: {sorted(unknown)}"
                )
            counts = {}
            for name, raw_val in changed_entries.items():
                if type(raw_val) is not int:
                    raise TypeError(
                        f"changed_entries[{name!r}] must be an int, got {type(raw_val).__name__}"
                    )
                if raw_val < 0:
                    raise ValueError("changed_entries must be nonnegative")
                counts[name] = raw_val
            for name in valid_keys:
                counts.setdefault(name, 0)
        else:
            raise TypeError(
                "changed_entries must be an int or a mapping from sparse input name to int"
            )

        if not self.is_incremental:
            changed = sum(counts.values())
            full_cost = float(
                self.full_replay_flops
            ) + cfg.bytes_per_flop_weight * float(self.full_replay_bytes)
            return IncrementalCostEstimate(
                update_fraction=1.0 if changed > 0 else 0.0,
                changed_entries=changed,
                total_entries=max(changed, 1),
                full_flops=self.full_replay_flops,
                incremental_flops=self.full_replay_flops,
                downstream_dense_flops=self.downstream_dense_flops,
                full_bytes=self.full_replay_bytes,
                incremental_bytes=self.full_replay_bytes,
                retained_state_bytes=self.retained_state_bytes,
                full_cost=full_cost,
                incremental_cost=full_cost,
                estimated_speedup=1.0,
                crossover_fraction=0.0,
                prefer_incremental=False,
                reason="no_incremental_contraction",
            )

        total_changed = sum(counts.values())
        total_entries = sum(
            c.total_contracted_entries for c in self.sparse_contracts.values()
        )
        update_fraction = (
            float(total_changed) / float(total_entries) if total_entries > 0 else 1.0
        )

        w_bytes = cfg.bytes_per_flop_weight
        full_cost = float(self.full_replay_flops) + w_bytes * float(
            self.full_replay_bytes
        )

        inc_flops = self.downstream_dense_flops
        inc_bytes = self.downstream_dense_bytes
        inc_cost = (
            float(self.downstream_dense_flops)
            + w_bytes * float(self.downstream_dense_bytes)
            + cfg.fixed_dispatch_overhead
            + cfg.validation_cost_per_entry * float(total_changed)
        )
        for spec in self.contractions:
            k = counts[spec.sparse_input]
            c_flops = k * spec.flops_per_changed_entry + spec.state_update_flops
            c_gather_bytes = k * spec.gather_bytes_per_changed_entry
            c_delta_bytes = k * spec.delta_bytes_per_changed_entry
            c_state_rw = 2 * spec.state_bytes
            inc_flops += c_flops
            inc_bytes += c_gather_bytes + c_delta_bytes + c_state_rw
            eff_bytes = (
                cfg.gather_bandwidth_penalty * float(c_gather_bytes)
                + float(c_delta_bytes)
                + float(c_state_rw)
            )
            inc_cost += float(c_flops) + w_bytes * eff_bytes

        crossover = self.crossover_fraction(cfg)
        if inc_cost > 0.0:
            estimated_speedup = full_cost / inc_cost
        elif full_cost == 0.0:
            estimated_speedup = 1.0
        else:
            estimated_speedup = float("inf")

        if (
            cfg.max_update_fraction is not None
            and update_fraction > cfg.max_update_fraction
        ):
            prefer = False
            reason = "update_fraction_exceeds_max_limit"
        elif inc_cost * cfg.min_speedup_ratio < full_cost:
            prefer = True
            reason = "cost_model_selected_incremental"
        else:
            prefer = False
            reason = (
                "update_fraction_exceeds_crossover"
                if crossover > 0.0 and update_fraction >= crossover
                else "not_cost_effective"
            )

        return IncrementalCostEstimate(
            update_fraction=update_fraction,
            changed_entries=total_changed,
            total_entries=total_entries,
            full_flops=self.full_replay_flops,
            incremental_flops=inc_flops,
            downstream_dense_flops=self.downstream_dense_flops,
            full_bytes=self.full_replay_bytes,
            incremental_bytes=inc_bytes,
            retained_state_bytes=self.retained_state_bytes,
            full_cost=full_cost,
            incremental_cost=inc_cost,
            estimated_speedup=estimated_speedup,
            crossover_fraction=crossover,
            prefer_incremental=prefer,
            reason=reason,
        )


def _build_update_program_impl(
    *,
    pruned_program: Program,
    requested_outputs: tuple[str, ...],
    parsed_contractions: tuple[_ParsedContraction, ...],
    contraction_specs: tuple[IncrementalContractionSpec, ...],
    sparse_contracts: Mapping[str, SparseInputContract],
    state_output_names: Mapping[Node, str],
    frontier_input_names: Mapping[Node, str],
    used_space_names: frozenset[str],
    patch_sizes: Mapping[str, int],
) -> Program:
    """Build the TensorIR incremental update Program for concrete ``patch_sizes``."""
    parsed_by_node = {p.node: p for p in parsed_contractions}
    spec_by_node = {s.node: s for s in contraction_specs}

    # Allocate fresh IndexSpaces for each incrementalized sparse input's patch axis.
    local_used_spaces = set(used_space_names)
    patch_axes: dict[str, Index] = {}
    idx_map_nodes: dict[str, tuple[Node, ...]] = {}
    delta_nodes: dict[str, Node] = {}

    live_inputs_by_name = {
        node.attrs["name"]: node
        for node in pruned_program.live_nodes
        if node.op == "input"
    }

    for sparse_name, contract in sparse_contracts.items():
        k = patch_sizes[sparse_name]
        space_name = _fresh_identifier(f"_gc_patch_{sparse_name}", local_used_spaces)
        patch_space = IndexSpace(space_name, "pair", k)
        patch_axis = Index("k", patch_space)
        patch_axes[sparse_name] = patch_axis

        idx_spec = TensorSpec((patch_axis,), dtype="int64", role="input")
        idx_map_nodes[sparse_name] = tuple(
            input_tensor(idx_name, idx_spec) for idx_name in contract.index_input_names
        )

        orig_sparse_node = live_inputs_by_name[sparse_name]
        orig_indices = orig_sparse_node.spec.indices
        # Keep free axes' semantic domains while renaming any axis that collides with "k".
        free_indices = []
        used_axis_names = {"k"}
        for ax in contract.free_axes:
            idx = orig_indices[ax]
            if idx.name in used_axis_names:
                new_name = _fresh_identifier(f"{idx.name}_f", used_axis_names)
                idx = replace(idx, name=new_name)
            else:
                used_axis_names.add(idx.name)
            free_indices.append(idx)

        if _is_contiguous(contract.contracted_axes):
            c0 = contract.contracted_axes[0]
            before_count = sum(1 for ax in contract.free_axes if ax < c0)
            delta_indices = (
                *free_indices[:before_count],
                patch_axis,
                *free_indices[before_count:],
            )
        else:
            delta_indices = (patch_axis, *free_indices)

        delta_spec = TensorSpec(
            delta_indices,
            dtype=contract.dtype,
            role="input",
            representation=orig_sparse_node.spec.representation,
        )
        delta_nodes[sparse_name] = input_tensor(contract.delta_input_name, delta_spec)

    # Walk live_nodes in topological order and rewrite incrementalized contractions
    # plus hoisted invariant frontier nodes.
    remapped: dict[Node, Node] = {}
    hoisted_inputs: dict[Node, Node] = {}

    for node in pruned_program.live_nodes:
        if node in frontier_input_names:
            inv_input = input_tensor(
                frontier_input_names[node],
                replace(node.spec, role="input", symmetries=()),
            )
            hoisted_inputs[node] = inv_input
            remapped[node] = inv_input
            continue

        if node in parsed_by_node:
            parsed = parsed_by_node[node]
            spec = spec_by_node[node]
            sparse_name = spec.sparse_input
            contract = sparse_contracts[sparse_name]
            patch_axis = patch_axes[sparse_name]
            maps = idx_map_nodes[sparse_name]
            delta_in = delta_nodes[sparse_name]

            inv_ref = hoisted_inputs.get(
                parsed.invariant_node, remapped[parsed.invariant_node]
            )

            # Map each contracted label to its coordinate map node, then sort
            # selections by ascending source axis as required by runtime_indexed_select.
            label_to_map = {
                parsed.labels_sparse[ax]: maps[ordinal]
                for ordinal, ax in enumerate(contract.contracted_axes)
            }
            sorted_inv_axes = tuple(sorted(parsed.contracted_inv_axes))
            selections = tuple(
                (inv_ax, label_to_map[parsed.labels_inv[inv_ax]])
                for inv_ax in sorted_inv_axes
            )
            inv_selected = runtime_indexed_select(inv_ref, selections, patch_axis)

            # Build canonical alphabetic einsum equation for the sparse delta contraction.
            remaining_inv_labels = tuple(
                lbl
                for ax, lbl in enumerate(parsed.labels_inv)
                if ax not in set(sorted_inv_axes)
            )
            free_sparse_labels = tuple(
                parsed.labels_sparse[ax] for ax in contract.free_axes
            )
            patch_label_id = -1
            if _is_contiguous(contract.contracted_axes):
                c0 = contract.contracted_axes[0]
                before_count = sum(1 for ax in contract.free_axes if ax < c0)
                delta_label_ids = (
                    *free_sparse_labels[:before_count],
                    patch_label_id,
                    *free_sparse_labels[before_count:],
                )
            else:
                delta_label_ids = (patch_label_id, *free_sparse_labels)

            inv_sel_label_ids = (patch_label_id, *remaining_inv_labels)
            all_ids = list(
                dict.fromkeys(
                    (*inv_sel_label_ids, *delta_label_ids, *parsed.labels_out)
                )
            )
            if len(all_ids) > len(_EINSUM_ALPHABET):
                raise ValueError(
                    "incremental contraction exceeds maximum supported einsum rank"
                )
            char_for_id = {
                lid: _EINSUM_ALPHABET[pos] for pos, lid in enumerate(all_ids)
            }
            lhs_eq = "".join(char_for_id[lid] for lid in inv_sel_label_ids)
            rhs_eq = "".join(char_for_id[lid] for lid in delta_label_ids)
            out_eq = "".join(char_for_id[lid] for lid in parsed.labels_out)
            delta_out = einsum(
                f"{lhs_eq},{rhs_eq}->{out_eq}",
                inv_selected,
                delta_in,
                coefficient=parsed.coefficient,
            )

            prev_state = input_tensor(
                spec.state_input_name,
                replace(node.spec, role="input", symmetries=()),
            )
            remapped[node] = add(prev_state, delta_out)
            continue

        if node.op == "input":
            remapped[node] = node
            continue

        new_inputs = tuple(remapped[child] for child in node.inputs)
        if new_inputs == node.inputs:
            remapped[node] = node
        else:
            new_spec = _infer(node.op, new_inputs, node.attrs, node.spec)
            remapped[node] = Node(node.op, new_inputs, new_spec, node.attributes)

    outputs: dict[str, Node] = {
        name: remapped[pruned_program.outputs[name]] for name in requested_outputs
    }
    for node, state_out_name in state_output_names.items():
        outputs.setdefault(state_out_name, remapped[node])

    return Program(outputs)


def analyze_incremental_contraction(
    program: Program,
    *,
    invariant_inputs: Sequence[str],
    sparse_inputs: Sequence[str],
    requested_outputs: Sequence[str] | None = None,
    effects: Mapping[str, EffectKind] | None = None,
    require_incremental: bool = False,
) -> IncrementalContractionPlan:
    """Analyze a TensorIR :class:`Program` and synthesize initial + sparse-update programs.

    Parameters
    ----------
    program
        Immutable TensorIR :class:`Program` to analyze.
    invariant_inputs
        Input names held immutable across one execution epoch (same contract as
        :func:`~generative_compiler.tensor.iteration_reuse.analyze_iteration_reuse`).
    sparse_inputs
        Input names that change sparsely along contracted axes on each update.
    requested_outputs
        Optional subset of output names to compute. Any unrequested outputs and
        their exclusively consumed upstream nodes are pruned from both generated
        programs and the cost model.
    effects
        Optional conservative operation-effect overrides (cannot promote an
        unknown/opaque operation to ``PURE``).
    require_incremental
        When ``True``, raise ``ValueError`` if no contraction in the pruned
        program can be incrementalized.
    """
    if not isinstance(program, Program):
        raise TypeError("incremental contraction analysis requires a TensorIR Program")

    inv_names = _validate_name_sequence(invariant_inputs, "invariant_inputs")
    sparse_names_raw = _validate_name_sequence(sparse_inputs, "sparse_inputs")
    if not sparse_names_raw:
        raise ValueError("sparse_inputs must contain at least one input name")

    overlap = set(inv_names) & set(sparse_names_raw)
    if overlap:
        raise ValueError(
            f"inputs cannot be both invariant and sparse: {sorted(overlap)}"
        )

    if requested_outputs is None:
        req_outputs = tuple(program.outputs.keys())
    else:
        req_outputs = _validate_name_sequence(requested_outputs, "requested_outputs")
        if not req_outputs:
            raise ValueError("requested_outputs must not be empty")
        missing_out = [name for name in req_outputs if name not in program.outputs]
        if missing_out:
            raise ValueError(f"requested outputs absent from program: {missing_out}")

    if effects is None:
        effects_map: Mapping[str, EffectKind] = {}
    else:
        if not isinstance(effects, Mapping) or any(
            not isinstance(op, str) or not isinstance(effect, EffectKind)
            for op, effect in effects.items()
        ):
            raise TypeError("effects must map operation names to EffectKind")
        effects_map = dict(effects)

    orig_live_inputs = {
        node.attrs["name"] for node in program.live_nodes if node.op == "input"
    }
    missing_inv = set(inv_names) - orig_live_inputs
    if missing_inv:
        raise ValueError(
            f"invariant input absent from the live program: {sorted(missing_inv)}"
        )
    missing_sparse = set(sparse_names_raw) - orig_live_inputs
    if missing_sparse:
        raise ValueError(
            f"sparse input absent from the live program: {sorted(missing_sparse)}"
        )

    # Prune dead outputs first so unused downstream dense work disappears from
    # both generated programs and cost accounting.
    pruned_program = Program({name: program.outputs[name] for name in req_outputs})
    pruned_live_nodes = pruned_program.live_nodes
    pruned_live_inputs = {
        node.attrs["name"]: node for node in pruned_live_nodes if node.op == "input"
    }

    live_inv_names = tuple(sorted(n for n in inv_names if n in pruned_live_inputs))
    live_sparse_names = tuple(
        sorted(n for n in sparse_names_raw if n in pruned_live_inputs)
    )

    # Reuse the shared epoch-invariance & purity proof from iteration_reuse.py.
    reuse_plan = analyze_iteration_reuse(
        pruned_program,
        invariant_inputs=live_inv_names,
        effects=effects_map,
    )

    deps_by_node = {
        node: frozenset(dep_names) for node, dep_names in reuse_plan.input_dependencies
    }
    pure_nodes: set[Node] = set()
    for node in pruned_live_nodes:
        proof = _tensor_effect(node)
        eff = effects_map.get(node.op, proof)
        if proof is EffectKind.PURE and eff is EffectKind.PURE:
            pure_nodes.add(node)

    invariant_node_set: set[Node] = set(reuse_plan.invariant_nodes) | {
        pruned_live_inputs[name]
        for name in live_inv_names
        if pruned_live_inputs[name] in pure_nodes
    }
    sparse_input_nodes: set[Node] = {
        pruned_live_inputs[name]
        for name in live_sparse_names
        if pruned_live_inputs[name] in pure_nodes
    }
    sparse_name_set = set(live_sparse_names)
    inv_name_set = set(live_inv_names)

    # Identify all pure binary linear contractions and record explicit rejections.
    parsed_candidates: list[_ParsedContraction] = []
    rejected: list[RejectedIncrementalNode] = []
    consumed_multiplies: set[Node] = set()

    for node in pruned_live_nodes:
        if node.op == "input" or node in invariant_node_set:
            continue
        touches_sparse = bool(deps_by_node[node] & sparse_name_set)
        if not touches_sparse:
            continue

        if node not in pure_nodes:
            if node.op in _CANDIDATE_NONLINEAR_OPS:
                rejected.append(
                    RejectedIncrementalNode(node, node.op, "effectful_operation")
                )
            continue

        if node.op == "einsum":
            parsed, reason = _try_parse_einsum_contraction(
                node,
                invariant_nodes=invariant_node_set,
                sparse_input_nodes=sparse_input_nodes,
                deps_by_node=deps_by_node,
                sparse_names=sparse_name_set,
                invariant_names=inv_name_set,
            )
            if parsed is not None:
                parsed_candidates.append(parsed)
            elif reason is not None:
                rejected.append(RejectedIncrementalNode(node, node.op, reason))
        elif node.op == "reduce":
            parsed, reason = _try_parse_reduce_multiply_contraction(
                node,
                invariant_nodes=invariant_node_set,
                sparse_input_nodes=sparse_input_nodes,
                pure_nodes=pure_nodes,
                deps_by_node=deps_by_node,
                sparse_names=sparse_name_set,
            )
            if parsed is not None:
                parsed_candidates.append(parsed)
                if parsed.consumed_multiply is not None:
                    consumed_multiplies.add(parsed.consumed_multiply)
            elif reason is not None:
                rejected.append(RejectedIncrementalNode(node, node.op, reason))
        elif node.op in ("multiply", "scaled_bilinear", "grouped_einsum"):
            # Record direct bilinear/nonlinear product of two dynamic operands
            # (e.g. d * d or d * y) as rejected; defer multiply consumed by a
            # recognized linear reduce_sum(multiply(A, d)).
            if node.op == "multiply":
                lhs, rhs = node.inputs
                lhs_inv = lhs in invariant_node_set
                rhs_inv = rhs in invariant_node_set
                if not lhs_inv and not rhs_inv:
                    rejected.append(
                        RejectedIncrementalNode(
                            node, node.op, "bilinear_or_nonlinear_dependence"
                        )
                    )
            else:
                rejected.append(
                    RejectedIncrementalNode(
                        node, node.op, "bilinear_or_nonlinear_dependence"
                    )
                )

    # Enforce consistent contracted axes per sparse input.
    agreed_axes: dict[str, tuple[int, ...]] = {}
    accepted_parsed: list[_ParsedContraction] = []
    for parsed in parsed_candidates:
        s_name = parsed.sparse_node.attrs["name"]
        prev_axes = agreed_axes.get(s_name)
        if prev_axes is None:
            agreed_axes[s_name] = parsed.contracted_sparse_axes
            accepted_parsed.append(parsed)
        elif prev_axes == parsed.contracted_sparse_axes:
            accepted_parsed.append(parsed)
        else:
            rejected.append(
                RejectedIncrementalNode(
                    parsed.node, parsed.node.op, "conflicting_contracted_axes"
                )
            )

    if require_incremental and not accepted_parsed:
        reasons = (
            ", ".join(sorted({r.reason for r in rejected})) or "no_linear_contraction"
        )
        raise ValueError(
            f"program has no incrementalizable linear contraction ({reasons})"
        )

    # Determine hoisted invariant frontier intermediates (computed once in
    # initial_program and passed as inputs to update_program).
    frontier_nodes = invariant_frontier(pruned_program, reuse_plan)
    used_output_names = set(req_outputs)
    used_input_names = set(pruned_live_inputs)
    used_space_names = frozenset(
        idx.space.name for node in pruned_live_nodes for idx in node.spec.indices
    )

    frontier_outputs: list[tuple[str, Node]] = []
    frontier_input_names: dict[Node, str] = {}
    frontier_output_to_input: list[tuple[str, str]] = []
    # Map any invariant frontier node that is already a requested output directly
    # for initial_program output naming, while ALWAYS allocating a distinct
    # hoisted input name disjoint from all live input names for update_program.
    output_name_for_node: dict[Node, str] = {}
    for out_name in req_outputs:
        output_name_for_node.setdefault(pruned_program.outputs[out_name], out_name)

    for idx_f, fnode in enumerate(frontier_nodes):
        if fnode in output_name_for_node:
            out_fname = output_name_for_node[fnode]
        else:
            out_fname = _fresh_identifier(f"__gc_inc_inv_{idx_f}", used_output_names)
        in_fname = _fresh_identifier(f"__gc_inc_inv_{idx_f}", used_input_names)
        frontier_input_names[fnode] = in_fname
        frontier_outputs.append((out_fname, fnode))
        frontier_output_to_input.append((out_fname, in_fname))

    # Build sparse input contracts for each incrementalized sparse input.
    sparse_contracts: dict[str, SparseInputContract] = {}
    used_symbols: set[str] = set()
    for s_idx, s_name in enumerate(sorted(agreed_axes)):
        s_node = pruned_live_inputs[s_name]
        c_axes = agreed_axes[s_name]
        c_extents = tuple(s_node.spec.shape[ax] for ax in c_axes)
        c_set = set(c_axes)
        free_axes = tuple(
            ax for ax in range(len(s_node.spec.indices)) if ax not in c_set
        )
        free_shape = tuple(s_node.spec.shape[ax] for ax in free_axes)
        patch_pos = c_axes[0] if _is_contiguous(c_axes) else 0
        idx_names = tuple(
            _fresh_identifier(f"__gc_inc_idx_{s_name}_{t}", used_input_names)
            for t in range(len(c_axes))
        )
        delta_name = _fresh_identifier(f"__gc_inc_delta_{s_name}", used_input_names)
        sym_base = "K" if len(agreed_axes) == 1 else f"K_{s_idx}"
        sym_name = _fresh_identifier(sym_base, used_symbols)
        sparse_contracts[s_name] = SparseInputContract(
            name=s_name,
            full_shape=s_node.spec.shape,
            dtype=s_node.spec.dtype,
            contracted_axes=c_axes,
            contracted_extents=c_extents,
            total_contracted_entries=prod(c_extents),
            free_axes=free_axes,
            free_shape=free_shape,
            patch_axis_position=patch_pos,
            index_input_names=idx_names,
            delta_input_name=delta_name,
            symbol_name=sym_name,
        )

    # Build contraction specs and state naming.
    contraction_specs: list[IncrementalContractionSpec] = []
    state_output_names: dict[Node, str] = {}
    retained_state_bytes = 0

    for c_idx, parsed in enumerate(accepted_parsed):
        node = parsed.node
        s_name = parsed.sparse_node.attrs["name"]
        contract = sparse_contracts[s_name]

        if node in output_name_for_node:
            state_out_name = output_name_for_node[node]
        else:
            state_out_name = _fresh_identifier(
                f"__gc_inc_state_{c_idx}", used_output_names
            )
        state_output_names[node] = state_out_name
        state_in_name = _fresh_identifier(
            f"__gc_inc_prev_{state_out_name}", used_input_names
        )

        inv_node = parsed.invariant_node
        if inv_node.op == "input":
            inv_feed_name = inv_node.attrs["name"]
        else:
            inv_feed_name = frontier_input_names[inv_node]

        full_flops, full_bytes = _estimate_node_flops_and_bytes(node)
        if parsed.consumed_multiply is not None:
            m_flops, m_bytes = _estimate_node_flops_and_bytes(parsed.consumed_multiply)
            full_flops += m_flops
            full_bytes += m_bytes

        p_total = contract.total_contracted_entries
        flops_per_entry = 2 * (parsed.loop_space // p_total)
        state_update_flops = node.spec.size
        gather_bytes_per_entry = (
            inv_node.spec.size // p_total
        ) * inv_node.spec.itemsize
        delta_bytes_per_entry = (
            parsed.sparse_node.spec.size // p_total
        ) * parsed.sparse_node.spec.itemsize + len(contract.contracted_axes) * 8
        state_bytes = checked_bytes(
            node.spec.size * node.spec.itemsize, "incremental state bytes"
        )
        retained_state_bytes = checked_bytes(
            retained_state_bytes + state_bytes, "incremental retained state bytes"
        )

        contraction_specs.append(
            IncrementalContractionSpec(
                node=node,
                source_op=parsed.source_op,
                sparse_input=s_name,
                invariant_node=inv_node,
                invariant_feed_name=inv_feed_name,
                state_name=state_out_name,
                state_input_name=state_in_name,
                contracted_sparse_axes=parsed.contracted_sparse_axes,
                contracted_invariant_axes=parsed.contracted_inv_axes,
                output_shape=node.spec.shape,
                dtype=node.spec.dtype,
                full_flops=full_flops,
                flops_per_changed_entry=flops_per_entry,
                state_update_flops=state_update_flops,
                full_bytes=full_bytes,
                gather_bytes_per_changed_entry=gather_bytes_per_entry,
                delta_bytes_per_changed_entry=delta_bytes_per_entry,
                state_bytes=state_bytes,
            )
        )

    # Compute total dynamic full-replay cost and downstream dense cost.
    incremental_node_set = {p.node for p in accepted_parsed}
    accepted_consumed_mul = {
        p.consumed_multiply for p in accepted_parsed if p.consumed_multiply is not None
    }
    # A consumed multiply is eliminated from downstream work only if every
    # live consumer of it is an incrementalized contraction.
    consumers: dict[Node, set[Node]] = {n: set() for n in pruned_live_nodes}
    for n in pruned_live_nodes:
        for child in n.inputs:
            if child in consumers:
                consumers[child].add(n)
    output_node_set = set(pruned_program.outputs.values())
    eliminated_nodes = set(incremental_node_set)
    for mul_node in accepted_consumed_mul:
        if (
            mul_node not in output_node_set
            and consumers[mul_node] <= incremental_node_set
        ):
            eliminated_nodes.add(mul_node)
            # Also drop a pure broadcast of sparse input solely feeding this multiply.
            for ch in mul_node.inputs:
                if (
                    ch.op == "broadcast"
                    and ch not in output_node_set
                    and consumers[ch] == {mul_node}
                ):
                    eliminated_nodes.add(ch)

    full_replay_flops = 0
    full_replay_bytes = 0
    downstream_dense_flops = 0
    downstream_dense_bytes = 0
    for node in reuse_plan.dynamic_nodes:
        n_flops, n_bytes = _estimate_node_flops_and_bytes(node)
        full_replay_flops += n_flops
        full_replay_bytes += n_bytes
        if node not in eliminated_nodes:
            downstream_dense_flops += n_flops
            downstream_dense_bytes += n_bytes

    # Build initial_program (all requested outputs + internal retained state +
    # hoisted invariant frontier outputs).
    init_outputs: dict[str, Node] = {
        name: pruned_program.outputs[name] for name in req_outputs
    }
    for node, s_out in state_output_names.items():
        init_outputs.setdefault(s_out, node)
    if accepted_parsed:
        for fname, fnode in frontier_outputs:
            init_outputs.setdefault(fname, fnode)
    initial_program = Program(init_outputs)

    # Build template update_program (patch_size=2) and dynamic-axis metadata for JIT.
    # Use a non-unit placeholder extent (>= 2) so downstream layout passes (such as
    # direct-GEMM axis matching before symbolic extent binding) never fold the
    # dynamic patch axis away as a singleton size-1 dimension.
    if accepted_parsed:
        template_sizes = {name: 2 for name in sparse_contracts}
        update_program: Program | None = _build_update_program_impl(
            pruned_program=pruned_program,
            requested_outputs=req_outputs,
            parsed_contractions=tuple(accepted_parsed),
            contraction_specs=tuple(contraction_specs),
            sparse_contracts=sparse_contracts,
            state_output_names=state_output_names,
            frontier_input_names=frontier_input_names,
            used_space_names=used_space_names,
            patch_sizes=template_sizes,
        )
        dyn_axes: dict[str, Mapping[int, str]] = {}
        sym_order: list[str] = []
        for contract in sparse_contracts.values():
            sym_order.append(contract.symbol_name)
            for idx_name in contract.index_input_names:
                dyn_axes[idx_name] = MappingProxyType({0: contract.symbol_name})
            dyn_axes[contract.delta_input_name] = MappingProxyType(
                {contract.patch_axis_position: contract.symbol_name}
            )
        update_live_inputs = {
            nd.attrs["name"] for nd in update_program.live_nodes if nd.op == "input"
        }
        update_reads_dense_sparse = frozenset(
            name for name in live_sparse_names if name in update_live_inputs
        )
    else:
        update_program = None
        dyn_axes = {}
        sym_order = []
        update_reads_dense_sparse = frozenset(live_sparse_names)

    hashes = node_hashes(pruned_live_nodes)
    identity = canonical_hash(
        {
            "schema": INCREMENTAL_CONTRACTION_SCHEMA,
            "program": pruned_program.logical_hash,
            "reuse_identity": reuse_plan.identity,
            "requested_outputs": req_outputs,
            "invariant_inputs": live_inv_names,
            "sparse_inputs": live_sparse_names,
            "contractions": [
                {
                    "node": hashes[s.node],
                    "sparse_input": s.sparse_input,
                    "contracted_sparse_axes": s.contracted_sparse_axes,
                    "contracted_invariant_axes": s.contracted_invariant_axes,
                }
                for s in contraction_specs
            ],
        }
    )

    return IncrementalContractionPlan(
        original_program=program,
        pruned_program=pruned_program,
        requested_outputs=req_outputs,
        invariant_inputs=live_inv_names,
        sparse_inputs=live_sparse_names,
        reuse_plan=reuse_plan,
        invariant_frontier_outputs=tuple(frontier_outputs) if accepted_parsed else (),
        sparse_contracts=MappingProxyType(sparse_contracts),
        contractions=tuple(contraction_specs),
        rejected_nodes=tuple(rejected),
        initial_program=initial_program,
        update_program=update_program,
        update_dynamic_axes=MappingProxyType(dyn_axes),
        update_symbol_order=tuple(sym_order),
        retained_state_bytes=retained_state_bytes,
        full_replay_flops=full_replay_flops,
        full_replay_bytes=full_replay_bytes,
        downstream_dense_flops=downstream_dense_flops,
        downstream_dense_bytes=downstream_dense_bytes,
        identity=identity,
        _parsed_contractions=tuple(accepted_parsed),
        _state_output_names=MappingProxyType(state_output_names),
        _frontier_input_names=MappingProxyType(frontier_input_names),
        _frontier_output_to_input=(
            tuple(frontier_output_to_input) if accepted_parsed else ()
        ),
        _used_space_names=used_space_names,
        _update_reads_dense_sparse=update_reads_dense_sparse,
    )


def _selector_for_coords(
    full_ndim: int,
    contracted_axes: tuple[int, ...],
    coords_2d: np.ndarray,
) -> tuple[typing.Any, ...]:
    """Build a NumPy fancy-indexing tuple mapping ``coords_2d`` onto ``contracted_axes``."""
    if len(contracted_axes) == 1:
        selector: list[typing.Any] = [slice(None)] * full_ndim
        selector[contracted_axes[0]] = coords_2d[:, 0]
        return tuple(selector)
    axis_to_col = {ax: col for col, ax in enumerate(contracted_axes)}
    return tuple(
        coords_2d[:, axis_to_col[ax]] if ax in axis_to_col else slice(None)
        for ax in range(full_ndim)
    )


def _read_patch_values(
    state_arr: np.ndarray,
    selector: tuple[typing.Any, ...],
    k: int,
    target_dtype: str,
    np_mod: typing.Any = None,
) -> np.ndarray:
    """Read patched entries from ``state_arr``, handling rank-0 scalars cleanly."""
    if np_mod is None:
        import numpy as np_mod  # noqa: TID251

    if state_arr.ndim == 0:
        if k == 0:
            return np_mod.empty((0,), dtype=target_dtype)
        return np_mod.array([state_arr.item()], dtype=target_dtype)
    # Fancy indexing with integer coordinate arrays already allocates a copy.
    vals = state_arr[selector]
    if vals.dtype == target_dtype:
        return vals
    return np_mod.array(vals, dtype=target_dtype, copy=True)


def _write_patch_values(
    state_arr: np.ndarray,
    selector: tuple[typing.Any, ...],
    vals: np.ndarray,
) -> None:
    """Write patched entries into ``state_arr``, handling rank-0 scalars cleanly."""
    if vals.size == 0:
        return
    if state_arr.ndim == 0:
        state_arr[()] = vals[0]
    else:
        state_arr[selector] = vals


def _all_finite(arr: np.ndarray, target_dtype: str, np_mod: typing.Any) -> bool:
    """Check finiteness, avoiding NumPy ufunc dispatch overhead on tiny real patches."""
    if target_dtype in ("float32", "float64") and arr.size <= 16:
        for x in arr.flat:
            if not math.isfinite(x):
                return False
        return True
    return bool(np_mod.isfinite(arr).all())


def _coerce_patch_values(
    raw: typing.Any,
    *,
    target_dtype: str,
    name: str,
    field: str,
    np_mod: typing.Any = None,
    copy: bool = True,
) -> np.ndarray:
    """Validate and optionally copy patch values with strict dtype checks."""
    if np_mod is None:
        import numpy as np_mod  # noqa: TID251

    if (
        type(raw) is np_mod.ndarray
        and raw.dtype == target_dtype
        and (not copy and raw.flags.c_contiguous)
    ):
        return raw
    arr = np_mod.asarray(raw)
    if arr.dtype == target_dtype:
        if not copy and arr.flags.c_contiguous:
            return arr
        return arr.copy(order="C")
    if target_dtype in ("float32", "float64"):
        if (
            arr.dtype == np_mod.bool_
            or np_mod.issubdtype(arr.dtype, np_mod.complexfloating)
            or not (
                np_mod.issubdtype(arr.dtype, np_mod.floating)
                or np_mod.issubdtype(arr.dtype, np_mod.integer)
            )
        ):
            raise TypeError(
                f"patch {field} for {name!r} must be real numeric for dtype {target_dtype}, got {arr.dtype}"
            )
    elif target_dtype == "int64":
        if arr.dtype == np_mod.bool_ or not np_mod.issubdtype(
            arr.dtype, np_mod.integer
        ):
            raise TypeError(
                f"patch {field} for {name!r} must be integer-typed for dtype int64, got {arr.dtype}"
            )
    elif target_dtype == "bool":
        if arr.dtype != np_mod.bool_:
            raise TypeError(
                f"patch {field} for {name!r} must be bool-typed, got {arr.dtype}"
            )
    elif target_dtype in ("complex64", "complex128"):
        if arr.dtype == np_mod.bool_ or not (
            np_mod.issubdtype(arr.dtype, np_mod.complexfloating)
            or np_mod.issubdtype(arr.dtype, np_mod.floating)
            or np_mod.issubdtype(arr.dtype, np_mod.integer)
        ):
            raise TypeError(
                f"patch {field} for {name!r} must be numeric for dtype {target_dtype}, got {arr.dtype}"
            )
    return np_mod.array(arr, dtype=target_dtype, copy=True, order="C")


def make_sparse_patch(
    plan: IncrementalContractionPlan,
    *,
    base_version: int,
    new_array: typing.Any,
    old_array: typing.Any | None = None,
    indices: typing.Any | None = None,
    input_name: str | None = None,
    atol: float = 0.0,
) -> SparsePatch:
    """Construct a :class:`SparsePatch` from dense arrays or explicit coordinates.

    When ``indices`` is omitted, ``old_array`` must be provided and the changed
    coordinates along ``contract.contracted_axes`` are extracted automatically
    (any entry differing by more than ``atol`` along any free axis, including
    transitions to/from ``NaN`` or differing infinities).
    """
    import numpy as np  # noqa: TID251

    if (
        isinstance(atol, bool)
        or not isinstance(atol, (int, float))
        or not math.isfinite(float(atol))
        or float(atol) < 0.0
    ):
        raise ValueError("atol must be a finite nonnegative number")

    if input_name is None:
        if len(plan.sparse_contracts) != 1:
            raise ValueError(
                "input_name is required when the plan does not have exactly one incrementalized sparse input"
            )
        input_name = next(iter(plan.sparse_contracts))
    if input_name not in plan.sparse_contracts:
        raise ValueError(f"input {input_name!r} has no incremental sparse contract")

    contract = plan.sparse_contracts[input_name]
    new_arr = np.asarray(new_array, dtype=contract.dtype)
    if new_arr.shape != contract.full_shape:
        raise ValueError(
            f"new_array shape {new_arr.shape} does not match expected {contract.full_shape}"
        )

    old_arr: np.ndarray | None = None
    if old_array is not None:
        old_arr = np.asarray(old_array, dtype=contract.dtype)
        if old_arr.shape != contract.full_shape:
            raise ValueError(
                f"old_array shape {old_arr.shape} does not match expected {contract.full_shape}"
            )

    m = len(contract.contracted_axes)
    if indices is None:
        if old_arr is None:
            raise ValueError("either indices or old_array must be supplied")
        # Flag any entry outside atol as well as any transition involving NaN or
        # differing infinities so non-finite updates are never silently dropped.
        diff = ~np.isclose(new_arr, old_arr, rtol=0.0, atol=float(atol), equal_nan=True)
        if contract.free_axes:
            changed_mask = np.any(diff, axis=contract.free_axes)
        else:
            changed_mask = diff
        coords_tuple = np.nonzero(changed_mask)
        if m == 1:
            idx_out: np.ndarray = np.asarray(coords_tuple[0], dtype=np.int64)
            coords_2d = idx_out[:, None]
        else:
            coords_2d = np.stack(coords_tuple, axis=1).astype(np.int64, copy=False)
            idx_out = coords_2d
    else:
        raw_idx = np.asarray(indices)
        if not np.issubdtype(raw_idx.dtype, np.integer) or raw_idx.dtype == np.bool_:
            raise TypeError("indices must be an integer array")
        if m == 1:
            if raw_idx.ndim == 1:
                idx_out = raw_idx.astype(np.int64, copy=True)
                coords_2d = idx_out[:, None]
            elif raw_idx.ndim == 2 and raw_idx.shape[1] == 1:
                coords_2d = raw_idx.astype(np.int64, copy=True)
                idx_out = coords_2d[:, 0]
            else:
                raise ValueError(
                    f"expected 1D (K,) or (K, 1) indices for 1 contracted axis, got {raw_idx.shape}"
                )
        else:
            if raw_idx.ndim != 2 or raw_idx.shape[1] != m:
                raise ValueError(
                    f"expected 2D (K, {m}) indices for {m} contracted axes, got {raw_idx.shape}"
                )
            coords_2d = raw_idx.astype(np.int64, copy=True)
            idx_out = coords_2d

    sel = _selector_for_coords(
        len(contract.full_shape), contract.contracted_axes, coords_2d
    )
    new_vals = np.array(new_arr[sel], dtype=contract.dtype, copy=True)
    old_vals = None
    if old_arr is not None:
        old_vals = np.array(old_arr[sel], dtype=contract.dtype, copy=True)

    return SparsePatch(
        base_version=base_version,
        indices=idx_out,
        new_values=new_vals,
        input_name=input_name,
        old_values=old_vals,
    )


class IncrementalContractionSession:
    """Stateful epoch-aware executor for incremental TensorIR contractions.

    Manages:
    - Epoch initialization (binding invariant inputs, computing initial outputs
      and retained incremental states, hoisting invariant frontier values).
    - Strict per-patch validation (version, bounds, duplicates, shape, dtype,
      finiteness, and optional ``old_values`` verification).
    - Atomic state preservation on any failed update.
    - Execution mode selection: ``"incremental"``, ``"full_replay"``,
      ``"periodic_rebuild"``, or ``"noop"`` (empty patch).
    - Both Python TensorIR interpreter (``backend="interpreter"``) and native
      compiled CPU execution (``backend="cpu"`` via ``compile_and_load`` with
      epoch-resident invariant weights and dynamic patch size ``K``).

    ``check_finite=True`` (default) rejects non-finite inputs, patch values,
    and deltas at the session boundary before execution. Setting
    ``check_finite=False`` skips session pre-validation (underlying TensorIR
    interpreter and native backends still enforce TensorIR's finite-value
    execution contract for floating operations).
    """

    def __init__(
        self,
        plan: IncrementalContractionPlan,
        *,
        strict_bitwise: bool = False,
        rebuild_interval: int | None = None,
        cost_config: IncrementalCostModelConfig | None = None,
        backend: typing.Literal["interpreter", "cpu"] = "interpreter",
        cache_dir: str | Path | None = None,
        check_finite: bool = True,
    ) -> None:
        if not isinstance(plan, IncrementalContractionPlan):
            raise TypeError("session requires an IncrementalContractionPlan")
        if type(strict_bitwise) is not bool:
            raise TypeError("strict_bitwise must be a bool")
        if rebuild_interval is not None and (
            type(rebuild_interval) is not int or rebuild_interval <= 0
        ):
            raise ValueError("rebuild_interval must be None or a positive integer")
        if backend not in ("interpreter", "cpu"):
            raise ValueError(
                f"unsupported backend {backend!r}; expected 'interpreter' or 'cpu'"
            )
        if type(check_finite) is not bool:
            raise TypeError("check_finite must be a bool")

        import numpy as np  # noqa: TID251

        self._np = np
        self._plan = plan
        self._strict_bitwise = strict_bitwise
        self._rebuild_interval = rebuild_interval
        self._cost_config = (
            DEFAULT_COST_MODEL_CONFIG if cost_config is None else cost_config
        )
        self._backend = backend
        self._cache_dir = cache_dir
        self._check_finite = check_finite

        self._epoch: int = 0
        self._epoch_active: bool = False
        self._version: int = 0
        self._steps_since_rebuild: int = 0
        self._drift_rebuild_count: int = 0

        self._invariant_feeds: dict[str, typing.Any] = {}
        self._frontier_feeds: dict[str, typing.Any] = {}
        self._sparse_state: dict[str, typing.Any] = {}
        self._other_dynamic_feeds: dict[str, typing.Any] = {}
        self._retained_state: dict[str, typing.Any] = {}
        self._last_outputs: dict[str, typing.Any] = {}

        # Cache statically sized interpreter update programs by patch-size tuple.
        self._static_update_programs: dict[tuple[tuple[str, int], ...], Program] = {}
        # The plan and cost configuration are immutable for the session. Keep
        # only the last estimate so varying patch sizes cannot grow the cache.
        self._last_cost: tuple[dict[str, int], IncrementalCostEstimate] | None = None
        self._single_cost_cache: tuple[int, IncrementalCostEstimate] | None = None

        # Native CPU JIT handles (compiled lazily / rebound per epoch for weights).
        self._cpu_init_exe: typing.Any = None
        self._cpu_update_exe: typing.Any = None
        self._cpu_single_input_roles: tuple[int, int, int] | None = None

        self._input_specs: dict[str, TensorSpec] = {
            node.attrs["name"]: node.spec
            for node in plan.initial_program.live_nodes
            if node.op == "input"
        }
        self._other_dynamic_names: tuple[str, ...] = tuple(
            sorted(
                name
                for name in self._input_specs
                if name not in plan.invariant_inputs and name not in plan.sparse_inputs
            )
        )
        self._is_incremental: bool = plan.is_incremental
        self._needs_dense_sparse: bool = bool(plan._update_reads_dense_sparse)
        # Pre-extract single-contraction metadata for the lean CPU fast path.
        if (
            self._is_incremental
            and len(plan.sparse_contracts) == 1
            and len(plan.contractions) == 1
            and not self._needs_dense_sparse
            and not self._other_dynamic_names
        ):
            only_sparse_name, only_contract = next(iter(plan.sparse_contracts.items()))
            self._single_fast_spec: (
                tuple[str, SparseInputContract, IncrementalContractionSpec] | None
            ) = (only_sparse_name, only_contract, plan.contractions[0])
        else:
            self._single_fast_spec = None

    @property
    def plan(self) -> IncrementalContractionPlan:
        return self._plan

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def epoch_active(self) -> bool:
        return self._epoch_active

    @property
    def version(self) -> int:
        return self._version

    @property
    def steps_since_rebuild(self) -> int:
        return self._steps_since_rebuild

    @property
    def drift_rebuild_count(self) -> int:
        return self._drift_rebuild_count

    @property
    def strict_bitwise(self) -> bool:
        return self._strict_bitwise

    @property
    def rebuild_interval(self) -> int | None:
        return self._rebuild_interval

    def current_outputs(self) -> dict[str, typing.Any]:
        """Return detached copies of the last valid requested outputs."""
        import numpy as np  # noqa: TID251

        if not self._epoch_active:
            raise EpochInvalidatedError("no active epoch; call initialize() first")
        return {
            name: np.array(arr, copy=True) for name, arr in self._last_outputs.items()
        }

    def current_sparse_input(self, name: str | None = None) -> typing.Any:
        """Return a detached copy of the retained dense state for one sparse input."""
        import numpy as np  # noqa: TID251

        if not self._epoch_active:
            raise EpochInvalidatedError("no active epoch; call initialize() first")
        if name is None:
            if len(self._plan.sparse_inputs) != 1:
                raise ValueError(
                    "input name required when multiple sparse inputs exist"
                )
            name = self._plan.sparse_inputs[0]
        if name not in self._sparse_state:
            raise KeyError(f"unknown sparse input {name!r}")
        return np.array(self._sparse_state[name], copy=True)

    def invalidate_epoch(self) -> None:
        """Explicitly end the current execution epoch."""
        self._epoch_active = False

    def close(self) -> None:
        """Release any compiled native CPU handles."""
        if self._cpu_init_exe is not None:
            self._cpu_init_exe.close()
            self._cpu_init_exe = None
        if self._cpu_update_exe is not None:
            self._cpu_update_exe.close()
            self._cpu_update_exe = None
        self._cpu_single_input_roles = None

    def __enter__(self) -> IncrementalContractionSession:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def _validate_dense_input(self, name: str, value: typing.Any) -> np.ndarray:
        import numpy as np  # noqa: TID251

        spec = self._input_specs[name]
        raw = np.asarray(value)
        if spec.dtype in ("float32", "float64"):
            if (
                raw.dtype == np.bool_
                or np.issubdtype(raw.dtype, np.complexfloating)
                or not (
                    np.issubdtype(raw.dtype, np.floating)
                    or np.issubdtype(raw.dtype, np.integer)
                )
            ):
                raise TypeError(
                    f"input {name!r} requires real numeric data for dtype {spec.dtype}, got {raw.dtype}"
                )
        elif spec.dtype == "int64":
            if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
                raise TypeError(
                    f"input {name!r} requires integer data, got {raw.dtype}"
                )
        arr = np.array(raw, dtype=spec.dtype, copy=True, order="C")
        if arr.shape != spec.shape:
            raise ValueError(
                f"input {name!r} shape mismatch: got {arr.shape}, expected {spec.shape}"
            )
        if (
            self._check_finite
            and spec.dtype in ("float32", "float64", "complex64", "complex128")
            and not np.all(np.isfinite(arr))
        ):
            raise ValueError(f"input {name!r} contains non-finite values")
        return arr

    def _compile_cpu_update_handle(
        self,
        invariant_feeds: Mapping[str, np.ndarray],
        frontier_feeds: Mapping[str, np.ndarray],
    ) -> typing.Any:
        if not (self._plan.is_incremental and self._plan.update_program is not None):
            return None
        from .native_jit import compile_and_load

        # Bind epoch-invariant inputs and hoisted frontier intermediates as
        # resident static weights so sparse updates never copy O(P Q) tensors.
        weight_feeds: dict[str, np.ndarray] = {
            **invariant_feeds,
            **frontier_feeds,
        }
        return compile_and_load(
            self._plan.update_program,
            backend="cpu",
            dynamic_axes=self._plan.update_dynamic_axes,
            symbol_order=self._plan.update_symbol_order,
            weight_feeds=weight_feeds,
            weight_storage_dtype="float64",
            cache_dir=self._cache_dir,
        )

    def _execute_initial(
        self,
        feeds: Mapping[str, np.ndarray],
        *,
        init_exe: typing.Any = None,
    ) -> dict[str, np.ndarray]:
        if self._backend == "cpu":
            exe = self._cpu_init_exe if init_exe is None else init_exe
            assert exe is not None
            return exe.run(feeds)
        from .interpreter import execute

        return dict(execute(self._plan.initial_program, feeds).outputs)

    def _execute_update(
        self,
        update_feeds: Mapping[str, np.ndarray],
        patch_sizes: Mapping[str, int],
    ) -> dict[str, np.ndarray]:
        if self._backend == "cpu":
            assert self._cpu_update_exe is not None
            return self._cpu_update_exe.run(update_feeds)
        from .interpreter import execute

        key = tuple(sorted(patch_sizes.items()))
        prog = self._static_update_programs.get(key)
        if prog is None:
            prog = self._plan.build_update_program(patch_sizes)
            self._static_update_programs[key] = prog
        return dict(execute(prog, update_feeds).outputs)

    def initialize(
        self,
        feeds: Mapping[str, typing.Any],
        *,
        reason: str = "epoch_initialized",
    ) -> IncrementalExecutionResult:
        """Start a fresh execution epoch by binding all inputs and computing initial state."""
        import numpy as np  # noqa: TID251

        if not isinstance(feeds, Mapping):
            raise TypeError("feeds must be a mapping of input names to arrays")
        missing = [name for name in self._input_specs if name not in feeds]
        if missing:
            raise KeyError(f"missing required initial inputs: {sorted(missing)}")

        validated = {
            name: self._validate_dense_input(name, feeds[name])
            for name in self._input_specs
        }

        created_init_exe = False
        new_init_exe = self._cpu_init_exe
        new_update_exe = None
        try:
            if self._backend == "cpu" and new_init_exe is None:
                from .native_jit import compile_and_load

                new_init_exe = compile_and_load(
                    self._plan.initial_program,
                    backend="cpu",
                    cache_dir=self._cache_dir,
                )
                created_init_exe = True

            raw_outputs = self._execute_initial(validated, init_exe=new_init_exe)

            inv_feeds = {name: validated[name] for name in self._plan.invariant_inputs}
            frontier_feeds = {
                in_fname: np.array(raw_outputs[out_fname], copy=True)
                for out_fname, in_fname in self._plan._frontier_output_to_input
            }
            sparse_state = {name: validated[name] for name in self._plan.sparse_inputs}
            other_dynamic = {
                name: validated[name] for name in self._other_dynamic_names
            }
            retained_state = {
                spec.state_name: np.array(raw_outputs[spec.state_name], copy=True)
                for spec in self._plan.contractions
            }
            req_outputs = {
                name: np.array(raw_outputs[name], copy=True)
                for name in self._plan.requested_outputs
            }

            if self._backend == "cpu":
                new_update_exe = self._compile_cpu_update_handle(
                    inv_feeds, frontier_feeds
                )
        except Exception:
            if new_update_exe is not None:
                new_update_exe.close()
            if created_init_exe and new_init_exe is not None:
                new_init_exe.close()
            raise

        # Atomic commit after all validation, execution, and compilation succeed.
        if (
            self._cpu_update_exe is not None
            and self._cpu_update_exe is not new_update_exe
        ):
            self._cpu_update_exe.close()
        self._cpu_init_exe = new_init_exe
        self._cpu_update_exe = new_update_exe
        self._cpu_single_input_roles = None
        if self._single_fast_spec is not None and new_update_exe is not None:
            _s_name, contract, spec = self._single_fast_spec
            if (
                len(contract.index_input_names) == 1
                and len(new_update_exe.symbol_order) == 1
                and len(new_update_exe._dyn_in_plan) == 3
                and all(
                    factor == 1
                    for ax_map in new_update_exe.dynamic_axes.values()
                    for _sym, factor in ax_map.values()
                )
            ):
                role_map = {
                    spec.state_input_name: 0,
                    contract.index_input_names[0]: 1,
                    contract.delta_input_name: 2,
                }
                plan_names = [entry[0] for entry in new_update_exe._dyn_in_plan]
                if set(plan_names) == set(role_map):
                    self._cpu_single_input_roles = (
                        role_map[plan_names[0]],
                        role_map[plan_names[1]],
                        role_map[plan_names[2]],
                    )

        self._epoch += 1
        self._epoch_active = True
        self._version = 0
        self._steps_since_rebuild = 0
        self._invariant_feeds = inv_feeds
        self._frontier_feeds = frontier_feeds
        self._sparse_state = sparse_state
        self._other_dynamic_feeds = other_dynamic
        self._retained_state = retained_state
        self._last_outputs = req_outputs

        total_entries = sum(
            c.total_contracted_entries for c in self._plan.sparse_contracts.values()
        )
        diag = IncrementalStepDiagnostics(
            mode="initial",
            reason=reason,
            epoch=self._epoch,
            version=self._version,
            steps_since_rebuild=0,
            drift_rebuild_count=self._drift_rebuild_count,
            update_fraction=1.0,
            changed_entries=total_entries,
            total_entries=total_entries,
            estimated_full_flops=self._plan.full_replay_flops,
            estimated_executed_flops=self._plan.full_replay_flops,
            estimated_full_bytes=self._plan.full_replay_bytes,
            estimated_executed_bytes=self._plan.full_replay_bytes,
            crossover_fraction=self._plan.crossover_fraction(self._cost_config),
            backend=self._backend,
        )
        return IncrementalExecutionResult(
            outputs={
                name: np.array(arr, copy=True) for name, arr in req_outputs.items()
            },
            diagnostics=diag,
        )

    def update_invariants(
        self,
        invariant_feeds: Mapping[str, typing.Any],
    ) -> IncrementalExecutionResult:
        """Bind new invariant input values, starting a fresh epoch with version 0."""
        if not self._epoch_active:
            raise EpochInvalidatedError(
                "cannot update invariants without an initialized epoch; call initialize()"
            )
        if not isinstance(invariant_feeds, Mapping) or not invariant_feeds:
            raise ValueError("invariant_feeds must be a nonempty mapping")
        unknown = set(invariant_feeds) - set(self._plan.invariant_inputs)
        if unknown:
            raise ValueError(f"unknown invariant inputs: {sorted(unknown)}")
        merged: dict[str, typing.Any] = {
            **self._invariant_feeds,
            **self._sparse_state,
            **self._other_dynamic_feeds,
            **invariant_feeds,
        }
        return self.initialize(merged, reason="invariant_changed_epoch_reset")

    def _invariants_match(self, invariants: Mapping[str, typing.Any]) -> bool:
        """Check exact value equality against epoch snapshots (never shape/pointer identity)."""
        import numpy as np  # noqa: TID251

        unknown = set(invariants) - set(self._plan.invariant_inputs)
        if unknown:
            raise ValueError(f"unknown invariant inputs: {sorted(unknown)}")
        for name, candidate in invariants.items():
            ref = self._invariant_feeds[name]
            cand_arr = np.asarray(candidate)
            if cand_arr.shape != ref.shape or cand_arr.dtype != ref.dtype:
                return False
            if not np.array_equal(cand_arr, ref, equal_nan=not self._check_finite):
                return False
        return True

    def _normalize_patches(
        self,
        patch: SparsePatch | Sequence[SparsePatch],
    ) -> dict[str, SparsePatch]:
        if isinstance(patch, SparsePatch):
            patches = (patch,)
        elif isinstance(patch, Sequence) and not isinstance(patch, (str, bytes)):
            if not patch or any(not isinstance(p, SparsePatch) for p in patch):
                raise TypeError(
                    "patches must be a SparsePatch or nonempty sequence of SparsePatch"
                )
            patches = tuple(patch)
        else:
            raise TypeError("patch must be a SparsePatch or sequence of SparsePatch")

        by_name: dict[str, SparsePatch] = {}
        for item in patches:
            if item.input_name is None:
                if len(self._plan.sparse_inputs) != 1:
                    raise ValueError(
                        "SparsePatch.input_name is required when multiple sparse inputs exist"
                    )
                name = self._plan.sparse_inputs[0]
            else:
                name = item.input_name
                if name not in self._plan.sparse_inputs:
                    raise ValueError(f"unknown sparse input {name!r}")
            if name in by_name:
                raise ValueError(f"duplicate patch for sparse input {name!r}")
            by_name[name] = item
        return by_name

    def _validate_single_patch(
        self,
        name: str,
        patch: SparsePatch,
    ) -> tuple[np.ndarray, tuple[typing.Any, ...], np.ndarray, np.ndarray, np.ndarray]:
        """Validate one patch completely without mutating any session state.

        Returns ``(coords_2d, selector, old_vals, new_vals, delta)``.
        """
        np = self._np

        if type(patch.base_version) is not int:
            raise TypeError("SparsePatch.base_version must be an int")
        if patch.base_version != self._version:
            raise StalePatchVersionError(
                f"stale patch base_version={patch.base_version}; "
                f"active state is at version={self._version}"
            )

        state_arr = self._sparse_state[name]
        if name in self._plan.sparse_contracts:
            contract = self._plan.sparse_contracts[name]
            contracted_axes = contract.contracted_axes
            contracted_extents = contract.contracted_extents
            expected_shape_fn = contract.patch_value_shape
            target_dtype = contract.dtype
        else:
            # Non-incrementalized sparse input: treat all axes as indexable coordinates.
            contracted_axes = tuple(range(state_arr.ndim))
            contracted_extents = state_arr.shape
            expected_shape_fn = lambda k: (k,)  # noqa: E731
            target_dtype = str(state_arr.dtype)

        m = len(contracted_axes)
        raw_idx = (
            patch.indices
            if type(patch.indices) is np.ndarray
            else np.asarray(patch.indices)
        )
        if raw_idx.dtype != np.int64 and not np.issubdtype(raw_idx.dtype, np.integer):
            raise TypeError(
                f"patch indices for {name!r} must be integer-typed, got {raw_idx.dtype}"
            )

        if m == 0:
            if raw_idx.ndim == 2 and raw_idx.shape[1] == 0:
                coords_2d = raw_idx.astype(np.int64, copy=True)
            elif raw_idx.ndim == 1 and raw_idx.shape[0] == 0:
                coords_2d = np.empty((0, 0), dtype=np.int64)
            else:
                raise ValueError(
                    f"patch indices for rank-0 input {name!r} must have shape (0,) or (K, 0), got {raw_idx.shape}"
                )
        elif m == 1:
            if raw_idx.ndim == 1:
                if raw_idx.dtype == np.int64 and raw_idx.flags.c_contiguous:
                    coords_2d = raw_idx[:, None]
                else:
                    coords_2d = raw_idx.astype(np.int64, copy=True)[:, None]
            elif raw_idx.ndim == 2 and raw_idx.shape[1] == 1:
                if raw_idx.dtype == np.int64 and raw_idx.flags.c_contiguous:
                    coords_2d = raw_idx
                else:
                    coords_2d = raw_idx.astype(np.int64, copy=True)
            else:
                raise ValueError(
                    f"patch indices for {name!r} must have shape (K,) or (K, 1), got {raw_idx.shape}"
                )
        else:
            if raw_idx.ndim != 2 or raw_idx.shape[1] != m:
                raise ValueError(
                    f"patch indices for {name!r} must have shape (K, {m}), got {raw_idx.shape}"
                )
            if raw_idx.dtype == np.int64 and raw_idx.flags.c_contiguous:
                coords_2d = raw_idx
            else:
                coords_2d = raw_idx.astype(np.int64, copy=True)

        k = int(coords_2d.shape[0])
        # For short one-axis updates the coordinates are already linear keys.
        # Avoid allocating NumPy masks, computing strides and sorting them.
        if m == 1 and 0 < k <= 32:
            keys = coords_2d[:, 0].tolist()
            if min(keys) < 0 or max(keys) >= contracted_extents[0]:
                raise ValueError(
                    f"patch index out of bounds on axis {contracted_axes[0]} "
                    f"of {name!r} (extent {contracted_extents[0]})"
                )
            duplicate = k > 1 and len(set(keys)) != k
        else:
            for col, extent in enumerate(contracted_extents):
                col_vals = coords_2d[:, col]
                if (col_vals < 0).any() or (col_vals >= extent).any():
                    raise ValueError(
                        f"patch index out of bounds on axis {contracted_axes[col]} "
                        f"of {name!r} (extent {extent})"
                    )
            duplicate = False
            if k > 1:
                if m == 0:
                    raise ValueError(
                        f"sparse patch for rank-0 input {name!r} contains duplicate coordinates"
                    )
                flat_keys = np.ravel_multi_index(
                    tuple(coords_2d[:, col] for col in range(m)),
                    contracted_extents,
                )
                duplicate = np.unique(flat_keys).size != k
        if duplicate:
            raise ValueError(
                f"sparse patch for {name!r} contains duplicate coordinates"
            )

        expected_val_shape = expected_shape_fn(k)
        new_vals = _coerce_patch_values(
            patch.new_values,
            target_dtype=target_dtype,
            name=name,
            field="new_values",
            np_mod=np,
            copy=False,
        )
        if new_vals.shape != expected_val_shape:
            raise ValueError(
                f"patch new_values shape mismatch for {name!r}: "
                f"got {new_vals.shape}, expected {expected_val_shape}"
            )
        is_float_dtype = target_dtype in (
            "float32",
            "float64",
            "complex64",
            "complex128",
        )
        if (
            self._check_finite
            and is_float_dtype
            and k > 0
            and not _all_finite(new_vals, target_dtype, np)
        ):
            raise ValueError(f"patch new_values for {name!r} contain non-finite values")

        selector = _selector_for_coords(state_arr.ndim, contracted_axes, coords_2d)
        current_vals = _read_patch_values(state_arr, selector, k, target_dtype, np)

        if patch.old_values is not None:
            old_vals = _coerce_patch_values(
                patch.old_values,
                target_dtype=target_dtype,
                name=name,
                field="old_values",
                np_mod=np,
                copy=False,
            )
            if old_vals.shape != expected_val_shape:
                raise ValueError(
                    f"patch old_values shape mismatch for {name!r}: "
                    f"got {old_vals.shape}, expected {expected_val_shape}"
                )
            if not np.array_equal(
                old_vals, current_vals, equal_nan=not self._check_finite
            ):
                raise ValueError(
                    f"patch old_values for {name!r} do not match retained state at version {self._version}"
                )

        if target_dtype == "bool":
            delta = new_vals != current_vals
            if not delta.flags.c_contiguous:
                delta = np.ascontiguousarray(delta, dtype=np.bool_)
        else:
            delta = new_vals - current_vals
            if delta.dtype != target_dtype or not delta.flags.c_contiguous:
                delta = np.ascontiguousarray(delta, dtype=target_dtype)
        if (
            self._check_finite
            and is_float_dtype
            and k > 0
            and not _all_finite(delta, target_dtype, np)
        ):
            raise ValueError(f"patch delta for {name!r} contains non-finite values")

        return coords_2d, selector, current_vals, new_vals, delta

    def apply_patch(
        self,
        patch: SparsePatch | Sequence[SparsePatch],
        *,
        invariants: Mapping[str, typing.Any] | None = None,
        other_inputs: Mapping[str, typing.Any] | None = None,
        reset_on_invariant_change: bool = False,
    ) -> IncrementalExecutionResult:
        """Validate and apply a versioned sparse patch, returning updated outputs & diagnostics.

        On any validation or execution error, the session's retained state,
        version, and outputs remain bit-identical to before the call.
        """
        np = self._np

        if not self._epoch_active:
            raise EpochInvalidatedError(
                "incremental epoch is inactive; call initialize() to start a new epoch"
            )

        # Fast path for the common single-sparse-input CPU incremental update.
        # Runs the exact same _validate_single_patch checks and cost model,
        # falling through to the general path for k==0, rebuilds, or dense fallback.
        prevalidated_single: (
            tuple[
                str,
                tuple[
                    np.ndarray,
                    tuple[typing.Any, ...],
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                ],
            ]
            | None
        ) = None
        if (
            self._single_fast_spec is not None
            and invariants is None
            and other_inputs is None
            and isinstance(patch, SparsePatch)
        ):
            sparse_name, contract, spec = self._single_fast_spec
            if patch.input_name is not None and patch.input_name != sparse_name:
                raise ValueError(f"unknown sparse input {patch.input_name!r}")
            validated = self._validate_single_patch(sparse_name, patch)
            coords_2d, sel, _old_vals, new_vals, delta = validated
            k = int(coords_2d.shape[0])
            if (
                k > 0
                and self._backend == "cpu"
                and not self._strict_bitwise
                and (
                    self._rebuild_interval is None
                    or (self._steps_since_rebuild + 1) < self._rebuild_interval
                )
            ):
                cached_single = self._single_cost_cache
                if cached_single is not None and cached_single[0] == k:
                    cost = cached_single[1]
                else:
                    cost = self._plan.estimate_cost(
                        {sparse_name: k}, config=self._cost_config
                    )
                    self._single_cost_cache = (k, cost)
                if cost.prefer_incremental:
                    assert self._cpu_update_exe is not None
                    exe = self._cpu_update_exe
                    roles = self._cpu_single_input_roles
                    if roles is not None:
                        idx_arr = (
                            coords_2d.reshape(k)
                            if coords_2d.flags.c_contiguous
                            else np.ascontiguousarray(coords_2d[:, 0], dtype=np.int64)
                        )
                        triple = (self._retained_state[spec.state_name], idx_arr, delta)
                        raw_outputs = exe._run_cpu_ordered(
                            (triple[roles[0]], triple[roles[1]], triple[roles[2]]), (k,)
                        )
                    else:
                        update_feeds: dict[str, np.ndarray] = {
                            spec.state_input_name: self._retained_state[
                                spec.state_name
                            ],
                            contract.delta_input_name: delta,
                        }
                        if len(contract.index_input_names) == 1:
                            update_feeds[contract.index_input_names[0]] = (
                                coords_2d.reshape(k)
                                if coords_2d.flags.c_contiguous
                                else np.ascontiguousarray(
                                    coords_2d[:, 0], dtype=np.int64
                                )
                            )
                        else:
                            for col, idx_name in enumerate(contract.index_input_names):
                                update_feeds[idx_name] = np.ascontiguousarray(
                                    coords_2d[:, col], dtype=np.int64
                                )
                        raw_outputs = exe.run(update_feeds)
                    _write_patch_values(self._sparse_state[sparse_name], sel, new_vals)
                    # `raw_outputs` are freshly allocated and never mutated in-place;
                    # share them internally and return one defensive copy to caller.
                    self._retained_state[spec.state_name] = raw_outputs[spec.state_name]
                    new_outputs = {
                        out_name: raw_outputs[out_name]
                        for out_name in self._plan.requested_outputs
                    }
                    self._last_outputs = new_outputs
                    self._version += 1
                    self._steps_since_rebuild += 1
                    return IncrementalExecutionResult(
                        outputs={
                            out_name: arr.copy()
                            for out_name, arr in new_outputs.items()
                        },
                        diagnostics=IncrementalStepDiagnostics(
                            mode="incremental",
                            reason=cost.reason,
                            epoch=self._epoch,
                            version=self._version,
                            steps_since_rebuild=self._steps_since_rebuild,
                            drift_rebuild_count=self._drift_rebuild_count,
                            update_fraction=cost.update_fraction,
                            changed_entries=cost.changed_entries,
                            total_entries=cost.total_entries,
                            estimated_full_flops=cost.full_flops,
                            estimated_executed_flops=cost.incremental_flops,
                            estimated_full_bytes=cost.full_bytes,
                            estimated_executed_bytes=cost.incremental_bytes,
                            crossover_fraction=cost.crossover_fraction,
                            backend=self._backend,
                        ),
                    )
            prevalidated_single = (sparse_name, validated)

        # 1. Check epoch invariants if supplied by the caller.
        invariants_changed = False
        if invariants is not None:
            if not isinstance(invariants, Mapping):
                raise TypeError("invariants must be a mapping")
            if not self._invariants_match(invariants):
                if not reset_on_invariant_change:
                    self._epoch_active = False
                    raise EpochInvalidatedError(
                        "invariant input changed; active epoch invalidated — "
                        "call initialize() or pass reset_on_invariant_change=True"
                    )
                invariants_changed = True

        # 2. Validate all patches and any other dynamic inputs BEFORE mutating state.
        if prevalidated_single is not None:
            validated_patches: dict[
                str,
                tuple[
                    np.ndarray,
                    tuple[typing.Any, ...],
                    np.ndarray,
                    np.ndarray,
                    np.ndarray,
                ],
            ] = {prevalidated_single[0]: prevalidated_single[1]}
        else:
            patch_map = self._normalize_patches(patch)
            validated_patches = {}
            for name, item in patch_map.items():
                validated_patches[name] = self._validate_single_patch(name, item)

        validated_other: dict[str, np.ndarray] = dict(self._other_dynamic_feeds)
        other_changed = False
        if other_inputs is not None:
            if not isinstance(other_inputs, Mapping):
                raise TypeError("other_inputs must be a mapping")
            unknown_other = set(other_inputs) - set(self._other_dynamic_names)
            if unknown_other:
                raise ValueError(f"unknown dynamic inputs: {sorted(unknown_other)}")
            for name, value in other_inputs.items():
                arr = self._validate_dense_input(name, value)
                if not np.array_equal(
                    arr, validated_other[name], equal_nan=not self._check_finite
                ):
                    other_changed = True
                validated_other[name] = arr

        # Handle invariant-triggered epoch reset atomically after patch validation.
        if invariants_changed:
            assert invariants is not None
            new_sparse = {
                name: np.array(arr, copy=True)
                for name, arr in self._sparse_state.items()
            }
            for name, (
                _coords,
                sel,
                _old,
                new_vals,
                _delta,
            ) in validated_patches.items():
                _write_patch_values(new_sparse[name], sel, new_vals)
            merged_feeds: dict[str, typing.Any] = {
                **self._invariant_feeds,
                **invariants,
                **new_sparse,
                **validated_other,
            }
            return self.initialize(merged_feeds, reason="invariant_changed_epoch_reset")

        count_keys = (
            self._plan.sparse_contracts
            if self._plan.is_incremental
            else self._plan.sparse_inputs
        )
        changed_counts: dict[str, int] = {
            name: (
                int(validated_patches[name][0].shape[0])
                if name in validated_patches
                else 0
            )
            for name in count_keys
        }
        total_changed_all = sum(int(v[0].shape[0]) for v in validated_patches.values())
        # 3. Fast O(1) no-op when patch is completely empty and no other dynamic input changed.
        if total_changed_all == 0 and not other_changed:
            total_entries = sum(
                c.total_contracted_entries for c in self._plan.sparse_contracts.values()
            )
            self._version += 1
            diag = IncrementalStepDiagnostics(
                mode="noop",
                reason="empty_patch",
                epoch=self._epoch,
                version=self._version,
                steps_since_rebuild=self._steps_since_rebuild,
                drift_rebuild_count=self._drift_rebuild_count,
                update_fraction=0.0,
                changed_entries=0,
                total_entries=total_entries,
                estimated_full_flops=self._plan.full_replay_flops,
                estimated_executed_flops=0,
                estimated_full_bytes=self._plan.full_replay_bytes,
                estimated_executed_bytes=0,
                crossover_fraction=self._plan.crossover_fraction(self._cost_config),
                backend=self._backend,
            )
            return IncrementalExecutionResult(
                outputs={
                    name: np.array(arr, copy=True)
                    for name, arr in self._last_outputs.items()
                },
                diagnostics=diag,
            )

        # 4. Select execution mode using strict_bitwise, rebuild_interval, and cost model.
        if self._last_cost is None or self._last_cost[0] != changed_counts:
            self._last_cost = (
                changed_counts,
                self._plan.estimate_cost(changed_counts, config=self._cost_config),
            )
        cost = self._last_cost[1]
        # Also force full replay if a non-incrementalized sparse input was patched
        # without touching an incrementalized contraction.
        has_zero_contract_patch = (
            any(k == 0 for k in changed_counts.values()) and self._plan.is_incremental
        )

        mode: typing.Literal["incremental", "full_replay", "periodic_rebuild"]
        if not self._plan.is_incremental:
            mode = "full_replay"
            reason = "no_incremental_contraction"
        elif self._strict_bitwise:
            mode = "full_replay"
            reason = "strict_bitwise"
        elif (
            self._rebuild_interval is not None
            and (self._steps_since_rebuild + 1) >= self._rebuild_interval
        ):
            mode = "periodic_rebuild"
            reason = "rebuild_interval_reached"
        elif not cost.prefer_incremental:
            mode = "full_replay"
            reason = cost.reason
        elif has_zero_contract_patch:
            # One of multiple incrementalized sparse inputs had 0 changed entries;
            # update_program expects k>=0 per contract, which works directly in
            # interpreter, and in CPU JIT if k==0 we fall back safely if needed.
            if self._backend == "cpu":
                mode = "full_replay"
                reason = "partial_empty_multi_patch_cpu_fallback"
            else:
                mode = "incremental"
                reason = cost.reason
        else:
            mode = "incremental"
            reason = cost.reason

        # 5. Execute on staging state with O(k) rollback guarantee on any error.
        if mode == "incremental":
            if self._backend == "cpu":
                # Invariants and frontier tensors are already bound as static weights
                # in `_cpu_update_exe`, so only dynamic runtime inputs need to be fed.
                update_feeds: dict[str, np.ndarray] = (
                    dict(validated_other) if validated_other else {}
                )
            else:
                update_feeds = {
                    **self._invariant_feeds,
                    **self._frontier_feeds,
                    **validated_other,
                }
            for spec in self._plan.contractions:
                update_feeds[spec.state_input_name] = self._retained_state[
                    spec.state_name
                ]

            patch_sizes: dict[str, int] = {}
            for s_name, contract in self._plan.sparse_contracts.items():
                if s_name in validated_patches:
                    coords_2d, _sel, _old, _new, delta = validated_patches[s_name]
                    k = int(coords_2d.shape[0])
                else:
                    k = 0
                    coords_2d = np.empty(
                        (0, len(contract.contracted_axes)), dtype=np.int64
                    )
                    delta = np.empty(
                        contract.patch_value_shape(0), dtype=contract.dtype
                    )
                patch_sizes[s_name] = k
                if len(contract.index_input_names) == 1:
                    update_feeds[contract.index_input_names[0]] = (
                        coords_2d.reshape(k)
                        if coords_2d.flags.c_contiguous
                        else np.ascontiguousarray(coords_2d[:, 0], dtype=np.int64)
                    )
                else:
                    for col, idx_name in enumerate(contract.index_input_names):
                        update_feeds[idx_name] = np.ascontiguousarray(
                            coords_2d[:, col], dtype=np.int64
                        )
                update_feeds[contract.delta_input_name] = delta

            # If update_program also reads full dense sparse state (for a sibling
            # non-incrementalized consumer), temporarily apply O(k) patch with rollback.
            needs_dense = bool(self._plan._update_reads_dense_sparse)
            applied_for_exec: list[tuple[str, tuple[typing.Any, ...], np.ndarray]] = []
            try:
                if needs_dense:
                    for name, (
                        _c,
                        sel,
                        old_vals,
                        new_vals,
                        _d,
                    ) in validated_patches.items():
                        _write_patch_values(self._sparse_state[name], sel, new_vals)
                        applied_for_exec.append((name, sel, old_vals))
                    for name in self._plan._update_reads_dense_sparse:
                        update_feeds[name] = self._sparse_state[name]
                raw_outputs = self._execute_update(update_feeds, patch_sizes)
            except Exception:
                for name, sel, old_vals in applied_for_exec:
                    _write_patch_values(self._sparse_state[name], sel, old_vals)
                raise

            # Commit sparse dense state in O(k) if not already updated above.
            if not needs_dense:
                for name, (_c, sel, _old, new_vals, _d) in validated_patches.items():
                    _write_patch_values(self._sparse_state[name], sel, new_vals)

            # `raw_outputs` contains freshly allocated arrays from `_execute_update`
            # and is never mutated in-place; share internally and return one copy.
            new_outputs = {
                name: raw_outputs[name] for name in self._plan.requested_outputs
            }
            new_state = {
                spec.state_name: raw_outputs[spec.state_name]
                for spec in self._plan.contractions
            }
            self._retained_state = new_state
            self._other_dynamic_feeds = validated_other
            self._last_outputs = new_outputs
            self._version += 1
            self._steps_since_rebuild += 1

            diag = IncrementalStepDiagnostics(
                mode="incremental",
                reason=reason,
                epoch=self._epoch,
                version=self._version,
                steps_since_rebuild=self._steps_since_rebuild,
                drift_rebuild_count=self._drift_rebuild_count,
                update_fraction=cost.update_fraction,
                changed_entries=cost.changed_entries,
                total_entries=cost.total_entries,
                estimated_full_flops=cost.full_flops,
                estimated_executed_flops=cost.incremental_flops,
                estimated_full_bytes=cost.full_bytes,
                estimated_executed_bytes=cost.incremental_bytes,
                crossover_fraction=cost.crossover_fraction,
                backend=self._backend,
            )
            return IncrementalExecutionResult(
                outputs={name: arr.copy() for name, arr in new_outputs.items()},
                diagnostics=diag,
            )

        # Full replay or periodic drift rebuild with O(k) rollback protection.
        applied_rollback: list[tuple[str, tuple[typing.Any, ...], np.ndarray]] = []
        try:
            for name, (_c, sel, old_vals, new_vals, _d) in validated_patches.items():
                _write_patch_values(self._sparse_state[name], sel, new_vals)
                applied_rollback.append((name, sel, old_vals))
            full_feeds: dict[str, np.ndarray] = {
                **self._invariant_feeds,
                **self._sparse_state,
                **validated_other,
            }
            raw_outputs = self._execute_initial(full_feeds)
        except Exception:
            for name, sel, old_vals in applied_rollback:
                _write_patch_values(self._sparse_state[name], sel, old_vals)
            raise

        new_state = {
            spec.state_name: np.array(raw_outputs[spec.state_name], copy=True)
            for spec in self._plan.contractions
        }
        new_outputs = {
            name: np.array(raw_outputs[name], copy=True)
            for name in self._plan.requested_outputs
        }
        self._retained_state = new_state
        self._other_dynamic_feeds = validated_other
        self._last_outputs = new_outputs
        self._version += 1
        self._steps_since_rebuild = 0
        if mode == "periodic_rebuild":
            self._drift_rebuild_count += 1

        diag = IncrementalStepDiagnostics(
            mode=mode,
            reason=reason,
            epoch=self._epoch,
            version=self._version,
            steps_since_rebuild=0,
            drift_rebuild_count=self._drift_rebuild_count,
            update_fraction=cost.update_fraction,
            changed_entries=cost.changed_entries,
            total_entries=cost.total_entries,
            estimated_full_flops=cost.full_flops,
            estimated_executed_flops=cost.full_flops,
            estimated_full_bytes=cost.full_bytes,
            estimated_executed_bytes=cost.full_bytes,
            crossover_fraction=cost.crossover_fraction,
            backend=self._backend,
        )
        return IncrementalExecutionResult(
            outputs={
                name: np.array(arr, copy=True) for name, arr in new_outputs.items()
            },
            diagnostics=diag,
        )


__all__ = [
    "DEFAULT_COST_MODEL_CONFIG",
    "INCREMENTAL_CONTRACTION_SCHEMA",
    "EpochInvalidatedError",
    "IncrementalContractionPlan",
    "IncrementalContractionSession",
    "IncrementalContractionSpec",
    "IncrementalCostEstimate",
    "IncrementalCostModelConfig",
    "IncrementalExecutionResult",
    "IncrementalStepDiagnostics",
    "RejectedIncrementalNode",
    "SparseInputContract",
    "SparsePatch",
    "StalePatchVersionError",
    "analyze_incremental_contraction",
    "make_sparse_patch",
]
