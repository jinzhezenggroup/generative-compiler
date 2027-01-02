"""Hardware-agnostic first-fit workspace arena packer and budget primitives.

Extracts the vendor-neutral dynamic workspace planning primitives originally
embedded in :mod:`generative_compiler.backends.cuda.cuda_workspace_budget` so
CUDA, AMD HIP, Apple Metal, WebGPU, and CPU dynamic runtimes can share the
exact same deterministic aligned first-fit lifetime interval packer, remat
configuration, budget error handling, and target workspace policy types.

This module is strictly stdlib-only (zero NumPy or backend-vendor imports).
"""

from __future__ import annotations

import numbers
import typing
from collections.abc import Mapping
from dataclasses import dataclass

if typing.TYPE_CHECKING:
    from collections.abc import Sequence

    from ...ir.dynamic_symbolic import DynamicAxisSpec

ALIGNMENT = 256
MAX_INT64 = (1 << 63) - 1
MAX_UINT64 = (1 << 64) - 1
DEFAULT_BASELINE_TIER1_BPU = 81920
DEFAULT_BASELINE_TIER2_BPU = 163840
DEFAULT_MIN_CUT_TIER1_BPU = 512
DEFAULT_MIN_CUT_TIER2_BPU = 1024


def align_up(nbytes: int, alignment: int = ALIGNMENT) -> int:
    """Round non-negative ``nbytes`` up to a multiple of power-of-two ``alignment``."""
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(
            f"alignment must be a positive power of two, got {alignment!r}"
        )
    ival = int(nbytes)
    if ival < 0:
        raise ValueError(f"nbytes must be non-negative, got {ival}")
    mask = alignment - 1
    return (ival + mask) & ~mask


def normalize_bound_extents(
    symbol_order: Sequence[str],
    bound_extents: Mapping[str, int] | Sequence[int],
) -> dict[str, int]:
    """Resolve and strictly validate non-negative int64 extents for every symbol."""
    if isinstance(bound_extents, Mapping):
        extents_map = typing.cast("Mapping[str, int]", bound_extents)
        out: dict[str, int] = {}
        missing = [s for s in symbol_order if s not in extents_map]
        if missing:
            raise ValueError(
                f"Missing bound extents for dynamic symbols {missing}; "
                f"expected all of {tuple(symbol_order)}"
            )
        for s in symbol_order:
            val = extents_map[s]
            if isinstance(val, bool) or not isinstance(val, numbers.Integral):
                raise ValueError(  # noqa: TRY004 - preserve ValueError API contract
                    f"Bound extent for symbol {s!r} must be a non-negative integer, got {val!r}"
                )
            ival = int(val)
            if ival < 0 or ival > MAX_INT64:
                raise ValueError(
                    f"Bound extent for symbol {s!r} must be in [0, {MAX_INT64}], got {ival}"
                )
            out[s] = ival
        return out
    if len(bound_extents) != len(symbol_order):
        raise ValueError(
            f"Expected {len(symbol_order)} bound extents for {tuple(symbol_order)}, "
            f"got {len(bound_extents)}"
        )
    out = {}
    for s, val in zip(symbol_order, bound_extents, strict=True):
        if isinstance(val, bool) or not isinstance(val, numbers.Integral):
            raise ValueError(  # noqa: TRY004 - preserve ValueError API contract
                f"Bound extent for symbol {s!r} must be a non-negative integer, got {val!r}"
            )
        ival = int(val)
        if ival < 0 or ival > MAX_INT64:
            raise ValueError(
                f"Bound extent for symbol {s!r} must be in [0, {MAX_INT64}], got {ival}"
            )
        out[s] = ival
    return out


def validate_workspace_budget(workspace_budget_bytes: int | None) -> int | None:
    """Validate an optional workspace byte budget in ``[0, MAX_UINT64]``."""
    if workspace_budget_bytes is None:
        return None
    if isinstance(workspace_budget_bytes, bool) or not isinstance(
        workspace_budget_bytes, numbers.Integral
    ):
        raise ValueError(  # noqa: TRY004 - preserve ValueError API contract
            "workspace_budget_bytes must be a non-negative integer or None, "
            f"got {workspace_budget_bytes!r}"
        )
    ival = int(workspace_budget_bytes)
    if ival < 0 or ival > MAX_UINT64:
        raise ValueError(
            f"workspace_budget_bytes must be a non-negative integer in [0, {MAX_UINT64}], got {ival}"
        )
    return ival


@dataclass(frozen=True)
class DynamicRematConfig:
    """Structured symbolic min-cut rematerialization configuration.

    Hardware-agnostic configuration shared across dynamic backend planners
    (CUDA, HIP, Metal, WebGPU, CPU). Backward-compatible with legacy 3-tuple
    and 4-tuple ``dynamic_remat_spec`` inputs while allowing explicit control
    over ``tier1_trigger_bpu`` and ``tier2_trigger_bpu`` for opt-in
    dual-variant compilation.
    """

    dynamic_axes: Mapping[str, Mapping[int, DynamicAxisSpec]]
    symbol_order: tuple[str, ...]
    index_target_symbols: Mapping[str, str] | None = None
    gemm_precision: str = "fp32"
    tier0_trigger_bpu: int | None = None
    tier1_trigger_bpu: int = DEFAULT_BASELINE_TIER1_BPU
    tier2_trigger_bpu: int = DEFAULT_BASELINE_TIER2_BPU
    enabled: bool = True


class WorkspaceBudgetExceededError(MemoryError, ValueError):
    """Raised before kernel launch when no compiled variant fits the workspace budget."""

    def __init__(
        self,
        *,
        available_workspace_bytes: int,
        required_by_variant: Mapping[str, int],
        bound_extents: Mapping[str, int],
        estimates: Mapping[str, typing.Any] | None = None,
        target_name: str | None = None,
    ) -> None:
        self.available_workspace_bytes = int(available_workspace_bytes)
        self.required_by_variant = {
            str(k): int(v) for k, v in required_by_variant.items()
        }
        self.min_required_workspace_bytes = (
            min(self.required_by_variant.values()) if self.required_by_variant else 0
        )
        self.bound_extents = {str(k): int(v) for k, v in bound_extents.items()}
        self.estimates: dict[str, typing.Any] = dict(estimates or {})
        self.target_name = target_name
        detail = ", ".join(
            f"{name}={req} bytes" for name, req in self.required_by_variant.items()
        )
        prefix = (
            f"Dynamic {target_name} workspace budget exceeded"
            if target_name
            else "Dynamic workspace budget exceeded"
        )
        msg = (
            f"{prefix} for extents {self.bound_extents}: "
            f"available_workspace_bytes={self.available_workspace_bytes}, "
            f"required_workspace_bytes=({detail}); no feasible compiled variant"
        )
        super().__init__(msg)


@dataclass(frozen=True)
class TargetWorkspacePolicy:
    """Target-specific workspace alignment, cap, and cache/scratch reserve policy.

    Allows CUDA, AMD HIP, Apple Metal, WebGPU, and CPU dynamic runtimes to
    parameterize bound-shape workspace planning without duplicating packing or
    budget validation logic.
    """

    target_name: str = "generic"
    alignment: int = ALIGNMENT
    max_workspace_bytes: int | None = None
    l2_reserve_bytes: int = 0
    scratch_reserve_bytes: int = 0

    def __post_init__(self) -> None:
        if self.alignment <= 0 or (self.alignment & (self.alignment - 1)) != 0:
            raise ValueError(
                f"alignment must be a positive power of two, got {self.alignment!r}"
            )
        if self.max_workspace_bytes is not None:
            validate_workspace_budget(self.max_workspace_bytes)
        if self.l2_reserve_bytes < 0:
            raise ValueError(
                f"l2_reserve_bytes must be non-negative, got {self.l2_reserve_bytes}"
            )
        if self.scratch_reserve_bytes < 0:
            raise ValueError(
                "scratch_reserve_bytes must be non-negative, "
                f"got {self.scratch_reserve_bytes}"
            )

    @property
    def total_reserve_bytes(self) -> int:
        """Combined L2 and scratch reserve overhead in bytes."""
        return self.l2_reserve_bytes + self.scratch_reserve_bytes

    def fits(self, required_workspace_bytes: int) -> bool | None:
        """Return whether ``required_workspace_bytes`` fits ``max_workspace_bytes``."""
        if self.max_workspace_bytes is None:
            return None
        return int(required_workspace_bytes) <= self.max_workspace_bytes


@dataclass(frozen=True)
class ArenaAllocationInterval:
    """Single buffer lifetime interval for deterministic first-fit arena packing.

    ``first_step`` and ``last_step`` are inclusive execution step indices.
    When ``pinned=True``, the slot represents a persistent/pinned buffer that
    occupies memory for the entire lifetime of the packed schedule (unless
    ``pin_to_full_lifetime=False`` is explicitly requested to replay pre-pinned
    step coordinates verbatim).
    """

    slot_id: int
    nbytes: int
    first_step: int
    last_step: int
    pinned: bool = False


@dataclass(frozen=True)
class ArenaPackingResult:
    """Deterministic byte-offset layout and peak footprint from first-fit packing."""

    offsets: dict[int, int]
    aligned_sizes: dict[int, int]
    peak_bytes: int
    pinned_bytes: int
    transient_bytes: int
    alignment: int


@dataclass(frozen=True)
class WorkspaceBreakdown:
    """Hardware-agnostic bound-shape workspace memory breakdown."""

    required_workspace_bytes: int
    peak_arena_bytes: int
    scratch_bytes: int
    pinned_bytes: int
    transient_arena_bytes: int
    persistent_weight_bytes: int
    io_buffer_bytes: int
    fits_budget: bool | None
    workspace_budget_bytes: int | None
    alignment: int = ALIGNMENT
    target_name: str = "generic"
    l2_reserve_bytes: int = 0
    scratch_reserve_bytes: int = 0


def pack_first_fit_intervals(
    intervals: Sequence[ArenaAllocationInterval],
    *,
    alignment: int | None = None,
    policy: TargetWorkspacePolicy | None = None,
    workspace_budget_bytes: int | None = None,
    bound_extents: Mapping[str, int] | None = None,
    variant_name: str = "default",
    pin_to_full_lifetime: bool = True,
) -> ArenaPackingResult:
    """Pack lifetime intervals using deterministic aligned first-fit with coalescing.

    Matches the exact 256-byte aligned first-fit lifetime packing algorithm used
    by dynamic AOT runtime ``prepare`` paths:

    1. Intervals are processed in stable ascending ``first_step`` order.
    2. Live intervals whose ``last_step < cur_step`` expire into a free-block list.
    3. Adjacent free blocks are sorted by offset and merged into maximal
       contiguous blocks before scanning.
    4. Each interval's byte size is rounded up via :func:`align_up` and placed
       into the first free block with ``block_size >= aligned_size``, or
       appended at the high-water mark ``peak`` if no block fits.
    5. When ``workspace_budget_bytes`` (or ``policy.max_workspace_bytes``) is
       set and ``peak > budget``, raises :class:`WorkspaceBudgetExceededError`.
    """
    eff_align = (
        policy.alignment
        if (alignment is None and policy is not None)
        else (ALIGNMENT if alignment is None else int(alignment))
    )
    if eff_align <= 0 or (eff_align & (eff_align - 1)) != 0:
        raise ValueError(
            f"alignment must be a positive power of two, got {eff_align!r}"
        )

    eff_budget = validate_workspace_budget(
        workspace_budget_bytes
        if workspace_budget_bytes is not None
        else (policy.max_workspace_bytes if policy is not None else None)
    )

    if not intervals:
        return ArenaPackingResult(
            offsets={},
            aligned_sizes={},
            peak_bytes=0,
            pinned_bytes=0,
            transient_bytes=0,
            alignment=eff_align,
        )

    seen_ids: set[int] = set()
    for iv in intervals:
        if iv.slot_id in seen_ids:
            raise ValueError(f"Duplicate slot_id {iv.slot_id} in arena intervals")
        seen_ids.add(iv.slot_id)
        if iv.nbytes < 0:
            raise ValueError(
                f"Interval slot {iv.slot_id} has negative nbytes={iv.nbytes}"
            )
        if iv.last_step < iv.first_step:
            raise ValueError(
                f"Interval slot {iv.slot_id} has last_step={iv.last_step} < "
                f"first_step={iv.first_step}"
            )

    min_first = min(iv.first_step for iv in intervals)
    max_last = max(iv.last_step for iv in intervals)
    eff_first = [
        min_first if (pin_to_full_lifetime and iv.pinned) else iv.first_step
        for iv in intervals
    ]
    eff_last = [
        max_last if (pin_to_full_lifetime and iv.pinned) else iv.last_step
        for iv in intervals
    ]

    slot_order = sorted(range(len(intervals)), key=lambda idx: eff_first[idx])

    live: list[tuple[int, int, int]] = []  # (last_step, offset, aligned_size)
    free_b: list[tuple[int, int]] = []  # (offset, size)
    peak = 0
    pinned_bytes = 0
    offsets: dict[int, int] = {}
    aligned_sizes: dict[int, int] = {}

    for idx in slot_order:
        iv = intervals[idx]
        cur_step = eff_first[idx]
        cur_last = eff_last[idx]

        # Expire intervals that ended strictly before cur_step.
        next_live: list[tuple[int, int, int]] = []
        for last_s, off_s, sz_s in live:
            if last_s < cur_step:
                free_b.append((off_s, sz_s))
            else:
                next_live.append((last_s, off_s, sz_s))
        live = next_live

        # Coalesce adjacent free blocks in ascending offset order.
        if len(free_b) > 1:
            free_b.sort(key=lambda blk: blk[0])
            merged: list[tuple[int, int]] = [free_b[0]]
            for blk_off, blk_sz in free_b[1:]:
                prev_off, prev_sz = merged[-1]
                if prev_off + prev_sz == blk_off:
                    merged[-1] = (prev_off, prev_sz + blk_sz)
                else:
                    merged.append((blk_off, blk_sz))
            free_b = merged

        aligned = align_up(iv.nbytes, eff_align)
        aligned_sizes[iv.slot_id] = aligned

        # First-fit placement into coalesced free blocks or arena high-water mark.
        chosen = -1
        for k, (blk_off, blk_sz) in enumerate(free_b):
            if blk_sz >= aligned:
                chosen = blk_off
                if blk_sz == aligned:
                    free_b.pop(k)
                else:
                    free_b[k] = (blk_off + aligned, blk_sz - aligned)
                break
        if chosen < 0:
            chosen = peak
            peak += aligned

        offsets[iv.slot_id] = chosen
        live.append((cur_last, chosen, aligned))
        if iv.pinned:
            pinned_bytes += aligned

    if eff_budget is not None and peak > eff_budget:
        raise WorkspaceBudgetExceededError(
            available_workspace_bytes=eff_budget,
            required_by_variant={variant_name: peak},
            bound_extents=bound_extents or {},
            target_name=policy.target_name if policy is not None else None,
        )

    return ArenaPackingResult(
        offsets=offsets,
        aligned_sizes=aligned_sizes,
        peak_bytes=peak,
        pinned_bytes=pinned_bytes,
        transient_bytes=max(0, peak - pinned_bytes),
        alignment=eff_align,
    )


def build_workspace_breakdown(
    packing: ArenaPackingResult,
    *,
    policy: TargetWorkspacePolicy | None = None,
    scratch_bytes: int = 0,
    persistent_weight_bytes: int = 0,
    io_buffer_bytes: int = 0,
    workspace_budget_bytes: int | None = None,
) -> WorkspaceBreakdown:
    """Assemble a target-agnostic :class:`WorkspaceBreakdown` from arena packing."""
    if scratch_bytes < 0:
        raise ValueError(f"scratch_bytes must be non-negative, got {scratch_bytes}")
    if persistent_weight_bytes < 0:
        raise ValueError(
            f"persistent_weight_bytes must be non-negative, got {persistent_weight_bytes}"
        )
    if io_buffer_bytes < 0:
        raise ValueError(f"io_buffer_bytes must be non-negative, got {io_buffer_bytes}")

    l2_res = policy.l2_reserve_bytes if policy is not None else 0
    scr_res = policy.scratch_reserve_bytes if policy is not None else 0
    total_scratch = scratch_bytes + l2_res + scr_res
    required = packing.peak_bytes + total_scratch

    eff_budget = validate_workspace_budget(
        workspace_budget_bytes
        if workspace_budget_bytes is not None
        else (policy.max_workspace_bytes if policy is not None else None)
    )
    fits = None if eff_budget is None else (required <= eff_budget)

    return WorkspaceBreakdown(
        required_workspace_bytes=required,
        peak_arena_bytes=packing.peak_bytes,
        scratch_bytes=total_scratch,
        pinned_bytes=packing.pinned_bytes,
        transient_arena_bytes=packing.transient_bytes,
        persistent_weight_bytes=persistent_weight_bytes,
        io_buffer_bytes=io_buffer_bytes,
        fits_budget=fits,
        workspace_budget_bytes=eff_budget,
        alignment=policy.alignment if policy is not None else packing.alignment,
        target_name=policy.target_name if policy is not None else "generic",
        l2_reserve_bytes=l2_res,
        scratch_reserve_bytes=scr_res,
    )


__all__ = [
    "ALIGNMENT",
    "DEFAULT_BASELINE_TIER1_BPU",
    "DEFAULT_BASELINE_TIER2_BPU",
    "DEFAULT_MIN_CUT_TIER1_BPU",
    "DEFAULT_MIN_CUT_TIER2_BPU",
    "MAX_INT64",
    "MAX_UINT64",
    "ArenaAllocationInterval",
    "ArenaPackingResult",
    "DynamicRematConfig",
    "TargetWorkspacePolicy",
    "WorkspaceBreakdown",
    "WorkspaceBudgetExceededError",
    "align_up",
    "build_workspace_breakdown",
    "normalize_bound_extents",
    "pack_first_fit_intervals",
    "validate_workspace_budget",
]
