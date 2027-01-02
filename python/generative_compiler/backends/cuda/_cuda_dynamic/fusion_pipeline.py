"""Declarative dynamic CUDA fusion pass registry and region-claim table.

Replaces implicit, hand-threaded ``absorbed`` sets across the dynamic CUDA
emitter with an explicit, pass-driven :class:`DynamicFusionPipeline`:

- Each fusion pass declares a stable ``pass_id``, ``priority``, ``role``
  (``"primary"``, ``"epilogue"``, or ``"view"``), and ``description``.
- :class:`RegionClaimTable` owns the step-to-pass mapping, strictly rejecting
  overlapping claims across ``role="primary"`` passes while permitting
  explicit cooperative attachments from ``role="epilogue"`` and ``role="view"``
  passes.
- :class:`FusionPassConfig` supports disabling individual passes by ID and
  prefix bisection via ``max_enabled_passes`` for deterministic debugging.
- Every pass produces an immutable :class:`PassDecision` record (with status
  and optional :class:`FusionCostEstimate`) surfaced in
  ``manifest["fusion_pipeline"]``.
"""

from __future__ import annotations

import dataclasses
import typing

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

FusionRole = typing.Literal["primary", "epilogue", "view"]
PassStatus = typing.Literal["matched", "no_match", "disabled", "bisected_out"]


class RegionClaimConflictError(RuntimeError):
    """Raised when a fusion pass attempts to claim an already-owned step."""

    def __init__(self, step_id: int, existing_owner: str, requester: str) -> None:
        self.step_id = step_id
        self.existing_owner = existing_owner
        self.requester = requester
        super().__init__(
            f"Fusion pass {requester!r} attempted to claim step {step_id}, "
            f"already owned by {existing_owner!r}"
        )


@dataclasses.dataclass(frozen=True)
class FusionCostEstimate:
    """Estimated memory-traffic, launch, and shared-memory impact of a pass."""

    saved_hbm_bytes: int = 0
    saved_launches: int = 0
    smem_bytes: int = 0
    benefit_score: float = 0.0

    def to_manifest_dict(self) -> dict[str, typing.Any]:
        """Serialize this cost estimate into a JSON-compatible manifest dict."""
        return {
            "saved_hbm_bytes": int(self.saved_hbm_bytes),
            "saved_launches": int(self.saved_launches),
            "smem_bytes": int(self.smem_bytes),
            "benefit_score": float(self.benefit_score),
        }


@dataclasses.dataclass(frozen=True)
class FusionPassConfig:
    """Execution controls for :class:`DynamicFusionPipeline`."""

    disabled_passes: frozenset[str] = frozenset()
    strict_primary_claims: bool = True
    max_enabled_passes: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.disabled_passes, frozenset):
            object.__setattr__(self, "disabled_passes", frozenset(self.disabled_passes))
        if self.max_enabled_passes is not None and self.max_enabled_passes < 0:
            raise ValueError(
                f"max_enabled_passes must be >= 0 or None, got {self.max_enabled_passes}"
            )


@dataclasses.dataclass(frozen=True)
class PassDecision:
    """Structured outcome recorded for one fusion pass execution."""

    pass_id: str
    priority: int
    matched: bool
    claimed_steps: tuple[int, ...] = ()
    detail: str = ""
    role: FusionRole = "primary"
    status: PassStatus = "no_match"
    cost: FusionCostEstimate | None = None

    def __post_init__(self) -> None:
        # Preserve backwards-compatible 5-arg construction where callers set
        # matched=True without explicitly specifying status="matched".
        if self.matched and self.status == "no_match":
            object.__setattr__(self, "status", "matched")

    def to_manifest_dict(self) -> dict[str, typing.Any]:
        """Serialize this decision into a JSON-compatible manifest entry."""
        return {
            "pass_id": self.pass_id,
            "priority": int(self.priority),
            "role": self.role,
            "status": self.status,
            "matched": bool(self.matched),
            "claimed_count": len(self.claimed_steps),
            "detail": self.detail,
            "cost": self.cost.to_manifest_dict() if self.cost is not None else None,
        }


class RegionClaimTable:
    """Tracks disjoint TensorPlan step ownership across dynamic fusion passes.

    A step may be claimed by at most one pass unless ``allow_overlap=True`` is
    explicitly passed (for cooperative ``epilogue`` or ``view`` passes that
    intentionally attach to an already-claimed step). When a strict primary
    guard is active for ``pass_id``, overlap is forbidden regardless of the
    ``allow_overlap`` argument.
    """

    def __init__(self) -> None:
        self._owner_by_step: dict[int, str] = {}
        self._steps_by_pass: dict[str, set[int]] = {}
        self._strict_owner_guard: str | None = None

    def claim(
        self,
        pass_id: str,
        steps: Iterable[int],
        *,
        allow_overlap: bool = False,
    ) -> tuple[int, ...]:
        """Claim ownership of ``steps`` for ``pass_id``.

        Returns the sorted tuple of newly claimed step indices.
        """
        effective_overlap = (
            False if self._strict_owner_guard == pass_id else allow_overlap
        )
        new_steps: list[int] = []
        bucket = self._steps_by_pass.setdefault(pass_id, set())
        for step_id in steps:
            prev = self._owner_by_step.get(step_id)
            if prev is not None and prev != pass_id:
                if not effective_overlap:
                    raise RegionClaimConflictError(step_id, prev, pass_id)
                bucket.add(step_id)
                continue
            if prev is None:
                self._owner_by_step[step_id] = pass_id
                new_steps.append(step_id)
            bucket.add(step_id)
        new_steps.sort()
        return tuple(new_steps)

    def claim_for_role(
        self,
        pass_id: str,
        steps: Iterable[int],
        *,
        role: FusionRole = "primary",
        strict_primary: bool = True,
    ) -> tuple[int, ...]:
        """Claim ``steps`` using overlap semantics derived from ``role``."""
        allow_overlap = (role != "primary") or (not strict_primary)
        return self.claim(pass_id, steps, allow_overlap=allow_overlap)

    def release(self, pass_id: str, steps: Iterable[int]) -> None:
        """Release steps owned by ``pass_id`` (e.g., after a pass rolls back)."""
        bucket = self._steps_by_pass.get(pass_id)
        for step_id in steps:
            if self._owner_by_step.get(step_id) == pass_id:
                del self._owner_by_step[step_id]
            if bucket is not None:
                bucket.discard(step_id)

    def is_claimed(self, step_id: int) -> bool:
        """Return whether ``step_id`` is currently owned by any pass."""
        return step_id in self._owner_by_step

    def owner_of(self, step_id: int) -> str | None:
        """Return the owning ``pass_id`` for ``step_id``, or ``None``."""
        return self._owner_by_step.get(step_id)

    def claimed_steps(self) -> frozenset[int]:
        """Return all step indices currently claimed across all passes."""
        return frozenset(self._owner_by_step)

    def claimed_by(self, pass_id: str) -> frozenset[int]:
        """Return all step indices claimed by ``pass_id``."""
        return frozenset(self._steps_by_pass.get(pass_id, ()))

    def unclaimed(self, steps: Iterable[int]) -> list[int]:
        """Filter ``steps`` down to those not yet claimed by any pass."""
        return [s for s in steps if s not in self._owner_by_step]

    def summary(self) -> dict[str, int]:
        """Return a per-pass claimed step count map."""
        return {
            pid: len(steps)
            for pid, steps in sorted(self._steps_by_pass.items())
            if steps
        }


@dataclasses.dataclass(frozen=True)
class DynamicFusionPass:
    """Descriptor for one registered pass in a :class:`DynamicFusionPipeline`."""

    pass_id: str
    priority: int
    description: str
    run: Callable[[typing.Any, RegionClaimTable], PassDecision]
    role: FusionRole = "primary"


class DynamicFusionPipeline:
    """Ordered registry and pass-driven executor for dynamic CUDA fusion passes."""

    def __init__(self, passes: Sequence[DynamicFusionPass] = ()) -> None:
        self._passes: list[tuple[int, DynamicFusionPass]] = []
        self._ids: set[str] = set()
        for p in passes:
            self.register(p)

    def register(self, fusion_pass: DynamicFusionPass) -> None:
        """Register a fusion pass; rejects duplicate ``pass_id`` values."""
        if fusion_pass.pass_id in self._ids:
            raise ValueError(
                f"Duplicate dynamic fusion pass_id: {fusion_pass.pass_id!r}"
            )
        self._ids.add(fusion_pass.pass_id)
        self._passes.append((len(self._passes), fusion_pass))

    def ordered_passes(self) -> tuple[DynamicFusionPass, ...]:
        """Return registered passes sorted stably by ascending priority."""
        ordered = sorted(self._passes, key=lambda item: (item[1].priority, item[0]))
        return tuple(item[1] for item in ordered)

    def run(
        self,
        ctx: typing.Any,
        *,
        config: FusionPassConfig | None = None,
        claims: RegionClaimTable | None = None,
    ) -> tuple[RegionClaimTable, list[PassDecision]]:
        """Execute passes in priority order honoring ``config`` and role claims."""
        cfg = config if config is not None else FusionPassConfig()
        table = claims if claims is not None else RegionClaimTable()
        decisions: list[PassDecision] = []
        enabled_ran = 0
        for fpass in self.ordered_passes():
            if fpass.pass_id in cfg.disabled_passes:
                decisions.append(
                    PassDecision(
                        pass_id=fpass.pass_id,
                        priority=fpass.priority,
                        matched=False,
                        claimed_steps=(),
                        detail="disabled by FusionPassConfig",
                        role=fpass.role,
                        status="disabled",
                    )
                )
                continue
            if (
                cfg.max_enabled_passes is not None
                and enabled_ran >= cfg.max_enabled_passes
            ):
                decisions.append(
                    PassDecision(
                        pass_id=fpass.pass_id,
                        priority=fpass.priority,
                        matched=False,
                        claimed_steps=(),
                        detail=(
                            f"bisected out (max_enabled_passes={cfg.max_enabled_passes})"
                        ),
                        role=fpass.role,
                        status="bisected_out",
                    )
                )
                continue
            enabled_ran += 1
            enforce_strict = fpass.role == "primary" and cfg.strict_primary_claims
            prev_guard = table._strict_owner_guard
            if enforce_strict:
                table._strict_owner_guard = fpass.pass_id
            try:
                decision = fpass.run(ctx, table)
            finally:
                table._strict_owner_guard = prev_guard
            if decision.role != fpass.role:
                decision = dataclasses.replace(decision, role=fpass.role)
            decisions.append(decision)
        return table, decisions

    @staticmethod
    def format_manifest(
        claims: RegionClaimTable,
        decisions: Sequence[PassDecision],
    ) -> dict[str, typing.Any]:
        """Build the ``manifest['fusion_pipeline']`` audit payload."""
        return {
            "pass_count": len(decisions),
            "matched_passes": [d.pass_id for d in decisions if d.matched],
            "disabled_passes": [d.pass_id for d in decisions if d.status == "disabled"],
            "bisected_out_passes": [
                d.pass_id for d in decisions if d.status == "bisected_out"
            ],
            "claimed_steps_total": len(claims.claimed_steps()),
            "claimed_by_pass": claims.summary(),
            "decisions": [d.to_manifest_dict() for d in decisions],
        }


__all__ = [
    "DynamicFusionPass",
    "DynamicFusionPipeline",
    "FusionCostEstimate",
    "FusionPassConfig",
    "FusionRole",
    "PassDecision",
    "PassStatus",
    "RegionClaimConflictError",
    "RegionClaimTable",
]
