"""Declarative dynamic CUDA fusion pass registry and region-claim table.

Replaces implicit, hand-threaded ``absorbed`` sets across the dynamic CUDA
emitter with an explicit, inspectable :class:`DynamicFusionPipeline`:

- Each fusion pass declares a stable ``pass_id``, ``priority``, and
  ``description``.
- :class:`RegionClaimTable` owns the step-to-pass mapping, preventing
  accidental double-ownership conflicts when multiple matchers inspect the
  same ``TensorPlan``.
- Every executed pass produces an immutable :class:`PassDecision` record that
  is surfaced in the emitted manifest under ``manifest["fusion_pipeline"]``
  for reproducibility, debugging, and compiler auditability.
"""

from __future__ import annotations

import dataclasses
import typing

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence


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
class PassDecision:
    """Structured outcome recorded for one fusion pass execution."""

    pass_id: str
    priority: int
    matched: bool
    claimed_steps: tuple[int, ...] = ()
    detail: str = ""

    def to_manifest_dict(self) -> dict[str, typing.Any]:
        """Serialize this decision into a JSON-compatible manifest entry."""
        return {
            "pass_id": self.pass_id,
            "priority": int(self.priority),
            "matched": bool(self.matched),
            "claimed_count": len(self.claimed_steps),
            "detail": self.detail,
        }


class RegionClaimTable:
    """Tracks disjoint TensorPlan step ownership across dynamic fusion passes.

    A step may be claimed by at most one pass unless ``allow_overlap=True`` is
    explicitly passed (for cooperative passes such as auxiliary epilogue
    attachments that intentionally share a boundary step).
    """

    def __init__(self) -> None:
        self._owner_by_step: dict[int, str] = {}
        self._steps_by_pass: dict[str, set[int]] = {}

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
        new_steps: list[int] = []
        bucket = self._steps_by_pass.setdefault(pass_id, set())
        for step_id in steps:
            prev = self._owner_by_step.get(step_id)
            if prev is not None and prev != pass_id:
                if not allow_overlap:
                    raise RegionClaimConflictError(step_id, prev, pass_id)
                bucket.add(step_id)
                continue
            if prev is None:
                self._owner_by_step[step_id] = pass_id
                new_steps.append(step_id)
            bucket.add(step_id)
        new_steps.sort()
        return tuple(new_steps)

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


class DynamicFusionPipeline:
    """Ordered registry and executor for dynamic CUDA fusion passes."""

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
        claims: RegionClaimTable | None = None,
    ) -> tuple[RegionClaimTable, list[PassDecision]]:
        """Execute all passes in priority order and collect their decisions."""
        table = claims if claims is not None else RegionClaimTable()
        decisions: list[PassDecision] = []
        for fpass in self.ordered_passes():
            decision = fpass.run(ctx, table)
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
            "claimed_steps_total": len(claims.claimed_steps()),
            "claimed_by_pass": claims.summary(),
            "decisions": [d.to_manifest_dict() for d in decisions],
        }


__all__ = [
    "DynamicFusionPass",
    "DynamicFusionPipeline",
    "PassDecision",
    "RegionClaimConflictError",
    "RegionClaimTable",
]
