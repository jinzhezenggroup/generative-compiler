"""Layer 5 CUDA static schedule estimator bridge for Layer 3 contraction search.

Keeps :mod:`generative_compiler.opt.contraction_egraph` strictly Layer 3
(zero CUDA / backend imports) while allowing multi-target callers and the
``generative_compiler.tensor.contraction_egraph`` compatibility facade to
register the static CUDA planner estimator without touching any GPU.
"""

from __future__ import annotations

import typing

from ..opt.contraction_egraph import (
    _resolve_estimator_target,
    register_schedule_estimator,
)

if typing.TYPE_CHECKING:
    from generative_compiler.common.cuda_target import CudaTargetInfo

    from ..ir.program import Program


def estimate_cuda_contraction_schedule(
    program: Program,
    target: str | CudaTargetInfo,
    duplicated: bool,
    max_total_bytes: int | None,
) -> tuple[dict[str, typing.Any] | None, str, tuple[str, ...]]:
    """Invoke ``plan_cuda`` + ``cuda_search.estimate_schedule`` without touching any GPU."""
    from ..tensor.cuda_plan import (
        MIN_PROVIDER_BYTES,
        VALIDATION_BYTES,
        TensorSchedule,
        plan_cuda,
    )
    from ..tensor.cuda_search import estimate_schedule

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


def install_cuda_schedule_estimator() -> None:
    """Register :func:`estimate_cuda_contraction_schedule` with ``opt.contraction_egraph``."""
    register_schedule_estimator(estimate_cuda_contraction_schedule)


__all__ = [
    "estimate_cuda_contraction_schedule",
    "install_cuda_schedule_estimator",
]
