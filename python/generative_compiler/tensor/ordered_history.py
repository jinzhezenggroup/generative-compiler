"""Backwards-compatibility shim for :mod:`generative_compiler.backends.ordered_history`.

The canonical implementation lives in :mod:`generative_compiler.backends.ordered_history`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.ordered_history``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..backends import ordered_history as _impl
from ..backends.ordered_history import (
    OrderedHistoryProgram,
    RetainedHistorySchedule,
    chronological_slots,
    ordered_history_candidate,
    ordered_history_program,
    recognize_ordered_history,
    require_history_candidate,
    require_history_schedule,
    retained_history_schedule,
)

__all__ = [
    "OrderedHistoryProgram",
    "RetainedHistorySchedule",
    "chronological_slots",
    "ordered_history_candidate",
    "ordered_history_program",
    "recognize_ordered_history",
    "require_history_candidate",
    "require_history_schedule",
    "retained_history_schedule",
]

sys.modules[__name__] = _impl
