"""Backwards-compatibility shim for :mod:`generative_compiler.opt.batch_schedule`.

The canonical implementation lives in :mod:`generative_compiler.opt.batch_schedule`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.batch_schedule``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..opt import batch_schedule as _impl
from ..opt.batch_schedule import (
    BATCH_SCHEDULE_SCHEMA,
    RAGGED_OPS,
    BatchScheduleIR,
    RaggedStepSchedule,
    analyze_batch_schedule,
    index_table_length,
    index_table_values,
    scatter_add_inverted_table,
)

__all__ = [
    "BATCH_SCHEDULE_SCHEMA",
    "RAGGED_OPS",
    "BatchScheduleIR",
    "RaggedStepSchedule",
    "analyze_batch_schedule",
    "index_table_length",
    "index_table_values",
    "scatter_add_inverted_table",
]

sys.modules[__name__] = _impl
