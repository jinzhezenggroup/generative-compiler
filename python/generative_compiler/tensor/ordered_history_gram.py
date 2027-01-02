"""Backwards-compatibility shim for :mod:`generative_compiler.backends.ordered_history_gram`.

The canonical implementation lives in :mod:`generative_compiler.backends.ordered_history_gram`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.ordered_history_gram``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..backends import ordered_history_gram as _impl
from ..backends.ordered_history_gram import (
    GramBindings,
    emit_history_gram,
    emit_history_window,
)

__all__ = [
    "GramBindings",
    "emit_history_gram",
    "emit_history_window",
]

sys.modules[__name__] = _impl
