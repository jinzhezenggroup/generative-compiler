"""Backwards-compatibility shim for :mod:`generative_compiler.backends.native_arena`.

The canonical implementation lives in :mod:`generative_compiler.backends.native_arena`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.native_arena``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..backends import native_arena as _impl
from ..backends.native_arena import (
    NativeCopyRoundTrips,
    SymbolicArenaPlan,
    analyze_native_copy_roundtrips,
    plan_symbolic_arena,
)

__all__ = [
    "NativeCopyRoundTrips",
    "SymbolicArenaPlan",
    "analyze_native_copy_roundtrips",
    "plan_symbolic_arena",
]

sys.modules[__name__] = _impl
