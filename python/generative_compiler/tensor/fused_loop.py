"""Backwards-compatibility shim for :mod:`generative_compiler.backends.fused_loop`.

The canonical implementation lives in :mod:`generative_compiler.backends.fused_loop`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.fused_loop``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..backends import fused_loop as _impl
from ..backends.fused_loop import (
    BufferAccess,
    BufferBinding,
    BufferDType,
    CounterRngSpec,
    FusedLoopArtifact,
    FusedLoopSpec,
    LoopStageSpec,
    LoopTarget,
    ReductionKind,
    ReductionSpec,
    ScalarBinding,
    ScalarDType,
    can_lower_fused_loop_to_low_ir,
    compile_fused_loop_bundle,
    emit_fused_loop_for_target,
    emit_fused_loop_header,
    emit_fused_loop_source,
    fuse_loop_stages,
    lower_fused_loop_to_low_ir,
    lower_fused_loops_to_low_ir_module,
)

__all__ = [
    "BufferAccess",
    "BufferBinding",
    "BufferDType",
    "CounterRngSpec",
    "FusedLoopArtifact",
    "FusedLoopSpec",
    "LoopStageSpec",
    "LoopTarget",
    "ReductionKind",
    "ReductionSpec",
    "ScalarBinding",
    "ScalarDType",
    "can_lower_fused_loop_to_low_ir",
    "compile_fused_loop_bundle",
    "emit_fused_loop_for_target",
    "emit_fused_loop_header",
    "emit_fused_loop_source",
    "fuse_loop_stages",
    "lower_fused_loop_to_low_ir",
    "lower_fused_loops_to_low_ir_module",
]

sys.modules[__name__] = _impl
