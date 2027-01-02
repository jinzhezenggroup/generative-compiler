"""Layer 2: Composable automatic differentiation and rematerialization.

Provides the canonical top-level entry point for forward-mode linearization
(JVP), reverse-mode transposition (VJP), higher-order Hessian programs,
implicit differentiation, and activation rematerialization.

Depends strictly on Layer 0 (``common``) and Layer 1 (``ir``), with zero
NumPy, backend, or framework imports on load.
"""

from __future__ import annotations

from .ad_program import (
    GENERATION_VERSION,
    JVPProgram,
    VJPProgram,
    derivative_input,
    hessian_program,
    linearize,
    rebuild_node,
    substitute_program,
    transpose_program,
)
from .dynamic_remat import rematerialize_long_lived_dynamic_steps

__all__ = [
    "GENERATION_VERSION",
    "JVPProgram",
    "VJPProgram",
    "derivative_input",
    "hessian_program",
    "linearize",
    "rebuild_node",
    "rematerialize_long_lived_dynamic_steps",
    "substitute_program",
    "transpose_program",
]
