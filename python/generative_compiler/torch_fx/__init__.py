"""PyTorch Core ATen FX frontend & ``torch.compile`` backend for Generative Compiler.

Lowers unmodified PyTorch ``nn.Module`` / functional models (including DeePMD-kit
``se_e2_a`` and ``DPA4`` / ``SeZMModel``) via ``make_fx(functionalize(...),
core_aten_decompositions())`` directly into symbolic dynamic-shape TensorIR, and
provides composable higher-order AD helpers for:

- Order 1: Conservative forces ``F = -dE/dR`` via ``transpose_program``
- Order 2: Exact Hessian-Vector Product ``H @ v`` via ``linearize(transpose_program)``
- Order 3: Joint ``E + F`` and ``E + F + H`` training parameter gradients
  ``dL(E, F, H @ v)/d(theta)`` with ``O(1)`` arena VRAM across Hessian columns.
"""

from __future__ import annotations

from .backend import (
    CoreAtenFxLowerer,
    build_ef_training_program,
    build_efh_training_program,
    build_energy_force_program,
    build_hvp_program,
    enable_differentiable_inputs,
    lower_fx_to_tensor_ir,
    make_torch_compile_backend,
    torch_compile_backend,
)
from .mlip_export import (
    trace_torch_edge_mlip,
    unscript_e3nn_module,
)

__all__ = [
    "CoreAtenFxLowerer",
    "build_ef_training_program",
    "build_efh_training_program",
    "build_energy_force_program",
    "build_hvp_program",
    "enable_differentiable_inputs",
    "lower_fx_to_tensor_ir",
    "make_torch_compile_backend",
    "torch_compile_backend",
    "trace_torch_edge_mlip",
    "unscript_e3nn_module",
]
