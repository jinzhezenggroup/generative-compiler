"""PyTorch Core ATen FX frontend & ``torch.compile`` backend for Generative Compiler.

Lowers unmodified PyTorch ``nn.Module`` / functional models via
``make_fx(functionalize(...), core_aten_decompositions())`` directly into
symbolic dynamic-shape TensorIR, and provides AD helpers for conservative
forces ``F = -dE/dR`` and derivative program construction.
"""

from __future__ import annotations

from .backend import (
    CoreAtenFxLowerer,
    accumulate_directional_training_gradients,
    build_batched_directional_training_program,
    build_ef_training_program,
    build_efh_training_program,
    build_energy_force_program,
    build_hvp_program,
    enable_differentiable_inputs,
    get_last_torch_compile_execution,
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
    "accumulate_directional_training_gradients",
    "build_batched_directional_training_program",
    "build_ef_training_program",
    "build_efh_training_program",
    "build_energy_force_program",
    "build_hvp_program",
    "enable_differentiable_inputs",
    "get_last_torch_compile_execution",
    "lower_fx_to_tensor_ir",
    "make_torch_compile_backend",
    "torch_compile_backend",
    "trace_torch_edge_mlip",
    "unscript_e3nn_module",
]
