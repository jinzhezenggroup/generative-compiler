"""PyTorch Core ATen FX frontend & ``torch.compile`` backend for Generative Compiler.

Lowers unmodified PyTorch ``nn.Module`` / functional models via
``make_fx(functionalize(...), core_aten_decompositions())`` directly into
symbolic dynamic-shape TensorIR, and provides AD helpers for conservative
forces ``F = -dE/dR`` and derivative program construction.
"""

from __future__ import annotations

import importlib
import typing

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
from .hybrid import (
    ClusterReport,
    HybridCompiledGraph,
    HybridCompileSummary,
    compile_fx_hybrid,
    has_external_ops,
)

if typing.TYPE_CHECKING:
    from .mlip_export import (
        trace_torch_edge_mlip,
        unscript_e3nn_module,
    )

_LAZY_COMPAT_EXPORTS = frozenset({"trace_torch_edge_mlip", "unscript_e3nn_module"})


def __getattr__(name: str) -> typing.Any:
    if name in _LAZY_COMPAT_EXPORTS:
        mod = importlib.import_module("generative_compiler.torch_fx.mlip_export")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ClusterReport",
    "CoreAtenFxLowerer",
    "HybridCompileSummary",
    "HybridCompiledGraph",
    "accumulate_directional_training_gradients",
    "build_batched_directional_training_program",
    "build_ef_training_program",
    "build_efh_training_program",
    "build_energy_force_program",
    "build_hvp_program",
    "compile_fx_hybrid",
    "enable_differentiable_inputs",
    "get_last_torch_compile_execution",
    "has_external_ops",
    "lower_fx_to_tensor_ir",
    "make_torch_compile_backend",
    "torch_compile_backend",
    "trace_torch_edge_mlip",
    "unscript_e3nn_module",
]
