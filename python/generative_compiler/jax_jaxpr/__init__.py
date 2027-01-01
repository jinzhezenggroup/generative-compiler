"""JAX ``ClosedJaxpr`` -> TensorIR frontend for Generative Compiler.

Lowers unmodified JAX / Flax / Haiku / Equinox / GRACE / JAX-MD models via
``jax.make_jaxpr`` directly into symbolic dynamic-shape ``(N, E)`` TensorIR,
with exact symbolic reverse-mode AD for conservative forces ``-dE/dR`` and
virials, compiling to standalone zero-JAX CUDA / CPU / WASM / WebGPU bundles.
"""

from __future__ import annotations

import importlib
import typing

from .lower import JaxprLowerer, compile_jax_function, lower_jaxpr_to_tensor_ir

if typing.TYPE_CHECKING:
    from .mlip_export import trace_jax_edge_mlip


def __getattr__(name: str) -> typing.Any:
    if name == "trace_jax_edge_mlip":
        mod = importlib.import_module("generative_compiler.jax_jaxpr.mlip_export")
        val = mod.trace_jax_edge_mlip
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "JaxprLowerer",
    "compile_jax_function",
    "lower_jaxpr_to_tensor_ir",
    "trace_jax_edge_mlip",
]
