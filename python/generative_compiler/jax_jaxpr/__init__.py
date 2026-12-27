"""JAX ``ClosedJaxpr`` -> TensorIR frontend for Generative Compiler.

Lowers unmodified JAX / Flax / Haiku / Equinox / GRACE / JAX-MD models via
``jax.make_jaxpr`` directly into symbolic dynamic-shape ``(N, E)`` TensorIR,
with exact symbolic reverse-mode AD for conservative forces ``-dE/dR`` and
virials, compiling to standalone zero-JAX CUDA / CPU / WASM / WebGPU bundles.
"""

from __future__ import annotations

from .lower import JaxprLowerer, compile_jax_function, lower_jaxpr_to_tensor_ir
from .mlip_export import trace_jax_edge_mlip

__all__ = [
    "JaxprLowerer",
    "compile_jax_function",
    "lower_jaxpr_to_tensor_ir",
    "trace_jax_edge_mlip",
]
