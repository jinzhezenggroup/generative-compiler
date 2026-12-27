"""Generative Compiler: domain-agnostic TensorIR, composable higher-order AD,
Array API 2025.12, PyTorch FX (`torch.compile`), JAX Jaxpr, and dynamic
CUDA/CPU/WASM/WebGPU AOT compiler powering GenerativeQC, GenerativeMD, and
DeePMD-kit.

Importing this package never loads a native library or probes a GPU.
"""

from __future__ import annotations

__version__ = "0.1.4"

__all__ = [
    "__version__",
    "array_api",
    "common",
    "jax_jaxpr",
    "mlip",
    "rules",
    "tensor",
    "torch_fx",
]
