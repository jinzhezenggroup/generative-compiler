"""Generative Compiler: domain-agnostic TensorIR, composable higher-order AD,
Array API 2024.12, PyTorch FX (`torch.compile`), and dynamic CUDA/CPU/WASM/WebGPU
AOT compiler powering GenerativeQC, GenerativeMD, and DeePMD-kit.

Importing this package never loads a native library or probes a GPU.
"""

from __future__ import annotations

__version__ = "0.1.1"

__all__ = [
    "__version__",
    "array_api",
    "common",
    "mlip",
    "rules",
    "tensor",
    "torch_fx",
]
