"""Generative Compiler: domain-agnostic TensorIR, composable automatic
differentiation, Array API 2025.12, PyTorch FX (`torch.compile`), JAX Jaxpr,
and dynamic CUDA/CPU/WASM/WebGPU AOT compiler powering GenerativeQC and
GenerativeMD.

Importing this package never loads a native library or probes a GPU.
"""

from __future__ import annotations

import typing

if typing.TYPE_CHECKING:
    from . import (
        array_api,
        common,
        jax_jaxpr,
        mlip,
        pt2_export,
        rules,
        tensor,
        tf_graphdef,
        torch_fx,
    )

__version__ = "0.1.8"

__all__ = [
    "__version__",
    "array_api",
    "common",
    "jax_jaxpr",
    "mlip",
    "pt2_export",
    "rules",
    "tensor",
    "tf_graphdef",
    "torch_fx",
]
