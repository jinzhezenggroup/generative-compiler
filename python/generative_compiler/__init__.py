"""Generative Compiler: domain-agnostic TensorIR, composable automatic
differentiation, Array API 2025.12, PyTorch FX (`torch.compile`), JAX Jaxpr,
and dynamic CUDA/CPU/WASM/WebGPU AOT compiler powering GenerativeQC and
GenerativeMD.

Importing this package never loads a native library or probes a GPU.
"""

from __future__ import annotations

import typing

__version__ = "0.1.7"


def accelerate(
    fn: typing.Callable[..., typing.Any] | None = None,
    *,
    box: typing.Any = None,
    backend: typing.Literal["auto", "cuda", "cpu"] = "auto",
    rcut: float | None = None,
    cuda_arch: str = "auto",
) -> typing.Any:
    """Zero-code-change accelerator/decorator for JAX / JAX-MD and PyTorch potentials.

    Importing ``generative_compiler`` never loads native libraries or probes a
    GPU; compilation happens lazily on first invocation of the wrapped callable.
    """
    from .mlip.framework_accel import accelerate as _accelerate

    return _accelerate(
        fn,
        box=box,
        backend=backend,
        rcut=rcut,
        cuda_arch=cuda_arch,
    )


__all__ = [
    "__version__",
    "accelerate",
    "array_api",
    "common",
    "jax_jaxpr",
    "mlip",
    "rules",
    "tensor",
    "torch_fx",
]
