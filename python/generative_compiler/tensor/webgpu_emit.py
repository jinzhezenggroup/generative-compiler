"""Backwards-compatibility shim for :mod:`generative_compiler.backends.webgpu.webgpu_emit`.

The canonical implementation lives in :mod:`generative_compiler.backends.webgpu.webgpu_emit`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.webgpu_emit``
imports and downstream build-system source tracking."""

from __future__ import annotations

import typing

from ..backends.webgpu import webgpu_emit as _impl
from ..backends.webgpu.webgpu_emit import (
    WEBGPU_WGSL_MODULE_MARKER,
    WebGPUDeviceCapabilities,  # noqa: F401
    WebGpuDynamicBundle,
    emit_webgpu_dynamic_bundle,
    pack_webgpu_dynamic_bundle,
)

__all__ = [
    "WEBGPU_WGSL_MODULE_MARKER",
    "WebGpuDynamicBundle",
    "emit_webgpu_dynamic_bundle",
    "pack_webgpu_dynamic_bundle",
]


def __getattr__(name: str) -> typing.Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
