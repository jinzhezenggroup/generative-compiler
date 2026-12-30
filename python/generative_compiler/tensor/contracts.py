"""Structured typing contracts for dynamic multi-backend compilation.

Defines pure-stdlib ``TypedDict`` and type-alias contracts shared across the
CPU/WASM, CUDA, and WebGPU dynamic AOT emitters, manifests, and JIT loaders.
All manifest contracts remain 100% compatible with plain JSON ``dict`` objects
while giving static type checkers (Pyright / Mypy) accurate field validation.
"""

from __future__ import annotations

import typing

DynamicBackendName = typing.Literal["cuda", "cpu", "webgpu"]
WeightStorageDtype = typing.Literal["float32", "float16", "float64"]
GemmPrecisionMode = typing.Literal["fp32", "tf32", "fp16", "fp64"]


class SymbolicExtentSpec(typing.TypedDict, total=False):
    """Serialized symbolic axis expression: ``factor * sym`` (or static ``factor``)."""

    sym: str | None
    factor: int


class DynamicWeightEntry(typing.TypedDict, total=False):
    """Single weight tensor entry in ``weights.bin`` manifest metadata."""

    name: str
    dtype: str
    storage_dtype: str
    shape: list[int]
    offset_bytes: int
    blob_nbytes: int


class DynamicWeightsBinManifest(typing.TypedDict, total=False):
    """Binary layout and integrity digest for external ``weights.bin`` blobs."""

    nbytes: int
    sha256: str
    weights: list[DynamicWeightEntry]


class DynamicBufferManifest(typing.TypedDict, total=False):
    """Input/output tensor descriptor in a dynamic AOT manifest."""

    name: str
    dtype: str
    shape: list[int]
    sym_shape: list[typing.Any]
    nbytes: int


class DynamicProgramManifest(typing.TypedDict, total=False):
    """Structured contract for CPU/CUDA/WebGPU dynamic AOT bundle manifests."""

    backend: str
    schema_version: int
    prefix: str
    symbol_order: list[str]
    inputs: list[DynamicBufferManifest]
    outputs: list[DynamicBufferManifest]
    weights_bin: DynamicWeightsBinManifest
    uses_cusolver: bool
    edge_demat_fused: bool
    edge_demat_saved_e_slots: int
    edge_demat_saved_bytes_per_edge: int
    edge_gemm_csr_fused: bool
    edge_gemm_csr_rejection_reason: str | None
    edge_gemm_csr_cost: dict[str, typing.Any] | None


__all__ = [
    "DynamicBackendName",
    "DynamicBufferManifest",
    "DynamicProgramManifest",
    "DynamicWeightEntry",
    "DynamicWeightsBinManifest",
    "GemmPrecisionMode",
    "SymbolicExtentSpec",
    "WeightStorageDtype",
]
