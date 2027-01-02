"""Conservative binary-einsum contracts for typed cuBLAS lowering.

This module describes matrix coordinates, not allocation or execution. A
contraction requiring a one-sided reduction, repeated input labels, or more
than two operands keeps the general TensorIR kernel. No shape-based orbital
or spin symmetry is inferred when grouping labels into matrix dimensions.
"""

from __future__ import annotations

import typing

from ...ir._gemm_contract import (
    GemmContract,
    fp64_coefficient,
    gemm_contract,
)
from ...tensor.gemm_lowering import match_direct_gemm

__all__ = [
    "SPLITK_CUBLAS_WORKSPACE_THRESHOLD",
    "SPLITK_DEFAULT_MAX_SPLITS",
    "SPLITK_DEFAULT_MIN_CHUNK",
    "SPLITK_MAX_OUTPUT_ELEMENTS",
    "SPLITK_MIN_K_OVER_MN_RATIO",
    "GemmContract",
    "direct_gemm_kind",
    "fp64_coefficient",
    "gemm_contract",
    "select_splitk_splits",
]


def direct_gemm_kind(g: GemmContract, layouts: typing.Any) -> str | None:
    """Recognize dense grouped matrices from physical rather than logical order.

    None denotes a virtual operand without a directly addressable buffer. Such
    operands deliberately keep generated packing until affine alias lowering is
    separately qualified. Singleton axes impose no addressing constraint.

    Any consistent intra-group label permutation across ``(batch, m, n, k)``
    flattens identically into dense contiguous matrix dimensions: ``batch``,
    ``m``, and ``n`` must match the output's physical group order, and ``k``
    must match between operands A and B.

    In addition to the canonical ``(batch, m, n)`` output order (``direct-NN``
    through ``direct-TT``), accept the swapped ``(batch, n, m)`` output order
    produced by reverse-mode contraction VJPs such as ``einsum("ngc,ngd->ndc",
    dY, A)``. Scalar multiplication is commutative and the reduction over
    ``k`` is unchanged, so evaluating ``op(B) op(A)`` directly avoids falling
    back to tiled host-loop packing.
    """
    if any(layout is None for layout in layouts) or min(g.batch, g.m, g.n, g.k) == 0:
        return None
    if max(g.batch, g.m, g.n, g.k) > 2**31 - 1:
        return None
    physical = tuple(
        tuple(labels[axis] for axis in layout.order)
        for labels, layout in zip(
            (g.a_labels, g.b_labels, g.output_labels), layouts, strict=True
        )
    )
    matched = match_direct_gemm(
        g,
        a_labels=physical[0],
        b_labels=physical[1],
        output_labels=physical[2],
        ignore_singletons=True,
        allow_swap=True,
    )
    return None if matched is None else matched.kind


SPLITK_DEFAULT_MAX_SPLITS = 64
SPLITK_DEFAULT_MIN_CHUNK = 4096
SPLITK_MAX_OUTPUT_ELEMENTS = 16384
SPLITK_MIN_K_OVER_MN_RATIO = 16
# On CUDA 12.9+ / sm_120, cuBLAS enables its own hardware-tuned internal split-K
# once the handle workspace is >= 256 KiB (e.g. 17.3 ms vs 5,692 ms at 0 B for
# 36x36x3.5M FP64). Compiler-emitted batched split-K is therefore profitable
# only when cuBLAS lacks sufficient workspace (< 256 KiB) to run internal split-K.
SPLITK_CUBLAS_WORKSPACE_THRESHOLD = 256 * 1024


def select_splitk_splits(
    m: int,
    n: int,
    k: int,
    *,
    batch: int = 1,
    max_splits: int = SPLITK_DEFAULT_MAX_SPLITS,
    min_chunk: int = SPLITK_DEFAULT_MIN_CHUNK,
    max_output_elements: int = SPLITK_MAX_OUTPUT_ELEMENTS,
    min_k_ratio: int = SPLITK_MIN_K_OVER_MN_RATIO,
) -> int:
    """Choose a deterministic split-K partition count for tall-skinny direct GEMMs.

    Returns ``1`` (ordinary single GEMM) whenever the output matrix is already
    large enough to occupy GPU SMs, the contraction is batched, or ``k`` is not
    strongly reduction-dominated. When eligible, returns ``S in [2, max_splits]``
    bounded by ``k // min_chunk`` so each strided-batched split does substantial
    work without creating excessive reduction overhead.
    """
    if batch != 1 or m <= 0 or n <= 0 or k <= 0 or max_splits < 2 or min_chunk <= 0:
        return 1
    if m * n > max_output_elements:
        return 1
    if k < 2 * min_chunk or k < min_k_ratio * max(m, n):
        return 1
    splits = min(max_splits, k // min_chunk)
    return splits if splits >= 2 else 1
