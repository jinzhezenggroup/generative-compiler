"""Multi-axis separable 1D Hankel contraction lowering in pure TensorIR.

Evaluates additive-index separable contractions of arbitrary dimension ``d >= 2``

    S[...] = sum_{i_0=0}^{L_0-1} ... sum_{i_{d-1}=0}^{L_{d-1}-1}
                 P_0[..., i_0] * ... * P_{d-1}[..., i_{d-1}]
                 * K[..., i_0 + ... + i_{d-1}]

(such as McMurchie-Davidson Cartesian Coulomb/Boys contractions
``sum_{t,u,v} p_x[t] p_y[u] p_z[v] boys[t + u + v]``, separable polynomial
moments, and multi-axis Hankel transforms) by factoring the ``O(prod(L_a))``
nested sum into ``d - 1`` sequential 1D Hankel contractions of total complexity
``O(sum_{a} L_a * R_a)`` where ``R_a = 1 + sum_{b < a} (L_b - 1)``.

Because the factored graph uses only standard TensorIR primitives
(``gather``, ``reshape``, ``einsum``), reverse-mode automatic differentiation
(``transpose_program``) automatically synthesizes the exact ``O(L^2)`` adjoint
contractions for every axis without ever materializing an ``O(L^d)`` tensor.
"""

from __future__ import annotations

from math import prod

from ..ir.ir import Node, einsum, gather, input_tensor, reshape
from ..ir.program import Program
from ..ir.types import Index, IndexSpace, TensorSpec, checked_size


def naive_hankel_flops(extents: tuple[int, ...]) -> int:
    """Multiply-add work of an unfactored ``O(prod(L_a))`` nested loop."""
    if len(extents) < 2:
        raise ValueError("Hankel contraction requires at least 2 axes")
    for extent in extents:
        checked_size(extent, "axis extent")
        if extent <= 0:
            raise ValueError(f"axis extent must be positive, got {extent!r}")
    return len(extents) * prod(extents)


def separable_hankel_flops(extents: tuple[int, ...]) -> int:
    """Multiply-add work of sequential 1D Hankel contraction (exact ``O(L^2)``)."""
    if len(extents) < 2:
        raise ValueError("Hankel contraction requires at least 2 axes")
    for extent in extents:
        checked_size(extent, "axis extent")
        if extent <= 0:
            raise ValueError(f"axis extent must be positive, got {extent!r}")
    # Contract from the last axis backwards: stage a produces vector of length
    # remaining_sum = 1 + sum_{j < a} (L_j - 1), each entry summing over L_a.
    total = 0
    for axis in range(len(extents) - 1, 0, -1):
        out_len = 1 + sum(extents[j] - 1 for j in range(axis))
        total += out_len * extents[axis]
    # Final 1D dot product with axis 0 of length extents[0].
    total += extents[0]
    return total


def separable_hankel_contraction_node(
    axis_factors: tuple[Node, ...],
    kernel: Node,
) -> Node:
    """Factor a ``d``-axis separable Hankel contraction into sequential 1D stages.

    Parameters
    ----------
    axis_factors:
        Tuple of ``d >= 2`` TensorIR nodes, each of shape ``(*batch, L_a)``
        sharing identical leading batch axes.
    kernel:
        1D-trailing Hankel kernel node of shape ``(*batch, M)`` with
        ``M >= 1 + sum(L_a - 1)``.
    """
    if len(axis_factors) < 2:
        raise ValueError("separable Hankel contraction requires at least 2 axes")
    batch_shape = kernel.spec.shape[:-1]
    batch_rank = len(batch_shape)
    batch_indices = kernel.spec.indices[:-1]
    extents = tuple(factor.spec.shape[-1] for factor in axis_factors)
    for axis, factor in enumerate(axis_factors):
        if factor.spec.shape[:-1] != batch_shape:
            raise ValueError(
                f"axis {axis} factor batch shape {factor.spec.shape[:-1]} "
                f"does not match kernel batch shape {batch_shape}"
            )
        if factor.spec.shape[-1] <= 0:
            raise ValueError(f"axis {axis} extent must be positive")
    min_kernel_len = 1 + sum(ext - 1 for ext in extents)
    if kernel.spec.shape[-1] < min_kernel_len:
        raise ValueError(
            f"Hankel kernel trailing length {kernel.spec.shape[-1]} is smaller "
            f"than required {min_kernel_len} for extents {extents}"
        )

    # Batch labels for einsum (support up to 10 batch axes cleanly).
    if batch_rank > 10:
        raise ValueError("separable Hankel contraction supports at most 10 batch axes")
    batch_labels = "".join(chr(ord("a") + i) for i in range(batch_rank))

    current = kernel
    # Sequentially fold axes d-1, d-2, ..., 1 into the Hankel kernel.
    for axis in range(len(extents) - 1, 0, -1):
        length = extents[axis]
        out_len = 1 + sum(extents[j] - 1 for j in range(axis))
        # Build flat Hankel index table: positions[k * length + n] = k + n.
        positions = tuple(k + n for k in range(out_len) for n in range(length))
        gathered = gather(current, batch_rank, positions)
        k_idx = Index(
            f"hk_{axis}", IndexSpace(f"hankel_k_{axis}_{out_len}", "matrix", out_len)
        )
        n_idx = axis_factors[axis].spec.indices[-1]
        hankel_2d = reshape(gathered, (*batch_indices, k_idx, n_idx))
        # Contract along the axis factor: (*batch, out_len, length) x (*batch, length) -> (*batch, out_len).
        current = einsum(
            f"{batch_labels}kn,{batch_labels}n->{batch_labels}k",
            hankel_2d,
            axis_factors[axis],
        )

    # Final 1D inner product with axis 0 (current now has trailing extent extents[0]).
    # Align trailing axis index domain via reshape if needed.
    current_aligned = reshape(current, axis_factors[0].spec.indices)
    return einsum(
        f"{batch_labels}n,{batch_labels}n->{batch_labels}",
        axis_factors[0],
        current_aligned,
    )


def build_separable_hankel_contraction_program(
    extents: tuple[int, ...],
    *,
    batch_shape: tuple[int, ...] = (),
    dtype: str = "float64",
) -> Program:
    """Build a pure-TensorIR factored 1D Hankel contraction :class:`Program`.

    Inputs:
    - ``p_0, ..., p_{d-1}``: shapes ``(*batch_shape, extents[a])``
    - ``kernel``: shape ``(*batch_shape, 1 + sum(L_a - 1))``
    Output:
    - ``out``: shape ``batch_shape`` (scalar when ``batch_shape == ()``).
    """
    if len(extents) < 2:
        raise ValueError("Hankel contraction requires at least 2 axes")
    for extent in extents:
        checked_size(extent, "axis extent")
        if extent <= 0:
            raise ValueError(f"axis extent must be positive, got {extent!r}")
    for b in batch_shape:
        checked_size(b, "batch extent")
        if b <= 0:
            raise ValueError(f"batch extent must be positive, got {b!r}")
    if dtype not in ("float32", "float64"):
        raise ValueError(f"expected float32 or float64, got {dtype!r}")

    batch_indices = tuple(
        Index(f"b{i}", IndexSpace(f"hankel_b{i}_{b}", "matrix", b))
        for i, b in enumerate(batch_shape)
    )
    factors = tuple(
        input_tensor(
            f"p_{axis}",
            TensorSpec(
                (
                    *batch_indices,
                    Index(
                        f"n{axis}",
                        IndexSpace(f"hankel_n{axis}_{ext}", "matrix", ext),
                    ),
                ),
                dtype=dtype,
                role="input",
                differentiable=True,
            ),
        )
        for axis, ext in enumerate(extents)
    )
    k_len = 1 + sum(ext - 1 for ext in extents)
    kernel = input_tensor(
        "kernel",
        TensorSpec(
            (
                *batch_indices,
                Index("m", IndexSpace(f"hankel_m_{k_len}", "matrix", k_len)),
            ),
            dtype=dtype,
            role="input",
            differentiable=True,
        ),
    )
    out = separable_hankel_contraction_node(factors, kernel)
    return Program({"out": out})
