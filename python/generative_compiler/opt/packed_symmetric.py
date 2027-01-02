"""First-class packed lower-triangular symmetric TensorIR views and lowering.

Compresses symmetric trailing matrix axes ``(*batch, n, n)`` into packed
lower-triangular storage ``(*batch, n * (n + 1) // 2)`` using row-major pair
index ``p = i * (i + 1) // 2 + j`` (``0 <= j <= i < n``), halving memory
footprint and contraction bandwidth while preserving exact dense Frobenius
inner products and exact forward/reverse automatic differentiation.

Because off-diagonal entries appear twice in the dense matrix and once in
packed storage, exact Frobenius contractions use the integer multiplicity
metric ``w[p] = 1 if i == j else 2``:

    sum_{i, j} A[..., i, j] * B[..., i, j]
      == sum_{p} A_packed[..., p] * (w[p] * B_packed[..., p])

avoiding any ``sqrt(2)`` rounding error.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

from ..ir.ir import (
    Node,
    add,
    broadcast,
    constant,
    einsum,
    gather,
    input_tensor,
    multiply,
    reshape,
)
from ..ir.program import Program
from ..ir.types import Index, IndexSpace, TensorSpec, checked_size


def packed_symmetric_size(n: int) -> int:
    """Return ``n * (n + 1) // 2`` for a square symmetric matrix of order ``n``."""
    checked_size(n, "symmetric matrix order")
    return n * (n + 1) // 2


def lower_triangle_pair_index(row: int, col: int) -> int:
    """Map symmetric matrix coordinates ``(row, col)`` to lower-triangle index."""
    if row < col:
        row, col = col, row
    return row * (row + 1) // 2 + col


def lower_triangle_gather_tables(
    n: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return exact flat index tables for order-``n`` lower-triangular packing.

    Returns ``(lower_flat, upper_flat, dense_to_packed, weights)``:
    - ``lower_flat[p] = i * n + j`` for ``0 <= j <= i < n`` (length ``P``).
    - ``upper_flat[p] = j * n + i`` for ``0 <= j <= i < n`` (length ``P``).
    - ``dense_to_packed[i * n + j] = lower_triangle_pair_index(i, j)`` (length ``n*n``).
    - ``weights[p] = 1 if i == j else 2`` (length ``P``).
    """
    checked_size(n, "symmetric matrix order")
    lower_flat: list[int] = []
    upper_flat: list[int] = []
    weights: list[int] = []
    for i in range(n):
        for j in range(i + 1):
            lower_flat.append(i * n + j)
            upper_flat.append(j * n + i)
            weights.append(1 if i == j else 2)
    dense_to_packed = [
        lower_triangle_pair_index(i, j) for i in range(n) for j in range(n)
    ]
    return (
        tuple(lower_flat),
        tuple(upper_flat),
        tuple(dense_to_packed),
        tuple(weights),
    )


@dataclass(frozen=True)
class PackedSymmetricSpec:
    """Declarative storage view for a trailing symmetric ``(n, n)`` matrix pair."""

    order: int
    batch_shape: tuple[int, ...] = ()
    dtype: str = "float64"

    def __post_init__(self) -> None:
        checked_size(self.order, "symmetric matrix order")
        if self.order <= 0:
            raise ValueError(
                f"symmetric matrix order must be positive, got {self.order!r}"
            )
        for extent in self.batch_shape:
            checked_size(extent, "batch extent")
            if extent <= 0:
                raise ValueError(f"batch extent must be positive, got {extent!r}")
        if self.dtype not in ("float32", "float64"):
            raise ValueError(
                f"PackedSymmetricSpec requires float32 or float64, got {self.dtype!r}"
            )

    @property
    def packed_extent(self) -> int:
        return packed_symmetric_size(self.order)

    @property
    def dense_shape(self) -> tuple[int, ...]:
        return (*self.batch_shape, self.order, self.order)

    @property
    def packed_shape(self) -> tuple[int, ...]:
        return (*self.batch_shape, self.packed_extent)

    @property
    def compression_ratio(self) -> float:
        return (self.order * self.order) / self.packed_extent


def _batch_indices(batch_shape: tuple[int, ...], prefix: str) -> tuple[Index, ...]:
    return tuple(
        Index(
            f"b{ax}",
            IndexSpace(f"{prefix}_b{ax}_{extent}", "matrix", extent),
        )
        for ax, extent in enumerate(batch_shape)
    )


def pack_symmetric_node(
    dense: Node,
    *,
    weight_off_diagonal: bool = False,
    symmetrize: bool = False,
) -> Node:
    """Lower a trailing ``(*batch, n, n)`` TensorIR node into packed lower-triangle form.

    - ``symmetrize=False, weight_off_diagonal=False``: gathers ``dense[..., i, j]``.
    - ``symmetrize=False, weight_off_diagonal=True``: multiplies off-diagonals by ``2``.
    - ``symmetrize=True, weight_off_diagonal=False``: averages ``0.5 * (A[i,j] + A[j,i])``.
    - ``symmetrize=True, weight_off_diagonal=True``: sums ``A[i,j] + A[j,i]`` on off-diagonals
      and keeps ``A[i,i]`` on the diagonal (exact adjoint of unpack, zero rounding).
    """
    shape = dense.spec.shape
    if len(shape) < 2 or shape[-1] != shape[-2] or shape[-1] <= 0:
        raise ValueError(
            f"pack_symmetric_node requires trailing square axes (..., n, n), got {shape}"
        )
    n = shape[-1]
    dtype = dense.spec.dtype
    lower_flat, upper_flat, _, weights = lower_triangle_gather_tables(n)

    batch_indices = dense.spec.indices[:-2]
    flat_n2_idx = Index("sq", IndexSpace(f"sym_sq_{n * n}", "matrix", n * n))
    flat_dense = reshape(dense, (*batch_indices, flat_n2_idx))
    axis = len(batch_indices)

    lower = gather(flat_dense, axis, lower_flat)
    packed_idx = lower.spec.indices[axis]
    if symmetrize:
        upper = reshape(gather(flat_dense, axis, upper_flat), lower.spec.indices)
        if weight_off_diagonal:
            # Diagonal: 0.5*(A[i,i]+A[i,i]) = A[i,i]; off-diag: A[i,j]+A[j,i].
            half_sum = add(lower, upper, coefficients=("1/2", "1/2"))
            w_const = constant(
                weights, TensorSpec((packed_idx,), dtype=dtype, role="constant")
            )
            w_bcast = (
                broadcast(w_const, (*batch_indices, packed_idx), (axis,))
                if batch_indices
                else w_const
            )
            return multiply(half_sum, w_bcast)
        return add(lower, upper, coefficients=("1/2", "1/2"))

    if weight_off_diagonal:
        w_const = constant(
            weights, TensorSpec((packed_idx,), dtype=dtype, role="constant")
        )
        w_bcast = (
            broadcast(w_const, (*batch_indices, packed_idx), (axis,))
            if batch_indices
            else w_const
        )
        return multiply(lower, w_bcast)
    return lower


def unpack_symmetric_node(packed: Node, order: int) -> Node:
    """Expand a trailing ``(*batch, n*(n+1)//2)`` packed node to ``(*batch, n, n)``."""
    shape = packed.spec.shape
    expected_p = packed_symmetric_size(order)
    if len(shape) < 1 or shape[-1] != expected_p:
        raise ValueError(
            f"unpack_symmetric_node expects trailing packed axis {expected_p} for order {order}, "
            f"got {shape}"
        )
    _, _, dense_to_packed, _ = lower_triangle_gather_tables(order)
    batch_indices = packed.spec.indices[:-1]
    axis = len(batch_indices)
    r_idx = Index("i", IndexSpace(f"sym_n_{order}", "matrix", order))
    c_idx = Index("j", IndexSpace(f"sym_n_{order}", "matrix", order))
    expanded_flat = gather(packed, axis, dense_to_packed)
    return reshape(expanded_flat, (*batch_indices, r_idx, c_idx))


def build_pack_symmetric_program(
    order: int,
    *,
    batch_shape: tuple[int, ...] = (),
    weight_off_diagonal: bool = False,
    symmetrize: bool = False,
    dtype: str = "float64",
) -> Program:
    """Build a pure-TensorIR program packing ``(*batch, n, n) -> (*batch, P)``."""
    spec = PackedSymmetricSpec(order=order, batch_shape=batch_shape, dtype=dtype)
    b_idx = _batch_indices(spec.batch_shape, "pack")
    r_idx = Index("i", IndexSpace(f"sym_n_{order}", "matrix", order))
    c_idx = Index("j", IndexSpace(f"sym_n_{order}", "matrix", order))
    dense_in = input_tensor(
        "dense",
        TensorSpec(
            (*b_idx, r_idx, c_idx), dtype=dtype, role="input", differentiable=True
        ),
    )
    packed = pack_symmetric_node(
        dense_in,
        weight_off_diagonal=weight_off_diagonal,
        symmetrize=symmetrize,
    )
    return Program({"packed": packed})


def build_unpack_symmetric_program(
    order: int,
    *,
    batch_shape: tuple[int, ...] = (),
    dtype: str = "float64",
) -> Program:
    """Build a pure-TensorIR program unpacking ``(*batch, P) -> (*batch, n, n)``."""
    spec = PackedSymmetricSpec(order=order, batch_shape=batch_shape, dtype=dtype)
    b_idx = _batch_indices(spec.batch_shape, "unpack")
    p_idx = Index(
        "p", IndexSpace(f"sym_p_{spec.packed_extent}", "matrix", spec.packed_extent)
    )
    packed_in = input_tensor(
        "packed",
        TensorSpec((*b_idx, p_idx), dtype=dtype, role="input", differentiable=True),
    )
    return Program({"dense": unpack_symmetric_node(packed_in, order)})


def build_packed_symmetric_contraction_program(
    order: int,
    left_channels: int,
    right_channels: int,
    *,
    batch_size: int = 1,
    dtype: str = "float64",
) -> Program:
    """Contract two packed symmetric tensors via one exact multiplicity-weighted GEMM.

    Inputs:
    - ``left``: ``(left_channels, batch_size, P)``
    - ``right``: ``(right_channels, batch_size, P)``
    Output:
    - ``out``: ``(left_channels, right_channels)`` equal to
      ``sum_{b, i, j} left_dense[a, b, i, j] * right_dense[c, b, i, j]``
      at half the storage and half the FLOPs of dense contraction.
    """
    spec = PackedSymmetricSpec(order=order, batch_shape=(batch_size,), dtype=dtype)
    for label, val in (
        ("left_channels", left_channels),
        ("right_channels", right_channels),
    ):
        checked_size(val, label)
        if val <= 0:
            raise ValueError(f"{label} must be positive, got {val!r}")
    p_size = spec.packed_extent
    _, _, _, weights = lower_triangle_gather_tables(order)

    a_idx = Index("a", IndexSpace(f"sym_left_{left_channels}", "matrix", left_channels))
    c_idx = Index(
        "c", IndexSpace(f"sym_right_{right_channels}", "matrix", right_channels)
    )
    b_idx = Index("b", IndexSpace(f"sym_batch_{batch_size}", "matrix", batch_size))
    p_idx = Index("p", IndexSpace(f"sym_p_{p_size}", "matrix", p_size))
    k_flat = Index(
        "k", IndexSpace(f"sym_bp_{batch_size * p_size}", "matrix", batch_size * p_size)
    )

    left_in = input_tensor(
        "left",
        TensorSpec(
            (a_idx, b_idx, p_idx), dtype=dtype, role="input", differentiable=True
        ),
    )
    right_in = input_tensor(
        "right",
        TensorSpec(
            (c_idx, b_idx, p_idx), dtype=dtype, role="input", differentiable=True
        ),
    )
    w_const = constant(weights, TensorSpec((p_idx,), dtype=dtype, role="constant"))
    w_bcast = broadcast(w_const, (c_idx, b_idx, p_idx), (2,))
    weighted_right = multiply(right_in, w_bcast)

    # Flatten (batch_size, P) into a single contiguous reduction axis K so
    # CUDA/CPU lowerers emit a single direct GEMM (and Split-K when K >> a, c).
    left_2d = reshape(left_in, (a_idx, k_flat))
    right_2d = reshape(weighted_right, (c_idx, k_flat))
    out = einsum("ak,ck->ac", left_2d, right_2d)
    return Program({"out": out})


def emit_packed_symmetric_cuda_helpers() -> str:
    """Emit canonical C++17/CUDA lower-triangular symmetric pack/unpack helpers."""
    return r"""#pragma once
#include <cmath>
#include <cstddef>

namespace generativeqc_tensor {

#if defined(__CUDACC__)
#define GQC_PACKED_HD __host__ __device__ __forceinline__
#else
#define GQC_PACKED_HD inline
#endif

/** Map (row, col) of a symmetric matrix to lower-triangular packed index. */
GQC_PACKED_HD std::size_t pack_lower_triangle_index(std::size_t row, std::size_t col) noexcept {
  const std::size_t hi = row >= col ? row : col;
  const std::size_t lo = row >= col ? col : row;
  return (hi * (hi + 1)) / 2 + lo;
}

/** Invert lower-triangular packed index into exact (row, col) with row >= col. */
GQC_PACKED_HD void unpack_lower_triangle_index(std::size_t pair, std::size_t& row,
                                               std::size_t& col) noexcept {
  row = static_cast<std::size_t>((std::sqrt(8.0 * static_cast<double>(pair) + 1.0) - 1.0) * 0.5);
  while (((row + 1) * (row + 2)) / 2 <= pair) ++row;
  while ((row * (row + 1)) / 2 > pair) --row;
  col = pair - (row * (row + 1)) / 2;
}

/** Exact Frobenius multiplicity weight (1 on diagonal, 2 off-diagonal). */
GQC_PACKED_HD double lower_triangle_weight(std::size_t row, std::size_t col) noexcept {
  return row == col ? 1.0 : 2.0;
}

#if defined(__CUDACC__)
/** Pack batched symmetric matrices [batches, n, n] into [batches, n*(n+1)/2]. */
template <class Scalar>
__global__ void pack_symmetric_lower_kernel(const Scalar* __restrict__ dense,
                                            Scalar* __restrict__ packed, std::size_t batches,
                                            std::size_t order, bool symmetrize,
                                            bool weight_off_diagonal) {
  const std::size_t pairs = (order * (order + 1)) / 2;
  const std::size_t total = batches * pairs;
  const std::size_t stride_dense = order * order;
  for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const std::size_t batch = idx / pairs;
    const std::size_t pair = idx % pairs;
    std::size_t row = 0, col = 0;
    unpack_lower_triangle_index(pair, row, col);
    const Scalar* src = dense + batch * stride_dense;
    Scalar value = src[row * order + col];
    if (symmetrize && row != col) {
      value = Scalar(0.5) * (value + src[col * order + row]);
    }
    if (weight_off_diagonal && row != col) {
      value *= Scalar(2);
    }
    packed[idx] = value;
  }
}

/** Unpack batched lower-triangular storage [batches, n*(n+1)/2] to [batches, n, n]. */
template <class Scalar>
__global__ void unpack_symmetric_lower_kernel(const Scalar* __restrict__ packed,
                                              Scalar* __restrict__ dense, std::size_t batches,
                                              std::size_t order) {
  const std::size_t pairs = (order * (order + 1)) / 2;
  const std::size_t stride_dense = order * order;
  const std::size_t total = batches * stride_dense;
  for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const std::size_t batch = idx / stride_dense;
    const std::size_t rem = idx % stride_dense;
    const std::size_t row = rem / order;
    const std::size_t col = rem % order;
    dense[idx] = packed[batch * pairs + pack_lower_triangle_index(row, col)];
  }
}
#endif  // defined(__CUDACC__)

#undef GQC_PACKED_HD
}  // namespace generativeqc_tensor
"""


def packed_symmetric_bytes(spec: PackedSymmetricSpec) -> int:
    """Return exact packed storage bytes vs dense bytes for resource budgeting."""
    itemsize = 8 if spec.dtype == "float64" else 4
    return checked_size(prod(spec.packed_shape) * itemsize, "packed symmetric bytes")
