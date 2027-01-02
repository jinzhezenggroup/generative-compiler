"""Target-independent static index-table and C-stride helpers for TensorIR.

Owned by Layer 1 (``ir``) so symbolic shape propagation, CPU/WASM emitters,
WebGPU emitters, and CUDA planners share one authoritative table layout without
non-CUDA layers ever importing ``cuda_plan``.
"""

from __future__ import annotations

import typing
from math import prod

if typing.TYPE_CHECKING:
    from .ir import Node

_STATIC_INDEX_TABLE_OPS = frozenset(
    ("gather", "indexed_gather", "scatter_add", "segment_sum", "sampled_contract")
)


def strides(shape: typing.Any) -> tuple[int, ...]:
    """Element strides for the materialized logical C layout."""
    return tuple(int(prod(shape[i + 1 :])) for i in range(len(shape)))


def scatter_add_inverted_table(node: typing.Any) -> tuple[int, ...]:
    """Compile a scatter map into offsets+members while preserving source order."""
    if node.op != "scatter_add":
        raise ValueError("inverted scatter table requires scatter_add")
    axis = node.attrs["axis"]
    positions = tuple(node.attrs["positions"])
    target_extent = node.spec.shape[axis]
    if not positions:
        return ()
    buckets: list[list[int]] = [[] for _ in range(target_extent)]
    for source, target in enumerate(positions):
        buckets[target].append(source)
    offsets = [0]
    members: list[int] = []
    for bucket in buckets:
        members.extend(bucket)
        offsets.append(len(members))
    return tuple(offsets + members)


def index_table_length(node: typing.Any) -> int | None:
    """Count topology entries without materializing a host-side target map."""
    if node.op in ("gather", "indexed_gather"):
        return len(node.attrs["positions"])
    if node.op == "segment_sum":
        return len(node.attrs["offsets"])
    if node.op == "scatter_add":
        count = len(node.attrs["positions"])
        return node.spec.shape[node.attrs["axis"]] + 1 + count if count else 0
    if node.op == "sampled_contract":
        return 2 * len(node.attrs["row_indices"])
    return None


def index_table_values(node: typing.Any) -> tuple[int, ...]:
    """Return the exact static integer payload copied for one indexed primitive."""
    if node.op in ("gather", "indexed_gather"):
        return tuple(node.attrs["positions"])
    if node.op == "scatter_add":
        return scatter_add_inverted_table(node)
    if node.op == "segment_sum":
        return tuple(node.attrs["offsets"])
    if node.op == "sampled_contract":
        return tuple(node.attrs["row_indices"]) + tuple(node.attrs["col_indices"])
    raise ValueError(f"primitive has no static index table: {node.op}")


def _index_table_values(node: Node) -> tuple[int, ...] | None:
    """Return static index-table values for indexed primitives, else ``None``."""
    if node.op not in _STATIC_INDEX_TABLE_OPS:
        return None
    return index_table_values(node)
