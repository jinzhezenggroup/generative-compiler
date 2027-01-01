"""Compressed exact Hessian training via structural support inference and graph coloring.

For local many-body models (MLIPs, graph neural networks, bonded/cutoff potentials),
the Cartesian Hessian :math:`H = \\nabla_R^2 E(R; \\theta)` is structurally sparse:
only coordinate pairs connected through shared nonlinear interactions can have a
nonzero mixed second derivative.

This module implements:

1. **Explicit validated support & conservative TensorIR support inference**:
   - :func:`validate_explicit_hessian_support` normalizes and validates caller-provided
     atom-level or coordinate-level support matrices, CSR structures, or edge lists.
   - :func:`infer_hessian_support` performs sound forward-mode second-order sparsity
     propagation ``(Dep, Hess)`` over a whitelisted TensorIR energy ``Program``:
     linear ops union dependencies without introducing cross terms, while nonlinear
     and bilinear ops couple every pair of atoms in their operand dependency sets
     (:math:`H(f(x)) = H(x) \\cup (D(x) \\times D(x))`,
     :math:`H(u v) = H(u) \\cup H(v) \\cup (D(u) \\times D(v)) \\cup (D(v) \\times D(u))`).
     Unsupported/opaque ops or dense couplings fall back conservatively to full support.

2. **Verified column-intersection graph coloring & topology-keyed caching**:
   - :func:`color_column_intersection_graph` colors the column-intersection conflict
     graph using deterministic Smallest-Last and DSATUR heuristics, picking the tighter
     coloring and explicitly verifying via :func:`verify_support_coloring` that every
     ``(row, color)`` slot contains at most one supported column.
   - :class:`HessianColoringCache` keys plans by ``Program.logical_hash`` plus a
     content digest of all live ``int64`` / ``bool`` control inputs (edge arrays,
     CSR offsets, masks), so changing even a single edge at fixed edge count
     invalidates the cache unless an explicitly validated superset covers it.

3. **Exact compressed squared-loss & parameter gradient recovery**:
   - :func:`pack_hessian_targets` masks the target tensor ``T`` by the verified
     structural support **before** projecting onto color directions
     (``Y_packed = (T * support_mask) @ S``), avoiding aliasing from out-of-support
     labels, and computes the exact out-of-support constant loss contribution
     :math:`\\tfrac{1}{2} w_H \\sum_{(r,c) \\notin \\mathcal{M}} T_{rc}^2`.
   - :func:`accumulate_compressed_hessian_training_gradients` reuses the block-batched
     directional training program from ``torch_fx`` (evaluating energy/forces once and
     masking padded tail slots) to recover exact total loss and all parameter gradients.
"""

from __future__ import annotations

import hashlib
import math
import time
import typing
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from .interpreter import _evaluate as _eval_ir_node
from .ir import (
    COMPARISONS,
    LOGICAL_OPS,
    Node,
)

if typing.TYPE_CHECKING:
    from .program import Program

# Sentinel marking a cell whose 2nd-order Hessian support covers every atom pair
# (i.e. full N x N). Using a dedicated sentinel avoids allocating dense N x N dicts
# once any intermediate becomes globally coupled.
_DENSE_HESS: typing.Final[object] = object()

_UNARY_NONLINEAR_OPS = frozenset(
    ("exp", "expm1", "log", "log1p", "sqrt", "sin", "cos", "tanh")
)
_NON_DIFF_OPS = frozenset(
    (
        "constant",
        "stop_gradient",
        "floor",
        "round",
        "prng_uniform",
        "prng_normal",
        *COMPARISONS,
        *LOGICAL_OPS,
    )
)


class _DenseFallback(Exception):
    """Internal control-flow signal when abstract inference must fall back to dense."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class HessianSupport:
    """Validated or inferred conservative structural support of a Hessian.

    Attributes
    ----------
    coord_shape
        Shape of the coordinate tensor (e.g. ``(n_atoms, 3)``).
    granularity
        ``"atom"`` if ``adjacency`` has shape ``(n_atoms, n_atoms)`` (lifted across
        all trailing coordinate axes such as ``(x, y, z)``), or ``"coord"`` if
        ``adjacency`` has shape ``(D, D)`` with ``D = prod(coord_shape)``.
    adjacency
        Read-only 2D boolean matrix encoding potentially nonzero entries.
        Symmetric by default; asymmetric matrices are only retained when
        explicitly constructed with ``symmetrize=False`` in
        :func:`validate_explicit_hessian_support`.
    eligible
        ``True`` when sparse support is sound and eligible for coloring; ``False``
        when conservative fallback to dense support was triggered.
    fallback_reason
        Diagnostic string explaining why ``eligible`` is ``False`` (or ``None``).
    source
        ``"explicit"`` for caller-supplied support, ``"inferred"`` for TensorIR
        abstract interpretation.
    topology_signature
        Canonical SHA-256 hex digest identifying the connectivity / support.
        Always populated (computed automatically from ``(coord_shape, granularity,
        adjacency)`` if omitted).
    """

    coord_shape: tuple[int, ...]
    granularity: typing.Literal["block", "atom", "coord"]
    adjacency: np.ndarray
    eligible: bool = True
    fallback_reason: str | None = None
    source: typing.Literal["explicit", "inferred"] = "inferred"
    topology_signature: str | None = None

    def __post_init__(self) -> None:
        c_shape = tuple(int(d) for d in self.coord_shape)
        if any(d < 0 for d in c_shape):
            raise ValueError(
                f"coord_shape dimensions must be non-negative, got {c_shape}"
            )
        if self.granularity not in ("block", "atom", "coord"):
            raise ValueError(
                f"granularity must be 'block', 'atom', or 'coord', got {self.granularity!r}"
            )
        adj = np.array(self.adjacency, dtype=np.bool_, copy=True)
        expected = (
            (c_shape[0] if c_shape else 1)
            if self.granularity in ("block", "atom")
            else (math.prod(c_shape) if c_shape else 1)
        )
        if adj.ndim != 2 or adj.shape != (expected, expected):
            raise ValueError(
                f"HessianSupport adjacency must have shape {(expected, expected)} "
                f"for coord_shape={c_shape} and granularity={self.granularity!r}, "
                f"got {adj.shape}"
            )
        adj.flags.writeable = False
        object.__setattr__(self, "adjacency", adj)
        object.__setattr__(self, "coord_shape", c_shape)
        if self.topology_signature is None:
            sig = _explicit_support_signature(c_shape, self.granularity, adj)
            object.__setattr__(self, "topology_signature", sig)

    @property
    def full_directions(self) -> int:
        """Total flattened coordinate dimension ``D = prod(coord_shape)``."""
        return math.prod(self.coord_shape) if self.coord_shape else 1

    @property
    def n_blocks(self) -> int:
        """Leading entity/block count (``coord_shape[0]``, or 1 for scalar coord)."""
        return self.coord_shape[0] if self.coord_shape else 1

    @property
    def n_atoms(self) -> int:
        """Backward-compatible alias for :attr:`n_blocks`."""
        return self.n_blocks

    @property
    def block_size(self) -> int:
        """Trailing elements per entity/block (``prod(coord_shape[1:])``, e.g. 3 for ``(N, 3)``)."""
        return math.prod(self.coord_shape[1:]) if len(self.coord_shape) > 1 else 1

    @property
    def coord_axis_size(self) -> int:
        """Backward-compatible alias for :attr:`block_size`."""
        return self.block_size

    @property
    def nnz_coord(self) -> int:
        """Number of supported ``(row, col)`` entries at coordinate granularity."""
        if self.granularity in ("block", "atom"):
            c = self.block_size
            return int(np.count_nonzero(self.adjacency)) * (c * c)
        return int(np.count_nonzero(self.adjacency))

    @property
    def density(self) -> float:
        """Fraction of supported coordinate-level Hessian entries in ``[0, 1]``."""
        total = self.full_directions * self.full_directions
        return float(self.nnz_coord) / float(total) if total > 0 else 0.0

    def to_coord_mask(self) -> np.ndarray:
        """Return the ``(D, D)`` boolean coordinate-level Hessian support mask."""
        if self.granularity == "coord":
            return self.adjacency.copy()
        c = self.block_size
        if c == 1:
            return self.adjacency.copy()
        return np.kron(self.adjacency, np.ones((c, c), dtype=np.bool_))

    def covers(self, other: HessianSupport) -> bool:
        """Return ``True`` iff ``self`` is a valid conservative superset of ``other``."""
        if self.coord_shape != other.coord_shape:
            return False
        if self.granularity in ("block", "atom") and other.granularity in (
            "block",
            "atom",
        ):
            return not bool(np.any(other.adjacency & ~self.adjacency))
        return not bool(np.any(other.to_coord_mask() & ~self.to_coord_mask()))


@dataclass(frozen=True)
class HessianColoringPlan:
    """Verified column-intersection coloring plan and seed-direction generator.

    When ``used_coloring`` is ``True``, ``num_colors < full_directions`` and
    :meth:`build_directions` returns ``(num_colors, *coord_shape)`` binary seed
    vectors. When ``used_coloring`` is ``False``, the plan transparently falls back
    to the ``full_directions`` standard coordinate basis directions.
    """

    support: HessianSupport
    coord_shape: tuple[int, ...]
    granularity: typing.Literal["block", "atom", "coord"]
    colors: np.ndarray
    num_atom_colors: int | None
    num_colors: int
    full_directions: int
    used_coloring: bool
    fallback_reason: str | None
    planning_time_s: float
    cache_hit: bool = False
    topology_signature: str | None = None

    @property
    def num_block_colors(self) -> int | None:
        """Domain-neutral alias for :attr:`num_atom_colors`."""
        return self.num_atom_colors

    def __post_init__(self) -> None:
        arr = np.array(self.colors, dtype=np.int64, copy=True)
        arr.flags.writeable = False
        object.__setattr__(self, "colors", arr)
        object.__setattr__(self, "coord_shape", tuple(int(d) for d in self.coord_shape))

    @property
    def compression_ratio(self) -> float:
        """Ratio ``full_directions / num_colors`` (``inf`` if zero probes needed)."""
        if self.full_directions == 0:
            return 1.0
        if self.num_colors == 0:
            return float("inf")
        return float(self.full_directions) / float(self.num_colors)

    def coord_colors(self) -> np.ndarray:
        """Return length-``D`` int64 color index per coordinate column (``-1`` if unused)."""
        if not self.used_coloring:
            return np.arange(self.full_directions, dtype=np.int64)
        if self.granularity == "coord":
            return self.colors.copy()
        c_dim = self.support.coord_axis_size
        out = np.full((self.support.n_atoms, c_dim), -1, dtype=np.int64)
        active = self.colors >= 0
        if np.any(active):
            base = self.colors[active, None] * c_dim
            out[active] = base + np.arange(c_dim, dtype=np.int64)[None, :]
        return out.reshape(-1)

    def build_directions(self, dtype: str = "float64") -> np.ndarray:
        """Materialize ``(num_colors, *coord_shape)`` binary seed direction vectors."""
        np_dt = np.dtype(dtype)
        d = self.full_directions
        if not self.used_coloring:
            return np.eye(d, dtype=np_dt).reshape((d, *self.coord_shape))
        k = self.num_colors
        dirs = np.zeros((k, d), dtype=np_dt)
        c_colors = self.coord_colors()
        active_cols = np.nonzero(c_colors >= 0)[0]
        if active_cols.size > 0:
            dirs[c_colors[active_cols], active_cols] = np_dt.type(1.0)
        return dirs.reshape((k, *self.coord_shape))

    def pack_targets(
        self,
        hessian_target: typing.Any,
        *,
        dtype: str = "float64",
        target_layout: typing.Literal["auto", "matrix", "columns"] = "auto",
        hessian_weight: float = 1.0,
    ) -> tuple[np.ndarray, float]:
        """Pack supported target entries and return ``(packed_targets, out_of_support_loss)``."""
        return pack_hessian_targets(
            hessian_target,
            self,
            dtype=dtype,
            target_layout=target_layout,
            hessian_weight=hessian_weight,
        )

    def covers_support(self, support: HessianSupport) -> bool:
        """Return ``True`` iff this plan's support is a valid superset of ``support``."""
        return self.support.covers(support)


@dataclass(frozen=True)
class CompressedHessianTrainingResult:
    """Exact loss, parameter gradients, and compression diagnostics from training."""

    loss: float
    grads: dict[str, np.ndarray]
    plan: HessianColoringPlan
    out_of_support_loss: float
    num_colors: int
    full_directions: int
    compression_ratio: float
    used_coloring: bool
    fallback_reason: str | None
    planning_time_s: float
    label_storage_bytes: int
    full_label_storage_bytes: int
    workspace_bytes: int
    end_to_end_time_s: float
    cache_hit: bool
    n_blocks: int
    block_size: int
    predicted_matrix_bytes: int = 0


class HessianColoringCache:
    """Bounded LRU cache for verified :class:`HessianColoringPlan` objects.

    Keys include program logical identity and a content digest of every live
    integer/boolean control tensor (or the normalized explicit support), so
    mutating even a single edge at fixed edge count produces a cache miss.
    """

    def __init__(self, max_entries: int = 128) -> None:
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        self._max_entries = int(max_entries)
        self._entries: OrderedDict[tuple[typing.Any, ...], HessianColoringPlan] = (
            OrderedDict()
        )

    @property
    def size(self) -> int:
        """Return the current number of cached coloring plans."""
        return len(self._entries)

    def clear(self) -> None:
        """Remove all cached coloring plans."""
        self._entries.clear()

    def get(self, key: tuple[typing.Any, ...]) -> HessianColoringPlan | None:
        """Look up a cached plan and refresh its LRU recency."""
        plan = self._entries.get(key)
        if plan is not None:
            self._entries.move_to_end(key)
        return plan

    def put(self, key: tuple[typing.Any, ...], plan: HessianColoringPlan) -> None:
        """Insert or update a cached plan, evicting the oldest entry if full."""
        self._entries[key] = plan
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)

    def find_covering_superset(
        self, support: HessianSupport
    ) -> HessianColoringPlan | None:
        """Return the tightest cached compressed plan whose support covers ``support``.

        Matches ``support.granularity`` and refreshes LRU recency on a hit.
        """
        best_key: tuple[typing.Any, ...] | None = None
        best_plan: HessianColoringPlan | None = None
        for key, plan in self._entries.items():
            if (
                plan.used_coloring
                and plan.granularity == support.granularity
                and plan.covers_support(support)
            ) and (best_plan is None or plan.num_colors < best_plan.num_colors):
                best_key = key
                best_plan = plan
        if best_key is not None:
            self._entries.move_to_end(best_key)
        return best_plan


_DEFAULT_COLORING_CACHE = HessianColoringCache()


def clear_default_hessian_coloring_cache() -> None:
    """Clear the process-global default :class:`HessianColoringCache`."""
    _DEFAULT_COLORING_CACHE.clear()


# ---------------------------------------------------------------------------
# Explicit Support Normalization & Validation
# ---------------------------------------------------------------------------


def _digest_array(arr: np.ndarray) -> str:
    contig = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(contig.shape).encode("ascii"))
    h.update(b":")
    h.update(str(contig.dtype).encode("ascii"))
    h.update(b":")
    h.update(contig.tobytes())
    return h.hexdigest()


def _explicit_support_signature(
    coord_shape: tuple[int, ...],
    granularity: typing.Literal["block", "atom", "coord"],
    adjacency: np.ndarray,
) -> str:
    canon_gran = "atom" if granularity == "block" else granularity
    sig_hash = hashlib.sha256()
    sig_hash.update(f"explicit:{coord_shape}:{canon_gran}:".encode("ascii"))
    sig_hash.update(_digest_array(adjacency).encode("ascii"))
    return sig_hash.hexdigest()


def _adjacency_from_csr(
    indptr: typing.Any,
    indices: typing.Any,
    size: int,
) -> np.ndarray:
    ptr = np.asarray(indptr)
    idx = np.asarray(indices)
    if ptr.ndim != 1 or not np.issubdtype(ptr.dtype, np.integer):
        raise ValueError("CSR indptr must be a 1D integer array")
    if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer):
        raise ValueError("CSR indices must be a 1D integer array")
    if ptr.shape[0] != size + 1:
        raise ValueError(
            f"CSR indptr length {ptr.shape[0]} does not match expected size+1 ({size + 1})"
        )
    if size == 0:
        if ptr[0] != 0 or idx.size != 0:
            raise ValueError(
                "empty CSR structure must have indptr=[0] and empty indices"
            )
        return np.zeros((0, 0), dtype=np.bool_)
    if int(ptr[0]) != 0 or int(ptr[-1]) != idx.shape[0]:
        raise ValueError(
            f"CSR indptr endpoints [{int(ptr[0])}, {int(ptr[-1])}] must match [0, {idx.shape[0]}]"
        )
    if np.any(ptr[1:] < ptr[:-1]):
        raise ValueError("CSR indptr must be monotonically non-decreasing")
    if idx.size > 0 and (int(np.min(idx)) < 0 or int(np.max(idx)) >= size):
        raise ValueError(f"CSR column indices out of bounds [0, {size})")
    adj = np.zeros((size, size), dtype=np.bool_)
    for row in range(size):
        start, stop = int(ptr[row]), int(ptr[row + 1])
        if stop > start:
            adj[row, idx[start:stop]] = True
    return adj


def _adjacency_from_edge_pairs(
    rows: typing.Any,
    cols: typing.Any,
    size: int,
) -> np.ndarray:
    r = np.asarray(rows)
    c = np.asarray(cols)
    if r.ndim != 1 or c.ndim != 1 or r.shape != c.shape:
        raise ValueError(
            f"edge pair arrays must be 1D with matching shapes, got {r.shape} and {c.shape}"
        )
    if not (np.issubdtype(r.dtype, np.integer) and np.issubdtype(c.dtype, np.integer)):
        raise ValueError("edge pair indices must have integer dtype")
    if r.size > 0:
        if int(np.min(r)) < 0 or int(np.max(r)) >= size:
            raise ValueError(f"edge row indices out of bounds [0, {size})")
        if int(np.min(c)) < 0 or int(np.max(c)) >= size:
            raise ValueError(f"edge col indices out of bounds [0, {size})")
    adj = np.zeros((size, size), dtype=np.bool_)
    if r.size > 0:
        adj[r, c] = True
    return adj


def validate_explicit_hessian_support(
    support: typing.Any,
    coord_shape: Sequence[int],
    *,
    granularity: typing.Literal["auto", "block", "atom", "coord"] = "auto",
    symmetrize: bool = True,
    require_symmetric: bool = False,
) -> HessianSupport:
    """Validate and normalize a caller-provided Hessian structural support.

    Accepted formats for ``support``:
    - An existing :class:`HessianSupport` instance (checked against ``coord_shape``,
      ``require_symmetric``, ``symmetrize``, and ``granularity``).
    - A 2D boolean/numeric array of shape ``(n_blocks, n_blocks)`` (block/atom-level) or
      ``(D, D)`` (coord-level), or a ``2 * len(coord_shape)``-D array of shape
      ``(*coord_shape, *coord_shape)`` (coord-level).
    - A CSR mapping ``{"indptr": ..., "indices": ...}`` or tagged 3-tuple
      ``("csr", indptr, indices)``.
    - Edge pairs: mapping ``{"rows": ..., "cols": ...}``, 2-tuple ``(rows, cols)``
      of equal-length 1D integer ``np.ndarray`` objects, or a sequence of
      ``(row, col)`` integer pairs.
    """
    if granularity not in ("auto", "block", "atom", "coord"):
        raise ValueError(
            f"granularity must be 'auto', 'block', 'atom', or 'coord', got {granularity!r}"
        )
    c_shape = tuple(int(d) for d in coord_shape)
    if any(d < 0 for d in c_shape):
        raise ValueError(f"coord_shape dimensions must be non-negative, got {c_shape}")
    n_atoms = c_shape[0] if c_shape else 1
    full_d = math.prod(c_shape) if c_shape else 1

    if isinstance(support, HessianSupport):
        if support.coord_shape != c_shape:
            raise ValueError(
                f"HessianSupport coord_shape {support.coord_shape} != expected {c_shape}"
            )
        resolved_gran: typing.Literal["block", "atom", "coord"]
        if granularity != "auto" and support.granularity != granularity:
            if granularity == "coord" and support.granularity in ("block", "atom"):
                resolved_gran = "coord"
                adj = support.to_coord_mask()
            elif granularity in ("block", "atom") and support.granularity in (
                "block",
                "atom",
            ):
                resolved_gran = granularity
                adj = support.adjacency.copy()
            else:
                raise ValueError(
                    f"cannot narrow coord-level HessianSupport to granularity={granularity!r}"
                )
        else:
            resolved_gran = support.granularity
            adj = support.adjacency.copy()
        if require_symmetric and not np.array_equal(adj, adj.T):
            raise ValueError("explicit Hessian support must be symmetric")
        if symmetrize:
            adj = adj | adj.T
        return HessianSupport(
            coord_shape=c_shape,
            granularity=resolved_gran,
            adjacency=adj,
            eligible=support.eligible,
            fallback_reason=support.fallback_reason,
            source="explicit",
            topology_signature=_explicit_support_signature(c_shape, resolved_gran, adj),
        )

    def _resolve_size(
        hint_size: int | None = None,
    ) -> tuple[typing.Literal["block", "atom", "coord"], int]:
        if granularity in ("block", "atom"):
            return granularity, n_atoms
        if granularity == "coord":
            return "coord", full_d
        if hint_size is not None:
            if hint_size == n_atoms and hint_size != full_d:
                return "atom", n_atoms
            if hint_size == full_d:
                return ("atom", n_atoms) if n_atoms == full_d else ("coord", full_d)
        raise ValueError(
            f"cannot infer support granularity for size={hint_size} with "
            f"n_blocks={n_atoms}, full_directions={full_d}; pass granularity='block', 'atom', or 'coord'"
        )

    if isinstance(support, Mapping):
        if "indptr" in support and "indices" in support:
            ptr = np.asarray(support["indptr"])
            resolved_gran, size = _resolve_size(
                int(ptr.shape[0]) - 1 if ptr.ndim == 1 else None
            )
            adj = _adjacency_from_csr(support["indptr"], support["indices"], size)
        elif "rows" in support and "cols" in support:
            resolved_gran, size = _resolve_size(
                n_atoms if granularity == "auto" else None
            )
            adj = _adjacency_from_edge_pairs(support["rows"], support["cols"], size)
        else:
            raise ValueError(
                "mapping support must contain ('indptr', 'indices') or ('rows', 'cols')"
            )
    elif isinstance(support, tuple) and len(support) == 3 and support[0] == "csr":
        ptr = np.asarray(support[1])
        resolved_gran, size = _resolve_size(
            int(ptr.shape[0]) - 1 if ptr.ndim == 1 else None
        )
        adj = _adjacency_from_csr(support[1], support[2], size)
    elif (
        isinstance(support, tuple)
        and len(support) == 2
        and isinstance(support[0], np.ndarray)
        and isinstance(support[1], np.ndarray)
        and support[0].ndim == 1
        and support[1].ndim == 1
    ):
        a0, a1 = support
        if a0.shape[0] != a1.shape[0]:
            raise ValueError(
                f"untagged 2-tuple of 1D arrays must have matching lengths for (rows, cols), "
                f"got {a0.shape} and {a1.shape}; pass ('csr', indptr, indices) or "
                "{'indptr': ..., 'indices': ...} for CSR support"
            )
        if granularity == "auto":
            resolved_gran, size = "atom", n_atoms
        else:
            resolved_gran, size = _resolve_size()
        adj = _adjacency_from_edge_pairs(a0, a1, size)
    else:
        arr = np.asarray(support)
        if (
            arr.ndim == 2
            and arr.shape == (n_atoms, n_atoms)
            and granularity in ("auto", "block", "atom")
        ):
            resolved_gran = "block" if granularity == "block" else "atom"
            adj = arr.astype(np.bool_, copy=True)
        elif (
            arr.ndim == 2
            and arr.shape == (full_d, full_d)
            and granularity in ("auto", "coord")
        ):
            resolved_gran = "coord"
            adj = arr.astype(np.bool_, copy=True)
        elif (
            len(c_shape) >= 2
            and arr.ndim == 2 * len(c_shape)
            and arr.shape == (*c_shape, *c_shape)
            and granularity in ("auto", "coord")
        ):
            resolved_gran = "coord"
            adj = arr.reshape(full_d, full_d).astype(np.bool_, copy=True)
        elif (
            len(arr.shape) == 2
            and arr.shape[1] == 2
            and np.issubdtype(arr.dtype, np.integer)
        ):
            # Sequence of (row, col) pairs.
            if granularity == "auto":
                resolved_gran, size = "atom", n_atoms
            else:
                resolved_gran, size = _resolve_size()
            adj = _adjacency_from_edge_pairs(arr[:, 0], arr[:, 1], size)
        elif arr.ndim == 1 and arr.size == 0:
            # Empty edge list [].
            if granularity == "auto":
                resolved_gran, size = "atom", n_atoms
            else:
                resolved_gran, size = _resolve_size()
            adj = np.zeros((size, size), dtype=np.bool_)
        else:
            raise ValueError(
                f"unsupported explicit support shape {arr.shape} (dtype={arr.dtype}) "
                f"for coord_shape={c_shape} and granularity={granularity!r}"
            )

    if require_symmetric and not np.array_equal(adj, adj.T):
        raise ValueError("explicit Hessian support must be symmetric")
    if symmetrize:
        adj = adj | adj.T

    return HessianSupport(
        coord_shape=c_shape,
        granularity=resolved_gran,
        adjacency=adj,
        eligible=True,
        fallback_reason=None,
        source="explicit",
        topology_signature=_explicit_support_signature(c_shape, resolved_gran, adj),
    )


# ---------------------------------------------------------------------------
# TensorIR Forward Abstract Interpreter for Conservative Hessian Support
# ---------------------------------------------------------------------------


def _hess_union(
    h1: dict[int, int] | object | None,
    h2: dict[int, int] | object | None,
) -> dict[int, int] | object | None:
    if h1 is None:
        return h2
    if h2 is None:
        return h1
    if h1 is _DENSE_HESS or h2 is _DENSE_HESS:
        return _DENSE_HESS
    if h1 is h2:
        return h1
    assert isinstance(h1, dict) and isinstance(h2, dict)
    if len(h1) < len(h2):
        h1, h2 = h2, h1
    out = dict(h1)
    for row, mask in h2.items():
        prev = out.get(row, 0)
        if (prev | mask) != prev:
            out[row] = prev | mask
    return out


def _hess_add_outer(
    h: dict[int, int] | object | None,
    mask_a: int,
    mask_b: int,
    full_mask: int,
    n_atoms: int,
) -> dict[int, int] | object | None:
    """Return ``h U (mask_a x mask_b) U (mask_b x mask_a)`` without mutating ``h``."""
    if mask_a == 0 or mask_b == 0:
        return h
    if h is _DENSE_HESS:
        return _DENSE_HESS
    if mask_a == full_mask and mask_b == full_mask:
        return _DENSE_HESS
    if h is None:
        out: dict[int, int] = {}
    else:
        assert isinstance(h, dict)
        out = dict(h)
    m = mask_a
    while m:
        lsb = m & -m
        r = lsb.bit_length() - 1
        out[r] = out.get(r, 0) | mask_b
        m ^= lsb
    if mask_b != mask_a:
        m = mask_b
        while m:
            lsb = m & -m
            r = lsb.bit_length() - 1
            out[r] = out.get(r, 0) | mask_a
            m ^= lsb
    if len(out) == n_atoms and all(v == full_mask for v in out.values()):
        return _DENSE_HESS
    return out


@dataclass(frozen=True)
class _AbstractTensor:
    """Compressed axis-indexed abstract state ``(Dep, Hess)`` for a TensorIR node.

    All axes NOT in ``tracked_axes`` are uniform (every index along an untracked
    axis shares the same first- and second-order atom dependency sets). This keeps
    feature channels ``(N, F)`` and ``(E, F)`` at ``O(N)`` / ``O(E)`` cost while
    remaining exact for arbitrary combinations of spatial/graph axes.
    """

    shape: tuple[int, ...]
    is_const: bool
    tracked_axes: tuple[int, ...]
    deps: tuple[int, ...]
    hess: tuple[typing.Any, ...]

    @staticmethod
    def constant(shape: tuple[int, ...]) -> _AbstractTensor:
        return _AbstractTensor(
            shape=shape, is_const=True, tracked_axes=(), deps=(), hess=()
        )

    @staticmethod
    def uniform(
        shape: tuple[int, ...], dep: int, hess_val: typing.Any
    ) -> _AbstractTensor:
        if dep == 0 and hess_val is None:
            return _AbstractTensor.constant(shape)
        return _AbstractTensor(
            shape=shape,
            is_const=False,
            tracked_axes=(),
            deps=(dep,),
            hess=(hess_val,),
        )

    @property
    def tracked_shape(self) -> tuple[int, ...]:
        return tuple(self.shape[a] for a in self.tracked_axes)


def _expand_to_axes(
    t: _AbstractTensor,
    target_axes: tuple[int, ...],
    max_tracked_cells: int,
) -> tuple[list[int], list[typing.Any]]:
    """Project/broadcast ``t``'s cells onto a superset ``target_axes``."""
    if t.is_const:
        n_out = math.prod(t.shape[a] for a in target_axes) if target_axes else 1
        if n_out > max_tracked_cells:
            raise _DenseFallback("tracked_cell_budget_exceeded")
        return [0] * n_out, [None] * n_out
    if t.tracked_axes == target_axes:
        return list(t.deps), list(t.hess)
    dst_shape = tuple(t.shape[a] for a in target_axes)
    n_out = math.prod(dst_shape) if dst_shape else 1
    if n_out > max_tracked_cells:
        raise _DenseFallback("tracked_cell_budget_exceeded")
    if not t.tracked_axes:
        return [t.deps[0]] * n_out, [t.hess[0]] * n_out
    pos_map = {ax: i for i, ax in enumerate(t.tracked_axes)}
    src_shape = tuple(t.shape[ax] if ax in pos_map else 1 for ax in target_axes)
    idx = np.arange(len(t.deps), dtype=np.intp).reshape(src_shape)
    bidx = np.broadcast_to(idx, dst_shape).ravel()
    return [t.deps[int(i)] for i in bidx], [t.hess[int(i)] for i in bidx]


def _resolve_energy_output(program: Program, energy_output: str | None) -> str:
    if energy_output is not None:
        if energy_output not in program.outputs:
            raise ValueError(
                f"energy_output {energy_output!r} not found in program outputs "
                f"{tuple(program.outputs)}"
            )
        return energy_output
    if "energy" in program.outputs:
        return "energy"
    if "out" in program.outputs:
        return "out"
    if len(program.outputs) == 1:
        return next(iter(program.outputs))
    raise ValueError(
        f"ambiguous program outputs {tuple(program.outputs)}; pass energy_output explicitly"
    )


def _reachable_nodes(root: Node) -> tuple[Node, ...]:
    """Return nodes reachable from ``root`` in deterministic topological order."""
    order: list[Node] = []
    states: dict[Node, int] = {}
    stack: list[tuple[Node, bool]] = [(root, False)]
    while stack:
        nd, finish = stack.pop()
        if finish:
            states[nd] = 2
            order.append(nd)
        elif states.get(nd) != 2:
            states[nd] = 1
            stack.append((nd, True))
            stack.extend((child, False) for child in reversed(nd.inputs))
    return tuple(order)


def _validate_control_feed(
    name: str,
    value: typing.Any,
    expected_dtype: str,
) -> np.ndarray:
    """Convert an ``int64`` or ``bool`` control feed without silently truncating floats."""
    raw = np.asarray(value)
    if expected_dtype == "int64":
        if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError(
                f"control input {name!r} requires integer dtype for int64 TensorIR input, "
                f"got {raw.dtype}"
            )
        return raw.astype(np.int64, copy=False)
    if expected_dtype == "bool":
        if raw.dtype != np.bool_:
            raise ValueError(
                f"control input {name!r} requires bool dtype for bool TensorIR input, "
                f"got {raw.dtype}"
            )
        return raw
    return raw.astype(np.dtype(expected_dtype), copy=False)


def _compute_program_topology_signature(
    program: Program,
    energy_output: str,
    coord_input: str,
    coord_shape: tuple[int, ...],
    live_nodes: tuple[Node, ...],
    feeds: Mapping[str, typing.Any],
) -> str:
    """Compute a content-addressed topology signature for caching.

    Hashes the program's logical equation identity together with the exact
    contents of every live ``int64`` and ``bool`` input tensor (edge lists,
    CSR offsets, masks), so changing any edge or mask—even at fixed tensor
    shapes—immediately invalidates the cache while floating-point coordinate
    or parameter updates still hit the cache.
    """
    h = hashlib.sha256()
    h.update(
        f"prog:{program.logical_hash}:{energy_output}:{coord_input}:{coord_shape}".encode(
            "ascii"
        )
    )
    ctrl_inputs = sorted(
        {
            nd.attrs["name"]: nd
            for nd in live_nodes
            if nd.op == "input" and nd.spec.dtype in ("int64", "bool")
        }.items()
    )
    for name, nd in ctrl_inputs:
        h.update(f"|ctrl:{name}:{nd.spec.dtype}:{nd.spec.shape}:".encode("ascii"))
        if name in feeds:
            arr = _validate_control_feed(name, feeds[name], nd.spec.dtype)
            h.update(_digest_array(arr).encode("ascii"))
        else:
            h.update(b"<missing>")
    return h.hexdigest()


def _eval_int64_node(
    node: Node,
    feeds: Mapping[str, typing.Any],
    memo: dict[Node, np.ndarray],
    coord_input: str,
) -> np.ndarray:
    """Evaluate a pure int64 index subgraph from ``feeds``, rejecting coord-dependent maps."""
    if node in memo:
        return memo[node]
    if node.op == "input":
        name = node.attrs["name"]
        if name == coord_input:
            raise _DenseFallback("coord_dependent_index_map")
        if name not in feeds:
            raise _DenseFallback(f"missing_index_feed:{name}")
        val = _validate_control_feed(name, feeds[name], node.spec.dtype)
        if val.shape != node.spec.shape:
            raise _DenseFallback(f"index_feed_shape_mismatch:{name}")
        memo[node] = val
        return val
    # Reject any int64 index map derived from floating-point coordinate values.
    if any(child.spec.dtype not in ("int64", "bool") for child in node.inputs):
        raise _DenseFallback("float_dependent_index_map")
    child_vals = [
        _eval_int64_node(child, feeds, memo, coord_input) for child in node.inputs
    ]
    try:
        val = np.asarray(_eval_ir_node(node, child_vals, feeds))
    except ValueError as exc:
        raise _DenseFallback(f"index_eval_error:{node.op}") from exc
    memo[node] = val
    return val


def _apply_unary_nonlinear(
    x: _AbstractTensor,
    full_mask: int,
    n_atoms: int,
) -> _AbstractTensor:
    if x.is_const:
        return x
    new_hess = tuple(
        _hess_add_outer(h, d, d, full_mask, n_atoms)
        for d, h in zip(x.deps, x.hess, strict=True)
    )
    return _AbstractTensor(
        shape=x.shape,
        is_const=False,
        tracked_axes=x.tracked_axes,
        deps=x.deps,
        hess=new_hess,
    )


def _apply_elementwise_union(
    tensors: Sequence[_AbstractTensor],
    out_shape: tuple[int, ...],
    max_tracked_cells: int,
) -> _AbstractTensor:
    active = [t for t in tensors if not t.is_const]
    if not active:
        return _AbstractTensor.constant(out_shape)
    if len(active) == 1:
        return active[0]
    merged_axes = tuple(sorted({ax for t in active for ax in t.tracked_axes}))
    n_out = math.prod(out_shape[a] for a in merged_axes) if merged_axes else 1
    if n_out > max_tracked_cells:
        raise _DenseFallback("tracked_cell_budget_exceeded")
    acc_deps = [0] * n_out
    acc_hess: list[typing.Any] = [None] * n_out
    for t in active:
        td, th = _expand_to_axes(t, merged_axes, max_tracked_cells)
        for i in range(n_out):
            if td[i]:
                acc_deps[i] |= td[i]
            if th[i] is not None:
                acc_hess[i] = _hess_union(acc_hess[i], th[i])
    return _AbstractTensor(
        shape=out_shape,
        is_const=False,
        tracked_axes=merged_axes,
        deps=tuple(acc_deps),
        hess=tuple(acc_hess),
    )


def _apply_bilinear_or_divide(
    u: _AbstractTensor,
    v: _AbstractTensor,
    out_shape: tuple[int, ...],
    *,
    is_divide: bool,
    full_mask: int,
    n_atoms: int,
    max_tracked_cells: int,
) -> _AbstractTensor:
    if u.is_const and v.is_const:
        return _AbstractTensor.constant(out_shape)
    if v.is_const:
        # Linear scaling (u * const or u / const): no new couplings!
        return u
    if u.is_const:
        # const * v is linear in v; const / v is nonlinear in v!
        return _apply_unary_nonlinear(v, full_mask, n_atoms) if is_divide else v
    merged_axes = tuple(sorted(set(u.tracked_axes) | set(v.tracked_axes)))
    ud, uh = _expand_to_axes(u, merged_axes, max_tracked_cells)
    vd, vh = _expand_to_axes(v, merged_axes, max_tracked_cells)
    n_out = len(ud)
    out_deps = [0] * n_out
    out_hess: list[typing.Any] = [None] * n_out
    for i in range(n_out):
        du, dv = ud[i], vd[i]
        out_deps[i] = du | dv
        h = _hess_union(uh[i], vh[i])
        if du and dv:
            h = _hess_add_outer(h, du, dv, full_mask, n_atoms)
        if is_divide and dv:
            h = _hess_add_outer(h, dv, dv, full_mask, n_atoms)
        out_hess[i] = h
    return _AbstractTensor(
        shape=out_shape,
        is_const=False,
        tracked_axes=merged_axes,
        deps=tuple(out_deps),
        hess=tuple(out_hess),
    )


def _apply_transpose(
    x: _AbstractTensor, axes: tuple[int, ...], out_shape: tuple[int, ...]
) -> _AbstractTensor:
    if x.is_const or not x.tracked_axes:
        return _AbstractTensor(out_shape, x.is_const, (), x.deps, x.hess)
    # axes[out_ax] = in_ax -> inv[in_ax] = out_ax
    inv = {in_ax: out_ax for out_ax, in_ax in enumerate(axes)}
    mapped = [(inv[in_ax], pos) for pos, in_ax in enumerate(x.tracked_axes)]
    mapped.sort(key=lambda item: item[0])
    new_tracked = tuple(item[0] for item in mapped)
    perm = tuple(item[1] for item in mapped)
    if perm == tuple(range(len(perm))):
        return _AbstractTensor(out_shape, False, new_tracked, x.deps, x.hess)
    idx = (
        np.arange(len(x.deps), dtype=np.intp)
        .reshape(x.tracked_shape)
        .transpose(perm)
        .ravel()
    )
    return _AbstractTensor(
        shape=out_shape,
        is_const=False,
        tracked_axes=new_tracked,
        deps=tuple(x.deps[int(i)] for i in idx),
        hess=tuple(x.hess[int(i)] for i in idx),
    )


def _apply_broadcast(
    x: _AbstractTensor,
    in_to_out_axes: tuple[int, ...],
    out_shape: tuple[int, ...],
) -> _AbstractTensor:
    if x.is_const or not x.tracked_axes:
        return _AbstractTensor(out_shape, x.is_const, (), x.deps, x.hess)
    mapped = [(in_to_out_axes[in_ax], pos) for pos, in_ax in enumerate(x.tracked_axes)]
    mapped.sort(key=lambda item: item[0])
    new_tracked = tuple(item[0] for item in mapped)
    perm = tuple(item[1] for item in mapped)
    if perm == tuple(range(len(perm))):
        return _AbstractTensor(out_shape, False, new_tracked, x.deps, x.hess)
    idx = (
        np.arange(len(x.deps), dtype=np.intp)
        .reshape(x.tracked_shape)
        .transpose(perm)
        .ravel()
    )
    return _AbstractTensor(
        shape=out_shape,
        is_const=False,
        tracked_axes=new_tracked,
        deps=tuple(x.deps[int(i)] for i in idx),
        hess=tuple(x.hess[int(i)] for i in idx),
    )


def _apply_reduce_sum(
    x: _AbstractTensor,
    reduced_axes: tuple[int, ...],
    out_shape: tuple[int, ...],
) -> _AbstractTensor:
    if x.is_const:
        return _AbstractTensor.constant(out_shape)
    red_set = set(reduced_axes)
    if not x.tracked_axes:
        return _AbstractTensor(out_shape, False, (), x.deps, x.hess)

    # Map surviving original axes to their new output axis index.
    kept_old_to_new: dict[int, int] = {}
    new_idx = 0
    for ax in range(len(x.shape)):
        if ax not in red_set:
            kept_old_to_new[ax] = new_idx
            new_idx += 1

    kept_tracked_pos = [
        pos for pos, ax in enumerate(x.tracked_axes) if ax not in red_set
    ]
    red_tracked_pos = [pos for pos, ax in enumerate(x.tracked_axes) if ax in red_set]
    new_tracked = tuple(
        kept_old_to_new[x.tracked_axes[pos]] for pos in kept_tracked_pos
    )

    if not red_tracked_pos:
        # Pure feature-axis reduction: zero cost, tracked cells unchanged!
        return _AbstractTensor(out_shape, False, new_tracked, x.deps, x.hess)

    if not kept_tracked_pos:
        # Reducing all tracked axes (e.g. final sum_i e_i -> scalar energy).
        dep = 0
        h: typing.Any = None
        for d, hv in zip(x.deps, x.hess, strict=True):
            dep |= d
            if hv is not None:
                h = _hess_union(h, hv)
        return _AbstractTensor.uniform(out_shape, dep, h)

    # Partial reduction over a subset of tracked axes.
    if 0 in out_shape:
        return _AbstractTensor.constant(out_shape)
    n_kept = math.prod(x.tracked_shape[pos] for pos in kept_tracked_pos)
    if n_kept == 0:
        return _AbstractTensor(
            shape=out_shape,
            is_const=False,
            tracked_axes=new_tracked,
            deps=(),
            hess=(),
        )
    perm = tuple(kept_tracked_pos) + tuple(red_tracked_pos)
    idx = np.arange(len(x.deps), dtype=np.intp).reshape(x.tracked_shape).transpose(perm)
    idx_2d = idx.reshape(n_kept, -1)
    out_deps = [0] * n_kept
    out_hess: list[typing.Any] = [None] * n_kept
    for out_i in range(n_kept):
        dep = 0
        h = None
        for src_i in idx_2d[out_i].tolist():
            dep |= x.deps[src_i]
            hv = x.hess[src_i]
            if hv is not None:
                h = _hess_union(h, hv)
        out_deps[out_i] = dep
        out_hess[out_i] = h
    return _AbstractTensor(
        shape=out_shape,
        is_const=False,
        tracked_axes=new_tracked,
        deps=tuple(out_deps),
        hess=tuple(out_hess),
    )


def _apply_slice(
    x: _AbstractTensor,
    ranges: tuple[tuple[int, int], ...],
    out_shape: tuple[int, ...],
) -> _AbstractTensor:
    if x.is_const or not x.tracked_axes:
        return _AbstractTensor(out_shape, x.is_const, (), x.deps, x.hess)
    slices = tuple(slice(ranges[ax][0], ranges[ax][1]) for ax in x.tracked_axes)
    idx = np.arange(len(x.deps), dtype=np.intp).reshape(x.tracked_shape)[slices].ravel()
    return _AbstractTensor(
        shape=out_shape,
        is_const=False,
        tracked_axes=x.tracked_axes,
        deps=tuple(x.deps[int(i)] for i in idx),
        hess=tuple(x.hess[int(i)] for i in idx),
    )


def _apply_reshape(
    x: _AbstractTensor,
    out_shape: tuple[int, ...],
    max_tracked_cells: int,
) -> _AbstractTensor:
    if 0 in out_shape:
        return _AbstractTensor.constant(out_shape)
    if x.is_const or not x.tracked_axes:
        return _AbstractTensor(out_shape, x.is_const, (), x.deps, x.hess)
    if x.shape == out_shape:
        return x

    # Fast path for single tracked axis when prefix/suffix products align cleanly
    # (covers (N,) <-> (N, 1), (N, 4, 16) <-> (N, 64), (1, N, 3) <-> (N, 3), etc.).
    if len(x.tracked_axes) == 1:
        ax = x.tracked_axes[0]
        pre = math.prod(x.shape[:ax]) if ax > 0 else 1
        mid = x.shape[ax]
        suf = math.prod(x.shape[ax + 1 :]) if ax + 1 < len(x.shape) else 1
        running_pre = 1
        for out_ax, dim in enumerate(out_shape):
            if running_pre == pre and dim == mid:
                rem = (
                    math.prod(out_shape[out_ax + 1 :])
                    if out_ax + 1 < len(out_shape)
                    else 1
                )
                if rem == suf:
                    return _AbstractTensor(out_shape, False, (out_ax,), x.deps, x.hess)
            running_pre *= dim

    # General exact reshape: peel maximal matching untracked prefix & suffix blocks,
    # then expand the remaining middle block if within max_tracked_cells.
    in_rank = len(x.shape)
    out_rank = len(out_shape)
    min_t = x.tracked_axes[0]
    max_t = x.tracked_axes[-1]

    # Match untracked prefix axes whose products agree.
    in_pre_end = 0
    out_pre_end = 0
    p_in, p_out = 1, 1
    best_pre = (0, 0)
    while in_pre_end < min_t or out_pre_end < out_rank:
        if p_in == p_out and (in_pre_end > 0 or out_pre_end > 0):
            best_pre = (in_pre_end, out_pre_end)
        if in_pre_end < min_t and (p_in <= p_out or out_pre_end >= out_rank):
            p_in *= x.shape[in_pre_end]
            in_pre_end += 1
        elif out_pre_end < out_rank and p_out < p_in:
            p_out *= out_shape[out_pre_end]
            out_pre_end += 1
        else:
            break
    if p_in == p_out:
        best_pre = (in_pre_end, out_pre_end)

    # Match untracked suffix axes whose products agree.
    in_suf_start = in_rank
    out_suf_start = out_rank
    s_in, s_out = 1, 1
    best_suf = (in_rank, out_rank)
    while in_suf_start > max_t + 1 or out_suf_start > best_pre[1]:
        if s_in == s_out and (in_suf_start < in_rank or out_suf_start < out_rank):
            best_suf = (in_suf_start, out_suf_start)
        if in_suf_start > max_t + 1 and (s_in <= s_out or out_suf_start <= best_pre[1]):
            in_suf_start -= 1
            s_in *= x.shape[in_suf_start]
        elif out_suf_start > best_pre[1] and s_out < s_in:
            out_suf_start -= 1
            s_out *= out_shape[out_suf_start]
        else:
            break
    if s_in == s_out:
        best_suf = (in_suf_start, out_suf_start)

    in_mid_axes = tuple(range(best_pre[0], best_suf[0]))
    out_mid_axes = tuple(range(best_pre[1], best_suf[1]))
    mid_size = math.prod(x.shape[a] for a in in_mid_axes) if in_mid_axes else 1
    if mid_size > max_tracked_cells:
        raise _DenseFallback("reshape_cell_budget_exceeded")
    mid_deps, mid_hess = _expand_to_axes(x, in_mid_axes, max_tracked_cells)
    return _AbstractTensor(
        shape=out_shape,
        is_const=False,
        tracked_axes=out_mid_axes,
        deps=tuple(mid_deps),
        hess=tuple(mid_hess),
    )


def _apply_gather_static(
    x: _AbstractTensor,
    axis: int,
    positions: tuple[int, ...],
    out_shape: tuple[int, ...],
    max_tracked_cells: int,
) -> _AbstractTensor:
    if x.is_const or axis not in x.tracked_axes:
        return _AbstractTensor(out_shape, x.is_const, x.tracked_axes, x.deps, x.hess)
    out_tracked_size = math.prod(out_shape[a] for a in x.tracked_axes)
    if out_tracked_size > max_tracked_cells:
        raise _DenseFallback("gather_cell_budget_exceeded")
    pos_idx = x.tracked_axes.index(axis)
    idx = np.arange(len(x.deps), dtype=np.intp).reshape(x.tracked_shape)
    taken = np.take(idx, np.asarray(positions, dtype=np.intp), axis=pos_idx).ravel()
    return _AbstractTensor(
        shape=out_shape,
        is_const=False,
        tracked_axes=x.tracked_axes,
        deps=tuple(x.deps[int(i)] for i in taken),
        hess=tuple(x.hess[int(i)] for i in taken),
    )


def _apply_scatter_add_static(
    x: _AbstractTensor,
    axis: int,
    positions: tuple[int, ...],
    out_shape: tuple[int, ...],
    max_tracked_cells: int,
) -> _AbstractTensor:
    if x.is_const:
        return _AbstractTensor.constant(out_shape)
    target_axes = tuple(sorted(set(x.tracked_axes) | {axis}))
    xd, xh = _expand_to_axes(x, target_axes, max_tracked_cells)
    ax_pos = target_axes.index(axis)
    in_tracked_shape = tuple(x.shape[a] for a in target_axes)
    out_tracked_shape = tuple(out_shape[a] for a in target_axes)
    n_out = math.prod(out_tracked_shape)
    if n_out > max_tracked_cells:
        raise _DenseFallback("scatter_cell_budget_exceeded")
    out_deps = [0] * n_out
    out_hess: list[typing.Any] = [None] * n_out

    # Vectorize index translation for the common 1D-tracked-axis case.
    if len(target_axes) == 1:
        for src_i, dst_i in enumerate(positions):
            if xd[src_i]:
                out_deps[dst_i] |= xd[src_i]
            if xh[src_i] is not None:
                out_hess[dst_i] = _hess_union(out_hess[dst_i], xh[src_i])
    else:
        src_strides = np.empty(len(target_axes), dtype=np.intp)
        dst_strides = np.empty(len(target_axes), dtype=np.intp)
        s_in, s_out = 1, 1
        for k in range(len(target_axes) - 1, -1, -1):
            src_strides[k] = s_in
            dst_strides[k] = s_out
            s_in *= in_tracked_shape[k]
            s_out *= out_tracked_shape[k]
        for coords in np.ndindex(in_tracked_shape):
            src_i = sum(c * int(st) for c, st in zip(coords, src_strides, strict=True))
            dst_coords = list(coords)
            dst_coords[ax_pos] = int(positions[coords[ax_pos]])
            dst_i = sum(
                c * int(st) for c, st in zip(dst_coords, dst_strides, strict=True)
            )
            if xd[src_i]:
                out_deps[dst_i] |= xd[src_i]
            if xh[src_i] is not None:
                out_hess[dst_i] = _hess_union(out_hess[dst_i], xh[src_i])

    return _AbstractTensor(
        shape=out_shape,
        is_const=False,
        tracked_axes=target_axes,
        deps=tuple(out_deps),
        hess=tuple(out_hess),
    )


def _apply_segment_sum(
    x: _AbstractTensor,
    axis: int,
    offsets: np.ndarray,
    out_shape: tuple[int, ...],
    max_tracked_cells: int,
) -> _AbstractTensor:
    if x.is_const:
        return _AbstractTensor.constant(out_shape)
    src_len = x.shape[axis]
    n_seg = out_shape[axis]
    if offsets.ndim != 1 or offsets.shape[0] != n_seg + 1:
        raise _DenseFallback("invalid_segment_offsets")
    for g in range(n_seg):
        s, e = int(offsets[g]), int(offsets[g + 1])
        if s < 0 or e < s or e > src_len:
            raise _DenseFallback("segment_offsets_out_of_bounds")
    target_axes = tuple(sorted(set(x.tracked_axes) | {axis}))
    xd, xh = _expand_to_axes(x, target_axes, max_tracked_cells)
    out_tracked_shape = tuple(out_shape[a] for a in target_axes)
    n_out = math.prod(out_tracked_shape)
    if n_out > max_tracked_cells:
        raise _DenseFallback("segment_cell_budget_exceeded")
    out_deps = [0] * n_out
    out_hess: list[typing.Any] = [None] * n_out
    if len(target_axes) == 1:
        for g in range(n_seg):
            dep = 0
            h: typing.Any = None
            for src_i in range(int(offsets[g]), int(offsets[g + 1])):
                dep |= xd[src_i]
                if xh[src_i] is not None:
                    h = _hess_union(h, xh[src_i])
            out_deps[g] = dep
            out_hess[g] = h
    else:
        ax_pos = target_axes.index(axis)
        in_tracked_shape = tuple(x.shape[a] for a in target_axes)
        in_idx = np.arange(len(xd), dtype=np.intp).reshape(in_tracked_shape)
        out_idx = np.arange(n_out, dtype=np.intp).reshape(out_tracked_shape)
        for g in range(n_seg):
            s, e = int(offsets[g]), int(offsets[g + 1])
            if e <= s:
                continue
            dst_slice: list[int | slice] = [slice(None)] * len(target_axes)
            dst_slice[ax_pos] = g
            dst_flat = out_idx[tuple(dst_slice)].ravel()
            for src_p in range(s, e):
                src_slice: list[int | slice] = [slice(None)] * len(target_axes)
                src_slice[ax_pos] = src_p
                src_flat = in_idx[tuple(src_slice)].ravel()
                for di, si in zip(dst_flat.tolist(), src_flat.tolist(), strict=True):
                    if xd[si]:
                        out_deps[di] |= xd[si]
                    if xh[si] is not None:
                        out_hess[di] = _hess_union(out_hess[di], xh[si])
    return _AbstractTensor(
        shape=out_shape,
        is_const=False,
        tracked_axes=target_axes,
        deps=tuple(out_deps),
        hess=tuple(out_hess),
    )


def _apply_segment_broadcast(
    x: _AbstractTensor,
    axis: int,
    offsets: np.ndarray,
    out_shape: tuple[int, ...],
    max_tracked_cells: int,
) -> _AbstractTensor:
    if x.is_const:
        return _AbstractTensor.constant(out_shape)
    dst_len = out_shape[axis]
    n_seg = x.shape[axis]
    if offsets.ndim != 1 or offsets.shape[0] != n_seg + 1:
        raise _DenseFallback("invalid_segment_offsets")
    for g in range(n_seg):
        s, e = int(offsets[g]), int(offsets[g + 1])
        if s < 0 or e < s or e > dst_len:
            raise _DenseFallback("segment_offsets_out_of_bounds")
    target_axes = tuple(sorted(set(x.tracked_axes) | {axis}))
    xd, xh = _expand_to_axes(x, target_axes, max_tracked_cells)
    out_tracked_shape = tuple(out_shape[a] for a in target_axes)
    n_out = math.prod(out_tracked_shape)
    if n_out > max_tracked_cells:
        raise _DenseFallback("segment_cell_budget_exceeded")
    out_deps = [0] * n_out
    out_hess: list[typing.Any] = [None] * n_out
    if len(target_axes) == 1:
        for g in range(n_seg):
            s, e = int(offsets[g]), int(offsets[g + 1])
            dg, hg = xd[g], xh[g]
            for dst_i in range(s, e):
                out_deps[dst_i] = dg
                out_hess[dst_i] = hg
    else:
        ax_pos = target_axes.index(axis)
        in_tracked_shape = tuple(x.shape[a] for a in target_axes)
        in_idx = np.arange(len(xd), dtype=np.intp).reshape(in_tracked_shape)
        out_idx = np.arange(n_out, dtype=np.intp).reshape(out_tracked_shape)
        for g in range(n_seg):
            s, e = int(offsets[g]), int(offsets[g + 1])
            if e <= s:
                continue
            src_slice: list[int | slice] = [slice(None)] * len(target_axes)
            src_slice[ax_pos] = g
            src_flat = in_idx[tuple(src_slice)].ravel()
            for dst_p in range(s, e):
                dst_slice: list[int | slice] = [slice(None)] * len(target_axes)
                dst_slice[ax_pos] = dst_p
                dst_flat = out_idx[tuple(dst_slice)].ravel()
                for di, si in zip(dst_flat.tolist(), src_flat.tolist(), strict=True):
                    out_deps[di] = xd[si]
                    out_hess[di] = xh[si]
    return _AbstractTensor(
        shape=out_shape,
        is_const=False,
        tracked_axes=target_axes,
        deps=tuple(out_deps),
        hess=tuple(out_hess),
    )


def _apply_runtime_indexed_select(
    x: _AbstractTensor,
    axes: tuple[int, ...],
    maps: Sequence[np.ndarray],
    out_shape: tuple[int, ...],
    max_tracked_cells: int,
) -> _AbstractTensor:
    if x.is_const:
        return _AbstractTensor.constant(out_shape)
    for axis, mapping in zip(axes, maps, strict=True):
        if mapping.size > 0 and (
            int(np.min(mapping)) < 0 or int(np.max(mapping)) >= x.shape[axis]
        ):
            raise _DenseFallback("runtime_indexed_select_out_of_bounds")
    if not x.tracked_axes:
        return _AbstractTensor(out_shape, False, (), x.deps, x.hess)

    selected_set = set(axes)
    rem_axes = [a for a in range(len(x.shape)) if a not in selected_set]
    rem_pos = {a: 1 + idx for idx, a in enumerate(rem_axes)}

    selected_tracked = [a for a in x.tracked_axes if a in selected_set]
    remaining_tracked = [a for a in x.tracked_axes if a not in selected_set]

    if not selected_tracked:
        new_tracked = tuple(rem_pos[a] for a in remaining_tracked)
        return _AbstractTensor(out_shape, False, new_tracked, x.deps, x.hess)

    n_edge = out_shape[0]
    # Fast path (MLIP / GNN standard): single selected axis (usually 0) and no remaining tracked axes.
    if len(selected_tracked) == 1 and not remaining_tracked:
        sel_axis = selected_tracked[0]
        mapping = maps[axes.index(sel_axis)]
        if n_edge > max_tracked_cells:
            raise _DenseFallback("select_cell_budget_exceeded")
        idx_list = mapping.tolist()
        return _AbstractTensor(
            shape=out_shape,
            is_const=False,
            tracked_axes=(0,),
            deps=tuple(x.deps[i] for i in idx_list),
            hess=tuple(x.hess[i] for i in idx_list),
        )

    new_tracked = (0, *(rem_pos[a] for a in remaining_tracked))
    rem_shape = tuple(x.shape[a] for a in remaining_tracked)
    n_rem = math.prod(rem_shape) if rem_shape else 1
    if n_edge * n_rem > max_tracked_cells:
        raise _DenseFallback("select_cell_budget_exceeded")

    axis_to_map = {a: m.tolist() for a, m in zip(axes, maps, strict=True)}
    in_idx = np.arange(len(x.deps), dtype=np.intp).reshape(x.tracked_shape)
    out_deps: list[int] = []
    out_hess: list[typing.Any] = []
    for e in range(n_edge):
        sel_tuple = tuple(
            axis_to_map[a][e] if a in selected_set else slice(None)
            for a in x.tracked_axes
        )
        sub = np.asarray(in_idx[sel_tuple]).ravel()
        for src_i in sub.tolist():
            out_deps.append(x.deps[src_i])
            out_hess.append(x.hess[src_i])
    return _AbstractTensor(
        shape=out_shape,
        is_const=False,
        tracked_axes=new_tracked,
        deps=tuple(out_deps),
        hess=tuple(out_hess),
    )


def _apply_runtime_indexed_scatter_add(
    x: _AbstractTensor,
    axes: tuple[int, ...],
    maps: Sequence[np.ndarray],
    out_shape: tuple[int, ...],
    max_tracked_cells: int,
) -> _AbstractTensor:
    if x.is_const:
        return _AbstractTensor.constant(out_shape)
    for axis, mapping in zip(axes, maps, strict=True):
        if mapping.size > 0 and (
            int(np.min(mapping)) < 0 or int(np.max(mapping)) >= out_shape[axis]
        ):
            raise _DenseFallback("runtime_indexed_scatter_add_out_of_bounds")

    selected_set = set(axes)
    rem_out_axes = [a for a in range(len(out_shape)) if a not in selected_set]
    # Source axis 0 is the edge/runtime domain; source axis k >= 1 maps to rem_out_axes[k - 1].
    rem_tracked_src = [a for a in x.tracked_axes if a != 0]
    rem_tracked_out = [rem_out_axes[a - 1] for a in rem_tracked_src]
    out_tracked = tuple(sorted(set(axes) | set(rem_tracked_out)))
    out_tracked_shape = tuple(out_shape[a] for a in out_tracked)
    n_out = math.prod(out_tracked_shape)
    if n_out > max_tracked_cells:
        raise _DenseFallback("scatter_cell_budget_exceeded")

    n_edge = x.shape[0]
    # Fast path (MLIP / GNN standard): scatter along single axis into target with no remaining tracked axes.
    if len(axes) == 1 and not rem_tracked_src:
        xd, xh = _expand_to_axes(x, (0,), max_tracked_cells)
        out_deps = [0] * n_out
        out_hess: list[typing.Any] = [None] * n_out
        for e, dst_i in enumerate(maps[0].tolist()):
            d = xd[e]
            if d:
                out_deps[dst_i] |= d
            hv = xh[e]
            if hv is not None:
                out_hess[dst_i] = _hess_union(out_hess[dst_i], hv)
        return _AbstractTensor(
            shape=out_shape,
            is_const=False,
            tracked_axes=out_tracked,
            deps=tuple(out_deps),
            hess=tuple(out_hess),
        )

    src_axes = (0, *rem_tracked_src)
    xd, xh = _expand_to_axes(x, src_axes, max_tracked_cells)
    src_idx = np.arange(len(xd), dtype=np.intp).reshape(
        tuple(x.shape[a] for a in src_axes)
    )
    out_idx = np.arange(n_out, dtype=np.intp).reshape(out_tracked_shape)
    axis_to_map = {a: m.tolist() for a, m in zip(axes, maps, strict=True)}

    out_deps = [0] * n_out
    out_hess = [None] * n_out
    for e in range(n_edge):
        src_flat = np.asarray(src_idx[e]).ravel()
        dst_sel = tuple(
            axis_to_map[a][e] if a in selected_set else slice(None) for a in out_tracked
        )
        dst_flat = np.asarray(out_idx[dst_sel]).ravel()
        for di, si in zip(dst_flat.tolist(), src_flat.tolist(), strict=True):
            if xd[si]:
                out_deps[di] |= xd[si]
            if xh[si] is not None:
                out_hess[di] = _hess_union(out_hess[di], xh[si])
    return _AbstractTensor(
        shape=out_shape,
        is_const=False,
        tracked_axes=out_tracked,
        deps=tuple(out_deps),
        hess=tuple(out_hess),
    )


def _apply_runtime_cartesian_select(
    x: _AbstractTensor,
    axes: tuple[int, ...],
    maps: Sequence[np.ndarray],
    out_shape: tuple[int, ...],
    max_tracked_cells: int,
) -> _AbstractTensor:
    if x.is_const:
        return _AbstractTensor.constant(out_shape)
    for axis, mapping in zip(axes, maps, strict=True):
        if mapping.size > 0 and (
            int(np.min(mapping)) < 0 or int(np.max(mapping)) >= x.shape[axis]
        ):
            raise _DenseFallback("runtime_cartesian_select_out_of_bounds")
    cur = x
    for axis, mapping in zip(axes, maps, strict=True):
        cur_shape = list(cur.shape)
        cur_shape[axis] = int(mapping.shape[0])
        if axis in cur.tracked_axes:
            n_after = math.prod(cur_shape[a] for a in cur.tracked_axes)
            if n_after > max_tracked_cells:
                raise _DenseFallback("cartesian_select_cell_budget_exceeded")
        cur = _apply_gather_static(
            cur, axis, tuple(mapping.tolist()), tuple(cur_shape), max_tracked_cells
        )
    return cur


def _apply_runtime_cartesian_scatter_add(
    x: _AbstractTensor,
    axes: tuple[int, ...],
    maps: Sequence[np.ndarray],
    out_shape: tuple[int, ...],
    max_tracked_cells: int,
) -> _AbstractTensor:
    if x.is_const:
        return _AbstractTensor.constant(out_shape)
    for axis, mapping in zip(axes, maps, strict=True):
        if mapping.size > 0 and (
            int(np.min(mapping)) < 0 or int(np.max(mapping)) >= out_shape[axis]
        ):
            raise _DenseFallback("runtime_cartesian_scatter_add_out_of_bounds")
    cur = x
    for axis, mapping in zip(axes, maps, strict=True):
        cur_shape = list(cur.shape)
        cur_shape[axis] = out_shape[axis]
        cur = _apply_scatter_add_static(
            cur, axis, tuple(mapping.tolist()), tuple(cur_shape), max_tracked_cells
        )
    return cur


def _apply_concat(
    inputs: Sequence[_AbstractTensor],
    axis: int,
    out_shape: tuple[int, ...],
    max_tracked_cells: int,
) -> _AbstractTensor:
    if all(t.is_const for t in inputs):
        return _AbstractTensor.constant(out_shape)
    # If none of the operands varies along `axis` (e.g. concatenating feature channels
    # of shape (N, F1) and (N, F2) along axis=1), taking the cellwise union across
    # non-`axis` tracked axes is sound and avoids expanding across feature channels.
    if not any(axis in t.tracked_axes for t in inputs):
        merged_axes = tuple(
            sorted({ax for t in inputs if not t.is_const for ax in t.tracked_axes})
        )
        n_out = math.prod(out_shape[a] for a in merged_axes) if merged_axes else 1
        if n_out > max_tracked_cells:
            raise _DenseFallback("concat_cell_budget_exceeded")
        acc_deps = [0] * n_out
        acc_hess: list[typing.Any] = [None] * n_out
        for t in inputs:
            if t.is_const:
                continue
            td, th = _expand_to_axes(t, merged_axes, max_tracked_cells)
            for i in range(n_out):
                if td[i]:
                    acc_deps[i] |= td[i]
                if th[i] is not None:
                    acc_hess[i] = _hess_union(acc_hess[i], th[i])
        return _AbstractTensor(
            shape=out_shape,
            is_const=False,
            tracked_axes=merged_axes,
            deps=tuple(acc_deps),
            hess=tuple(acc_hess),
        )

    # Otherwise track `axis` explicitly and concatenate cells along `axis`.
    merged_axes = tuple(
        sorted({axis} | {ax for t in inputs if not t.is_const for ax in t.tracked_axes})
    )
    out_tracked_shape = tuple(out_shape[a] for a in merged_axes)
    n_out = math.prod(out_tracked_shape)
    if n_out > max_tracked_cells:
        raise _DenseFallback("concat_cell_budget_exceeded")
    ax_pos = merged_axes.index(axis)
    out_idx = np.arange(n_out, dtype=np.intp).reshape(out_tracked_shape)
    out_deps = [0] * n_out
    out_hess: list[typing.Any] = [None] * n_out
    offset = 0
    for t in inputs:
        extent = t.shape[axis]
        if not t.is_const and extent > 0:
            td, th = _expand_to_axes(t, merged_axes, max_tracked_cells)
            dst_slice = [slice(None)] * len(merged_axes)
            dst_slice[ax_pos] = slice(offset, offset + extent)
            dst_flat = out_idx[tuple(dst_slice)].ravel()
            for di, si in zip(dst_flat.tolist(), range(len(td)), strict=True):
                out_deps[di] = td[si]
                out_hess[di] = th[si]
        offset += extent
    return _AbstractTensor(
        shape=out_shape,
        is_const=False,
        tracked_axes=merged_axes,
        deps=tuple(out_deps),
        hess=tuple(out_hess),
    )


def _apply_einsum(
    operands: Sequence[_AbstractTensor],
    labels: tuple[tuple[int, ...], ...],
    output_labels: tuple[int, ...],
    out_shape: tuple[int, ...],
    *,
    full_mask: int,
    n_atoms: int,
    max_tracked_cells: int,
) -> _AbstractTensor:
    active = [
        (op, lbls) for op, lbls in zip(operands, labels, strict=True) if not op.is_const
    ]
    if not active:
        return _AbstractTensor.constant(out_shape)

    # Determine label extents from operand shapes.
    domains: dict[int, int] = {}
    for op, lbls in zip(operands, labels, strict=True):
        for lbl, dim in zip(lbls, op.shape, strict=True):
            domains[lbl] = dim

    active_labels_set: set[int] = set()
    for op, lbls in active:
        for ax in op.tracked_axes:
            active_labels_set.add(lbls[ax])

    # Fast path: single non-constant operand (linear projection / contraction like h @ W).
    if len(active) == 1:
        op, lbls = active[0]
        if not active_labels_set:
            return _AbstractTensor(out_shape, False, (), op.deps, op.hess)
        # Check if every tracked label appears once in op and appears in output_labels
        # (e.g. einsum("nf,fg->ng", h, W) -> zero-cost identity transfer!).
        tracked_lbls = [lbls[ax] for ax in op.tracked_axes]
        if len(tracked_lbls) == len(set(tracked_lbls)) and all(
            lbl in output_labels for lbl in tracked_lbls
        ):
            out_pos = [output_labels.index(lbl) for lbl in tracked_lbls]
            paired = sorted(zip(out_pos, range(len(tracked_lbls)), strict=True))
            new_tracked = tuple(p[0] for p in paired)
            perm = tuple(p[1] for p in paired)
            if perm == tuple(range(len(perm))):
                return _AbstractTensor(out_shape, False, new_tracked, op.deps, op.hess)
            idx = (
                np.arange(len(op.deps), dtype=np.intp)
                .reshape(op.tracked_shape)
                .transpose(perm)
                .ravel()
            )
            return _AbstractTensor(
                shape=out_shape,
                is_const=False,
                tracked_axes=new_tracked,
                deps=tuple(op.deps[int(i)] for i in idx),
                hess=tuple(op.hess[int(i)] for i in idx),
            )

    # General multilinear einsum over only the active (varying) labels!
    # Labels along which every operand is uniform are idempotent under set union.
    out_tracked_axes = tuple(
        ax for ax, lbl in enumerate(output_labels) if lbl in active_labels_set
    )
    out_tracked_labels = tuple(output_labels[ax] for ax in out_tracked_axes)
    red_tracked_labels = tuple(
        lbl for lbl in sorted(active_labels_set) if lbl not in output_labels
    )
    all_iter_labels = out_tracked_labels + red_tracked_labels
    iter_shape = tuple(domains[lbl] for lbl in all_iter_labels)
    total_work = math.prod(iter_shape) if iter_shape else 1
    out_tracked_shape = tuple(domains[lbl] for lbl in out_tracked_labels)
    n_out = math.prod(out_tracked_shape) if out_tracked_shape else 1
    if total_work > max_tracked_cells or n_out > max_tracked_cells:
        raise _DenseFallback("einsum_cell_budget_exceeded")

    lbl_pos = {lbl: pos for pos, lbl in enumerate(all_iter_labels)}
    # Precompute strides for each active operand's tracked axes.
    op_infos: list[tuple[_AbstractTensor, tuple[tuple[int, int], ...]]] = []
    for op, lbls in active:
        strides: list[int] = [1] * len(op.tracked_axes)
        run = 1
        for k in range(len(op.tracked_axes) - 1, -1, -1):
            strides[k] = run
            run *= op.shape[op.tracked_axes[k]]
        mapping = tuple(
            (lbl_pos[lbls[ax]], st)
            for ax, st in zip(op.tracked_axes, strides, strict=True)
        )
        op_infos.append((op, mapping))

    n_out_lbls = len(out_tracked_labels)
    out_strides: list[int] = [1] * n_out_lbls
    run = 1
    for k in range(n_out_lbls - 1, -1, -1):
        out_strides[k] = run
        run *= out_tracked_shape[k]

    out_deps = [0] * n_out
    out_hess: list[typing.Any] = [None] * n_out
    for coord in np.ndindex(iter_shape) if iter_shape else ((),):
        out_flat = sum(coord[k] * out_strides[k] for k in range(n_out_lbls))
        prod_dep = 0
        prod_hess: typing.Any = None
        term_deps: list[int] = []
        for op, mapping in op_infos:
            src_flat = sum(coord[p] * st for p, st in mapping)
            d = op.deps[src_flat]
            hv = op.hess[src_flat]
            prod_dep |= d
            if hv is not None:
                prod_hess = _hess_union(prod_hess, hv)
            if d:
                term_deps.append(d)
        # Multilinear product couples every pair of distinct coordinate-dependent operands.
        for i in range(len(term_deps)):
            di = term_deps[i]
            for j in range(i + 1, len(term_deps)):
                prod_hess = _hess_add_outer(
                    prod_hess, di, term_deps[j], full_mask, n_atoms
                )
        out_deps[out_flat] |= prod_dep
        if prod_hess is not None:
            out_hess[out_flat] = _hess_union(out_hess[out_flat], prod_hess)

    return _AbstractTensor(
        shape=out_shape,
        is_const=False,
        tracked_axes=out_tracked_axes,
        deps=tuple(out_deps),
        hess=tuple(out_hess),
    )


def _hess_dict_to_adjacency(
    hess_val: typing.Any,
    n_atoms: int,
) -> np.ndarray:
    if hess_val is None:
        return np.zeros((n_atoms, n_atoms), dtype=np.bool_)
    if hess_val is _DENSE_HESS:
        return np.ones((n_atoms, n_atoms), dtype=np.bool_)
    adj = np.zeros((n_atoms, n_atoms), dtype=np.bool_)
    assert isinstance(hess_val, dict)
    for row, mask in hess_val.items():
        m = mask
        while m:
            lsb = m & -m
            col = lsb.bit_length() - 1
            adj[row, col] = True
            adj[col, row] = True
            m ^= lsb
    return adj


def infer_hessian_support(
    program: Program,
    feeds: Mapping[str, typing.Any],
    *,
    coord_input: str = "coord",
    energy_output: str | None = None,
    max_tracked_cells: int = 65536,
) -> HessianSupport:
    """Infer a sound conservative structural Hessian support from a TensorIR ``Program``.

    Propagates first-order atom dependencies ``D`` and second-order mixed atom pair
    couplings ``H`` forward through the energy subgraph. Preserves all structurally
    reachable entries regardless of current numeric weight values or cancellation.
    Falls back conservatively to full dense support (``eligible=False``) whenever an
    unsupported op, coordinate-dependent index map, or dense coupling is encountered.
    """
    out_name = _resolve_energy_output(program, energy_output)
    root = program.outputs[out_name]
    if root.spec.size != 1:
        raise ValueError(
            f"energy output {out_name!r} must be a scalar (size 1), got shape {root.spec.shape}"
        )

    live_nodes = _reachable_nodes(root)
    coord_nodes = [
        nd for nd in live_nodes if nd.op == "input" and nd.attrs["name"] == coord_input
    ]
    if not coord_nodes:
        # Energy does not depend on coord_input at all -> empty Hessian support!
        if coord_input in feeds:
            coord_shape = tuple(int(d) for d in np.asarray(feeds[coord_input]).shape)
        else:
            # Check all program nodes (even dead) for coord_input shape.
            all_coord = [
                nd
                for nd in program.nodes
                if nd.op == "input" and nd.attrs["name"] == coord_input
            ]
            if not all_coord:
                raise ValueError(
                    f"coordinate input {coord_input!r} not found in program"
                )
            coord_shape = all_coord[0].spec.shape
        n_atoms = coord_shape[0] if coord_shape else 1
        sig = _compute_program_topology_signature(
            program, out_name, coord_input, coord_shape, live_nodes, feeds
        )
        return HessianSupport(
            coord_shape=coord_shape,
            granularity="atom",
            adjacency=np.zeros((n_atoms, n_atoms), dtype=np.bool_),
            eligible=True,
            fallback_reason=None,
            source="inferred",
            topology_signature=sig,
        )

    coord_shape = coord_nodes[0].spec.shape
    n_atoms = coord_shape[0] if coord_shape else 1
    full_mask = (1 << n_atoms) - 1
    sig = _compute_program_topology_signature(
        program, out_name, coord_input, coord_shape, live_nodes, feeds
    )

    states: dict[Node, _AbstractTensor] = {}
    int64_memo: dict[Node, np.ndarray] = {}

    try:
        for nd in live_nodes:
            op = nd.op
            shape = nd.spec.shape
            a = nd.attrs

            if op == "input":
                if a["name"] == coord_input:
                    if len(coord_shape) == 0:
                        states[nd] = _AbstractTensor.uniform((), 1, None)
                    else:
                        if n_atoms > max_tracked_cells:
                            raise _DenseFallback("atom_count_exceeds_tracked_budget")
                        states[nd] = _AbstractTensor(
                            shape=shape,
                            is_const=False,
                            tracked_axes=(0,),
                            deps=tuple(1 << i for i in range(n_atoms)),
                            hess=(None,) * n_atoms,
                        )
                else:
                    states[nd] = _AbstractTensor.constant(shape)
                continue

            if op in _NON_DIFF_OPS:
                states[nd] = _AbstractTensor.constant(shape)
                continue

            in_states = [states[child] for child in nd.inputs]

            if op == "cast":
                states[nd] = in_states[0]
            elif op == "where":
                # AD treats condition as non-differentiable branch selector;
                # unioning both value branches conservatively covers all switches.
                states[nd] = _apply_elementwise_union(
                    (in_states[1], in_states[2]), shape, max_tracked_cells
                )
            elif op == "add":
                # Preserve all operands with nonzero static coefficients even if
                # runtime weights or identical subexpressions numerically cancel.
                terms = [
                    st
                    for st, coeff in zip(in_states, a["coefficients"], strict=True)
                    if coeff[0] != 0
                ]
                states[nd] = _apply_elementwise_union(terms, shape, max_tracked_cells)
            elif op == "multiply":
                states[nd] = _apply_bilinear_or_divide(
                    in_states[0],
                    in_states[1],
                    shape,
                    is_divide=False,
                    full_mask=full_mask,
                    n_atoms=n_atoms,
                    max_tracked_cells=max_tracked_cells,
                )
            elif op == "divide":
                states[nd] = _apply_bilinear_or_divide(
                    in_states[0],
                    in_states[1],
                    shape,
                    is_divide=True,
                    full_mask=full_mask,
                    n_atoms=n_atoms,
                    max_tracked_cells=max_tracked_cells,
                )
            elif op in _UNARY_NONLINEAR_OPS:
                states[nd] = _apply_unary_nonlinear(in_states[0], full_mask, n_atoms)
            elif op == "power":
                num, den = a["exponent"]
                if num == 0:
                    states[nd] = _AbstractTensor.constant(shape)
                elif num == den:
                    states[nd] = in_states[0]
                else:
                    states[nd] = _apply_unary_nonlinear(
                        in_states[0], full_mask, n_atoms
                    )
            elif op == "atan2":
                merged = _apply_elementwise_union(in_states, shape, max_tracked_cells)
                states[nd] = _apply_unary_nonlinear(merged, full_mask, n_atoms)
            elif op == "cubic_spline_1d":
                if not in_states[1].is_const:
                    raise _DenseFallback("coord_dependent_spline_table")
                x_nl = _apply_unary_nonlinear(in_states[0], full_mask, n_atoms)
                states[nd] = _AbstractTensor(
                    shape=shape,
                    is_const=x_nl.is_const,
                    tracked_axes=x_nl.tracked_axes,
                    deps=x_nl.deps,
                    hess=x_nl.hess,
                )
            elif op == "scaled_bilinear":
                if all(st.is_const for st in in_states):
                    states[nd] = _AbstractTensor.constant(shape)
                else:
                    merged = _apply_elementwise_union(
                        in_states, shape, max_tracked_cells
                    )
                    states[nd] = _apply_unary_nonlinear(merged, full_mask, n_atoms)
            elif op == "transpose":
                states[nd] = _apply_transpose(in_states[0], tuple(a["axes"]), shape)
            elif op == "broadcast":
                states[nd] = _apply_broadcast(in_states[0], tuple(a["axes"]), shape)
            elif op == "reduce":
                states[nd] = _apply_reduce_sum(in_states[0], tuple(a["axes"]), shape)
            elif op == "slice":
                states[nd] = _apply_slice(in_states[0], tuple(a["ranges"]), shape)
            elif op == "reshape":
                states[nd] = _apply_reshape(in_states[0], shape, max_tracked_cells)
            elif op in ("gather", "indexed_gather"):
                states[nd] = _apply_gather_static(
                    in_states[0],
                    int(a["axis"]),
                    tuple(a["positions"]),
                    shape,
                    max_tracked_cells,
                )
            elif op == "scatter_add":
                states[nd] = _apply_scatter_add_static(
                    in_states[0],
                    int(a["axis"]),
                    tuple(a["positions"]),
                    shape,
                    max_tracked_cells,
                )
            elif op == "segment_sum":
                states[nd] = _apply_segment_sum(
                    in_states[0],
                    int(a["axis"]),
                    np.asarray(a["offsets"], dtype=np.int64),
                    shape,
                    max_tracked_cells,
                )
            elif op == "runtime_segment_sum":
                offsets = _eval_int64_node(nd.inputs[1], feeds, int64_memo, coord_input)
                states[nd] = _apply_segment_sum(
                    in_states[0], int(a["axis"]), offsets, shape, max_tracked_cells
                )
            elif op == "runtime_segment_broadcast":
                offsets = _eval_int64_node(nd.inputs[1], feeds, int64_memo, coord_input)
                states[nd] = _apply_segment_broadcast(
                    in_states[0], int(a["axis"]), offsets, shape, max_tracked_cells
                )
            elif op == "runtime_indexed_select":
                maps = [
                    _eval_int64_node(m_nd, feeds, int64_memo, coord_input)
                    for m_nd in nd.inputs[1:]
                ]
                states[nd] = _apply_runtime_indexed_select(
                    in_states[0], tuple(a["axes"]), maps, shape, max_tracked_cells
                )
            elif op == "runtime_indexed_scatter_add":
                maps = [
                    _eval_int64_node(m_nd, feeds, int64_memo, coord_input)
                    for m_nd in nd.inputs[1:]
                ]
                states[nd] = _apply_runtime_indexed_scatter_add(
                    in_states[0], tuple(a["axes"]), maps, shape, max_tracked_cells
                )
            elif op == "runtime_cartesian_select":
                maps = [
                    _eval_int64_node(m_nd, feeds, int64_memo, coord_input)
                    for m_nd in nd.inputs[1:]
                ]
                states[nd] = _apply_runtime_cartesian_select(
                    in_states[0], tuple(a["axes"]), maps, shape, max_tracked_cells
                )
            elif op == "runtime_cartesian_scatter_add":
                maps = [
                    _eval_int64_node(m_nd, feeds, int64_memo, coord_input)
                    for m_nd in nd.inputs[1:]
                ]
                states[nd] = _apply_runtime_cartesian_scatter_add(
                    in_states[0], tuple(a["axes"]), maps, shape, max_tracked_cells
                )
            elif op == "concat":
                states[nd] = _apply_concat(
                    in_states, int(a["axis"]), shape, max_tracked_cells
                )
            elif op == "einsum":
                states[nd] = _apply_einsum(
                    in_states,
                    tuple(tuple(lbls) for lbls in a["labels"]),
                    tuple(a["output"]),
                    shape,
                    full_mask=full_mask,
                    n_atoms=n_atoms,
                    max_tracked_cells=max_tracked_cells,
                )
            elif op == "grouped_einsum":
                lhs_st, rhs_st = in_states[0], in_states[1]
                if lhs_st.is_const and rhs_st.is_const:
                    states[nd] = _AbstractTensor.constant(shape)
                else:
                    offsets = _eval_int64_node(
                        nd.inputs[2], feeds, int64_memo, coord_input
                    )
                    elem_lbl = (
                        max((lbl for row in a["labels"] for lbl in row), default=-1) + 1
                    )
                    per_elem_shape = (nd.inputs[0].spec.shape[0], *shape[1:])
                    per_elem = _apply_einsum(
                        (lhs_st, rhs_st),
                        ((elem_lbl, *a["labels"][0]), (elem_lbl, *a["labels"][1])),
                        (elem_lbl, *a["output"]),
                        per_elem_shape,
                        full_mask=full_mask,
                        n_atoms=n_atoms,
                        max_tracked_cells=max_tracked_cells,
                    )
                    states[nd] = _apply_segment_sum(
                        per_elem, 0, offsets, shape, max_tracked_cells
                    )
            else:
                if all(st.is_const for st in in_states):
                    states[nd] = _AbstractTensor.constant(shape)
                else:
                    raise _DenseFallback(f"unsupported_op:{op}")
    except _DenseFallback as fb:
        return HessianSupport(
            coord_shape=coord_shape,
            granularity="atom",
            adjacency=np.ones((n_atoms, n_atoms), dtype=np.bool_),
            eligible=False,
            fallback_reason=fb.reason,
            source="inferred",
            topology_signature=sig,
        )

    root_state = states[root]
    if root_state.is_const:
        adj = np.zeros((n_atoms, n_atoms), dtype=np.bool_)
        return HessianSupport(
            coord_shape=coord_shape,
            granularity="atom",
            adjacency=adj,
            eligible=True,
            fallback_reason=None,
            source="inferred",
            topology_signature=sig,
        )

    # Energy output has size 1, so union across its (at most 1) tracked cell.
    final_hess: typing.Any = None
    for hv in root_state.hess:
        if hv is not None:
            final_hess = _hess_union(final_hess, hv)

    if final_hess is _DENSE_HESS:
        return HessianSupport(
            coord_shape=coord_shape,
            granularity="atom",
            adjacency=np.ones((n_atoms, n_atoms), dtype=np.bool_),
            eligible=False,
            fallback_reason="dense_coupling",
            source="inferred",
            topology_signature=sig,
        )

    adj = _hess_dict_to_adjacency(final_hess, n_atoms)
    if n_atoms > 0 and bool(np.all(adj)):
        return HessianSupport(
            coord_shape=coord_shape,
            granularity="atom",
            adjacency=adj,
            eligible=False,
            fallback_reason="dense_coupling",
            source="inferred",
            topology_signature=sig,
        )
    return HessianSupport(
        coord_shape=coord_shape,
        granularity="atom",
        adjacency=adj,
        eligible=True,
        fallback_reason=None,
        source="inferred",
        topology_signature=sig,
    )


# ---------------------------------------------------------------------------
# Column-Intersection Graph Coloring & Verification
# ---------------------------------------------------------------------------


def verify_support_coloring(
    support: HessianSupport | np.ndarray,
    colors: Sequence[int] | np.ndarray,
) -> None:
    """Explicitly verify that no two supported columns in any row share a color.

    Raises :class:`ValueError` with the exact colliding ``(row, col1, col2, color)``
    if the coloring is invalid or under-colors any active column.
    """
    adj = (
        support.adjacency
        if isinstance(support, HessianSupport)
        else np.asarray(support, dtype=np.bool_)
    )
    if adj.ndim != 2:
        raise ValueError(f"support adjacency must be 2D, got shape {adj.shape}")
    n_rows, n_cols = adj.shape
    c_arr = np.asarray(colors)
    if (
        c_arr.ndim != 1
        or c_arr.shape[0] != n_cols
        or not np.issubdtype(c_arr.dtype, np.integer)
    ):
        raise ValueError(
            f"colors must be a 1D integer array of length {n_cols}, got shape {c_arr.shape}"
        )

    c_list = [int(v) for v in c_arr.tolist()]
    for r in range(n_rows):
        seen: dict[int, int] = {}
        cols = np.nonzero(adj[r])[0]
        for col in cols.tolist():
            color = c_list[col]
            if color < 0:
                raise ValueError(
                    f"active supported column {col} (present in row {r}) has invalid color {color}"
                )
            prev = seen.get(color)
            if prev is not None:
                raise ValueError(
                    f"coloring collision at row {r}: columns {prev} and {col} both "
                    f"appear in support and share color {color}"
                )
            seen[color] = col


def _build_conflict_bitmasks(adj: np.ndarray) -> tuple[list[int], list[int]]:
    """Build column-intersection adjacency bitmasks in ``O(nnz)`` bitwise ops.

    Returns ``(conflict_masks, active_cols)``. Two active columns conflict iff
    there exists a row where both are supported.
    """
    n_rows, n_cols = adj.shape
    conflict = [0] * n_cols
    col_active = [False] * n_cols
    for r in range(n_rows):
        cols = np.nonzero(adj[r])[0].tolist()
        if not cols:
            continue
        row_mask = 0
        for c in cols:
            row_mask |= 1 << c
            col_active[c] = True
        for c in cols:
            conflict[c] |= row_mask
    for c in range(n_cols):
        conflict[c] &= ~(1 << c)
    active_cols = [c for c, flag in enumerate(col_active) if flag]
    return conflict, active_cols


def _greedy_color_in_order(
    conflict: list[int],
    order: list[int],
    n_cols: int,
) -> tuple[list[int], int]:
    """Assign each vertex in ``order`` the smallest non-conflicting color >= 0."""
    colors = [-1] * n_cols
    used_color_bits = [0] * n_cols
    max_color = -1
    for v in order:
        # Lowest unset bit of used_color_bits[v] is the smallest available color.
        forbidden = used_color_bits[v]
        free_bit = (~forbidden) & (forbidden + 1)
        color = free_bit.bit_length() - 1
        colors[v] = color
        max_color = max(max_color, color)
        color_bit = 1 << color
        nb = conflict[v]
        while nb:
            lsb = nb & -nb
            u = lsb.bit_length() - 1
            used_color_bits[u] |= color_bit
            nb ^= lsb
    return colors, max_color + 1


def _smallest_last_order(conflict: list[int], active_cols: list[int]) -> list[int]:
    """Compute Smallest-Last vertex ordering (provably optimal on chordal/band graphs)."""
    if not active_cols:
        return []
    n_active = len(active_cols)
    deg = {v: conflict[v].bit_count() for v in active_cols}
    max_deg = max(deg.values(), default=0)
    buckets: list[list[int]] = [[] for _ in range(max_deg + 1)]
    for v in active_cols:
        buckets[deg[v]].append(v)
    removed = [False] * len(conflict)
    removal_order: list[int] = []
    cur_min = 0
    while len(removal_order) < n_active:
        while cur_min <= max_deg and not buckets[cur_min]:
            cur_min += 1
        v = buckets[cur_min].pop()
        if removed[v] or deg[v] != cur_min:
            continue
        removed[v] = True
        removal_order.append(v)
        nb = conflict[v]
        while nb:
            lsb = nb & -nb
            u = lsb.bit_length() - 1
            nb ^= lsb
            if not removed[u]:
                new_d = deg[u] - 1
                deg[u] = new_d
                buckets[new_d].append(u)
                cur_min = min(cur_min, new_d)
    removal_order.reverse()
    return removal_order


def _dsatur_color(
    conflict: list[int],
    active_cols: list[int],
    n_cols: int,
) -> tuple[list[int], int]:
    """Deterministic DSATUR coloring (highest saturation, tie-break max degree, min index)."""
    colors = [-1] * n_cols
    if not active_cols:
        return colors, 0
    used_bits = [0] * n_cols
    sat = [0] * n_cols
    deg = [conflict[v].bit_count() for v in range(n_cols)]
    remaining = set(active_cols)
    max_color = -1
    while remaining:
        v = max(remaining, key=lambda u: (sat[u], deg[u], -u))
        remaining.remove(v)
        forbidden = used_bits[v]
        free_bit = (~forbidden) & (forbidden + 1)
        color = free_bit.bit_length() - 1
        colors[v] = color
        max_color = max(max_color, color)
        color_bit = 1 << color
        nb = conflict[v]
        while nb:
            lsb = nb & -nb
            u = lsb.bit_length() - 1
            nb ^= lsb
            if u in remaining and not (used_bits[u] & color_bit):
                used_bits[u] |= color_bit
                sat[u] += 1
    return colors, max_color + 1


def color_column_intersection_graph(
    support: HessianSupport | np.ndarray,
    *,
    verify: bool = True,
) -> tuple[np.ndarray, int]:
    """Color the column-intersection conflict graph of a structural support matrix.

    Runs Smallest-Last greedy coloring and (for ``<= 4096`` active columns) DSATUR,
    selects the coloring using fewer colors, and optionally verifies zero collisions
    via :func:`verify_support_coloring`. Inactive columns receive color ``-1``.
    """
    adj = (
        support.adjacency
        if isinstance(support, HessianSupport)
        else np.asarray(support, dtype=np.bool_)
    )
    if adj.ndim != 2:
        raise ValueError(f"support adjacency must be 2D, got shape {adj.shape}")
    _, n_cols = adj.shape
    conflict, active_cols = _build_conflict_bitmasks(adj)
    if not active_cols:
        colors_arr = np.full(n_cols, -1, dtype=np.int64)
        if verify:
            verify_support_coloring(adj, colors_arr)
        return colors_arr, 0

    sl_order = _smallest_last_order(conflict, active_cols)
    best_colors, best_k = _greedy_color_in_order(conflict, sl_order, n_cols)

    if len(active_cols) <= 4096:
        ds_colors, ds_k = _dsatur_color(conflict, active_cols, n_cols)
        if ds_k < best_k:
            best_colors, best_k = ds_colors, ds_k

    colors_arr = np.asarray(best_colors, dtype=np.int64)
    if verify:
        verify_support_coloring(adj, colors_arr)
    return colors_arr, best_k


# ---------------------------------------------------------------------------
# Planning, Caching & Automatic Fallback
# ---------------------------------------------------------------------------


def _build_fallback_plan(
    support: HessianSupport,
    *,
    reason: str,
    planning_time_s: float,
    cache_hit: bool = False,
) -> HessianColoringPlan:
    d = support.full_directions
    return HessianColoringPlan(
        support=support,
        coord_shape=support.coord_shape,
        granularity="coord",
        colors=np.arange(d, dtype=np.int64),
        num_atom_colors=None,
        num_colors=d,
        full_directions=d,
        used_coloring=False,
        fallback_reason=reason,
        planning_time_s=planning_time_s,
        cache_hit=cache_hit,
        topology_signature=support.topology_signature,
    )


def plan_hessian_coloring(
    program: Program | None = None,
    feeds: Mapping[str, typing.Any] | None = None,
    *,
    coord_input: str = "coord",
    energy_output: str | None = None,
    coord_shape: Sequence[int] | None = None,
    explicit_support: typing.Any = None,
    granularity: typing.Literal["auto", "block", "atom", "coord"] = "auto",
    cache: HessianColoringCache | None = None,
    use_cache: bool = True,
    max_tracked_cells: int = 65536,
    allow_superset_cache: bool = False,
) -> HessianColoringPlan:
    """Build (or retrieve from cache) a verified :class:`HessianColoringPlan`.

    Either ``explicit_support`` (with ``coord_shape`` or ``program``) OR
    ``(program, feeds)`` for automatic TensorIR support inference must be provided.
    Automatically falls back to full basis directions when the inferred support is
    dense/ineligible or when coloring yields no reduction (``num_colors >= D``).
    """
    t0 = time.perf_counter()
    if granularity not in ("auto", "block", "atom", "coord"):
        raise ValueError(
            f"granularity must be 'auto', 'block', 'atom', or 'coord', got {granularity!r}"
        )
    active_cache = (
        _DEFAULT_COLORING_CACHE
        if (use_cache and cache is None)
        else (cache if use_cache else None)
    )

    cache_key: tuple[typing.Any, ...] | None = None
    support: HessianSupport

    if explicit_support is not None:
        if coord_shape is None:
            if program is not None:
                c_nodes = [
                    nd
                    for nd in program.nodes
                    if nd.op == "input" and nd.attrs["name"] == coord_input
                ]
                if not c_nodes:
                    raise ValueError(
                        f"coord_input {coord_input!r} not found in program; pass coord_shape"
                    )
                c_shape = c_nodes[0].spec.shape
            elif feeds is not None and coord_input in feeds:
                c_shape = tuple(int(d) for d in np.asarray(feeds[coord_input]).shape)
            else:
                raise ValueError(
                    "coord_shape is required when explicit_support is provided without program/feeds"
                )
        else:
            c_shape = tuple(int(d) for d in coord_shape)

        support = validate_explicit_hessian_support(
            explicit_support, c_shape, granularity=granularity
        )
        cache_key = (
            "explicit",
            support.coord_shape,
            support.granularity,
            support.topology_signature,
        )
        if active_cache is not None:
            cached = active_cache.get(cache_key)
            if cached is not None:
                return replace(
                    cached,
                    planning_time_s=time.perf_counter() - t0,
                    cache_hit=True,
                )
    else:
        if program is None or feeds is None:
            raise ValueError(
                "must provide either explicit_support or both (program, feeds)"
            )
        out_name = _resolve_energy_output(program, energy_output)
        live_nodes = _reachable_nodes(program.outputs[out_name])
        c_nodes = [
            nd
            for nd in live_nodes
            if nd.op == "input" and nd.attrs["name"] == coord_input
        ]
        if c_nodes:
            c_shape = c_nodes[0].spec.shape
        elif coord_shape is not None:
            c_shape = tuple(int(d) for d in coord_shape)
        elif coord_input in feeds:
            c_shape = tuple(int(d) for d in np.asarray(feeds[coord_input]).shape)
        else:
            all_c = [
                nd
                for nd in program.nodes
                if nd.op == "input" and nd.attrs["name"] == coord_input
            ]
            if not all_c:
                raise ValueError(
                    f"coordinate input {coord_input!r} not found in program"
                )
            c_shape = all_c[0].spec.shape

        inferred_gran: typing.Literal["block", "atom", "coord"] = (
            "coord"
            if granularity == "coord"
            else ("block" if granularity == "block" else "atom")
        )
        topo_sig = _compute_program_topology_signature(
            program, out_name, coord_input, c_shape, live_nodes, feeds
        )
        cache_key = (
            "inferred",
            program.logical_hash,
            out_name,
            coord_input,
            c_shape,
            inferred_gran,
            int(max_tracked_cells),
            topo_sig,
        )
        if active_cache is not None:
            cached = active_cache.get(cache_key)
            if cached is not None:
                return replace(
                    cached,
                    planning_time_s=time.perf_counter() - t0,
                    cache_hit=True,
                )

        support = infer_hessian_support(
            program,
            feeds,
            coord_input=coord_input,
            energy_output=out_name,
            max_tracked_cells=max_tracked_cells,
        )
        if inferred_gran == "coord" and support.granularity in ("block", "atom"):
            support = HessianSupport(
                coord_shape=support.coord_shape,
                granularity="coord",
                adjacency=support.to_coord_mask(),
                eligible=support.eligible,
                fallback_reason=support.fallback_reason,
                source=support.source,
                topology_signature=support.topology_signature,
            )
        elif inferred_gran == "block" and support.granularity == "atom":
            support = HessianSupport(
                coord_shape=support.coord_shape,
                granularity="block",
                adjacency=support.adjacency,
                eligible=support.eligible,
                fallback_reason=support.fallback_reason,
                source=support.source,
                topology_signature=support.topology_signature,
            )

    # Optional validated superset cache reuse (only when explicitly enabled).
    if allow_superset_cache and active_cache is not None and support.eligible:
        superset = active_cache.find_covering_superset(support)
        if superset is not None:
            plan = replace(
                superset,
                planning_time_s=time.perf_counter() - t0,
                cache_hit=True,
            )
            if cache_key is not None:
                active_cache.put(cache_key, plan)
            return plan

    full_d = support.full_directions
    if not support.eligible:
        plan = _build_fallback_plan(
            support,
            reason=support.fallback_reason or "ineligible_support",
            planning_time_s=time.perf_counter() - t0,
        )
    elif support.adjacency.size > 0 and bool(np.all(support.adjacency)):
        plan = _build_fallback_plan(
            support,
            reason="dense_support",
            planning_time_s=time.perf_counter() - t0,
        )
    else:
        unit_colors, num_unit_colors = color_column_intersection_graph(
            support, verify=True
        )
        if support.granularity in ("block", "atom"):
            total_colors = num_unit_colors * support.block_size
            num_atom_colors: int | None = num_unit_colors
        else:
            total_colors = num_unit_colors
            num_atom_colors = None

        if total_colors >= full_d:
            plan = _build_fallback_plan(
                support,
                reason="no_compression_saving",
                planning_time_s=time.perf_counter() - t0,
            )
        else:
            plan = HessianColoringPlan(
                support=support,
                coord_shape=support.coord_shape,
                granularity=support.granularity,
                colors=unit_colors,
                num_atom_colors=num_atom_colors,
                num_colors=total_colors,
                full_directions=full_d,
                used_coloring=True,
                fallback_reason=None,
                planning_time_s=time.perf_counter() - t0,
                cache_hit=False,
                topology_signature=support.topology_signature,
            )

    if active_cache is not None and cache_key is not None:
        active_cache.put(cache_key, plan)
    return plan


# ---------------------------------------------------------------------------
# Exact Support-Masked Target Packing & Compressed Training Driver
# ---------------------------------------------------------------------------


def _normalize_target_matrix(
    hessian_target: typing.Any,
    coord_shape: tuple[int, ...],
    target_layout: typing.Literal["auto", "matrix", "columns"],
) -> np.ndarray:
    """Normalize ``hessian_target`` to 2D ``T_rc`` of shape ``(D, D)`` (row ``r``, col ``c``)."""
    arr = np.asarray(hessian_target)
    d = math.prod(coord_shape) if coord_shape else 1
    c_ndim = len(coord_shape)

    resolved: typing.Literal["matrix", "columns"]
    if target_layout == "auto":
        if c_ndim >= 2 and arr.ndim == 1 + c_ndim and arr.shape == (d, *coord_shape):
            resolved = "columns"
        elif (arr.ndim == 2 * c_ndim and arr.shape == (*coord_shape, *coord_shape)) or (
            arr.ndim == 2 and arr.shape == (d, d)
        ):
            resolved = "matrix"
        else:
            raise ValueError(
                f"hessian_target shape {arr.shape} incompatible with coord_shape={coord_shape} "
                f"(expected ({d}, {d}), ({d}, *{coord_shape}), or (*{coord_shape}, *{coord_shape}))"
            )
    elif target_layout in ("matrix", "columns"):
        resolved = target_layout
    else:
        raise ValueError(
            f"unsupported target_layout {target_layout!r}; expected 'auto', 'matrix', or 'columns'"
        )

    if resolved == "columns":
        if arr.shape != (d, *coord_shape) and arr.shape != (d, d):
            raise ValueError(
                f"target_layout='columns' expects shape {(d, *coord_shape)} or {(d, d)}, got {arr.shape}"
            )
        # In column layout (matching #35), entry [c] is target column c = T[:, c],
        # so reshape(D, D)[c, r] == T[r, c] => transpose to obtain T[r, c].
        return arr.reshape(d, d).T

    if arr.shape != (d, d) and arr.shape != (*coord_shape, *coord_shape):
        raise ValueError(
            f"target_layout='matrix' expects shape {(d, d)} or {(*coord_shape, *coord_shape)}, got {arr.shape}"
        )
    return arr.reshape(d, d)


def pack_hessian_targets(
    hessian_target: typing.Any,
    plan: HessianColoringPlan,
    *,
    dtype: str = "float64",
    target_layout: typing.Literal["auto", "matrix", "columns"] = "auto",
    hessian_weight: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Pack ONLY supported target entries into ``(num_colors, *coord_shape)``.

    Computes ``Y_packed = (T * support_mask) @ S`` (never naive ``T @ S``) so that
    out-of-support reference labels cannot alias into supported color slots, and
    returns the exact out-of-support squared-loss constant
    ``0.5 * hessian_weight * sum(T[~support_mask] ** 2)``.
    """
    if hessian_weight < 0.0:
        raise ValueError(f"hessian_weight must be >= 0, got {hessian_weight}")

    np_dt = np.dtype(dtype)
    t_rc = _normalize_target_matrix(hessian_target, plan.coord_shape, target_layout)
    d = plan.full_directions

    if not plan.used_coloring:
        # Full basis: every (r, c) is directly probed, so out-of-support constant is 0.
        packed = np.asarray(t_rc.T, dtype=np_dt).reshape((d, *plan.coord_shape))
        return packed, 0.0

    coord_mask = plan.support.to_coord_mask()
    coord_colors = plan.coord_colors()
    k = plan.num_colors

    # Pack ONLY supported (row, col) entries into their unique (color, row) slot.
    packed = np.zeros((k, d), dtype=np_dt)
    rows, cols = np.nonzero(coord_mask)
    if rows.size > 0:
        col_colors = coord_colors[cols]
        if np.any(col_colors < 0):
            raise ValueError(
                "verified coloring plan assigned negative color to supported column"
            )
        packed[col_colors, rows] = np.asarray(t_rc[rows, cols], dtype=np_dt)

    # Exact constant contribution of out-of-support target labels (accumulated in fp64).
    t_out = np.asarray(t_rc, dtype=np.float64)[~coord_mask]
    out_of_support_loss = (
        0.5 * float(hessian_weight) * float(np.sum(t_out * t_out))
        if t_out.size > 0 and hessian_weight > 0.0
        else 0.0
    )
    return packed.reshape((k, *plan.coord_shape)), out_of_support_loss


def accumulate_compressed_hessian_training_gradients(
    prog_block: Program,
    active_params: Sequence[str],
    base_feeds: Mapping[str, typing.Any],
    *,
    hessian_target: typing.Any,
    plan: HessianColoringPlan | None = None,
    energy_program: Program | None = None,
    coord_input: str = "coord",
    energy_output: str | None = None,
    explicit_support: typing.Any = None,
    granularity: typing.Literal["auto", "block", "atom", "coord"] = "auto",
    target_layout: typing.Literal["auto", "matrix", "columns"] = "auto",
    hessian_weight: float = 1.0,
    block_size: int = 1,
    dtype: str = "float32",
    cache: HessianColoringCache | None = None,
    use_cache: bool = True,
    max_tracked_cells: int = 65536,
    allow_superset_cache: bool = False,
    runner: typing.Any = None,
    use_compiled: bool = False,
    backend: str = "cpu",
    cache_dir: str | None = None,
    sym_extents: Mapping[str, int] | None = None,
) -> CompressedHessianTrainingResult:
    """Recover exact full Hessian training loss and all parameter gradients via coloring.

    Reuses :func:`generative_compiler.torch_fx.backend.accumulate_directional_training_gradients`
    on the compressed colored directions (counting energy/forces once and zero-masking
    any partial tail block) and adds back the exact out-of-support target constant
    ``0.5 * hessian_weight * sum(T[~support]^2)``.
    """
    from ..torch_fx.backend import accumulate_directional_training_gradients

    t_start = time.perf_counter()
    if hessian_weight < 0.0:
        raise ValueError(f"hessian_weight must be >= 0, got {hessian_weight}")

    if plan is None:
        if explicit_support is None and energy_program is None:
            raise ValueError(
                "must provide one of plan, energy_program, or explicit_support"
            )
        plan = plan_hessian_coloring(
            program=energy_program,
            feeds=base_feeds,
            coord_input=coord_input,
            energy_output=energy_output,
            explicit_support=explicit_support,
            granularity=granularity,
            cache=cache,
            use_cache=use_cache,
            max_tracked_cells=max_tracked_cells,
            allow_superset_cache=allow_superset_cache,
        )

    np_dt = np.dtype(dtype)
    dirs = plan.build_directions(dtype=dtype)
    packed_targets, out_of_support_loss = pack_hessian_targets(
        hessian_target,
        plan,
        dtype=dtype,
        target_layout=target_layout,
        hessian_weight=hessian_weight,
    )

    if hessian_weight == 0.0:
        run_dirs = np.zeros((0, *plan.coord_shape), dtype=np_dt)
        run_targets = np.zeros((0, *plan.coord_shape), dtype=np_dt)
    elif hessian_weight != 1.0:
        scale = np_dt.type(math.sqrt(hessian_weight))
        run_dirs = dirs * scale
        run_targets = packed_targets * scale
    else:
        run_dirs = dirs
        run_targets = packed_targets

    compressed_loss, grads, mem_info = accumulate_directional_training_gradients(
        prog_block,
        active_params,
        base_feeds,
        directions=run_dirs,
        target_columns=run_targets,
        coord_input=coord_input,
        block_size=block_size,
        dtype=dtype,
        runner=runner,
        use_compiled=use_compiled,
        backend=backend,
        cache_dir=cache_dir,
        sym_extents=sym_extents,
    )

    total_loss = float(compressed_loss) + float(out_of_support_loss)
    end_to_end_time_s = time.perf_counter() - t_start
    full_label_bytes = plan.full_directions * plan.full_directions * np_dt.itemsize

    return CompressedHessianTrainingResult(
        loss=total_loss,
        grads=grads,
        plan=plan,
        out_of_support_loss=float(out_of_support_loss),
        num_colors=plan.num_colors,
        full_directions=plan.full_directions,
        compression_ratio=plan.compression_ratio,
        used_coloring=plan.used_coloring,
        fallback_reason=plan.fallback_reason,
        planning_time_s=plan.planning_time_s,
        label_storage_bytes=int(mem_info["reference_label_bytes"]),
        full_label_storage_bytes=int(full_label_bytes),
        workspace_bytes=int(mem_info["workspace_bytes"]),
        end_to_end_time_s=end_to_end_time_s,
        cache_hit=plan.cache_hit,
        n_blocks=int(mem_info["n_blocks"]),
        block_size=int(block_size),
        predicted_matrix_bytes=int(mem_info["predicted_matrix_bytes"]),
    )


__all__ = [
    "CompressedHessianTrainingResult",
    "HessianColoringCache",
    "HessianColoringPlan",
    "HessianSupport",
    "accumulate_compressed_hessian_training_gradients",
    "clear_default_hessian_coloring_cache",
    "color_column_intersection_graph",
    "infer_hessian_support",
    "pack_hessian_targets",
    "plan_hessian_coloring",
    "validate_explicit_hessian_support",
    "verify_support_coloring",
]
