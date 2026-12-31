"""Versioned indexed multi-peer halo exchange descriptor, split-phase overlap lowering,
CPU forward/adjoint simulator, and async/blocking transport abstractions.

This module extends ProgramIR SPMD communication beyond v1 equal-width whole-shard
ring shifts without coupling the core compiler to any domain decomposition algorithm
or communication library (MPI/NCCL/NVSHMEM):

1. :class:`IndexedHaloExchangeDescriptor` (schema
   ``generative_compiler.spmd.indexed_halo.v1``): immutable, validated multi-peer
   gather/scatter-add contract carrying explicit owner/ghost maps, per-peer send/recv
   indices, counts, packed buffer offsets, feature layout, and a content-based
   ``topology_id`` hashing the actual index arrays (so changing a peer row at fixed
   counts invalidates cached plans and triggers rebuild).
2. :func:`lower_indexed_halo_program` & :func:`verify_indexed_halo_lowered_program`:
   lowers one or more indexed halo layers into explicit split-phase SSA
   :class:`ProgramIR` stages (``halo_pack`` -> ``halo_start`` -> ``interior_compute``
   -> ``halo_wait`` -> ``halo_unpack`` -> ``boundary_compute`` -> ``halo_merge``),
   enforces in-flight send/receive buffer lifetime safety through
   :class:`ProgramStoragePlan` + :class:`ProgramArenaPlan`, and emits a verified
   multi-lane :class:`DagSchedule` using :func:`schedule_cuda_dag_lanes`.
3. :func:`simulate_indexed_halo_forward` & :func:`simulate_indexed_halo_adjoint`:
   pure CPU reference simulator executing multi-peer forward gather and reverse
   adjoint scatter-add (accumulating into owner buffers via unbuffered scatter-add so
   multi-peer and repeated periodic ghost adjoints never overwrite local contributions).
4. :class:`IndexedHaloTransport`, :class:`AsyncIndexedHaloTransport`,
   :class:`BlockingIndexedHaloTransport`, and :func:`execute_indexed_halo_layers`:
   pluggable async (threaded, with configurable per-peer/per-layer latency injection)
   and blocking fallback transports over identical payloads, measuring
   ``pack_time_s``, ``bytes_exchanged``, ``exposed_wait_s``, and
   ``total_step_time_s`` separately.
"""

from __future__ import annotations

import json
import math
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Generic, Literal, Protocol, TypeVar

from .dag_schedule import DagOp, DagSchedule, schedule_cuda_dag_lanes
from .layout import DenseLayout
from .program import PlanCall, ProgramBuffer, ProgramIR
from .program_arena import ProgramArenaPlan, plan_program_arena, verify_program_arena
from .program_storage import CallDonationBinding, ProgramStoragePlan
from .provenance import canonical_hash
from .resources import byte_product, checked_bytes

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    import numpy as np  # noqa: TID251

INDEXED_HALO_SCHEMA = "generative_compiler.spmd.indexed_halo.v1"
INDEXED_HALO_LOWERED_SCHEMA = "generative_compiler.spmd.indexed_halo_lowered.v1"

# Standard dense dtype itemsize registry (kept NumPy-free at layer-0 import time).
_DTYPE_ITEMSIZES: Mapping[str, int] = MappingProxyType(
    {
        "bool": 1,
        "int8": 1,
        "uint8": 1,
        "int16": 2,
        "uint16": 2,
        "float16": 2,
        "bfloat16": 2,
        "int32": 4,
        "uint32": 4,
        "float32": 4,
        "int64": 8,
        "uint64": 8,
        "float64": 8,
        "complex64": 8,
        "complex128": 16,
    }
)

StageKind = Literal[
    "halo_pack",
    "halo_start",
    "interior_compute",
    "halo_wait",
    "halo_unpack",
    "boundary_compute",
    "halo_merge",
]
ExchangeDirection = Literal["forward", "adjoint"]

_T = TypeVar("_T")


def _require_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}")
    return value


def _require_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _strict_keys(payload: Any, expected: Iterable[str], name: str) -> None:
    if not isinstance(payload, dict) or set(payload) != set(expected):
        raise ValueError(f"invalid {name} fields")


def _normalize_int_tuple(
    values: Any, name: str, *, minimum: int = 0
) -> tuple[int, ...]:
    if not isinstance(values, (tuple, list)):
        raise TypeError(f"{name} must be a sequence of ints")
    return tuple(_require_int(v, name, minimum=minimum) for v in values)


def _resolve_dtype_itemsize(dtype: str, itemsize: int | None = None) -> tuple[str, int]:
    _require_nonempty_str(dtype, "dtype")
    if dtype not in _DTYPE_ITEMSIZES:
        raise ValueError(
            f"unsupported indexed halo dtype {dtype!r}; "
            f"supported: {', '.join(sorted(_DTYPE_ITEMSIZES))}"
        )
    expected = _DTYPE_ITEMSIZES[dtype]
    if itemsize is not None:
        _require_int(itemsize, "itemsize", minimum=1)
        if itemsize != expected:
            raise ValueError(
                f"itemsize {itemsize} does not match dtype {dtype!r} ({expected} bytes)"
            )
    return dtype, expected


# ---------------------------------------------------------------------------
# 1. Versioned Indexed Multi-Peer Exchange Descriptor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PeerExchangeSlice:
    """One directed peer transfer segment inside a rank's packed staging buffer.

    For a ``send`` slice on rank ``r`` to ``peer_rank``:
    - ``global_rows[k]`` is the global row ID being sent.
    - ``local_indices[k]`` is the index into rank ``r``'s owned array.

    For a ``recv`` slice on rank ``r`` from ``peer_rank``:
    - ``global_rows[k]`` is the global row ID being received.
    - ``local_indices[k]`` is the target ghost slot index into rank ``r``'s
      ghost array (``0 .. ghost_count - 1``).
    """

    peer_rank: int
    global_rows: tuple[int, ...]
    local_indices: tuple[int, ...]
    offset: int
    count: int
    bytes: int

    def __post_init__(self) -> None:
        _require_int(self.peer_rank, "peer_rank", minimum=0)
        g_rows = _normalize_int_tuple(self.global_rows, "global_rows", minimum=0)
        l_idx = _normalize_int_tuple(self.local_indices, "local_indices", minimum=0)
        _require_int(self.offset, "offset", minimum=0)
        _require_int(self.count, "count", minimum=0)
        checked_bytes(self.bytes, "peer slice bytes")
        if len(g_rows) != self.count or len(l_idx) != self.count:
            raise ValueError(
                f"PeerExchangeSlice length mismatch: count={self.count}, "
                f"len(global_rows)={len(g_rows)}, len(local_indices)={len(l_idx)}"
            )
        object.__setattr__(self, "global_rows", g_rows)
        object.__setattr__(self, "local_indices", l_idx)

    def to_payload(self) -> dict[str, Any]:
        return {
            "peer_rank": self.peer_rank,
            "global_rows": list(self.global_rows),
            "local_indices": list(self.local_indices),
            "offset": self.offset,
            "count": self.count,
            "bytes": self.bytes,
        }

    @classmethod
    def from_payload(cls, payload: Any) -> PeerExchangeSlice:
        _strict_keys(
            payload,
            ("peer_rank", "global_rows", "local_indices", "offset", "count", "bytes"),
            "PeerExchangeSlice",
        )
        return cls(
            peer_rank=payload["peer_rank"],
            global_rows=tuple(payload["global_rows"]),
            local_indices=tuple(payload["local_indices"]),
            offset=payload["offset"],
            count=payload["count"],
            bytes=payload["bytes"],
        )


@dataclass(frozen=True)
class RankHaloPlan:
    """Per-rank ownership, ghost requests, and packed multi-peer send/recv slices."""

    rank: int
    owned_rows: tuple[int, ...]
    ghost_rows: tuple[int, ...]
    sends: tuple[PeerExchangeSlice, ...]
    recvs: tuple[PeerExchangeSlice, ...]
    total_send_rows: int
    total_recv_rows: int
    send_bytes: int
    recv_bytes: int

    def __post_init__(self) -> None:
        _require_int(self.rank, "rank", minimum=0)
        owned = _normalize_int_tuple(self.owned_rows, "owned_rows", minimum=0)
        ghosts = _normalize_int_tuple(self.ghost_rows, "ghost_rows", minimum=0)
        if not isinstance(self.sends, (tuple, list)) or not all(
            isinstance(s, PeerExchangeSlice) for s in self.sends
        ):
            raise TypeError("sends must be a sequence of PeerExchangeSlice")
        if not isinstance(self.recvs, (tuple, list)) or not all(
            isinstance(r, PeerExchangeSlice) for r in self.recvs
        ):
            raise TypeError("recvs must be a sequence of PeerExchangeSlice")
        _require_int(self.total_send_rows, "total_send_rows", minimum=0)
        _require_int(self.total_recv_rows, "total_recv_rows", minimum=0)
        checked_bytes(self.send_bytes, "send_bytes")
        checked_bytes(self.recv_bytes, "recv_bytes")
        object.__setattr__(self, "owned_rows", owned)
        object.__setattr__(self, "ghost_rows", ghosts)
        object.__setattr__(self, "sends", tuple(self.sends))
        object.__setattr__(self, "recvs", tuple(self.recvs))

    @property
    def owned_count(self) -> int:
        return len(self.owned_rows)

    @property
    def ghost_count(self) -> int:
        return len(self.ghost_rows)

    @property
    def has_repeated_ghosts(self) -> bool:
        """True when any remote global row appears multiple times (e.g. periodic images)."""
        return len(set(self.ghost_rows)) < len(self.ghost_rows)

    @property
    def send_peers(self) -> tuple[int, ...]:
        return tuple(s.peer_rank for s in self.sends if s.count > 0)

    @property
    def recv_peers(self) -> tuple[int, ...]:
        return tuple(r.peer_rank for r in self.recvs if r.count > 0)

    def send_for_peer(self, peer_rank: int) -> PeerExchangeSlice | None:
        for item in self.sends:
            if item.peer_rank == peer_rank:
                return item
        return None

    def recv_for_peer(self, peer_rank: int) -> PeerExchangeSlice | None:
        for item in self.recvs:
            if item.peer_rank == peer_rank:
                return item
        return None

    def to_payload(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "owned_rows": list(self.owned_rows),
            "ghost_rows": list(self.ghost_rows),
            "sends": [item.to_payload() for item in self.sends],
            "recvs": [item.to_payload() for item in self.recvs],
            "total_send_rows": self.total_send_rows,
            "total_recv_rows": self.total_recv_rows,
            "send_bytes": self.send_bytes,
            "recv_bytes": self.recv_bytes,
        }

    @classmethod
    def from_payload(cls, payload: Any) -> RankHaloPlan:
        _strict_keys(
            payload,
            (
                "rank",
                "owned_rows",
                "ghost_rows",
                "sends",
                "recvs",
                "total_send_rows",
                "total_recv_rows",
                "send_bytes",
                "recv_bytes",
            ),
            "RankHaloPlan",
        )
        if not isinstance(payload["sends"], list) or not isinstance(
            payload["recvs"], list
        ):
            raise TypeError("RankHaloPlan sends and recvs must be lists")
        return cls(
            rank=payload["rank"],
            owned_rows=tuple(payload["owned_rows"]),
            ghost_rows=tuple(payload["ghost_rows"]),
            sends=tuple(PeerExchangeSlice.from_payload(s) for s in payload["sends"]),
            recvs=tuple(PeerExchangeSlice.from_payload(r) for r in payload["recvs"]),
            total_send_rows=payload["total_send_rows"],
            total_recv_rows=payload["total_recv_rows"],
            send_bytes=payload["send_bytes"],
            recv_bytes=payload["recv_bytes"],
        )


@dataclass(frozen=True)
class IndexedHaloExchangeDescriptor:
    """Versioned, transport-agnostic indexed multi-peer halo exchange contract.

    Domain decomposition (which rank owns which rows and which ghost rows are
    needed) and transport selection (MPI/NCCL/async threads/blocking) remain
    strictly outside this compiler descriptor.
    """

    num_ranks: int
    num_global_rows: int
    feature_shape: tuple[int, ...]
    dtype: str
    itemsize: int
    ranks: tuple[RankHaloPlan, ...]
    allow_repeated_ghosts: bool = True
    schema: str = INDEXED_HALO_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != INDEXED_HALO_SCHEMA:
            raise ValueError(
                f"unsupported indexed halo schema {self.schema!r}; "
                f"expected {INDEXED_HALO_SCHEMA!r}"
            )
        _require_int(self.num_ranks, "num_ranks", minimum=1)
        _require_int(self.num_global_rows, "num_global_rows", minimum=0)
        if type(self.allow_repeated_ghosts) is not bool:
            raise TypeError("allow_repeated_ghosts must be bool")
        f_shape = _normalize_int_tuple(self.feature_shape, "feature_shape", minimum=1)
        dtype, itemsize = _resolve_dtype_itemsize(self.dtype, self.itemsize)
        row_bytes = byte_product(itemsize, *f_shape)

        if not isinstance(self.ranks, (tuple, list)) or not all(
            isinstance(rp, RankHaloPlan) for rp in self.ranks
        ):
            raise TypeError("ranks must be a sequence of RankHaloPlan")
        ranks_t = tuple(self.ranks)
        if len(ranks_t) != self.num_ranks:
            raise ValueError(
                f"ranks length ({len(ranks_t)}) != num_ranks ({self.num_ranks})"
            )

        # 1. Validate rank numbering, row bounds, and disjoint full ownership.
        owner_map: dict[int, tuple[int, int]] = {}
        for expected_rank, rp in enumerate(ranks_t):
            if rp.rank != expected_rank:
                raise ValueError(
                    f"ranks[{expected_rank}] has rank={rp.rank}; expected {expected_rank}"
                )
            for local_i, g in enumerate(rp.owned_rows):
                if g >= self.num_global_rows:
                    raise ValueError(
                        f"rank {rp.rank} owned row {g} out of bounds [0, {self.num_global_rows})"
                    )
                if g in owner_map:
                    prev_rank, _ = owner_map[g]
                    raise ValueError(
                        f"duplicate owner for global row {g}: ranks {prev_rank} and {rp.rank}"
                    )
                owner_map[g] = (rp.rank, local_i)

        if len(owner_map) != self.num_global_rows:
            missing = sorted(set(range(self.num_global_rows)) - set(owner_map))
            raise ValueError(
                f"owner maps must partition [0, {self.num_global_rows}); missing rows {missing}"
            )

        # 2. Validate per-rank ghost lists, peer slices, offsets, bytes, self/duplicate checks.
        send_table: dict[tuple[int, int], tuple[int, ...]] = {}
        recv_table: dict[tuple[int, int], tuple[int, ...]] = {}
        for rp in ranks_t:
            if not self.allow_repeated_ghosts and rp.has_repeated_ghosts:
                raise ValueError(
                    f"rank {rp.rank} has repeated ghost rows while allow_repeated_ghosts=False"
                )
            for g in rp.ghost_rows:
                if g >= self.num_global_rows:
                    raise ValueError(
                        f"rank {rp.rank} ghost row {g} out of bounds [0, {self.num_global_rows})"
                    )
                owner_rank, _ = owner_map[g]
                if owner_rank == rp.rank:
                    raise ValueError(
                        f"rank {rp.rank} cannot request locally owned row {g} as a remote ghost"
                    )

            # Validate send slices on rp.
            seen_send_peers: set[int] = set()
            send_cursor = 0
            for s in rp.sends:
                if s.peer_rank >= self.num_ranks:
                    raise ValueError(
                        f"rank {rp.rank} send peer {s.peer_rank} out of bounds [0, {self.num_ranks})"
                    )
                if s.peer_rank == rp.rank:
                    raise ValueError(
                        f"rank {rp.rank} self-peer send slice is forbidden"
                    )
                if s.peer_rank in seen_send_peers:
                    raise ValueError(
                        f"rank {rp.rank} has duplicate send slice for peer {s.peer_rank}"
                    )
                seen_send_peers.add(s.peer_rank)
                if s.offset != send_cursor:
                    raise ValueError(
                        f"rank {rp.rank} send slice for peer {s.peer_rank} offset {s.offset} != expected {send_cursor}"
                    )
                expected_bytes = byte_product(s.count, row_bytes)
                if s.bytes != expected_bytes:
                    raise ValueError(
                        f"rank {rp.rank} send slice for peer {s.peer_rank} bytes {s.bytes} != {expected_bytes}"
                    )
                for g, loc in zip(s.global_rows, s.local_indices, strict=True):
                    if g >= self.num_global_rows:
                        raise ValueError(
                            f"rank {rp.rank} send global row {g} out of bounds"
                        )
                    o_rank, o_loc = owner_map[g]
                    if o_rank != rp.rank:
                        raise ValueError(
                            f"rank {rp.rank} cannot send row {g} owned by rank {o_rank}"
                        )
                    if loc != o_loc:
                        raise ValueError(
                            f"rank {rp.rank} send local index {loc} != owned index {o_loc} for row {g}"
                        )
                send_cursor += s.count
                if s.count > 0:
                    send_table[(rp.rank, s.peer_rank)] = s.global_rows
            if send_cursor != rp.total_send_rows:
                raise ValueError(
                    f"rank {rp.rank} total_send_rows {rp.total_send_rows} != summed counts {send_cursor}"
                )
            expected_send_bytes = byte_product(rp.total_send_rows, row_bytes)
            if rp.send_bytes != expected_send_bytes:
                raise ValueError(
                    f"rank {rp.rank} send_bytes {rp.send_bytes} != {expected_send_bytes}"
                )

            # Validate recv slices on rp.
            seen_recv_peers: set[int] = set()
            seen_ghost_slots: set[int] = set()
            recv_cursor = 0
            for r in rp.recvs:
                if r.peer_rank >= self.num_ranks:
                    raise ValueError(
                        f"rank {rp.rank} recv peer {r.peer_rank} out of bounds [0, {self.num_ranks})"
                    )
                if r.peer_rank == rp.rank:
                    raise ValueError(
                        f"rank {rp.rank} self-peer recv slice is forbidden"
                    )
                if r.peer_rank in seen_recv_peers:
                    raise ValueError(
                        f"rank {rp.rank} has duplicate recv slice for peer {r.peer_rank}"
                    )
                seen_recv_peers.add(r.peer_rank)
                if r.offset != recv_cursor:
                    raise ValueError(
                        f"rank {rp.rank} recv slice for peer {r.peer_rank} offset {r.offset} != expected {recv_cursor}"
                    )
                expected_bytes = byte_product(r.count, row_bytes)
                if r.bytes != expected_bytes:
                    raise ValueError(
                        f"rank {rp.rank} recv slice for peer {r.peer_rank} bytes {r.bytes} != {expected_bytes}"
                    )
                for g, slot in zip(r.global_rows, r.local_indices, strict=True):
                    if g >= self.num_global_rows:
                        raise ValueError(
                            f"rank {rp.rank} recv global row {g} out of bounds"
                        )
                    o_rank, _ = owner_map[g]
                    if o_rank != r.peer_rank:
                        raise ValueError(
                            f"rank {rp.rank} recv from peer {r.peer_rank} claims row {g} owned by rank {o_rank}"
                        )
                    if slot >= rp.ghost_count:
                        raise ValueError(
                            f"rank {rp.rank} recv ghost slot {slot} out of bounds [0, {rp.ghost_count})"
                        )
                    if slot in seen_ghost_slots:
                        raise ValueError(
                            f"rank {rp.rank} duplicate ghost destination slot {slot}"
                        )
                    seen_ghost_slots.add(slot)
                    if rp.ghost_rows[slot] != g:
                        raise ValueError(
                            f"rank {rp.rank} ghost_rows[{slot}]={rp.ghost_rows[slot]} != recv row {g}"
                        )
                recv_cursor += r.count
                if r.count > 0:
                    recv_table[(r.peer_rank, rp.rank)] = r.global_rows
            if recv_cursor != rp.total_recv_rows or recv_cursor != rp.ghost_count:
                raise ValueError(
                    f"rank {rp.rank} total_recv_rows {rp.total_recv_rows} / "
                    f"ghost_count {rp.ghost_count} != summed recv counts {recv_cursor}"
                )
            if len(seen_ghost_slots) != rp.ghost_count:
                raise ValueError(
                    f"rank {rp.rank} recv slices do not cover all {rp.ghost_count} ghost slots"
                )
            expected_recv_bytes = byte_product(rp.total_recv_rows, row_bytes)
            if rp.recv_bytes != expected_recv_bytes:
                raise ValueError(
                    f"rank {rp.rank} recv_bytes {rp.recv_bytes} != {expected_recv_bytes}"
                )

        # 3. Strict cross-rank peer send/recv agreement across all active pairs.
        all_pairs = sorted(set(send_table) | set(recv_table))
        for src, dst in all_pairs:
            sent = send_table.get((src, dst), ())
            recvd = recv_table.get((src, dst), ())
            if sent != recvd:
                raise ValueError(
                    f"peer send/recv disagreement for ({src} -> {dst}): "
                    f"rank {src} sends {sent}, rank {dst} expects {recvd}"
                )

        object.__setattr__(self, "feature_shape", f_shape)
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "itemsize", itemsize)
        object.__setattr__(self, "ranks", ranks_t)

    @classmethod
    def from_owner_and_ghost_maps(
        cls,
        owner_rows_by_rank: Sequence[Sequence[int]],
        ghost_requests_by_rank: Sequence[Sequence[int]],
        *,
        feature_shape: Sequence[int] = (),
        dtype: str = "float64",
        num_global_rows: int | None = None,
        allow_repeated_ghosts: bool = True,
    ) -> IndexedHaloExchangeDescriptor:
        """Build a validated descriptor from runtime-provided owner and ghost row maps.

        Args:
            owner_rows_by_rank: Per-rank global row IDs owned by each rank.
            ghost_requests_by_rank: Per-rank global row IDs requested as remote ghosts.
            feature_shape: Trailing per-row feature dimensions (``()`` for scalar rows).
            dtype: Dense element dtype string (e.g. ``"float64"``, ``"float32"``).
            num_global_rows: Optional explicit total global row count; inferred as
                ``sum(len(rows) for rows in owner_rows_by_rank)`` when omitted.
            allow_repeated_ghosts: Permit repeated remote ghost rows (e.g. periodic
                images) that accumulate via scatter-add during reverse VJP.
        """
        if not isinstance(owner_rows_by_rank, (tuple, list)) or not owner_rows_by_rank:
            raise ValueError("owner_rows_by_rank must be a nonempty sequence")
        if not isinstance(ghost_requests_by_rank, (tuple, list)) or len(
            ghost_requests_by_rank
        ) != len(owner_rows_by_rank):
            raise ValueError(
                "ghost_requests_by_rank must match the length of owner_rows_by_rank"
            )
        num_ranks = len(owner_rows_by_rank)
        f_shape = _normalize_int_tuple(feature_shape, "feature_shape", minimum=1)
        resolved_dtype, itemsize = _resolve_dtype_itemsize(dtype)
        row_bytes = byte_product(itemsize, *f_shape)

        normalized_owned = tuple(
            _normalize_int_tuple(rows, f"owner_rows[{r}]", minimum=0)
            for r, rows in enumerate(owner_rows_by_rank)
        )
        normalized_ghosts = tuple(
            _normalize_int_tuple(rows, f"ghost_requests[{r}]", minimum=0)
            for r, rows in enumerate(ghost_requests_by_rank)
        )

        inferred_global = sum(len(rows) for rows in normalized_owned)
        n_global = (
            inferred_global
            if num_global_rows is None
            else _require_int(num_global_rows, "num_global_rows", minimum=0)
        )

        owner_map: dict[int, tuple[int, int]] = {}
        for r, owned in enumerate(normalized_owned):
            for local_i, g in enumerate(owned):
                if g >= n_global:
                    raise ValueError(
                        f"rank {r} owned row {g} out of bounds [0, {n_global})"
                    )
                if g in owner_map:
                    prev_rank, _ = owner_map[g]
                    raise ValueError(
                        f"duplicate owner for global row {g}: ranks {prev_rank} and {r}"
                    )
                owner_map[g] = (r, local_i)

        if len(owner_map) != n_global:
            missing = sorted(set(range(n_global)) - set(owner_map))
            raise ValueError(
                f"owner maps must partition [0, {n_global}); missing rows {missing}"
            )

        # Group ghost requests per (dst_rank, src_rank) while preserving request order.
        recv_groups: list[dict[int, list[tuple[int, int]]]] = [
            {} for _ in range(num_ranks)
        ]
        send_groups: list[dict[int, list[tuple[int, int]]]] = [
            {} for _ in range(num_ranks)
        ]
        for dst, ghosts in enumerate(normalized_ghosts):
            for slot, g in enumerate(ghosts):
                if g >= n_global:
                    raise ValueError(
                        f"rank {dst} ghost row {g} out of bounds [0, {n_global})"
                    )
                src, src_local_idx = owner_map[g]
                if src == dst:
                    raise ValueError(
                        f"rank {dst} cannot request locally owned row {g} as a remote ghost"
                    )
                recv_groups[dst].setdefault(src, []).append((g, slot))
                send_groups[src].setdefault(dst, []).append((g, src_local_idx))

        rank_plans: list[RankHaloPlan] = []
        for r in range(num_ranks):
            sends: list[PeerExchangeSlice] = []
            send_offset = 0
            for peer in sorted(send_groups[r]):
                entries = send_groups[r][peer]
                cnt = len(entries)
                sends.append(
                    PeerExchangeSlice(
                        peer_rank=peer,
                        global_rows=tuple(g for g, _ in entries),
                        local_indices=tuple(loc for _, loc in entries),
                        offset=send_offset,
                        count=cnt,
                        bytes=byte_product(cnt, row_bytes),
                    )
                )
                send_offset += cnt

            recvs: list[PeerExchangeSlice] = []
            recv_offset = 0
            for peer in sorted(recv_groups[r]):
                entries = recv_groups[r][peer]
                cnt = len(entries)
                recvs.append(
                    PeerExchangeSlice(
                        peer_rank=peer,
                        global_rows=tuple(g for g, _ in entries),
                        local_indices=tuple(slot for _, slot in entries),
                        offset=recv_offset,
                        count=cnt,
                        bytes=byte_product(cnt, row_bytes),
                    )
                )
                recv_offset += cnt

            rank_plans.append(
                RankHaloPlan(
                    rank=r,
                    owned_rows=normalized_owned[r],
                    ghost_rows=normalized_ghosts[r],
                    sends=tuple(sends),
                    recvs=tuple(recvs),
                    total_send_rows=send_offset,
                    total_recv_rows=recv_offset,
                    send_bytes=byte_product(send_offset, row_bytes),
                    recv_bytes=byte_product(recv_offset, row_bytes),
                )
            )

        return cls(
            num_ranks=num_ranks,
            num_global_rows=n_global,
            feature_shape=f_shape,
            dtype=resolved_dtype,
            itemsize=itemsize,
            ranks=tuple(rank_plans),
            allow_repeated_ghosts=allow_repeated_ghosts,
        )

    @property
    def row_elements(self) -> int:
        return math.prod(self.feature_shape) if self.feature_shape else 1

    @property
    def row_bytes(self) -> int:
        return byte_product(self.itemsize, *self.feature_shape)

    @property
    def total_bytes_exchanged(self) -> int:
        """Total payload bytes transferred across all peers in one forward/adjoint sweep."""
        return checked_bytes(
            sum(rp.send_bytes for rp in self.ranks), "total_bytes_exchanged"
        )

    @property
    def has_repeated_ghosts(self) -> bool:
        return any(rp.has_repeated_ghosts for rp in self.ranks)

    @property
    def topology_id(self) -> str:
        """Content-addressed hash over all row index maps, peer slices, and layout.

        Hashes the actual index arrays (not just per-peer counts), so changing
        any single peer row at fixed counts changes ``topology_id`` and
        invalidates cached lowered plans.
        """
        return canonical_hash(self.to_payload())

    def needs_rebuild(self, cached_topology_id: str | None) -> bool:
        """Return True if a cached plan keyed by ``cached_topology_id`` is stale."""
        return cached_topology_id != self.topology_id

    def rank_plan(self, rank: int) -> RankHaloPlan:
        _require_int(rank, "rank", minimum=0)
        if rank >= self.num_ranks:
            raise ValueError(f"rank {rank} out of bounds [0, {self.num_ranks})")
        return self.ranks[rank]

    def owner_of_row(self, global_row: int) -> tuple[int, int]:
        """Return ``(owner_rank, local_owned_index)`` for ``global_row``."""
        _require_int(global_row, "global_row", minimum=0)
        if global_row >= self.num_global_rows:
            raise ValueError(
                f"global_row {global_row} out of bounds [0, {self.num_global_rows})"
            )
        for rp in self.ranks:
            if global_row in rp.owned_rows:
                return rp.rank, rp.owned_rows.index(global_row)
        raise AssertionError("unreachable: validated descriptor partitions all rows")

    def local_owned_shape(self, rank: int) -> tuple[int, ...]:
        return (self.rank_plan(rank).owned_count, *self.feature_shape)

    def local_ghost_shape(self, rank: int) -> tuple[int, ...]:
        return (self.rank_plan(rank).ghost_count, *self.feature_shape)

    def to_payload(self) -> dict[str, Any]:
        return json.loads(
            json.dumps(
                {
                    "schema": self.schema,
                    "num_ranks": self.num_ranks,
                    "num_global_rows": self.num_global_rows,
                    "feature_shape": list(self.feature_shape),
                    "dtype": self.dtype,
                    "itemsize": self.itemsize,
                    "allow_repeated_ghosts": self.allow_repeated_ghosts,
                    "ranks": [rp.to_payload() for rp in self.ranks],
                }
            )
        )

    @classmethod
    def from_payload(cls, payload: Any) -> IndexedHaloExchangeDescriptor:
        _strict_keys(
            payload,
            (
                "schema",
                "num_ranks",
                "num_global_rows",
                "feature_shape",
                "dtype",
                "itemsize",
                "allow_repeated_ghosts",
                "ranks",
            ),
            "IndexedHaloExchangeDescriptor",
        )
        if not isinstance(payload["ranks"], list):
            raise TypeError("IndexedHaloExchangeDescriptor ranks must be a list")
        return cls(
            schema=payload["schema"],
            num_ranks=payload["num_ranks"],
            num_global_rows=payload["num_global_rows"],
            feature_shape=tuple(payload["feature_shape"]),
            dtype=payload["dtype"],
            itemsize=payload["itemsize"],
            allow_repeated_ghosts=payload["allow_repeated_ghosts"],
            ranks=tuple(RankHaloPlan.from_payload(r) for r in payload["ranks"]),
        )


class IndexedHaloTopologyCache(Generic[_T]):
    """Content-keyed cache that rebuilds compiled halo artifacts when ``topology_id`` changes."""

    def __init__(self) -> None:
        self._entries: dict[str, _T] = {}
        self._last_topology_id: str | None = None
        self.builds: int = 0
        self.hits: int = 0

    @property
    def last_topology_id(self) -> str | None:
        return self._last_topology_id

    def get_or_build(
        self,
        descriptor: IndexedHaloExchangeDescriptor,
        builder: Callable[[IndexedHaloExchangeDescriptor], _T],
    ) -> _T:
        tid = descriptor.topology_id
        if tid in self._entries:
            self.hits += 1
            self._last_topology_id = tid
            return self._entries[tid]
        artifact = builder(descriptor)
        self._entries[tid] = artifact
        self.builds += 1
        self._last_topology_id = tid
        return artifact


# ---------------------------------------------------------------------------
# 2. Split-Phase Overlap Lowering & Multi-Lane DAG Scheduling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RankRowPartition:
    """Disjoint split of a rank's locally owned rows into interior vs boundary rows.

    - ``interior_local_rows``: owned rows whose inputs are 100% locally available
      and can execute concurrently with in-flight halo communication.
    - ``boundary_local_rows``: owned rows that depend on unpacked ghost rows and
      must wait for ``halo_wait`` -> ``halo_unpack``.
    """

    rank: int
    owned_count: int
    interior_local_rows: tuple[int, ...]
    boundary_local_rows: tuple[int, ...]

    def __post_init__(self) -> None:
        _require_int(self.rank, "rank", minimum=0)
        _require_int(self.owned_count, "owned_count", minimum=0)
        interior = _normalize_int_tuple(
            self.interior_local_rows, "interior_local_rows", minimum=0
        )
        boundary = _normalize_int_tuple(
            self.boundary_local_rows, "boundary_local_rows", minimum=0
        )
        if len(set(interior)) != len(interior):
            raise ValueError("duplicate index in interior_local_rows")
        if len(set(boundary)) != len(boundary):
            raise ValueError("duplicate index in boundary_local_rows")
        if set(interior) & set(boundary):
            raise ValueError(
                "interior_local_rows and boundary_local_rows must be disjoint"
            )
        union = set(interior) | set(boundary)
        expected = set(range(self.owned_count))
        if union != expected:
            raise ValueError(
                f"partition must cover [0, {self.owned_count}) exactly; "
                f"missing={sorted(expected - union)}, extra={sorted(union - expected)}"
            )
        object.__setattr__(self, "interior_local_rows", interior)
        object.__setattr__(self, "boundary_local_rows", boundary)


def partition_owned_rows(
    owned_count: int,
    boundary_local_rows: Iterable[int],
    *,
    rank: int = 0,
) -> RankRowPartition:
    """Partition ``0 .. owned_count - 1`` into sorted disjoint interior and boundary rows."""
    _require_int(owned_count, "owned_count", minimum=0)
    b_set: set[int] = set()
    for idx in boundary_local_rows:
        _require_int(idx, "boundary_local_row", minimum=0)
        if idx >= owned_count:
            raise ValueError(
                f"boundary row index {idx} out of bounds [0, {owned_count})"
            )
        b_set.add(idx)
    boundary = tuple(sorted(b_set))
    interior = tuple(i for i in range(owned_count) if i not in b_set)
    return RankRowPartition(
        rank=rank,
        owned_count=owned_count,
        interior_local_rows=interior,
        boundary_local_rows=boundary,
    )


@dataclass(frozen=True)
class IndexedHaloStageOp:
    """Metadata binding one lowered ``PlanCall`` and ``DagOp`` to a split-phase stage."""

    layer: int
    stage: StageKind
    call_name: str
    op_id: int
    lane_role: Literal["compute", "comm"]
    lane: int
    reads: tuple[str, ...]
    writes: tuple[str, ...]


@dataclass(frozen=True)
class LoweredIndexedHaloProgram:
    """Split-phase SSA ProgramIR, verified arena lifetimes, and multi-lane DAG schedule."""

    schema: str
    rank: int
    direction: ExchangeDirection
    topology_ids: tuple[str, ...]
    partitions: tuple[RankRowPartition, ...]
    program: ProgramIR
    storage_plan: ProgramStoragePlan
    arena_plan: ProgramArenaPlan
    dag_ops: tuple[DagOp, ...]
    dag_schedule: DagSchedule
    stage_ops: tuple[IndexedHaloStageOp, ...]
    compute_lane: int
    comm_lane: int
    identity: str

    def stage(self, layer: int, stage_kind: StageKind) -> IndexedHaloStageOp:
        for item in self.stage_ops:
            if item.layer == layer and item.stage == stage_kind:
                return item
        raise KeyError(f"missing stage ({layer}, {stage_kind!r})")


def _adjoint_exported_local_rows(rp: RankHaloPlan) -> tuple[int, ...]:
    """Local owned row indices that receive incoming remote ghost adjoints during reverse."""
    return tuple(sorted({idx for sl in rp.sends for idx in sl.local_indices}))


def lower_indexed_halo_program(
    descriptors: IndexedHaloExchangeDescriptor
    | Sequence[IndexedHaloExchangeDescriptor],
    *,
    rank: int,
    partitions: RankRowPartition | Sequence[RankRowPartition] | None = None,
    name: str = "indexed_halo_overlap",
    space: str = "device:0",
    direction: ExchangeDirection = "forward",
    donate_recv_on_wait: bool = True,
    interior_cost: int = 8,
    comm_cost: int = 8,
    boundary_cost: int = 4,
) -> LoweredIndexedHaloProgram:
    """Lower one or more indexed halo layers into a split-phase overlapped per-rank ProgramIR.

    Each layer emits 7 explicit SSA stages with strict buffer lifetime safety:

    1. ``halo_pack`` (compute lane): packs owned rows (or ghost adjoints in
       reverse) into ``send_buf``.
    2. ``halo_start`` (comm lane): initiates non-blocking peer sends from
       ``send_buf`` and receives into ``recv_inflight`` + ``comm_handle``.
    3. ``interior_compute`` (compute lane): computes locally-ready interior rows
       with ZERO dependency on communication buffers, overlapping with
       ``halo_start``..``halo_wait``.
    4. ``halo_wait`` (comm lane): reads ``(comm_handle, send_buf, recv_inflight)``
       and produces ``recv_ready``, keeping ``send_buf`` and ``recv_inflight``
       pinned/live across ``interior_compute`` until completion.
    5. ``halo_unpack`` (compute lane): waits on ``halo_wait``'s comm event and
       unpacks (forward) or scatter-adds (adjoint) ``recv_ready``.
    6. ``boundary_compute`` (compute lane): consumes unpacked remote data for
       ghost-dependent boundary rows.
    7. ``halo_merge`` (compute lane): merges/accumulates interior and boundary
       outputs into the layer's owned output buffer.
    """
    _require_nonempty_str(name, "name")
    _require_nonempty_str(space, "space")
    if direction not in ("forward", "adjoint"):
        raise ValueError(f"unsupported direction {direction!r}")
    if type(donate_recv_on_wait) is not bool:
        raise TypeError("donate_recv_on_wait must be bool")

    desc_seq: tuple[IndexedHaloExchangeDescriptor, ...] = (
        (descriptors,)
        if isinstance(descriptors, IndexedHaloExchangeDescriptor)
        else tuple(descriptors)
    )
    if not desc_seq or not all(
        isinstance(d, IndexedHaloExchangeDescriptor) for d in desc_seq
    ):
        raise TypeError(
            "descriptors must be an IndexedHaloExchangeDescriptor or nonempty sequence of them"
        )

    part_seq: tuple[RankRowPartition, ...]
    if partitions is None:
        if direction == "forward":
            part_seq = tuple(
                partition_owned_rows(
                    d.rank_plan(rank).owned_count,
                    range(d.rank_plan(rank).owned_count)
                    if d.rank_plan(rank).ghost_count > 0
                    else (),
                    rank=rank,
                )
                for d in desc_seq
            )
        else:
            # In adjoint mode, incoming remote ghost adjoints scatter-add into
            # locally owned rows that were exported during forward (`rp.sends`).
            part_seq = tuple(
                partition_owned_rows(
                    d.rank_plan(rank).owned_count,
                    _adjoint_exported_local_rows(d.rank_plan(rank)),
                    rank=rank,
                )
                for d in desc_seq
            )
    elif isinstance(partitions, RankRowPartition):
        part_seq = (partitions,)
    else:
        part_seq = tuple(partitions)

    if len(part_seq) != len(desc_seq):
        raise ValueError(
            f"partitions length ({len(part_seq)}) != descriptors length ({len(desc_seq)})"
        )
    for layer_idx, (desc, part) in enumerate(zip(desc_seq, part_seq, strict=True)):
        rp = desc.rank_plan(rank)
        if part.rank != rank or part.owned_count != rp.owned_count:
            raise ValueError(
                f"layer {layer_idx} partition (rank={part.rank}, owned={part.owned_count}) "
                f"does not match descriptor rank {rank} (owned={rp.owned_count})"
            )
        if direction == "adjoint":
            exported = set(_adjoint_exported_local_rows(rp))
            misplaced = sorted(exported - set(part.boundary_local_rows))
            if misplaced:
                raise ValueError(
                    f"layer {layer_idx} adjoint partition on rank {rank} places exported "
                    f"owned rows {misplaced} in interior_local_rows; exported rows receive "
                    "remote adjoints and must be in boundary_local_rows"
                )
        if layer_idx > 0:
            prev_desc = desc_seq[layer_idx - 1]
            prev_rp = prev_desc.rank_plan(rank)
            if (
                rp.owned_count != prev_rp.owned_count
                or desc.feature_shape != prev_desc.feature_shape
                or desc.dtype != prev_desc.dtype
            ):
                raise ValueError(
                    f"layer {layer_idx} owned layout ({rp.owned_count}, {desc.feature_shape}, {desc.dtype}) "
                    f"must match layer {layer_idx - 1} ({prev_rp.owned_count}, {prev_desc.feature_shape}, {prev_desc.dtype})"
                )

    def _dense_buf(
        buf_name: str, rows: int, desc: IndexedHaloExchangeDescriptor
    ) -> ProgramBuffer:
        shape = (rows, *desc.feature_shape)
        nbytes = byte_product(rows, desc.row_bytes)
        return ProgramBuffer(
            buf_name,
            nbytes,
            space,
            layout=DenseLayout(shape),
            itemsize=desc.itemsize,
        )

    compute_lane = 0
    comm_lane = 1

    buffers: list[ProgramBuffer] = []
    inputs: list[str] = []
    calls: list[PlanCall] = []
    donations: list[CallDonationBinding] = []
    dag_ops: list[DagOp] = []
    stage_meta: list[
        tuple[
            int,
            StageKind,
            str,
            int,
            Literal["compute", "comm"],
            tuple[str, ...],
            tuple[str, ...],
        ]
    ] = []

    first_desc = desc_seq[0]
    first_rp = first_desc.rank_plan(rank)
    if direction == "forward":
        current_owned = "owned_in"
        buffers.append(_dense_buf(current_owned, first_rp.owned_count, first_desc))
        inputs.append(current_owned)
    else:
        # In adjoint mode, each layer consumes a ghost adjoint input and local owned
        # adjoint seed (or prior layer's accumulated owned adjoint).
        current_owned = "local_owner_grad_in"
        buffers.append(_dense_buf(current_owned, first_rp.owned_count, first_desc))
        inputs.append(current_owned)

    op_id = 0
    for layer_idx, (desc, part) in enumerate(zip(desc_seq, part_seq, strict=True)):
        rp = desc.rank_plan(rank)
        pfx = f"l{layer_idx}"
        if direction == "forward":
            send_rows = rp.total_send_rows
            recv_rows = rp.total_recv_rows
            unpacked_rows = rp.ghost_count
            pack_input = current_owned
            interior_input = current_owned
        else:
            # Dual direction: receivers send ghost adjoints back to owners.
            send_rows = rp.total_recv_rows
            recv_rows = rp.total_send_rows
            unpacked_rows = rp.owned_count
            ghost_grad_in = f"{pfx}_ghost_grad_in"
            buffers.append(_dense_buf(ghost_grad_in, rp.ghost_count, desc))
            inputs.append(ghost_grad_in)
            pack_input = ghost_grad_in
            interior_input = current_owned

        send_buf = f"{pfx}_send_buf"
        comm_handle = f"{pfx}_comm_handle"
        recv_inflight = f"{pfx}_recv_inflight"
        interior_out = f"{pfx}_interior_out"
        recv_ready = f"{pfx}_recv_ready"
        unpacked_buf = (
            f"{pfx}_ghost_out" if direction == "forward" else f"{pfx}_remote_owner_grad"
        )
        boundary_out = f"{pfx}_boundary_out"
        owned_out = f"{pfx}_owned_out"

        buffers.extend(
            [
                _dense_buf(send_buf, send_rows, desc),
                ProgramBuffer(comm_handle, 8, space),
                _dense_buf(recv_inflight, recv_rows, desc),
                _dense_buf(interior_out, len(part.interior_local_rows), desc),
                _dense_buf(recv_ready, recv_rows, desc),
                _dense_buf(unpacked_buf, unpacked_rows, desc),
                _dense_buf(boundary_out, len(part.boundary_local_rows), desc),
                _dense_buf(owned_out, rp.owned_count, desc),
            ]
        )

        layer_id_seed = {
            "topology_id": desc.topology_id,
            "rank": rank,
            "layer": layer_idx,
            "direction": direction,
        }

        def _emit(
            stage_kind: StageKind,
            provider: str,
            reads: tuple[str, ...],
            writes: tuple[str, ...],
            *,
            lane_role: Literal["compute", "comm"],
            cost: int,
        ) -> None:
            nonlocal op_id
            call_name = f"{pfx}_{stage_kind}"
            calls.append(
                PlanCall(
                    name=call_name,
                    provider=provider,
                    identity=canonical_hash({**layer_id_seed, "stage": stage_kind}),
                    reads=reads,
                    writes=writes,
                )
            )
            pref_lane = comm_lane if lane_role == "comm" else compute_lane
            dag_ops.append(
                DagOp(
                    op_id=op_id,
                    writes=writes,
                    reads=reads,
                    cost=cost,
                    preferred_lane=pref_lane,
                )
            )
            stage_meta.append(
                (layer_idx, stage_kind, call_name, op_id, lane_role, reads, writes)
            )
            op_id += 1

        # 1. halo_pack (compute lane)
        _emit(
            "halo_pack",
            f"spmd.indexed_halo.{direction}.pack",
            (pack_input,),
            (send_buf,),
            lane_role="compute",
            cost=1,
        )
        # 2. halo_start (comm lane): non-blocking initiate; writes comm_handle & recv_inflight
        _emit(
            "halo_start",
            f"spmd.indexed_halo.{direction}.start",
            (send_buf,),
            (comm_handle, recv_inflight),
            lane_role="comm",
            cost=max(1, comm_cost // 2),
        )
        # 3. interior_compute (compute lane): owned-only rows independent of comm buffers
        _emit(
            "interior_compute",
            f"spmd.indexed_halo.{direction}.interior_compute",
            (interior_input,),
            (interior_out,),
            lane_role="compute",
            cost=max(1, interior_cost),
        )
        # 4. halo_wait (comm lane): keeps send_buf AND recv_inflight live until completion!
        _emit(
            "halo_wait",
            f"spmd.indexed_halo.{direction}.wait",
            (comm_handle, send_buf, recv_inflight),
            (recv_ready,),
            lane_role="comm",
            cost=max(1, comm_cost - comm_cost // 2),
        )
        if donate_recv_on_wait and recv_rows > 0:
            donations.append(
                CallDonationBinding(
                    call=f"{pfx}_halo_wait",
                    donor=recv_inflight,
                    recipient=recv_ready,
                )
            )
        # 5. halo_unpack (compute lane): waits on halo_wait event before reading recv_ready
        _emit(
            "halo_unpack",
            f"spmd.indexed_halo.{direction}.unpack",
            (recv_ready,),
            (unpacked_buf,),
            lane_role="compute",
            cost=1,
        )
        # 6. boundary_compute (compute lane): ghost-dependent rows
        _emit(
            "boundary_compute",
            f"spmd.indexed_halo.{direction}.boundary_compute",
            (current_owned, unpacked_buf),
            (boundary_out,),
            lane_role="compute",
            cost=max(1, boundary_cost),
        )
        # 7. halo_merge (compute lane): merge/accumulate interior + boundary outputs
        _emit(
            "halo_merge",
            f"spmd.indexed_halo.{direction}.merge",
            (interior_out, boundary_out),
            (owned_out,),
            lane_role="compute",
            cost=1,
        )
        current_owned = owned_out

    program = ProgramIR(
        name=f"{name}_rank{rank}",
        buffers=tuple(buffers),
        inputs=tuple(inputs),
        calls=tuple(calls),
        outputs=(current_owned,),
    )
    storage_plan = ProgramStoragePlan(program, donations=tuple(donations))
    arena_plan = plan_program_arena(storage_plan)

    dag_schedule = schedule_cuda_dag_lanes(
        dag_ops,
        n_lanes=2,
        min_ops=2,
    )
    stage_ops = tuple(
        IndexedHaloStageOp(
            layer=layer_i,
            stage=st_kind,
            call_name=c_name,
            op_id=oid,
            lane_role=l_role,
            lane=dag_schedule.lane_of[oid],
            reads=rds,
            writes=wrs,
        )
        for layer_i, st_kind, c_name, oid, l_role, rds, wrs in stage_meta
    )
    topology_ids = tuple(d.topology_id for d in desc_seq)
    identity = canonical_hash(
        {
            "schema": INDEXED_HALO_LOWERED_SCHEMA,
            "rank": rank,
            "direction": direction,
            "topology_ids": list(topology_ids),
            "program_identity": program.identity,
            "arena_identity": arena_plan.identity,
            "lanes": [[op.op_id, op.lane] for op in stage_ops],
        }
    )
    lowered = LoweredIndexedHaloProgram(
        schema=INDEXED_HALO_LOWERED_SCHEMA,
        rank=rank,
        direction=direction,
        topology_ids=topology_ids,
        partitions=part_seq,
        program=program,
        storage_plan=storage_plan,
        arena_plan=arena_plan,
        dag_ops=tuple(dag_ops),
        dag_schedule=dag_schedule,
        stage_ops=stage_ops,
        compute_lane=compute_lane,
        comm_lane=comm_lane,
        identity=identity,
    )
    verify_indexed_halo_lowered_program(lowered)
    return lowered


def verify_indexed_halo_lowered_program(lowered: LoweredIndexedHaloProgram) -> None:
    """Independently verify split-phase ordering, buffer lifetime safety, and DAG overlap.

    Raises ``ValueError`` if any lifetime, arena, or cross-lane synchronization
    invariant is violated.
    """
    if not isinstance(lowered, LoweredIndexedHaloProgram):
        raise TypeError(
            "verify_indexed_halo_lowered_program requires LoweredIndexedHaloProgram"
        )
    if lowered.schema != INDEXED_HALO_LOWERED_SCHEMA:
        raise ValueError(f"unsupported lowered schema {lowered.schema!r}")

    # 1. Verify ProgramIR payload round-trip and Arena non-overlap independently.
    if ProgramIR.from_payload(lowered.program.to_payload()) != lowered.program:
        raise ValueError("lowered ProgramIR failed strict payload round-trip")
    verify_program_arena(lowered.storage_plan, lowered.arena_plan)

    sched = lowered.dag_schedule
    if not sched.has_parallel_lanes:
        raise ValueError(
            "split-phase indexed halo schedule must use parallel compute/comm lanes"
        )

    phase_by_call = {
        call.name: phase for phase, call in enumerate(lowered.program.calls, start=1)
    }
    call_by_name = {call.name: call for call in lowered.program.calls}
    dag_by_id = {op.op_id: op for op in lowered.dag_ops}

    if len(lowered.stage_ops) != len(lowered.program.calls) or len(
        lowered.dag_ops
    ) != len(lowered.program.calls):
        raise ValueError(
            "stage_ops, dag_ops, and program.calls must have matching lengths"
        )
    for st in lowered.stage_ops:
        call = call_by_name.get(st.call_name)
        if call is None:
            raise ValueError(
                f"stage_op references unknown ProgramIR call {st.call_name!r}"
            )
        if call.reads != st.reads or call.writes != st.writes:
            raise ValueError(
                f"stage_op {st.call_name!r} reads/writes disagree with ProgramIR call"
            )
        dop = dag_by_id.get(st.op_id)
        if dop is None:
            raise ValueError(f"stage_op references unknown DagOp op_id {st.op_id}")
        if dop.reads != st.reads or dop.writes != st.writes:
            raise ValueError(
                f"stage_op {st.call_name!r} reads/writes disagree with DagOp {st.op_id}"
            )
        if sched.lane_of.get(st.op_id) != st.lane:
            raise ValueError(
                f"stage_op {st.call_name!r} lane {st.lane} disagrees with DagSchedule lane {sched.lane_of.get(st.op_id)}"
            )

    ranges = {
        item.owner: (item.first_phase, item.last_phase)
        for item in lowered.storage_plan.storage_analysis().ranges
    }
    arena_by_buf = {
        alloc.buffer: alloc
        for layout in lowered.arena_plan.spaces
        for alloc in layout.allocations
    }

    num_layers = len(lowered.topology_ids)
    for layer_idx in range(num_layers):
        pack = lowered.stage(layer_idx, "halo_pack")
        start = lowered.stage(layer_idx, "halo_start")
        interior = lowered.stage(layer_idx, "interior_compute")
        wait = lowered.stage(layer_idx, "halo_wait")
        unpack = lowered.stage(layer_idx, "halo_unpack")
        boundary = lowered.stage(layer_idx, "boundary_compute")
        merge = lowered.stage(layer_idx, "halo_merge")

        # Stage ordering invariant.
        ordered = (pack, start, interior, wait, unpack, boundary, merge)
        phases = [phase_by_call[st.call_name] for st in ordered]
        if phases != sorted(phases):
            raise ValueError(
                f"layer {layer_idx} split-phase stage order violated: {phases}"
            )

        # Buffer lifetime safety:
        # - send_buf, comm_handle, and recv_inflight all stay pinned until halo_wait!
        send_buf = pack.writes[0]
        comm_handle, recv_inflight = start.writes
        interior_out = interior.writes[0]
        recv_ready = wait.writes[0]
        unpacked_buf = unpack.writes[0]

        if (
            comm_handle not in wait.reads
            or send_buf not in wait.reads
            or recv_inflight not in wait.reads
        ):
            raise ValueError(
                f"layer {layer_idx} halo_wait must pin comm_handle, send_buf, and recv_inflight until completion"
            )
        pack_phase = phase_by_call[pack.call_name]
        start_phase = phase_by_call[start.call_name]
        wait_phase = phase_by_call[wait.call_name]
        for buf_label, buf_name, birth_phase in (
            ("send_buf", send_buf, pack_phase),
            ("comm_handle", comm_handle, start_phase),
            ("recv_inflight", recv_inflight, start_phase),
        ):
            if buf_name not in ranges:
                raise ValueError(
                    f"layer {layer_idx} missing storage live range for {buf_label} ({buf_name!r})"
                )
            b_first, b_last = ranges[buf_name]
            if b_first > birth_phase or b_last < wait_phase:
                raise ValueError(
                    f"layer {layer_idx} {buf_label} lifetime [{b_first}..{b_last}] "
                    f"does not span [{birth_phase}..{wait_phase}]"
                )

        # - recv_inflight must NOT be read by any call before halo_wait!
        for call in lowered.program.calls:
            c_phase = phase_by_call[call.name]
            if c_phase < wait_phase and (
                recv_inflight in call.reads
                or recv_ready in call.reads
                or unpacked_buf in call.reads
            ):
                raise ValueError(
                    f"layer {layer_idx} call {call.name!r} reads receive/ghost buffer before halo_wait"
                )

        # - interior_compute must not touch any comm/recv/ghost buffer.
        forbidden_for_interior = {
            send_buf,
            comm_handle,
            recv_inflight,
            recv_ready,
            unpacked_buf,
        }
        if set(interior.reads) & forbidden_for_interior:
            raise ValueError(
                f"layer {layer_idx} interior_compute illegally depends on halo comm buffers"
            )

        # - Arena byte-range safety: in-flight buffers in the same memory space must never alias interior_out!
        if interior_out in arena_by_buf:
            int_alloc = arena_by_buf[interior_out]
            if int_alloc.aligned_bytes > 0:
                i_lo = int_alloc.offset_bytes
                i_hi = i_lo + int_alloc.aligned_bytes
                for inflight_name in (send_buf, comm_handle, recv_inflight):
                    if inflight_name in arena_by_buf:
                        inf_alloc = arena_by_buf[inflight_name]
                        if (
                            inf_alloc.space == int_alloc.space
                            and inf_alloc.aligned_bytes > 0
                        ):
                            f_lo = inf_alloc.offset_bytes
                            f_hi = f_lo + inf_alloc.aligned_bytes
                            if not (i_hi <= f_lo or f_hi <= i_lo):
                                raise ValueError(
                                    f"layer {layer_idx} in-flight buffer {inflight_name!r} "
                                    f"[{f_lo}..{f_hi}) aliases interior_out [{i_lo}..{i_hi})"
                                )

        # Multi-lane DAG overlap & synchronization event invariants:
        if start.lane != lowered.comm_lane or wait.lane != lowered.comm_lane:
            raise ValueError(
                f"layer {layer_idx} halo_start/halo_wait must run on comm lane {lowered.comm_lane}"
            )
        for comp_stage in (pack, interior, unpack, boundary, merge):
            if comp_stage.lane != lowered.compute_lane:
                raise ValueError(
                    f"layer {layer_idx} {comp_stage.stage} must run on compute lane {lowered.compute_lane}"
                )
        if pack.op_id not in sched.waits_before[start.op_id]:
            raise ValueError(
                f"layer {layer_idx} halo_start must wait on halo_pack completion event"
            )
        if pack.op_id not in sched.event_slot:
            raise ValueError(
                f"layer {layer_idx} halo_pack must record a cross-lane event slot"
            )
        if sched.waits_before[interior.op_id]:
            raise ValueError(
                f"layer {layer_idx} interior_compute must not block on cross-lane comm events, "
                f"got waits={sched.waits_before[interior.op_id]}"
            )
        if wait.op_id not in sched.waits_before[unpack.op_id]:
            raise ValueError(
                f"layer {layer_idx} halo_unpack must wait on halo_wait completion event"
            )
        if wait.op_id not in sched.event_slot:
            raise ValueError(
                f"layer {layer_idx} halo_wait must record a cross-lane event slot"
            )
        if (
            sched.step_clock[boundary.op_id][lowered.comm_lane]
            < sched.ord_of[wait.op_id]
        ):
            raise ValueError(
                f"layer {layer_idx} boundary_compute is not ordered after halo_wait"
            )


# ---------------------------------------------------------------------------
# 3. Asynchronous & Blocking Transports behind IndexedHaloExchangeDescriptor
# ---------------------------------------------------------------------------


class IndexedHaloRequest(Protocol):
    """In-flight multi-peer indexed halo transfer request handle."""

    def wait(self) -> tuple[np.ndarray, ...]:
        """Complete all in-flight transfers and return per-rank packed receive buffers."""
        ...


class IndexedHaloTransport(Protocol):
    """Pluggable communication transport behind :class:`IndexedHaloExchangeDescriptor`."""

    @property
    def name(self) -> str:
        """Human-readable transport identifier."""
        ...

    @property
    def is_async(self) -> bool:
        """True if ``start_exchange`` returns before peer transfers complete."""
        ...

    def start_exchange(
        self,
        descriptor: IndexedHaloExchangeDescriptor,
        packed_sends_by_rank: Sequence[np.ndarray],
        *,
        direction: ExchangeDirection = "forward",
        layer_id: int = 0,
    ) -> IndexedHaloRequest:
        """Start a multi-peer exchange using pre-packed per-rank send staging buffers."""
        ...


def _iter_active_peer_transfers(
    descriptor: IndexedHaloExchangeDescriptor,
    direction: ExchangeDirection,
) -> list[tuple[int, int, PeerExchangeSlice, PeerExchangeSlice]]:
    """Return all active ``(src_rank, dst_rank, src_slice, dst_slice)`` pairs."""
    transfers: list[tuple[int, int, PeerExchangeSlice, PeerExchangeSlice]] = []
    if direction == "forward":
        for rp in descriptor.ranks:
            for send_slice in rp.sends:
                if send_slice.count == 0:
                    continue
                peer_rp = descriptor.rank_plan(send_slice.peer_rank)
                recv_slice = peer_rp.recv_for_peer(rp.rank)
                assert recv_slice is not None and recv_slice.count == send_slice.count
                transfers.append(
                    (rp.rank, send_slice.peer_rank, send_slice, recv_slice)
                )
    elif direction == "adjoint":
        # Adjoint dual: receivers send ghost adjoints back to owners along recv -> send slices.
        for rp in descriptor.ranks:
            for recv_slice in rp.recvs:
                if recv_slice.count == 0:
                    continue
                owner_rp = descriptor.rank_plan(recv_slice.peer_rank)
                send_slice = owner_rp.send_for_peer(rp.rank)
                assert send_slice is not None and send_slice.count == recv_slice.count
                transfers.append(
                    (rp.rank, recv_slice.peer_rank, recv_slice, send_slice)
                )
    else:
        raise ValueError(f"unsupported exchange direction {direction!r}")
    return transfers


def _validate_packed_sends(
    descriptor: IndexedHaloExchangeDescriptor,
    packed_sends_by_rank: Sequence[np.ndarray],
    direction: ExchangeDirection,
) -> tuple[np.ndarray, ...]:
    import numpy as np  # noqa: TID251

    if len(packed_sends_by_rank) != descriptor.num_ranks:
        raise ValueError(
            f"expected {descriptor.num_ranks} per-rank send buffers, got {len(packed_sends_by_rank)}"
        )
    expected_dtype = np.dtype(descriptor.dtype)
    validated: list[np.ndarray] = []
    for r, arr in enumerate(packed_sends_by_rank):
        rp = descriptor.rank_plan(r)
        expected_rows = (
            rp.total_send_rows if direction == "forward" else rp.total_recv_rows
        )
        expected_shape = (expected_rows, *descriptor.feature_shape)
        arr_np = np.asarray(arr)
        if arr_np.shape != expected_shape:
            raise ValueError(
                f"rank {r} packed send shape {arr_np.shape} != expected {expected_shape}"
            )
        if arr_np.dtype != expected_dtype:
            raise ValueError(
                f"rank {r} packed send dtype {arr_np.dtype} != expected {expected_dtype}"
            )
        validated.append(arr_np)
    return tuple(validated)


def _alloc_packed_recvs(
    descriptor: IndexedHaloExchangeDescriptor,
    direction: ExchangeDirection,
) -> list[np.ndarray]:
    import numpy as np  # noqa: TID251

    dtype = np.dtype(descriptor.dtype)
    recvs: list[np.ndarray] = []
    for rp in descriptor.ranks:
        rows = rp.total_recv_rows if direction == "forward" else rp.total_send_rows
        recvs.append(np.empty((rows, *descriptor.feature_shape), dtype=dtype))
    return recvs


def _lookup_latency(
    src: int,
    dst: int,
    layer_id: int,
    default_s: float,
    peer_latencies_s: Mapping[tuple[int, int], float],
    layer_peer_latencies_s: Mapping[tuple[int, int, int], float],
) -> float:
    if (layer_id, src, dst) in layer_peer_latencies_s:
        return layer_peer_latencies_s[(layer_id, src, dst)]
    if (src, dst) in peer_latencies_s:
        return peer_latencies_s[(src, dst)]
    return default_s


def _validate_latency_maps(
    default_peer_latency_s: float,
    peer_latencies_s: Mapping[tuple[int, int], float] | None,
    layer_peer_latencies_s: Mapping[tuple[int, int, int], float] | None,
) -> tuple[float, dict[tuple[int, int], float], dict[tuple[int, int, int], float]]:
    if default_peer_latency_s < 0.0 or not math.isfinite(default_peer_latency_s):
        raise ValueError("default_peer_latency_s must be finite and >= 0")
    p_map: dict[tuple[int, int], float] = {}
    for k, v in (peer_latencies_s or {}).items():
        if v < 0.0 or not math.isfinite(v):
            raise ValueError(f"peer latency for {k} must be finite and >= 0")
        p_map[(int(k[0]), int(k[1]))] = float(v)
    lp_map: dict[tuple[int, int, int], float] = {}
    for k, v in (layer_peer_latencies_s or {}).items():
        if v < 0.0 or not math.isfinite(v):
            raise ValueError(f"layer peer latency for {k} must be finite and >= 0")
        lp_map[(int(k[0]), int(k[1]), int(k[2]))] = float(v)
    return float(default_peer_latency_s), p_map, lp_map


class _CompletedHaloRequest:
    """Already-completed request returned by :class:`BlockingIndexedHaloTransport`."""

    def __init__(self, recvs: tuple[np.ndarray, ...]) -> None:
        self._recvs = recvs

    def wait(self) -> tuple[np.ndarray, ...]:
        return self._recvs


class _AsyncHaloRequest:
    """In-flight threaded request returned by :class:`AsyncIndexedHaloTransport`."""

    def __init__(
        self,
        futures: list[Future[None]],
        recvs: list[np.ndarray],
    ) -> None:
        self._futures = futures
        self._recvs = recvs
        self._completed = False
        self._error: BaseException | None = None

    def wait(self) -> tuple[np.ndarray, ...]:
        if not self._completed:
            # Always wait for ALL in-flight peer futures to finish before raising
            # any exception so no background thread keeps writing after wait() returns.
            wait_futures(self._futures)
            for fut in self._futures:
                exc = fut.exception()
                if exc is not None and self._error is None:
                    self._error = exc
            self._completed = True
        if self._error is not None:
            raise self._error
        return tuple(self._recvs)


class BlockingIndexedHaloTransport:
    """Synchronous blocking fallback transport over identical indexed payloads.

    Supports the exact same per-peer and per-layer latency injection model as
    :class:`AsyncIndexedHaloTransport` so blocking vs overlapped comparisons
    isolate communication-computation overlap on identical wire transfers.
    """

    def __init__(
        self,
        *,
        default_peer_latency_s: float = 0.0,
        peer_latencies_s: Mapping[tuple[int, int], float] | None = None,
        layer_peer_latencies_s: Mapping[tuple[int, int, int], float] | None = None,
    ) -> None:
        self._default_latency, self._peer_latencies, self._layer_peer_latencies = (
            _validate_latency_maps(
                default_peer_latency_s, peer_latencies_s, layer_peer_latencies_s
            )
        )

    @property
    def name(self) -> str:
        return "blocking_indexed_halo"

    @property
    def is_async(self) -> bool:
        return False

    def start_exchange(
        self,
        descriptor: IndexedHaloExchangeDescriptor,
        packed_sends_by_rank: Sequence[np.ndarray],
        *,
        direction: ExchangeDirection = "forward",
        layer_id: int = 0,
    ) -> IndexedHaloRequest:
        sends = _validate_packed_sends(descriptor, packed_sends_by_rank, direction)
        recvs = _alloc_packed_recvs(descriptor, direction)
        transfers = _iter_active_peer_transfers(descriptor, direction)
        if not transfers:
            return _CompletedHaloRequest(tuple(recvs))

        max_delay = 0.0
        for src, dst, _, _ in transfers:
            delay = _lookup_latency(
                src,
                dst,
                layer_id,
                self._default_latency,
                self._peer_latencies,
                self._layer_peer_latencies,
            )
            if delay > max_delay:
                max_delay = delay
        if max_delay > 0.0:
            time.sleep(max_delay)

        for src, dst, src_slice, dst_slice in transfers:
            recvs[dst][dst_slice.offset : dst_slice.offset + dst_slice.count] = sends[
                src
            ][src_slice.offset : src_slice.offset + src_slice.count]
        return _CompletedHaloRequest(tuple(recvs))


class AsyncIndexedHaloTransport:
    """Asynchronous threaded in-process transport behind :class:`IndexedHaloExchangeDescriptor`.

    Launches per-peer payload transfers on background worker threads immediately
    upon ``start_exchange`` so independent interior compute runs concurrently on
    the caller thread before ``request.wait()`` synchronizes.
    """

    def __init__(
        self,
        *,
        max_workers: int = 8,
        default_peer_latency_s: float = 0.0,
        peer_latencies_s: Mapping[tuple[int, int], float] | None = None,
        layer_peer_latencies_s: Mapping[tuple[int, int, int], float] | None = None,
    ) -> None:
        _require_int(max_workers, "max_workers", minimum=1)
        self._default_latency, self._peer_latencies, self._layer_peer_latencies = (
            _validate_latency_maps(
                default_peer_latency_s, peer_latencies_s, layer_peer_latencies_s
            )
        )
        self._pool = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="indexed-halo"
        )
        self._lock = threading.Lock()
        self._closed = False

    @property
    def name(self) -> str:
        return "async_indexed_halo"

    @property
    def is_async(self) -> bool:
        return True

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._pool.shutdown(wait=True)

    def __enter__(self) -> AsyncIndexedHaloTransport:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def start_exchange(
        self,
        descriptor: IndexedHaloExchangeDescriptor,
        packed_sends_by_rank: Sequence[np.ndarray],
        *,
        direction: ExchangeDirection = "forward",
        layer_id: int = 0,
    ) -> IndexedHaloRequest:
        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncIndexedHaloTransport is closed")
        sends = _validate_packed_sends(descriptor, packed_sends_by_rank, direction)
        recvs = _alloc_packed_recvs(descriptor, direction)
        transfers = _iter_active_peer_transfers(descriptor, direction)
        if not transfers:
            return _CompletedHaloRequest(tuple(recvs))

        def _transfer_peer(
            src_arr: np.ndarray,
            dst_arr: np.ndarray,
            src_off: int,
            dst_off: int,
            cnt: int,
            delay_s: float,
        ) -> None:
            if delay_s > 0.0:
                time.sleep(delay_s)
            dst_arr[dst_off : dst_off + cnt] = src_arr[src_off : src_off + cnt]

        futures: list[Future[None]] = []
        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncIndexedHaloTransport is closed")
            try:
                for src, dst, src_slice, dst_slice in transfers:
                    delay = _lookup_latency(
                        src,
                        dst,
                        layer_id,
                        self._default_latency,
                        self._peer_latencies,
                        self._layer_peer_latencies,
                    )
                    futures.append(
                        self._pool.submit(
                            _transfer_peer,
                            sends[src],
                            recvs[dst],
                            src_slice.offset,
                            dst_slice.offset,
                            src_slice.count,
                            delay,
                        )
                    )
            except BaseException:
                for fut in futures:
                    fut.cancel()
                if futures:
                    wait_futures(futures)
                raise
        return _AsyncHaloRequest(futures, recvs)


# ---------------------------------------------------------------------------
# 4. CPU Reference Pack / Unpack / Forward Gather / Reverse Adjoint Simulator
# ---------------------------------------------------------------------------


def scatter_global_rows(
    descriptor: IndexedHaloExchangeDescriptor,
    global_array: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Slice a global row-major array into per-rank owned arrays per ``descriptor``."""
    import numpy as np  # noqa: TID251

    arr = np.asarray(global_array, dtype=np.dtype(descriptor.dtype))
    expected_shape = (descriptor.num_global_rows, *descriptor.feature_shape)
    if arr.shape != expected_shape:
        raise ValueError(f"global_array shape {arr.shape} != expected {expected_shape}")
    out: list[np.ndarray] = []
    for rp in descriptor.ranks:
        if rp.owned_count == 0:
            out.append(np.empty((0, *descriptor.feature_shape), dtype=arr.dtype))
        else:
            out.append(arr[list(rp.owned_rows)].copy())
    return tuple(out)


def assemble_global_rows(
    descriptor: IndexedHaloExchangeDescriptor,
    owned_by_rank: Sequence[np.ndarray],
) -> np.ndarray:
    """Reassemble per-rank owned arrays back into a single global row-major array."""
    import numpy as np  # noqa: TID251

    if len(owned_by_rank) != descriptor.num_ranks:
        raise ValueError(
            f"expected {descriptor.num_ranks} rank arrays, got {len(owned_by_rank)}"
        )
    dtype = np.dtype(descriptor.dtype)
    out = np.empty((descriptor.num_global_rows, *descriptor.feature_shape), dtype=dtype)
    for r, arr in enumerate(owned_by_rank):
        rp = descriptor.rank_plan(r)
        arr_np = np.asarray(arr, dtype=dtype)
        expected_shape = (rp.owned_count, *descriptor.feature_shape)
        if arr_np.shape != expected_shape:
            raise ValueError(
                f"rank {r} owned array shape {arr_np.shape} != expected {expected_shape}"
            )
        if rp.owned_count > 0:
            out[list(rp.owned_rows)] = arr_np
    return out


def pack_indexed_halo_sends(
    descriptor: IndexedHaloExchangeDescriptor,
    arrays_by_rank: Sequence[np.ndarray],
    *,
    direction: ExchangeDirection = "forward",
) -> tuple[np.ndarray, ...]:
    """Pack per-rank owned arrays (forward) or ghost adjoints (adjoint) into staging buffers."""
    import numpy as np  # noqa: TID251

    if len(arrays_by_rank) != descriptor.num_ranks:
        raise ValueError(
            f"expected {descriptor.num_ranks} rank arrays, got {len(arrays_by_rank)}"
        )
    dtype = np.dtype(descriptor.dtype)
    packed: list[np.ndarray] = []
    for r, arr in enumerate(arrays_by_rank):
        rp = descriptor.rank_plan(r)
        arr_np = np.asarray(arr)
        if arr_np.dtype != dtype:
            raise ValueError(
                f"rank {r} input dtype {arr_np.dtype} != descriptor dtype {dtype}"
            )
        if direction == "forward":
            expected_in = (rp.owned_count, *descriptor.feature_shape)
            slices = rp.sends
            total_out = rp.total_send_rows
        elif direction == "adjoint":
            expected_in = (rp.ghost_count, *descriptor.feature_shape)
            slices = rp.recvs
            total_out = rp.total_recv_rows
        else:
            raise ValueError(f"unsupported direction {direction!r}")
        if arr_np.shape != expected_in:
            raise ValueError(
                f"rank {r} input shape {arr_np.shape} != expected {expected_in}"
            )
        buf = np.empty((total_out, *descriptor.feature_shape), dtype=dtype)
        for sl in slices:
            if sl.count > 0:
                buf[sl.offset : sl.offset + sl.count] = arr_np[list(sl.local_indices)]
        packed.append(buf)
    return tuple(packed)


def unpack_indexed_halo_recvs(
    descriptor: IndexedHaloExchangeDescriptor,
    packed_recvs_by_rank: Sequence[np.ndarray],
    *,
    direction: ExchangeDirection = "forward",
    local_owner_adjoints_by_rank: Sequence[np.ndarray] | None = None,
) -> tuple[np.ndarray, ...]:
    """Unpack received buffers into ghosts (forward) or scatter-add into owners (adjoint).

    In ``direction="adjoint"``, uses unbuffered ``np.add.at`` into a copy of
    ``local_owner_adjoints_by_rank`` (or zeros if omitted) so multi-peer and
    repeated periodic ghost contributions ALWAYS accumulate and NEVER overwrite.
    """
    import numpy as np  # noqa: TID251

    if len(packed_recvs_by_rank) != descriptor.num_ranks:
        raise ValueError(
            f"expected {descriptor.num_ranks} packed recv buffers, got {len(packed_recvs_by_rank)}"
        )
    dtype = np.dtype(descriptor.dtype)
    if direction == "forward":
        if local_owner_adjoints_by_rank is not None:
            raise ValueError(
                "local_owner_adjoints_by_rank is only valid for direction='adjoint'"
            )
        ghosts_out: list[np.ndarray] = []
        for r, recv_buf in enumerate(packed_recvs_by_rank):
            rp = descriptor.rank_plan(r)
            recv_np = np.asarray(recv_buf)
            expected_recv = (rp.total_recv_rows, *descriptor.feature_shape)
            if recv_np.shape != expected_recv or recv_np.dtype != dtype:
                raise ValueError(
                    f"rank {r} packed recv ({recv_np.shape}, {recv_np.dtype}) "
                    f"!= expected ({expected_recv}, {dtype})"
                )
            ghosts = np.empty((rp.ghost_count, *descriptor.feature_shape), dtype=dtype)
            for sl in rp.recvs:
                if sl.count > 0:
                    ghosts[list(sl.local_indices)] = recv_np[
                        sl.offset : sl.offset + sl.count
                    ]
            ghosts_out.append(ghosts)
        return tuple(ghosts_out)

    if direction != "adjoint":
        raise ValueError(f"unsupported direction {direction!r}")

    if (
        local_owner_adjoints_by_rank is not None
        and len(local_owner_adjoints_by_rank) != descriptor.num_ranks
    ):
        raise ValueError(
            f"expected {descriptor.num_ranks} local_owner_adjoints_by_rank, "
            f"got {len(local_owner_adjoints_by_rank)}"
        )

    owners_out: list[np.ndarray] = []
    for r, recv_buf in enumerate(packed_recvs_by_rank):
        rp = descriptor.rank_plan(r)
        recv_np = np.asarray(recv_buf)
        expected_recv = (rp.total_send_rows, *descriptor.feature_shape)
        if recv_np.shape != expected_recv or recv_np.dtype != dtype:
            raise ValueError(
                f"rank {r} adjoint packed recv ({recv_np.shape}, {recv_np.dtype}) "
                f"!= expected ({expected_recv}, {dtype})"
            )
        owner_shape = (rp.owned_count, *descriptor.feature_shape)
        if local_owner_adjoints_by_rank is not None:
            seed = np.asarray(local_owner_adjoints_by_rank[r])
            if seed.shape != owner_shape or seed.dtype != dtype:
                raise ValueError(
                    f"rank {r} local owner adjoint ({seed.shape}, {seed.dtype}) "
                    f"!= expected ({owner_shape}, {dtype})"
                )
            acc = seed.copy()
        else:
            acc = np.zeros(owner_shape, dtype=dtype)
        for sl in rp.sends:
            if sl.count > 0:
                # Unbuffered scatter-add ensures repeated indices (periodic images)
                # and multiple peers targeting the same owned row accumulate faithfully.
                np.add.at(
                    acc,
                    list(sl.local_indices),
                    recv_np[sl.offset : sl.offset + sl.count],
                )
        owners_out.append(acc)
    return tuple(owners_out)


def simulate_indexed_halo_forward(
    descriptor: IndexedHaloExchangeDescriptor,
    owned_by_rank: Sequence[np.ndarray],
    *,
    transport: IndexedHaloTransport | None = None,
    layer_id: int = 0,
) -> tuple[np.ndarray, ...]:
    """Execute indexed multi-peer forward gather across all ranks."""
    active_transport: IndexedHaloTransport = (
        BlockingIndexedHaloTransport() if transport is None else transport
    )
    packed_sends = pack_indexed_halo_sends(
        descriptor, owned_by_rank, direction="forward"
    )
    req = active_transport.start_exchange(
        descriptor, packed_sends, direction="forward", layer_id=layer_id
    )
    packed_recvs = req.wait()
    return unpack_indexed_halo_recvs(descriptor, packed_recvs, direction="forward")


def simulate_indexed_halo_adjoint(
    descriptor: IndexedHaloExchangeDescriptor,
    ghost_adjoints_by_rank: Sequence[np.ndarray],
    *,
    local_owner_adjoints_by_rank: Sequence[np.ndarray] | None = None,
    transport: IndexedHaloTransport | None = None,
    layer_id: int = 0,
) -> tuple[np.ndarray, ...]:
    """Execute indexed multi-peer reverse adjoint scatter-add across all ranks.

    Accumulates remote ghost adjoint contributions into owner buffers (preserving
    ``local_owner_adjoints_by_rank`` if supplied, never overwriting).
    """
    active_transport: IndexedHaloTransport = (
        BlockingIndexedHaloTransport() if transport is None else transport
    )
    packed_sends = pack_indexed_halo_sends(
        descriptor, ghost_adjoints_by_rank, direction="adjoint"
    )
    req = active_transport.start_exchange(
        descriptor, packed_sends, direction="adjoint", layer_id=layer_id
    )
    packed_recvs = req.wait()
    return unpack_indexed_halo_recvs(
        descriptor,
        packed_recvs,
        direction="adjoint",
        local_owner_adjoints_by_rank=local_owner_adjoints_by_rank,
    )


# ---------------------------------------------------------------------------
# 5. Overlapped vs Blocking Split-Phase Step Executor & Timing Metrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IndexedHaloLayerCallbacks:
    """User-supplied per-rank compute callbacks for one split-phase halo layer.

    - ``interior_fn(rank, owned_in, partition) -> interior_out``
    - ``boundary_fn(rank, owned_in, ghosts, partition) -> boundary_out``
    - ``merge_fn(rank, interior_out, boundary_out, partition) -> owned_out``
      (optional; defaults to writing interior and boundary rows into their
      respective owned row indices).
    """

    interior_fn: Callable[[int, np.ndarray, RankRowPartition], np.ndarray]
    boundary_fn: Callable[[int, np.ndarray, np.ndarray, RankRowPartition], np.ndarray]
    merge_fn: (
        Callable[[int, np.ndarray, np.ndarray, RankRowPartition], np.ndarray] | None
    ) = None


@dataclass(frozen=True)
class IndexedHaloLayerMetrics:
    """Fine-grained phase timing and payload volume for one executed halo layer."""

    layer_id: int
    topology_id: str
    bytes_exchanged: int
    pack_time_s: float
    interior_time_s: float
    exposed_wait_s: float
    unpack_time_s: float
    boundary_time_s: float
    merge_time_s: float
    layer_time_s: float


@dataclass(frozen=True)
class IndexedHaloStepMetrics:
    """Aggregated step metrics separating payload bytes, pack, exposed wait, and total time."""

    transport_name: str
    overlapped: bool
    topology_ids: tuple[str, ...]
    bytes_exchanged: int
    pack_time_s: float
    interior_time_s: float
    exposed_wait_s: float
    unpack_time_s: float
    boundary_time_s: float
    merge_time_s: float
    total_step_time_s: float
    layers: tuple[IndexedHaloLayerMetrics, ...]


def _default_merge_rows(
    _rank: int,
    interior_out: np.ndarray,
    boundary_out: np.ndarray,
    partition: RankRowPartition,
) -> np.ndarray:
    import numpy as np  # noqa: TID251

    trailing = (
        interior_out.shape[1:]
        if interior_out.ndim > 1
        else boundary_out.shape[1:]
        if boundary_out.ndim > 1
        else ()
    )
    dtype = interior_out.dtype if interior_out.size > 0 else boundary_out.dtype
    merged = np.empty((partition.owned_count, *trailing), dtype=dtype)
    if partition.interior_local_rows:
        merged[list(partition.interior_local_rows)] = interior_out
    if partition.boundary_local_rows:
        merged[list(partition.boundary_local_rows)] = boundary_out
    return merged


def execute_indexed_halo_layers(
    descriptors: Sequence[IndexedHaloExchangeDescriptor],
    partitions_by_layer: Sequence[Sequence[RankRowPartition]],
    callbacks_by_layer: Sequence[IndexedHaloLayerCallbacks],
    initial_owned_by_rank: Sequence[np.ndarray],
    *,
    transport: IndexedHaloTransport,
    overlap: bool = True,
) -> tuple[tuple[np.ndarray, ...], IndexedHaloStepMetrics]:
    """Execute one or more split-phase indexed halo layers over ``transport``.

    When ``overlap=True`` and ``transport.is_async`` is True, executes the
    split-phase schedule ``pack -> start -> interior_compute -> wait -> unpack
    -> boundary_compute -> merge`` so ``interior_compute`` runs concurrently
    with in-flight peer communication. Otherwise executes the blocking schedule
    ``pack -> start -> wait -> interior_compute -> unpack -> boundary_compute
    -> merge`` where all communication latency is exposed before interior work.
    """
    if not descriptors:
        raise ValueError("descriptors must be nonempty")
    if len(partitions_by_layer) != len(descriptors) or len(callbacks_by_layer) != len(
        descriptors
    ):
        raise ValueError(
            "descriptors, partitions_by_layer, and callbacks_by_layer must have equal length"
        )

    use_overlap = bool(overlap and transport.is_async)
    current_owned = tuple(initial_owned_by_rank)
    layer_metrics: list[IndexedHaloLayerMetrics] = []
    step_t0 = time.perf_counter()

    for layer_id, (desc, parts, cbs) in enumerate(
        zip(descriptors, partitions_by_layer, callbacks_by_layer, strict=True)
    ):
        if len(parts) != desc.num_ranks:
            raise ValueError(
                f"layer {layer_id} partitions length {len(parts)} != num_ranks {desc.num_ranks}"
            )
        for r, part in enumerate(parts):
            if not isinstance(part, RankRowPartition):
                raise TypeError(
                    f"layer {layer_id} partition[{r}] must be RankRowPartition"
                )
            rp = desc.rank_plan(r)
            if part.rank != r or part.owned_count != rp.owned_count:
                raise ValueError(
                    f"layer {layer_id} partition[{r}] (rank={part.rank}, owned={part.owned_count}) "
                    f"does not match descriptor rank {r} (owned={rp.owned_count})"
                )
        layer_t0 = time.perf_counter()

        # 1. Pack
        t0 = time.perf_counter()
        packed_sends = pack_indexed_halo_sends(desc, current_owned, direction="forward")
        pack_time_s = time.perf_counter() - t0

        if use_overlap:
            # 2. Non-blocking start
            req = transport.start_exchange(
                desc, packed_sends, direction="forward", layer_id=layer_id
            )
            waited = False
            try:
                # 3. Interior compute overlaps with in-flight comm!
                t0 = time.perf_counter()
                interior_outs = tuple(
                    cbs.interior_fn(r, current_owned[r], parts[r])
                    for r in range(desc.num_ranks)
                )
                interior_time_s = time.perf_counter() - t0
                # 4. Exposed wait (only residual comm time not hidden by interior work)
                t0 = time.perf_counter()
                packed_recvs = req.wait()
                waited = True
                exposed_wait_s = time.perf_counter() - t0
            finally:
                if not waited:
                    # Drain in-flight transfers before propagating interior_fn exceptions.
                    try:
                        req.wait()
                    except Exception:
                        pass
        else:
            # Blocking schedule: full start + wait is exposed before interior work!
            t0 = time.perf_counter()
            req = transport.start_exchange(
                desc, packed_sends, direction="forward", layer_id=layer_id
            )
            packed_recvs = req.wait()
            exposed_wait_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            interior_outs = tuple(
                cbs.interior_fn(r, current_owned[r], parts[r])
                for r in range(desc.num_ranks)
            )
            interior_time_s = time.perf_counter() - t0

        # 5. Unpack
        t0 = time.perf_counter()
        ghosts_by_rank = unpack_indexed_halo_recvs(
            desc, packed_recvs, direction="forward"
        )
        unpack_time_s = time.perf_counter() - t0

        # 6. Boundary compute (ghost-dependent rows)
        t0 = time.perf_counter()
        boundary_outs = tuple(
            cbs.boundary_fn(r, current_owned[r], ghosts_by_rank[r], parts[r])
            for r in range(desc.num_ranks)
        )
        boundary_time_s = time.perf_counter() - t0

        # 7. Merge/accumulate interior + boundary into owned output
        merge_fn = cbs.merge_fn if cbs.merge_fn is not None else _default_merge_rows
        t0 = time.perf_counter()
        current_owned = tuple(
            merge_fn(r, interior_outs[r], boundary_outs[r], parts[r])
            for r in range(desc.num_ranks)
        )
        merge_time_s = time.perf_counter() - t0

        layer_time_s = time.perf_counter() - layer_t0
        layer_metrics.append(
            IndexedHaloLayerMetrics(
                layer_id=layer_id,
                topology_id=desc.topology_id,
                bytes_exchanged=desc.total_bytes_exchanged,
                pack_time_s=pack_time_s,
                interior_time_s=interior_time_s,
                exposed_wait_s=exposed_wait_s,
                unpack_time_s=unpack_time_s,
                boundary_time_s=boundary_time_s,
                merge_time_s=merge_time_s,
                layer_time_s=layer_time_s,
            )
        )

    total_step_time_s = time.perf_counter() - step_t0
    metrics = IndexedHaloStepMetrics(
        transport_name=transport.name,
        overlapped=use_overlap,
        topology_ids=tuple(m.topology_id for m in layer_metrics),
        bytes_exchanged=sum(m.bytes_exchanged for m in layer_metrics),
        pack_time_s=sum(m.pack_time_s for m in layer_metrics),
        interior_time_s=sum(m.interior_time_s for m in layer_metrics),
        exposed_wait_s=sum(m.exposed_wait_s for m in layer_metrics),
        unpack_time_s=sum(m.unpack_time_s for m in layer_metrics),
        boundary_time_s=sum(m.boundary_time_s for m in layer_metrics),
        merge_time_s=sum(m.merge_time_s for m in layer_metrics),
        total_step_time_s=total_step_time_s,
        layers=tuple(layer_metrics),
    )
    return current_owned, metrics


def execute_indexed_halo_step(
    descriptor: IndexedHaloExchangeDescriptor,
    partitions: Sequence[RankRowPartition],
    callbacks: IndexedHaloLayerCallbacks,
    owned_by_rank: Sequence[np.ndarray],
    *,
    transport: IndexedHaloTransport,
    overlap: bool = True,
) -> tuple[tuple[np.ndarray, ...], IndexedHaloStepMetrics]:
    """Convenience wrapper executing a single split-phase indexed halo layer."""
    return execute_indexed_halo_layers(
        (descriptor,),
        (partitions,),
        (callbacks,),
        owned_by_rank,
        transport=transport,
        overlap=overlap,
    )
