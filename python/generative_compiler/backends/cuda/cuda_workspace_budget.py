"""Bound-shape dynamic CUDA workspace estimation and budget-driven remat selection.

Implements issue #74:

1. **Pure bound-shape workspace estimation** (:func:`estimate_dynamic_cuda_workspace`):
   Replays the exact 256-byte aligned first-fit lifetime packer and scratch
   allocations emitted by :mod:`generative_compiler.tensor.cuda_resident_dynamic_emit`
   and :mod:`generative_compiler.tensor._cuda_dynamic.host_api_template` for any
   concrete symbol extent binding. Accounts for final storage precision (FP32,
   BF16, FP16, FP64, int64, etc.), L2 chunk caps, FP16/BF16 & MLP scratch,
   auto-CSR scratch, chunk offset tables, and pinned full-lifetime buffers while
   explicitly separating persistent weights and static non-workspace allocations.
2. **Opt-in dual-variant compilation** (:func:`compile_dynamic_cuda_budgeted`):
   Compiles at most two variants (``"baseline"`` and ``"min_cut"``), deduplicating
   automatically whenever both plans coincide or ``"min_cut"`` yields no
   workspace reduction at any probed extent.
3. **Preparation-time variant selection & cache keys**
   (:func:`select_dynamic_cuda_variant`, :class:`DynamicCudaVariantSelector`):
   Evaluates bound extents against an explicit workspace budget before kernel
   launch—preserving the incumbent when both variants fit, switching to
   ``"min_cut"`` when only ``"min_cut"`` fits, and failing closed with
   :class:`WorkspaceBudgetExceededError` before any launch when neither fits—and
   encodes ``(selected_variant, shape_bucket)`` into prepared execution state and
   CUDA Graph cache keys without querying CUDA free memory or recompiling.
"""

from __future__ import annotations

import hashlib
import numbers
import typing
from collections.abc import Mapping
from dataclasses import dataclass

from generative_compiler.common.cuda_target import (
    CudaTargetInfo,
    cuda_target_info,
    normalize_cuda_architecture,
)

from .cuda_plan import (
    DEFAULT_DYNAMIC_SCHEDULE,
    TensorPlan,
    TensorSchedule,
    plan_cuda,
)
from .cuda_resident_dynamic_emit import (
    CudaResidentDynamicBundle,
    pack_cuda_resident_dynamic_bundle,
)

if typing.TYPE_CHECKING:
    from collections.abc import Sequence

    from ...ir.contracts import GemmPrecisionMode, WeightStorageDtype
    from ...ir.dynamic_symbolic import DynamicAxisSpec
    from ...ir.program import Program

ALIGNMENT = 256
MAX_INT64 = (1 << 63) - 1
MAX_UINT64 = (1 << 64) - 1
DEFAULT_BASELINE_TIER1_BPU = 81920
DEFAULT_BASELINE_TIER2_BPU = 163840
DEFAULT_MIN_CUT_TIER1_BPU = 512
DEFAULT_MIN_CUT_TIER2_BPU = 1024


def _align_up(nbytes: int, alignment: int = ALIGNMENT) -> int:
    """Round ``nbytes`` up to a multiple of power-of-two ``alignment``."""
    mask = alignment - 1
    return (int(nbytes) + mask) & ~mask


@dataclass(frozen=True)
class DynamicRematConfig:
    """Structured symbolic min-cut rematerialization configuration for :func:`plan_cuda`.

    Backward-compatible with the legacy 3-tuple and 4-tuple ``dynamic_remat_spec``
    inputs while allowing explicit control over ``tier1_trigger_bpu`` and
    ``tier2_trigger_bpu`` for opt-in dual-variant compilation.
    """

    dynamic_axes: Mapping[str, Mapping[int, DynamicAxisSpec]]
    symbol_order: tuple[str, ...]
    index_target_symbols: Mapping[str, str] | None = None
    gemm_precision: str = "fp32"
    tier0_trigger_bpu: int | None = None
    tier1_trigger_bpu: int = DEFAULT_BASELINE_TIER1_BPU
    tier2_trigger_bpu: int = DEFAULT_BASELINE_TIER2_BPU
    enabled: bool = True


class WorkspaceBudgetExceededError(MemoryError, ValueError):
    """Raised before kernel launch when no compiled variant fits the workspace budget."""

    def __init__(
        self,
        *,
        available_workspace_bytes: int,
        required_by_variant: Mapping[str, int],
        bound_extents: Mapping[str, int],
        estimates: Mapping[str, DynamicCudaWorkspaceEstimate] | None = None,
    ) -> None:
        self.available_workspace_bytes = int(available_workspace_bytes)
        self.required_by_variant = {
            str(k): int(v) for k, v in required_by_variant.items()
        }
        self.min_required_workspace_bytes = (
            min(self.required_by_variant.values()) if self.required_by_variant else 0
        )
        self.bound_extents = {str(k): int(v) for k, v in bound_extents.items()}
        self.estimates = dict(estimates or {})
        detail = ", ".join(
            f"{name}={req} bytes" for name, req in self.required_by_variant.items()
        )
        msg = (
            f"Dynamic CUDA workspace budget exceeded for extents {self.bound_extents}: "
            f"available_workspace_bytes={self.available_workspace_bytes}, "
            f"required_workspace_bytes=({detail}); no feasible compiled variant"
        )
        super().__init__(msg)


@dataclass(frozen=True)
class DynamicCudaSlotLayout:
    """Single dynamic-arena slot from the final lowered CUDA storage layout."""

    slot_id: int
    sym_id: int
    sym: str
    bytes_per_unit: int
    first_step: int
    last_step: int
    max_extent_cap: int = 0
    storage_dtype: str = "float32"
    logical_dtype: str = "float32"
    pinned: bool = False
    is_public_io: bool = False
    is_topo_invariant: bool = False
    is_auto_csr_dst: bool = False
    lowp_lowered: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, typing.Any]) -> DynamicCudaSlotLayout:
        return cls(
            slot_id=int(data["slot_id"]),
            sym_id=int(data["sym_id"]),
            sym=str(data["sym"]),
            bytes_per_unit=int(data["bytes_per_unit"]),
            first_step=int(data["first_step"]),
            last_step=int(data["last_step"]),
            max_extent_cap=int(data.get("max_extent_cap", 0)),
            storage_dtype=str(data.get("storage_dtype", "float32")),
            logical_dtype=str(data.get("logical_dtype", "float32")),
            pinned=bool(data.get("pinned", False)),
            is_public_io=bool(data.get("is_public_io", False)),
            is_topo_invariant=bool(data.get("is_topo_invariant", False)),
            is_auto_csr_dst=bool(data.get("is_auto_csr_dst", False)),
            lowp_lowered=bool(data.get("lowp_lowered", False)),
        )


@dataclass(frozen=True)
class DynamicCudaWorkspaceLayout:
    """Final lowered dynamic CUDA storage and scratch layout extracted from a bundle."""

    symbol_order: tuple[str, ...]
    storage_precision: str
    use_lowp_gemm: bool
    lowp_dtype: str
    alignment: int
    dyn_slots: tuple[DynamicCudaSlotLayout, ...]
    fp16_scratch_enabled: bool
    fp16_scratch_element_bytes: int
    fp16_scratch_static_elements: int
    fp16_scratch_pad_elements: int
    fp16_scratch_by_sym: tuple[tuple[str, int], ...]
    mlp_scratch_enabled: bool
    mlp_scratch_sym: str | None
    mlp_scratch_num_bufs: int
    mlp_scratch_width: int
    mlp_scratch_element_bytes: int
    auto_csr_scratch_enabled: bool
    auto_csr_scratch_sym: str | None
    chunk_offsets_scratch_enabled: bool
    chunk_offsets_scratch_sym: str | None
    chunk_size: int
    chunk_offsets_entry_bytes: int
    tcsr_scratch_maps: tuple[tuple[str, str], ...] = ()
    band_staging_scratch_enabled: bool = False
    band_staging_scratch_sym: str | None = None
    band_staging_min_cap: int = 0
    band_staging_bytes: int = 0
    static_arena_bytes: int = 0
    fp16_weights_bytes: int = 0
    mlp_wt_bytes: int = 0
    csr_spline_bytes: int = 0
    weight_entries_arena_bytes: int = 0
    static_constants_and_tables_bytes: int = 0
    static_io_bytes: int = 0

    @property
    def persistent_weight_bytes(self) -> int:
        """Total persistent device bytes dedicated to weights and weight caches."""
        return (
            self.weight_entries_arena_bytes
            + self.fp16_weights_bytes
            + self.mlp_wt_bytes
            + self.csr_spline_bytes
        )

    @property
    def persistent_non_workspace_bytes(self) -> int:
        """Total persistent device bytes allocated outside ``dynamic_arena``."""
        return (
            self.static_arena_bytes
            + self.fp16_weights_bytes
            + self.mlp_wt_bytes
            + self.csr_spline_bytes
        )

    @classmethod
    def from_manifest(
        cls, manifest: Mapping[str, typing.Any]
    ) -> DynamicCudaWorkspaceLayout:
        """Parse a :class:`DynamicCudaWorkspaceLayout` from an emitted CUDA manifest."""
        raw = (
            manifest.get("workspace_layout")
            if "workspace_layout" in manifest
            else manifest
        )
        if not isinstance(raw, Mapping) or "dyn_slots" not in raw:
            raise ValueError(
                "Manifest does not contain 'workspace_layout' metadata required "
                "for bound-shape dynamic CUDA workspace estimation"
            )
        fp16_sc = raw.get("fp16_scratch", {})
        mlp_sc = raw.get("mlp_scratch", {})
        acsr_sc = raw.get("auto_csr_scratch", {})
        tcsr_sc = raw.get("tcsr_scratch", {})
        chk_sc = raw.get("chunk_offsets_scratch", {})
        band_sc = raw.get("band_staging_scratch", {})
        pers = raw.get("persistent", {})
        tcsr_maps_parsed = tuple(
            (str(m["src_sym"]), str(m["dst_sym"]))
            for m in (tcsr_sc.get("maps", ()) if isinstance(tcsr_sc, Mapping) else ())
        )
        fp16_by_sym_raw = fp16_sc.get("by_sym", {})
        fp16_by_sym = tuple(
            (str(k), int(v)) for k, v in sorted(fp16_by_sym_raw.items())
        )
        return cls(
            symbol_order=tuple(str(s) for s in raw.get("symbol_order", ())),
            storage_precision=str(raw.get("storage_precision", "fp32")),
            use_lowp_gemm=bool(raw.get("use_lowp_gemm", False)),
            lowp_dtype=str(raw.get("lowp_dtype", "none")),
            alignment=int(raw.get("alignment", ALIGNMENT)),
            dyn_slots=tuple(
                DynamicCudaSlotLayout.from_dict(slot) for slot in raw["dyn_slots"]
            ),
            fp16_scratch_enabled=bool(fp16_sc.get("enabled", False)),
            fp16_scratch_element_bytes=int(fp16_sc.get("element_bytes", 2)),
            fp16_scratch_static_elements=int(fp16_sc.get("static_elements", 0)),
            fp16_scratch_pad_elements=int(fp16_sc.get("pad_elements", 0)),
            fp16_scratch_by_sym=fp16_by_sym,
            mlp_scratch_enabled=bool(mlp_sc.get("enabled", False)),
            mlp_scratch_sym=(None if mlp_sc.get("sym") is None else str(mlp_sc["sym"])),
            mlp_scratch_num_bufs=int(mlp_sc.get("num_bufs", 0)),
            mlp_scratch_width=int(mlp_sc.get("width", 0)),
            mlp_scratch_element_bytes=int(mlp_sc.get("element_bytes", 4)),
            auto_csr_scratch_enabled=bool(acsr_sc.get("enabled", False)),
            auto_csr_scratch_sym=(
                None if acsr_sc.get("sym") is None else str(acsr_sc["sym"])
            ),
            tcsr_scratch_maps=tcsr_maps_parsed,
            chunk_offsets_scratch_enabled=bool(chk_sc.get("enabled", False)),
            chunk_offsets_scratch_sym=(
                None if chk_sc.get("sym") is None else str(chk_sc["sym"])
            ),
            chunk_size=int(chk_sc.get("chunk_size", 0)),
            chunk_offsets_entry_bytes=int(chk_sc.get("entry_bytes", 8)),
            band_staging_scratch_enabled=bool(band_sc.get("enabled", False)),
            band_staging_scratch_sym=(
                None if band_sc.get("sym") is None else str(band_sc["sym"])
            ),
            band_staging_min_cap=int(band_sc.get("min_cap", 0)),
            band_staging_bytes=int(band_sc.get("bytes", 0)),
            static_arena_bytes=int(pers.get("static_arena_bytes", 0)),
            fp16_weights_bytes=int(pers.get("fp16_weights_bytes", 0)),
            mlp_wt_bytes=int(pers.get("mlp_wt_bytes", 0)),
            csr_spline_bytes=int(pers.get("csr_spline_bytes", 0)),
            weight_entries_arena_bytes=int(pers.get("weight_entries_arena_bytes", 0)),
            static_constants_and_tables_bytes=int(
                pers.get("static_constants_and_tables_bytes", 0)
            ),
            static_io_bytes=int(pers.get("static_io_bytes", 0)),
        )


@dataclass(frozen=True)
class DynamicCudaWorkspaceEstimate:
    """Exact bound-shape dynamic CUDA workspace estimate and memory breakdown."""

    required_workspace_bytes: int
    peak_arena_bytes: int
    scratch_bytes: int
    pinned_bytes: int
    persistent_weight_bytes: int
    io_buffer_bytes: int
    chunk_capped_buffers: tuple[dict[str, typing.Any], ...]
    bound_extents: dict[str, int]
    fits_budget: bool | None
    workspace_budget_bytes: int | None
    storage_precision: str
    breakdown: dict[str, typing.Any]


@dataclass(frozen=True)
class DynamicCudaVariantSelection:
    """Preparation-time selection decision across compiled dynamic CUDA variants."""

    selected_variant: str
    estimated_workspace_bytes: int
    workspace_budget_bytes: int | None
    decision_reason: str
    shape_bucket: tuple[tuple[str, int], ...]
    variants_available: tuple[str, ...]
    deduplicated: bool
    estimates: dict[str, DynamicCudaWorkspaceEstimate]
    graph_cache_key: tuple[typing.Any, ...]


@dataclass(frozen=True)
class PreparedDynamicCudaState:
    """Structured prepared execution state and diagnostics for dynamic CUDA."""

    selected_variant: str
    estimated_workspace_bytes: int
    workspace_budget_bytes: int | None
    decision_reason: str
    shape_bucket: tuple[tuple[str, int], ...]
    variants_available: tuple[str, ...]
    deduplicated: bool
    bound_extents: dict[str, int]
    graph_cache_key: tuple[typing.Any, ...]
    estimate: DynamicCudaWorkspaceEstimate
    all_estimates: dict[str, DynamicCudaWorkspaceEstimate]
    actual_workspace_bytes: int | None = None
    actual_capacity_bytes: int | None = None

    def to_dict(self) -> dict[str, typing.Any]:
        """Return a JSON-friendly dictionary view of execution diagnostics."""
        return {
            "selected_variant": self.selected_variant,
            "estimated_workspace_bytes": self.estimated_workspace_bytes,
            "workspace_budget_bytes": self.workspace_budget_bytes,
            "decision_reason": self.decision_reason,
            "shape_bucket": [list(item) for item in self.shape_bucket],
            "variants_available": list(self.variants_available),
            "deduplicated": self.deduplicated,
            "bound_extents": dict(self.bound_extents),
            "graph_cache_key": self.graph_cache_key,
            "actual_workspace_bytes": self.actual_workspace_bytes,
            "actual_capacity_bytes": self.actual_capacity_bytes,
        }


@dataclass(frozen=True)
class BudgetedDynamicCudaBundle:
    """Opt-in dual-variant (at most 2) dynamic CUDA bundle with deduplication metadata."""

    variants: dict[str, CudaResidentDynamicBundle]
    deduplicated: bool
    dedup_reason: str | None
    symbol_order: tuple[str, ...]
    gemm_precision: str
    remat_config: dict[str, typing.Any]

    @property
    def variants_available(self) -> tuple[str, ...]:
        return tuple(self.variants.keys())

    @property
    def baseline(self) -> CudaResidentDynamicBundle:
        return self.variants["baseline"]

    @property
    def min_cut(self) -> CudaResidentDynamicBundle | None:
        return self.variants.get("min_cut")

    def layout(self, variant: str = "baseline") -> DynamicCudaWorkspaceLayout:
        if variant not in self.variants:
            raise KeyError(
                f"Unknown variant {variant!r}; available variants: {self.variants_available}"
            )
        return extract_dynamic_cuda_workspace_layout(self.variants[variant])

    def estimate(
        self,
        bound_extents: Mapping[str, int] | Sequence[int],
        *,
        variant: str = "baseline",
        workspace_budget_bytes: int | None = None,
    ) -> DynamicCudaWorkspaceEstimate:
        return estimate_dynamic_cuda_workspace(
            self.variants[variant],
            bound_extents,
            workspace_budget_bytes=workspace_budget_bytes,
        )

    def select(
        self,
        bound_extents: Mapping[str, int] | Sequence[int],
        *,
        workspace_budget_bytes: int | None = None,
        incumbent_variant: str | None = None,
    ) -> DynamicCudaVariantSelection:
        return select_dynamic_cuda_variant(
            self.variants,
            bound_extents,
            workspace_budget_bytes=workspace_budget_bytes,
            incumbent_variant=incumbent_variant,
            deduplicated=self.deduplicated,
        )


def extract_dynamic_cuda_workspace_layout(
    source: (
        DynamicCudaWorkspaceLayout
        | CudaResidentDynamicBundle
        | BudgetedDynamicCudaBundle
        | Mapping[str, typing.Any]
        | typing.Any
    ),
    *,
    variant: str = "baseline",
) -> DynamicCudaWorkspaceLayout:
    """Extract a :class:`DynamicCudaWorkspaceLayout` from a bundle, manifest, or program."""
    if isinstance(source, DynamicCudaWorkspaceLayout):
        return source
    if isinstance(source, BudgetedDynamicCudaBundle):
        return source.layout(variant)
    if isinstance(source, CudaResidentDynamicBundle):
        return DynamicCudaWorkspaceLayout.from_manifest(source.manifest)
    if isinstance(source, Mapping):
        return DynamicCudaWorkspaceLayout.from_manifest(source)
    manifest = getattr(source, "manifest", None)
    if isinstance(manifest, Mapping):
        return DynamicCudaWorkspaceLayout.from_manifest(manifest)
    raise TypeError(
        "Expected DynamicCudaWorkspaceLayout, CudaResidentDynamicBundle, "
        "BudgetedDynamicCudaBundle, manifest mapping, or CompiledDynamicProgram; "
        f"got {type(source).__name__}"
    )


def _normalize_bound_extents(
    symbol_order: Sequence[str],
    bound_extents: Mapping[str, int] | Sequence[int],
) -> dict[str, int]:
    """Resolve and strictly validate non-negative int64 extents for every symbol."""
    if isinstance(bound_extents, Mapping):
        extents_map = typing.cast("Mapping[str, int]", bound_extents)
        out: dict[str, int] = {}
        missing = [s for s in symbol_order if s not in extents_map]
        if missing:
            raise ValueError(
                f"Missing bound extents for dynamic symbols {missing}; "
                f"expected all of {tuple(symbol_order)}"
            )
        for s in symbol_order:
            val = extents_map[s]
            if isinstance(val, bool) or not isinstance(val, numbers.Integral):
                raise ValueError(  # noqa: TRY004 - preserve ValueError API contract
                    f"Bound extent for symbol {s!r} must be a non-negative integer, got {val!r}"
                )
            ival = int(val)
            if ival < 0 or ival > MAX_INT64:
                raise ValueError(
                    f"Bound extent for symbol {s!r} must be in [0, {MAX_INT64}], got {ival}"
                )
            out[s] = ival
        return out
    if len(bound_extents) != len(symbol_order):
        raise ValueError(
            f"Expected {len(symbol_order)} bound extents for {tuple(symbol_order)}, "
            f"got {len(bound_extents)}"
        )
    out = {}
    for s, val in zip(symbol_order, bound_extents, strict=True):
        if isinstance(val, bool) or not isinstance(val, numbers.Integral):
            raise ValueError(  # noqa: TRY004 - preserve ValueError API contract
                f"Bound extent for symbol {s!r} must be a non-negative integer, got {val!r}"
            )
        ival = int(val)
        if ival < 0 or ival > MAX_INT64:
            raise ValueError(
                f"Bound extent for symbol {s!r} must be in [0, {MAX_INT64}], got {ival}"
            )
        out[s] = ival
    return out


def _validate_budget(workspace_budget_bytes: int | None) -> int | None:
    if workspace_budget_bytes is None:
        return None
    if isinstance(workspace_budget_bytes, bool) or not isinstance(
        workspace_budget_bytes, numbers.Integral
    ):
        raise ValueError(  # noqa: TRY004 - preserve ValueError API contract
            "workspace_budget_bytes must be a non-negative integer or None, "
            f"got {workspace_budget_bytes!r}"
        )
    ival = int(workspace_budget_bytes)
    if ival < 0 or ival > MAX_UINT64:
        raise ValueError(
            f"workspace_budget_bytes must be a non-negative integer in [0, {MAX_UINT64}], got {ival}"
        )
    return ival


def compute_shape_bucket(
    layout_or_symbols: DynamicCudaWorkspaceLayout | Sequence[str],
    bound_extents: Mapping[str, int] | Sequence[int],
) -> tuple[tuple[str, int], ...]:
    """Compute a deterministic canonical shape-bucket key for ``bound_extents``.

    Because dynamic CUDA arena offsets and launch grids depend directly on the
    bound symbolic extents, the canonical bucket key preserves exact per-symbol
    extents in ``symbol_order`` so incompatible shapes never alias prepared
    state or CUDA Graph cache entries.
    """
    symbol_order = (
        layout_or_symbols.symbol_order
        if isinstance(layout_or_symbols, DynamicCudaWorkspaceLayout)
        else tuple(layout_or_symbols)
    )
    ext = _normalize_bound_extents(symbol_order, bound_extents)
    return tuple((s, ext[s]) for s in symbol_order)


def make_graph_cache_key(
    selected_variant: str,
    shape_bucket: tuple[tuple[str, int], ...],
) -> tuple[typing.Any, ...]:
    """Construct the canonical CUDA Graph cache key for a variant + shape bucket."""
    return (str(selected_variant), tuple(shape_bucket))


def variant_id_tag(variant_name: str) -> int:
    """Return a stable non-zero 64-bit numeric tag identifying a variant in C++."""
    digest = hashlib.blake2b(
        f"gqc-variant:{variant_name}".encode(), digest_size=8
    ).digest()
    val = int.from_bytes(digest, "little", signed=False)
    return val if val != 0 else 1


def shape_bucket_hash_tag(shape_bucket: tuple[tuple[str, int], ...]) -> int:
    """Return a stable non-zero 64-bit numeric hash for a canonical shape bucket."""
    payload = "|".join(f"{s}={v}" for s, v in shape_bucket)
    digest = hashlib.blake2b(
        f"gqc-shape-bucket:{payload}".encode(), digest_size=8
    ).digest()
    val = int.from_bytes(digest, "little", signed=False)
    return val if val != 0 else 1


def estimate_dynamic_cuda_workspace(
    source: (
        DynamicCudaWorkspaceLayout
        | CudaResidentDynamicBundle
        | BudgetedDynamicCudaBundle
        | Mapping[str, typing.Any]
        | typing.Any
    ),
    bound_extents: Mapping[str, int] | Sequence[int],
    *,
    workspace_budget_bytes: int | None = None,
    variant: str = "baseline",
) -> DynamicCudaWorkspaceEstimate:
    """Compute exact bound-shape dynamic CUDA workspace requirements without touching a GPU.

    Matches the deterministic 256-byte aligned first-fit lifetime packing and
    auxiliary scratch allocations in ``cuda_prepare`` byte-for-byte while
    explicitly separating persistent weights and non-workspace memory.
    """
    layout = extract_dynamic_cuda_workspace_layout(source, variant=variant)
    ext = _normalize_bound_extents(layout.symbol_order, bound_extents)
    budget = _validate_budget(workspace_budget_bytes)
    align = layout.alignment

    # Step 1: Deterministic 256-byte aligned first-fit interval packing,
    # matching host_api_template.py::cuda_prepare identically.
    live: list[tuple[int, int, int]] = []  # (last_step, offset, aligned_size)
    free_b: list[tuple[int, int]] = []  # (offset, size)
    peak = 0
    pinned_bytes = 0
    dynamic_io_bytes = 0
    pinned_aux_bytes = 0
    slot_bytes_by_dtype: dict[str, int] = {}
    lowp_dyn_slot_count = 0
    chunk_capped: list[dict[str, typing.Any]] = []

    slot_order = sorted(
        range(len(layout.dyn_slots)),
        key=lambda idx: layout.dyn_slots[idx].first_step,
    )
    for i in slot_order:
        sp = layout.dyn_slots[i]
        cur_step = sp.first_step
        next_live: list[tuple[int, int, int]] = []
        for last_s, off_s, sz_s in live:
            if last_s < cur_step:
                free_b.append((off_s, sz_s))
            else:
                next_live.append((last_s, off_s, sz_s))
        live = next_live

        if len(free_b) > 1:
            free_b.sort(key=lambda blk: blk[0])
            merged: list[tuple[int, int]] = [free_b[0]]
            for blk_off, blk_sz in free_b[1:]:
                prev_off, prev_sz = merged[-1]
                if prev_off + prev_sz == blk_off:
                    merged[-1] = (prev_off, prev_sz + blk_sz)
                else:
                    merged.append((blk_off, blk_sz))
            free_b = merged

        bound_sym_ext = ext[sp.sym]
        if sp.max_extent_cap > 0 and bound_sym_ext > sp.max_extent_cap:
            eff_ext = sp.max_extent_cap
            uncapped_raw = bound_sym_ext * sp.bytes_per_unit
            uncapped_aligned = _align_up(uncapped_raw, align)
        else:
            eff_ext = bound_sym_ext
            uncapped_aligned = None

        raw_sz = eff_ext * sp.bytes_per_unit
        aligned = _align_up(raw_sz, align)

        chosen = -1
        for k, (blk_off, blk_sz) in enumerate(free_b):
            if blk_sz >= aligned:
                chosen = blk_off
                if blk_sz == aligned:
                    free_b.pop(k)
                else:
                    free_b[k] = (blk_off + aligned, blk_sz - aligned)
                break
        if chosen < 0:
            chosen = peak
            peak += aligned

        live.append((sp.last_step, chosen, aligned))

        if sp.pinned:
            pinned_bytes += aligned
            if sp.is_public_io:
                dynamic_io_bytes += aligned
            else:
                pinned_aux_bytes += aligned
        elif sp.is_public_io:
            dynamic_io_bytes += aligned

        slot_bytes_by_dtype[sp.storage_dtype] = (
            slot_bytes_by_dtype.get(sp.storage_dtype, 0) + aligned
        )
        if sp.lowp_lowered:
            lowp_dyn_slot_count += 1

        if sp.max_extent_cap > 0:
            capped_info = {
                "slot_id": sp.slot_id,
                "sym": sp.sym,
                "max_extent_cap": sp.max_extent_cap,
                "bound_extent": bound_sym_ext,
                "effective_extent": eff_ext,
                "cap_active": bound_sym_ext > sp.max_extent_cap,
                "capped_bytes": aligned,
                "uncapped_bytes": (
                    uncapped_aligned if uncapped_aligned is not None else aligned
                ),
                "saved_bytes": (
                    max(0, uncapped_aligned - aligned)
                    if uncapped_aligned is not None
                    else 0
                ),
                "storage_dtype": sp.storage_dtype,
            }
            chunk_capped.append(capped_info)

    peak_arena_bytes = peak

    # Step 2: FP16 / BF16 GEMM activation scratch.
    fp16_scratch_bytes = 0
    if layout.fp16_scratch_enabled:
        fp16_need = (
            layout.fp16_scratch_static_elements * layout.fp16_scratch_element_bytes
        )
        for sym_name, factor in layout.fp16_scratch_by_sym:
            cand = (
                ext[sym_name] * factor + layout.fp16_scratch_pad_elements
            ) * layout.fp16_scratch_element_bytes
            fp16_need = max(fp16_need, cand)
        peak_before = peak
        peak = _align_up(peak, align)
        peak += fp16_need
        fp16_scratch_bytes = peak - peak_before

    # Step 3: Fused MLP activation/gradient scratch.
    mlp_scratch_bytes = 0
    if (
        layout.mlp_scratch_enabled
        and layout.mlp_scratch_sym is not None
        and ext[layout.mlp_scratch_sym] > 0
    ):
        bstr = _align_up(
            ext[layout.mlp_scratch_sym]
            * layout.mlp_scratch_width
            * layout.mlp_scratch_element_bytes,
            align,
        )
        peak_before = peak
        peak = _align_up(peak, align)
        peak += layout.mlp_scratch_num_bufs * bstr
        mlp_scratch_bytes = peak - peak_before

    # Step 4: Auto-CSR row_ptr + block_max scratch.
    auto_csr_scratch_bytes = 0
    if (
        layout.auto_csr_scratch_enabled
        and layout.auto_csr_scratch_sym is not None
        and ext[layout.auto_csr_scratch_sym] > 0
    ):
        n_ac = ext[layout.auto_csr_scratch_sym]
        rp_bytes = _align_up((n_ac + 1) * 4, align)
        nb_ac = (n_ac + 1024) // 1024
        bm_bytes = _align_up(nb_ac * 4, align)
        peak_before = peak
        peak = _align_up(peak, align)
        peak += 256 + rp_bytes + bm_bytes
        auto_csr_scratch_bytes = peak - peak_before

    # Step 4b: Runtime-cached auto_transpose_csr scratch (per unsorted map).
    tcsr_scratch_bytes = 0
    for src_sym_tc, dst_sym_tc in layout.tcsr_scratch_maps:
        if ext[dst_sym_tc] > 0:
            n_tc = ext[dst_sym_tc]
            e_tc = max(1, ext[src_sym_tc])
            rp_tc = _align_up((n_tc + 1) * 4, align)
            nb_tc = (n_tc + 1024) // 1024
            bm_tc = _align_up(nb_tc * 4, align)
            perm_tc = _align_up(e_tc * 4, align)
            peak_before = peak
            peak = _align_up(peak, align)
            peak += 256 + rp_tc + rp_tc + rp_tc + bm_tc + perm_tc
            tcsr_scratch_bytes += peak - peak_before

    # Step 5: L2-chunked per-chunk slot offset table scratch.
    chunk_offsets_scratch_bytes = 0
    if (
        layout.chunk_offsets_scratch_enabled
        and layout.chunk_offsets_scratch_sym is not None
        and layout.chunk_size > 0
        and ext[layout.chunk_offsets_scratch_sym] > layout.chunk_size
    ):
        c_ext = ext[layout.chunk_offsets_scratch_sym]
        n_chunks = (c_ext + layout.chunk_size - 1) // layout.chunk_size
        c_bytes = _align_up(
            n_chunks * len(layout.dyn_slots) * layout.chunk_offsets_entry_bytes,
            align,
        )
        peak_before = peak
        peak = _align_up(peak, align)
        peak += c_bytes
        chunk_offsets_scratch_bytes = peak - peak_before

    # Step 6: Optional CUDA-Graph staged receiver-band scratch (0 when unused).
    if (
        layout.band_staging_scratch_enabled
        and layout.band_staging_scratch_sym is not None
        and layout.band_staging_bytes > 0
        and ext[layout.band_staging_scratch_sym] > layout.band_staging_min_cap
    ):
        peak = _align_up(peak, align)
        peak += layout.band_staging_bytes

    required_workspace_bytes = peak
    scratch_bytes = required_workspace_bytes - peak_arena_bytes
    transient_arena_bytes = max(0, peak_arena_bytes - pinned_bytes)
    io_buffer_bytes = dynamic_io_bytes + layout.static_io_bytes
    fits_budget = None if budget is None else (required_workspace_bytes <= budget)
    runtime_capacity_with_headroom_bytes = (
        required_workspace_bytes + (required_workspace_bytes >> 3) + 4096
        if required_workspace_bytes > 0
        else 0
    )

    breakdown: dict[str, typing.Any] = {
        "peak_arena_bytes": peak_arena_bytes,
        "transient_arena_bytes": transient_arena_bytes,
        "pinned_bytes": pinned_bytes,
        "pinned_aux_bytes": pinned_aux_bytes,
        "dynamic_io_bytes": dynamic_io_bytes,
        "static_io_bytes": layout.static_io_bytes,
        "io_buffer_bytes": io_buffer_bytes,
        "scratch_bytes": scratch_bytes,
        "fp16_scratch_bytes": fp16_scratch_bytes,
        "mlp_scratch_bytes": mlp_scratch_bytes,
        "auto_csr_scratch_bytes": auto_csr_scratch_bytes,
        "tcsr_scratch_bytes": tcsr_scratch_bytes,
        "chunk_offsets_scratch_bytes": chunk_offsets_scratch_bytes,
        "persistent_weight_bytes": layout.persistent_weight_bytes,
        "persistent_non_workspace_bytes": layout.persistent_non_workspace_bytes,
        "static_arena_bytes": layout.static_arena_bytes,
        "fp16_weights_bytes": layout.fp16_weights_bytes,
        "mlp_wt_bytes": layout.mlp_wt_bytes,
        "csr_spline_bytes": layout.csr_spline_bytes,
        "weight_entries_arena_bytes": layout.weight_entries_arena_bytes,
        "static_constants_and_tables_bytes": layout.static_constants_and_tables_bytes,
        "slot_bytes_by_dtype": dict(sorted(slot_bytes_by_dtype.items())),
        "lowp_dyn_slot_count": lowp_dyn_slot_count,
        "total_dyn_slot_count": len(layout.dyn_slots),
        "chunk_size": layout.chunk_size,
        "chunk_capped_saved_bytes": sum(int(c["saved_bytes"]) for c in chunk_capped),
        "runtime_capacity_with_headroom_bytes": runtime_capacity_with_headroom_bytes,
    }

    return DynamicCudaWorkspaceEstimate(
        required_workspace_bytes=required_workspace_bytes,
        peak_arena_bytes=peak_arena_bytes,
        scratch_bytes=scratch_bytes,
        pinned_bytes=pinned_bytes,
        persistent_weight_bytes=layout.persistent_weight_bytes,
        io_buffer_bytes=io_buffer_bytes,
        chunk_capped_buffers=tuple(chunk_capped),
        bound_extents=ext,
        fits_budget=fits_budget,
        workspace_budget_bytes=budget,
        storage_precision=layout.storage_precision,
        breakdown=breakdown,
    )


def select_dynamic_cuda_variant(
    variants: Mapping[str, typing.Any] | BudgetedDynamicCudaBundle,
    bound_extents: Mapping[str, int] | Sequence[int],
    *,
    workspace_budget_bytes: int | None = None,
    incumbent_variant: str | None = None,
    deduplicated: bool | None = None,
    shape_bucket: tuple[tuple[str, int], ...] | None = None,
) -> DynamicCudaVariantSelection:
    """Select the feasible dynamic CUDA variant at preparation time before launch.

    Decision policy:
    - If **both** ``"baseline"`` and ``"min_cut"`` fit ``workspace_budget_bytes``:
      preserve the incumbent (``"baseline"`` by default, or currently prepared
      feasible variant) and report ``decision_reason="both_fit_preserve_incumbent"``.
    - If **only** ``"min_cut"`` fits: select ``"min_cut"`` and report
      ``decision_reason="budget_requires_min_cut"``.
    - If **neither** fits: raise :class:`WorkspaceBudgetExceededError` before
      launching any kernel, reporting exact required bytes for every variant
      and ``available_workspace_bytes``.
    """
    if isinstance(variants, BudgetedDynamicCudaBundle):
        variant_map: Mapping[str, typing.Any] = variants.variants
        is_dedup = variants.deduplicated if deduplicated is None else bool(deduplicated)
    else:
        variant_map = variants
        is_dedup = bool(deduplicated) if deduplicated is not None else False

    if not variant_map:
        raise ValueError("select_dynamic_cuda_variant requires at least one variant")

    budget = _validate_budget(workspace_budget_bytes)
    layouts = {
        name: extract_dynamic_cuda_workspace_layout(obj)
        for name, obj in variant_map.items()
    }
    first_layout = next(iter(layouts.values()))
    bucket = (
        shape_bucket
        if shape_bucket is not None
        else compute_shape_bucket(first_layout, bound_extents)
    )
    estimates = {
        name: estimate_dynamic_cuda_workspace(
            layout, bound_extents, workspace_budget_bytes=budget
        )
        for name, layout in layouts.items()
    }
    avail = tuple(variant_map.keys())
    default_incumbent = "baseline" if "baseline" in variant_map else avail[0]
    incumbent = (
        incumbent_variant
        if (incumbent_variant is not None and incumbent_variant in variant_map)
        else default_incumbent
    )

    if budget is None:
        chosen = incumbent
        if len(avail) == 1:
            reason = "single_variant_no_budget"
        elif incumbent_variant is not None and incumbent_variant in variant_map:
            reason = "both_fit_preserve_incumbent"
        else:
            reason = "no_budget_default_baseline"
    else:
        feasible = [name for name in avail if estimates[name].fits_budget]
        if not feasible:
            raise WorkspaceBudgetExceededError(
                available_workspace_bytes=budget,
                required_by_variant={
                    name: est.required_workspace_bytes
                    for name, est in estimates.items()
                },
                bound_extents=estimates[default_incumbent].bound_extents,
                estimates=estimates,
            )
        if "baseline" in feasible and "min_cut" in feasible:
            chosen = incumbent if incumbent in feasible else "baseline"
            reason = "both_fit_preserve_incumbent"
        elif feasible == ["min_cut"]:
            chosen = "min_cut"
            reason = "budget_requires_min_cut"
        elif len(avail) == 1:
            chosen = feasible[0]
            reason = "only_variant_fits_budget"
        elif feasible == ["baseline"]:
            chosen = "baseline"
            reason = "only_baseline_fits_budget"
        else:
            chosen = incumbent if incumbent in feasible else feasible[0]
            reason = "both_fit_preserve_incumbent"

    chosen_est = estimates[chosen]
    return DynamicCudaVariantSelection(
        selected_variant=chosen,
        estimated_workspace_bytes=chosen_est.required_workspace_bytes,
        workspace_budget_bytes=budget,
        decision_reason=reason,
        shape_bucket=bucket,
        variants_available=avail,
        deduplicated=is_dedup,
        estimates=estimates,
        graph_cache_key=make_graph_cache_key(chosen, bucket),
    )


class DynamicCudaVariantSelector:
    """Stateful preparation-time variant selector with shape-bucket & graph-key cache.

    Used both directly in CPU unit tests (with no GPU required) and inside
    :class:`~generative_compiler.tensor.native_jit.CompiledDynamicProgram` so
    preparation binds once per compatible ``(selected_variant, shape_bucket)``
    without querying CUDA free memory or recompiling on every replay.
    """

    def __init__(
        self,
        variants: Mapping[str, typing.Any] | BudgetedDynamicCudaBundle,
        *,
        deduplicated: bool | None = None,
        default_workspace_budget_bytes: int | None = None,
    ) -> None:
        if isinstance(variants, BudgetedDynamicCudaBundle):
            self._layouts = {
                name: extract_dynamic_cuda_workspace_layout(bundle)
                for name, bundle in variants.variants.items()
            }
            self.deduplicated = (
                variants.deduplicated if deduplicated is None else bool(deduplicated)
            )
        else:
            self._layouts = {
                name: extract_dynamic_cuda_workspace_layout(obj)
                for name, obj in variants.items()
            }
            self.deduplicated = (
                bool(deduplicated) if deduplicated is not None else False
            )
        if not self._layouts:
            raise ValueError("DynamicCudaVariantSelector requires at least one variant")
        self.variants_available: tuple[str, ...] = tuple(self._layouts.keys())
        self.symbol_order: tuple[str, ...] = next(
            iter(self._layouts.values())
        ).symbol_order
        self.default_workspace_budget_bytes = _validate_budget(
            default_workspace_budget_bytes
        )
        self._prepared_state: PreparedDynamicCudaState | None = None
        self._prepared_cache: dict[
            tuple[typing.Any, ...], PreparedDynamicCudaState
        ] = {}
        # Memoize pure variant-selection decisions by (sym_tuple, eff_budget, incumbent)
        # and cache the exact active call key so steady-state replays avoid re-running
        # O(num_buffers) symbolic interval packing on every step.
        self._selection_cache: dict[
            tuple[tuple[int, ...], int | None, str | None],
            DynamicCudaVariantSelection,
        ] = {}
        self._fast_active_key: tuple[tuple[int, ...], int | None, str | None] | None = (
            None
        )
        self.prepare_calls: int = 0
        self.cache_hits: int = 0

    @property
    def incumbent_variant(self) -> str | None:
        return (
            None
            if self._prepared_state is None
            else self._prepared_state.selected_variant
        )

    @property
    def prepared_state(self) -> PreparedDynamicCudaState | None:
        return self._prepared_state

    def layout(self, variant: str = "baseline") -> DynamicCudaWorkspaceLayout:
        return self._layouts[variant]

    def plan_prepare(
        self,
        bound_extents: Mapping[str, int] | Sequence[int],
        *,
        workspace_budget_bytes: int | None = None,
        prefer_baseline: bool = False,
        actual_workspace_bytes: int | None = None,
        actual_capacity_bytes: int | None = None,
    ) -> tuple[PreparedDynamicCudaState, bool]:
        """Compute candidate prepared state WITHOUT mutating active selector state.

        Native runtimes call :meth:`plan_prepare`, execute the CUDA prepare call,
        and then call :meth:`commit_prepare` only after the device call succeeds so
        a native failure never corrupts the previously valid prepared state.
        """
        eff_budget = (
            self.default_workspace_budget_bytes
            if workspace_budget_bytes is None
            else _validate_budget(workspace_budget_bytes)
        )
        cur = self._prepared_state
        incumbent = (
            None if prefer_baseline else (None if cur is None else cur.selected_variant)
        )
        if (
            cur is not None
            and isinstance(bound_extents, tuple)
            and len(bound_extents) == len(self.symbol_order)
            and self._fast_active_key == (bound_extents, eff_budget, incumbent)
            and actual_workspace_bytes is None
            and actual_capacity_bytes is None
            and (
                eff_budget is None
                or cur.actual_capacity_bytes is None
                or cur.actual_capacity_bytes <= eff_budget
            )
        ):
            return cur, False

        norm_ext = _normalize_bound_extents(self.symbol_order, bound_extents)
        sym_tuple = tuple(norm_ext[s] for s in self.symbol_order)
        sel_key = (sym_tuple, eff_budget, incumbent)
        if (
            cur is not None
            and self._fast_active_key == sel_key
            and actual_workspace_bytes is None
            and actual_capacity_bytes is None
            and (
                eff_budget is None
                or cur.actual_capacity_bytes is None
                or cur.actual_capacity_bytes <= eff_budget
            )
        ):
            return cur, False

        selection = self._selection_cache.get(sel_key)
        if selection is None:
            selection = select_dynamic_cuda_variant(
                self._layouts,
                norm_ext,
                workspace_budget_bytes=eff_budget,
                incumbent_variant=incumbent,
                deduplicated=self.deduplicated,
            )
            if len(self._selection_cache) >= 256:
                self._selection_cache.clear()
            self._selection_cache[sel_key] = selection
        cache_key = selection.graph_cache_key
        # Reuse the active prepared binding when variant and shape bucket match
        # and any previously allocated device capacity still fits the budget.
        same_active = (
            cur is not None
            and cur.graph_cache_key == cache_key
            and (
                eff_budget is None
                or cur.actual_capacity_bytes is None
                or cur.actual_capacity_bytes <= eff_budget
            )
        )
        if same_active and cur is not None:
            updated = PreparedDynamicCudaState(
                selected_variant=selection.selected_variant,
                estimated_workspace_bytes=selection.estimated_workspace_bytes,
                workspace_budget_bytes=eff_budget,
                decision_reason=selection.decision_reason,
                shape_bucket=selection.shape_bucket,
                variants_available=selection.variants_available,
                deduplicated=selection.deduplicated,
                bound_extents=selection.estimates[
                    selection.selected_variant
                ].bound_extents,
                graph_cache_key=cache_key,
                estimate=selection.estimates[selection.selected_variant],
                all_estimates=selection.estimates,
                actual_workspace_bytes=(
                    cur.actual_workspace_bytes
                    if actual_workspace_bytes is None
                    else actual_workspace_bytes
                ),
                actual_capacity_bytes=(
                    cur.actual_capacity_bytes
                    if actual_capacity_bytes is None
                    else actual_capacity_bytes
                ),
            )
            return updated, False

        state = PreparedDynamicCudaState(
            selected_variant=selection.selected_variant,
            estimated_workspace_bytes=selection.estimated_workspace_bytes,
            workspace_budget_bytes=eff_budget,
            decision_reason=selection.decision_reason,
            shape_bucket=selection.shape_bucket,
            variants_available=selection.variants_available,
            deduplicated=selection.deduplicated,
            bound_extents=selection.estimates[selection.selected_variant].bound_extents,
            graph_cache_key=cache_key,
            estimate=selection.estimates[selection.selected_variant],
            all_estimates=selection.estimates,
            actual_workspace_bytes=actual_workspace_bytes,
            actual_capacity_bytes=actual_capacity_bytes,
        )
        return state, True

    def commit_prepare(
        self,
        state: PreparedDynamicCudaState,
        *,
        from_cache: bool,
        actual_workspace_bytes: int | None = None,
        actual_capacity_bytes: int | None = None,
    ) -> PreparedDynamicCudaState:
        """Commit a validated prepared state after backend preparation succeeds."""
        if (
            from_cache
            and state is self._prepared_state
            and (
                actual_workspace_bytes is None
                or actual_workspace_bytes == state.actual_workspace_bytes
            )
            and (
                actual_capacity_bytes is None
                or actual_capacity_bytes == state.actual_capacity_bytes
            )
        ):
            self.cache_hits += 1
            return state
        final_state = PreparedDynamicCudaState(
            selected_variant=state.selected_variant,
            estimated_workspace_bytes=state.estimated_workspace_bytes,
            workspace_budget_bytes=state.workspace_budget_bytes,
            decision_reason=state.decision_reason,
            shape_bucket=state.shape_bucket,
            variants_available=state.variants_available,
            deduplicated=state.deduplicated,
            bound_extents=state.bound_extents,
            graph_cache_key=state.graph_cache_key,
            estimate=state.estimate,
            all_estimates=state.all_estimates,
            actual_workspace_bytes=(
                state.actual_workspace_bytes
                if actual_workspace_bytes is None
                else actual_workspace_bytes
            ),
            actual_capacity_bytes=(
                state.actual_capacity_bytes
                if actual_capacity_bytes is None
                else actual_capacity_bytes
            ),
        )
        if from_cache:
            self.cache_hits += 1
        else:
            self.prepare_calls += 1
        self._prepared_state = final_state
        self._prepared_cache[final_state.graph_cache_key] = final_state
        self._fast_active_key = (
            tuple(final_state.bound_extents[s] for s in self.symbol_order),
            final_state.workspace_budget_bytes,
            final_state.selected_variant,
        )
        return final_state

    def clear_prepared_state(self) -> None:
        """Clear the active prepared state (e.g. after device arena deallocation)."""
        self._prepared_state = None
        self._fast_active_key = None

    def prepare(
        self,
        bound_extents: Mapping[str, int] | Sequence[int],
        *,
        workspace_budget_bytes: int | None = None,
        prefer_baseline: bool = False,
        actual_workspace_bytes: int | None = None,
        actual_capacity_bytes: int | None = None,
    ) -> tuple[PreparedDynamicCudaState, bool]:
        """Prepare for ``bound_extents`` and ``workspace_budget_bytes``.

        Returns ``(state, needs_backend_prepare)``, where ``needs_backend_prepare``
        is ``False`` when the active prepared state already matches the selected
        ``(selected_variant, shape_bucket)`` and satisfies the budget constraint.
        """
        state, needs_prepare = self.plan_prepare(
            bound_extents,
            workspace_budget_bytes=workspace_budget_bytes,
            prefer_baseline=prefer_baseline,
            actual_workspace_bytes=actual_workspace_bytes,
            actual_capacity_bytes=actual_capacity_bytes,
        )
        committed = self.commit_prepare(state, from_cache=not needs_prepare)
        return committed, needs_prepare

    def record_backend_allocation(
        self,
        *,
        actual_workspace_bytes: int | None,
        actual_capacity_bytes: int | None,
    ) -> PreparedDynamicCudaState | None:
        """Attach measured device workspace/capacity bytes to the active state."""
        cur = self._prepared_state
        if cur is None:
            return None
        updated = PreparedDynamicCudaState(
            selected_variant=cur.selected_variant,
            estimated_workspace_bytes=cur.estimated_workspace_bytes,
            workspace_budget_bytes=cur.workspace_budget_bytes,
            decision_reason=cur.decision_reason,
            shape_bucket=cur.shape_bucket,
            variants_available=cur.variants_available,
            deduplicated=cur.deduplicated,
            bound_extents=cur.bound_extents,
            graph_cache_key=cur.graph_cache_key,
            estimate=cur.estimate,
            all_estimates=cur.all_estimates,
            actual_workspace_bytes=actual_workspace_bytes,
            actual_capacity_bytes=actual_capacity_bytes,
        )
        self._prepared_state = updated
        self._prepared_cache[cur.graph_cache_key] = updated
        return updated


def _min_cut_reduces_workspace(
    baseline_layout: DynamicCudaWorkspaceLayout,
    min_cut_layout: DynamicCudaWorkspaceLayout,
    trace_extents: Mapping[str, int] | None = None,
) -> bool:
    """Return True if ``min_cut_layout`` uses strictly less workspace at any probe extent."""
    syms = baseline_layout.symbol_order
    if not syms:
        b0 = estimate_dynamic_cuda_workspace(
            baseline_layout, ()
        ).required_workspace_bytes
        m0 = estimate_dynamic_cuda_workspace(
            min_cut_layout, ()
        ).required_workspace_bytes
        return m0 < b0

    seen: set[tuple[int, ...]] = set()
    probes: list[dict[str, int]] = []

    def _add_probe(ext: dict[str, int]) -> None:
        key = tuple(ext[s] for s in syms)
        if key not in seen:
            seen.add(key)
            probes.append(ext)

    if trace_extents and all(s in trace_extents for s in syms):
        _add_probe({s: max(1, int(trace_extents[s])) for s in syms})

    # Uniform probes across small, chunk-transition, and asymptotic scales.
    uniform_scales: list[int] = [
        1,
        16,
        256,
        2048,
        16384,
        65536,
        200000,
        1_000_000,
        10_000_000,
    ]
    # Add chunk-boundary probes derived from both layouts' chunk sizes & slot caps.
    chunk_caps: set[int] = set()
    chunk_sym_caps: list[tuple[str | None, int]] = []
    for lay in (baseline_layout, min_cut_layout):
        if lay.chunk_size > 0:
            chunk_caps.add(lay.chunk_size)
            chunk_sym_caps.append((lay.chunk_offsets_scratch_sym, lay.chunk_size))
        for sl in lay.dyn_slots:
            if sl.max_extent_cap > 0:
                chunk_caps.add(sl.max_extent_cap)
                chunk_sym_caps.append((sl.sym, sl.max_extent_cap))
    for cs in sorted(chunk_caps):
        uniform_scales.extend((cs, cs + 1, 4 * cs))

    for scale in uniform_scales:
        _add_probe({s: scale for s in syms})

    for c_sym, cs in chunk_sym_caps:
        if c_sym is not None and c_sym in syms and len(syms) > 1:
            for c_val in (cs, cs + 1, 4 * cs):
                for other_val in (0, 1, 64):
                    _add_probe({s: (c_val if s == c_sym else other_val) for s in syms})

    # Per-symbol asymptotic axis probes and skewed multi-symbol probes.
    for big_s in syms:
        for small_v, big_v in (
            (0, 10_000_000),
            (1, 10_000_000),
            (16, 4096),
            (64, 65536),
            (128, 200000),
            (256, 1_000_000),
        ):
            _add_probe({s: (big_v if s == big_s else small_v) for s in syms})

    for ext in probes:
        b_req = estimate_dynamic_cuda_workspace(
            baseline_layout, ext
        ).required_workspace_bytes
        m_req = estimate_dynamic_cuda_workspace(
            min_cut_layout, ext
        ).required_workspace_bytes
        if m_req < b_req:
            return True
    return False


def plan_cuda_remat_variants(
    program: Program,
    target: str | CudaTargetInfo = "sm_80",
    *,
    dynamic_axes: Mapping[str, Mapping[int, DynamicAxisSpec]],
    symbol_order: Sequence[str],
    index_target_symbols: Mapping[str, str] | None = None,
    max_bytes: int = 64 * 1024**3,
    schedule: TensorSchedule = DEFAULT_DYNAMIC_SCHEDULE,
    gemm_precision: GemmPrecisionMode | str = "fp32",
    baseline_tier1_bpu: int = DEFAULT_BASELINE_TIER1_BPU,
    baseline_tier2_bpu: int = DEFAULT_BASELINE_TIER2_BPU,
    min_cut_tier1_bpu: int = DEFAULT_MIN_CUT_TIER1_BPU,
    min_cut_tier2_bpu: int = DEFAULT_MIN_CUT_TIER2_BPU,
) -> tuple[dict[str, TensorPlan], bool, str | None]:
    """Plan at most two CUDA variants (``baseline`` and ``min_cut``), deduplicating identical plans."""
    resolved_target = (
        target
        if isinstance(target, CudaTargetInfo)
        else cuda_target_info(normalize_cuda_architecture(target))
    )
    dyn_axes = dict(dynamic_axes or {})
    sym_order = tuple(symbol_order)
    prec = str(gemm_precision)

    baseline_spec = (
        DynamicRematConfig(
            dynamic_axes=dyn_axes,
            symbol_order=sym_order,
            index_target_symbols=index_target_symbols,
            gemm_precision=prec,
            tier0_trigger_bpu=int(baseline_tier1_bpu),
            tier1_trigger_bpu=int(baseline_tier1_bpu),
            tier2_trigger_bpu=int(baseline_tier2_bpu),
        )
        if dyn_axes and sym_order
        else None
    )
    baseline_plan = plan_cuda(
        program,
        resolved_target,
        max_bytes=max_bytes,
        schedule=schedule,
        dynamic_remat_spec=baseline_spec,
    )
    if not dyn_axes or not sym_order:
        return {"baseline": baseline_plan}, True, "no_dynamic_symbols"

    min_cut_spec = DynamicRematConfig(
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=index_target_symbols,
        gemm_precision=prec,
        tier0_trigger_bpu=int(min_cut_tier1_bpu),
        tier1_trigger_bpu=int(min_cut_tier1_bpu),
        tier2_trigger_bpu=int(min_cut_tier2_bpu),
    )
    min_cut_plan = plan_cuda(
        program,
        resolved_target,
        max_bytes=max_bytes,
        schedule=schedule,
        dynamic_remat_spec=min_cut_spec,
    )
    if min_cut_plan.identity == baseline_plan.identity:
        return {"baseline": baseline_plan}, True, "identical_plan"
    return {"baseline": baseline_plan, "min_cut": min_cut_plan}, False, None


def compile_dynamic_cuda_budgeted(
    program: Program,
    *,
    dynamic_axes: Mapping[str, Mapping[int, DynamicAxisSpec]] | None = None,
    symbol_order: Sequence[str] = (),
    weight_feeds: Mapping[str, typing.Any] | None = None,
    index_target_symbols: Mapping[str, str] | None = None,
    target: str | CudaTargetInfo = "sm_80",
    schedule: TensorSchedule = DEFAULT_DYNAMIC_SCHEDULE,
    max_bytes: int = 64 * 1024**3,
    gemm_precision: GemmPrecisionMode | str = "fp32",
    weight_storage_dtype: WeightStorageDtype | str = "float32",
    prefix: str = "gqc_",
    extra_source: str = "",
    enable_csr_edge_fusion: bool = True,
    enable_node_local_fusion: bool = True,
    baseline_tier1_bpu: int = DEFAULT_BASELINE_TIER1_BPU,
    baseline_tier2_bpu: int = DEFAULT_BASELINE_TIER2_BPU,
    min_cut_tier1_bpu: int = DEFAULT_MIN_CUT_TIER1_BPU,
    min_cut_tier2_bpu: int = DEFAULT_MIN_CUT_TIER2_BPU,
) -> BudgetedDynamicCudaBundle:
    """Opt-in dual-variant dynamic CUDA compiler (at most 2 variants, with deduplication).

    Plans and emits ``"baseline"`` (default remat policy) and ``"min_cut"``
    (lower-memory symbolic min-cut rematerialization). If both plans coincide
    or ``"min_cut"`` achieves no workspace reduction at any probed extent, only
    ``"baseline"`` is retained with ``deduplicated=True``.
    """
    dyn_axes = dict(dynamic_axes or {})
    sym_order = tuple(symbol_order)
    weights = dict(weight_feeds or {})
    plans, deduplicated, dedup_reason = plan_cuda_remat_variants(
        program,
        target,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=index_target_symbols,
        max_bytes=max_bytes,
        schedule=schedule,
        gemm_precision=gemm_precision,
        baseline_tier1_bpu=baseline_tier1_bpu,
        baseline_tier2_bpu=baseline_tier2_bpu,
        min_cut_tier1_bpu=min_cut_tier1_bpu,
        min_cut_tier2_bpu=min_cut_tier2_bpu,
    )
    baseline_bundle = pack_cuda_resident_dynamic_bundle(
        plans["baseline"],
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        weight_feeds=weights,
        index_target_symbols=index_target_symbols,
        gemm_precision=str(gemm_precision),
        weight_storage_dtype=str(weight_storage_dtype),
        prefix=prefix,
        extra_cuda=extra_source,
        enable_csr_edge_fusion=enable_csr_edge_fusion,
        enable_node_local_fusion=enable_node_local_fusion,
    )
    remat_config = {
        "baseline_tier1_bpu": int(baseline_tier1_bpu),
        "baseline_tier2_bpu": int(baseline_tier2_bpu),
        "min_cut_tier1_bpu": int(min_cut_tier1_bpu),
        "min_cut_tier2_bpu": int(min_cut_tier2_bpu),
    }
    if deduplicated or "min_cut" not in plans:
        return BudgetedDynamicCudaBundle(
            variants={"baseline": baseline_bundle},
            deduplicated=True,
            dedup_reason=dedup_reason or "identical_plan",
            symbol_order=sym_order,
            gemm_precision=str(gemm_precision),
            remat_config=remat_config,
        )

    min_cut_bundle = pack_cuda_resident_dynamic_bundle(
        plans["min_cut"],
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        weight_feeds=weights,
        index_target_symbols=index_target_symbols,
        gemm_precision=str(gemm_precision),
        weight_storage_dtype=str(weight_storage_dtype),
        prefix=prefix,
        extra_cuda=extra_source,
        enable_csr_edge_fusion=enable_csr_edge_fusion,
        enable_node_local_fusion=enable_node_local_fusion,
    )
    if min_cut_bundle.cuda_source == baseline_bundle.cuda_source:
        return BudgetedDynamicCudaBundle(
            variants={"baseline": baseline_bundle},
            deduplicated=True,
            dedup_reason="identical_cuda_source",
            symbol_order=sym_order,
            gemm_precision=str(gemm_precision),
            remat_config=remat_config,
        )

    base_layout = extract_dynamic_cuda_workspace_layout(baseline_bundle)
    mc_layout = extract_dynamic_cuda_workspace_layout(min_cut_bundle)
    trace_extents = baseline_bundle.manifest.get("trace_extents")
    if not _min_cut_reduces_workspace(base_layout, mc_layout, trace_extents):
        return BudgetedDynamicCudaBundle(
            variants={"baseline": baseline_bundle},
            deduplicated=True,
            dedup_reason="no_workspace_reduction",
            symbol_order=sym_order,
            gemm_precision=str(gemm_precision),
            remat_config=remat_config,
        )

    return BudgetedDynamicCudaBundle(
        variants={"baseline": baseline_bundle, "min_cut": min_cut_bundle},
        deduplicated=False,
        dedup_reason=None,
        symbol_order=sym_order,
        gemm_precision=str(gemm_precision),
        remat_config=remat_config,
    )


__all__ = [
    "DEFAULT_BASELINE_TIER1_BPU",
    "DEFAULT_BASELINE_TIER2_BPU",
    "DEFAULT_MIN_CUT_TIER1_BPU",
    "DEFAULT_MIN_CUT_TIER2_BPU",
    "BudgetedDynamicCudaBundle",
    "DynamicCudaSlotLayout",
    "DynamicCudaVariantSelection",
    "DynamicCudaVariantSelector",
    "DynamicCudaWorkspaceEstimate",
    "DynamicCudaWorkspaceLayout",
    "DynamicRematConfig",
    "PreparedDynamicCudaState",
    "WorkspaceBudgetExceededError",
    "compile_dynamic_cuda_budgeted",
    "compute_shape_bucket",
    "estimate_dynamic_cuda_workspace",
    "extract_dynamic_cuda_workspace_layout",
    "make_graph_cache_key",
    "plan_cuda_remat_variants",
    "select_dynamic_cuda_variant",
    "shape_bucket_hash_tag",
    "variant_id_tag",
]
