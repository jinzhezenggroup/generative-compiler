"""WebGPU device-limit batch chunk planner, capability gates, and reference simulator.

Plans chunked host-streamed execution schedules for dynamic WebGPU 1.0 TensorIR
bundles when an unchunked execution would violate WebGPU hardware or app-level
resource limits (for example ``maxStorageBufferBindingSize = 128 MiB`` on FP32
``y = x * x`` with 128 features/row at ``N = 262,145`` rows).

Core invariants:
- **Zero eager NumPy import**: all planning, safety proofs, WGSL emission, and
  cache-key hashing use pure Python stdlib so AOT codegen works without NumPy.
- **Unchunked fast path**: whenever the full unchunked schedule satisfies all
  device limits (and no tighter ``max_chunk_rows`` cap is requested), the
  portable unchunked plan is preserved unchanged (``chunked=False``).
- **Fail-closed batch-axis proof**: chunking is only permitted when every step
  is proven strictly row-independent along the chunked batch symbol. Unproven
  gathers, scatters, global reductions over the batch axis, CSR/segment ops,
  and cross-row slices/concats/reshapes are rejected with structured
  diagnostics.
- **Independent limit accounting**: storage binding sizes, total buffer sizes,
  ``minStorageBufferOffsetAlignment``, 32-bit ``u32`` offset/index bounds,
  workgroup storage/invocation limits, per-dimension dispatch workgroup counts,
  immutable weights, staging buffers, and optional ``memory_budget_bytes`` are
  checked independently.
- **Independent capabilities**: ``subgroups`` (validated power-of-2 subgroup
  width bounds in ``[4, 128]``) and ``shader_f16`` are tracked independently in
  both emission guards and ``webgpu_plan_cache_key``.
"""

from __future__ import annotations

import hashlib
import json
import math
import typing
from collections.abc import Mapping
from dataclasses import dataclass

from generative_compiler.common.arena_pack import ArenaInterval, pack_arena_intervals
from generative_compiler.common.cuda_target import cuda_target_info

from .cuda_plan import TensorPlan, TensorSchedule, plan_cuda
from .dynamic_symbolic import (
    DynamicAxisSpec,
    SymDim,
    propagate_symbolic_shapes,
)
from .ir import (
    BINARY_TRANSCENDENTALS,
    COMPARISONS,
    TRANSCENDENTALS,
    Node,
)
from .program import Program
from .types import Index, IndexSpace, TensorSpec

if typing.TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from .webgpu_emit import WebGpuDynamicBundle

WEBGPU_CHUNK_PLAN_SCHEMA = "gqc-webgpu-chunk-plan-v1"
WEBGPU_U32_MAX = (1 << 32) - 1

# W3C WebGPU 1.0 default device limits.
WEBGPU_DEFAULT_MAX_STORAGE_BUFFER_BINDING_SIZE = 128 * 1024 * 1024
WEBGPU_DEFAULT_MAX_BUFFER_SIZE = 256 * 1024 * 1024
WEBGPU_DEFAULT_MIN_STORAGE_BUFFER_OFFSET_ALIGNMENT = 256
WEBGPU_DEFAULT_MAX_STORAGE_BUFFERS_PER_SHADER_STAGE = 8
WEBGPU_DEFAULT_MAX_COMPUTE_WORKGROUP_STORAGE_SIZE = 16 * 1024
WEBGPU_DEFAULT_MAX_COMPUTE_INVOCATIONS_PER_WORKGROUP = 256
WEBGPU_DEFAULT_MAX_COMPUTE_WORKGROUP_SIZE_X = 256
WEBGPU_DEFAULT_MAX_COMPUTE_WORKGROUP_SIZE_Y = 256
WEBGPU_DEFAULT_MAX_COMPUTE_WORKGROUP_SIZE_Z = 64
WEBGPU_DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION = 65535

# Operations that can couple arbitrary elements across a dynamic batch axis
# unless backed by an explicit partition proof (not assumed here).
_UNPROVEN_GATHER_OPS = frozenset(
    (
        "gather",
        "indexed_gather",
        "runtime_indexed_select",
        "runtime_cartesian_select",
    )
)
_SCATTER_OPS = frozenset(
    (
        "scatter_add",
        "runtime_indexed_scatter_add",
        "runtime_cartesian_scatter_add",
        "runtime_indexed_max",
    )
)
_SEGMENT_OPS = frozenset(
    (
        "segment_sum",
        "runtime_segment_sum",
        "runtime_segment_broadcast",
    )
)
_ELEMENTWISE_OPS = frozenset(
    (
        "add",
        "multiply",
        "divide",
        "scaled_bilinear",
        "cast",
        "stop_gradient",
        "where",
        "floor",
        "round",
        "logical_not",
        "logical_and",
        "logical_or",
        *COMPARISONS,
        *TRANSCENDENTALS,
        *BINARY_TRANSCENDENTALS,
    )
)

_HOST_DTYPE_ITEMSIZE: dict[str, int] = {
    "float32": 4,
    "float64": 8,
    "int64": 8,
    "bool": 1,
}
_DEVICE_DTYPE_ENCODING: dict[str, str] = {
    "float32": "f32",
    "float64": "ds_f32",
    "int64": "i32",
    "bool": "u32",
}

_DEFAULT_WEBGPU_PLAN_TARGET = cuda_target_info("sm_80")
_DEFAULT_WEBGPU_SCHEDULE = TensorSchedule(views=True, fuse=True, direct_gemm=True)


def _require_pos_int(value: typing.Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _require_nonneg_int(value: typing.Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _align_up(size: int, alignment: int) -> int:
    if size == 0:
        return 0
    return ((size + alignment - 1) // alignment) * alignment


@dataclass(frozen=True)
class WebGPUDeviceLimits:
    """W3C WebGPU compute/buffer limits plus optional tighter application memory budget."""

    max_storage_buffer_binding_size: int = (
        WEBGPU_DEFAULT_MAX_STORAGE_BUFFER_BINDING_SIZE
    )
    max_buffer_size: int = WEBGPU_DEFAULT_MAX_BUFFER_SIZE
    min_storage_buffer_offset_alignment: int = (
        WEBGPU_DEFAULT_MIN_STORAGE_BUFFER_OFFSET_ALIGNMENT
    )
    max_storage_buffers_per_shader_stage: int = (
        WEBGPU_DEFAULT_MAX_STORAGE_BUFFERS_PER_SHADER_STAGE
    )
    max_compute_workgroup_storage_size: int = (
        WEBGPU_DEFAULT_MAX_COMPUTE_WORKGROUP_STORAGE_SIZE
    )
    max_compute_invocations_per_workgroup: int = (
        WEBGPU_DEFAULT_MAX_COMPUTE_INVOCATIONS_PER_WORKGROUP
    )
    max_compute_workgroup_size_x: int = WEBGPU_DEFAULT_MAX_COMPUTE_WORKGROUP_SIZE_X
    max_compute_workgroup_size_y: int = WEBGPU_DEFAULT_MAX_COMPUTE_WORKGROUP_SIZE_Y
    max_compute_workgroup_size_z: int = WEBGPU_DEFAULT_MAX_COMPUTE_WORKGROUP_SIZE_Z
    max_compute_workgroups_per_dimension: int = (
        WEBGPU_DEFAULT_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION
    )
    memory_budget_bytes: int | None = None

    def __post_init__(self) -> None:
        _require_pos_int(
            self.max_storage_buffer_binding_size, "max_storage_buffer_binding_size"
        )
        _require_pos_int(self.max_buffer_size, "max_buffer_size")
        align = _require_pos_int(
            self.min_storage_buffer_offset_alignment,
            "min_storage_buffer_offset_alignment",
        )
        if align < 32 or not _is_power_of_two(align):
            raise ValueError(
                "min_storage_buffer_offset_alignment must be a power of 2 >= 32, "
                f"got {align}"
            )
        _require_pos_int(
            self.max_storage_buffers_per_shader_stage,
            "max_storage_buffers_per_shader_stage",
        )
        _require_nonneg_int(
            self.max_compute_workgroup_storage_size,
            "max_compute_workgroup_storage_size",
        )
        _require_pos_int(
            self.max_compute_invocations_per_workgroup,
            "max_compute_invocations_per_workgroup",
        )
        _require_pos_int(
            self.max_compute_workgroup_size_x, "max_compute_workgroup_size_x"
        )
        _require_pos_int(
            self.max_compute_workgroup_size_y, "max_compute_workgroup_size_y"
        )
        _require_pos_int(
            self.max_compute_workgroup_size_z, "max_compute_workgroup_size_z"
        )
        _require_pos_int(
            self.max_compute_workgroups_per_dimension,
            "max_compute_workgroups_per_dimension",
        )
        if self.memory_budget_bytes is not None:
            _require_pos_int(self.memory_budget_bytes, "memory_budget_bytes")

    def to_payload(self) -> dict[str, typing.Any]:
        """Return canonical JSON-serializable limit dictionary."""
        return {
            "max_storage_buffer_binding_size": self.max_storage_buffer_binding_size,
            "max_buffer_size": self.max_buffer_size,
            "min_storage_buffer_offset_alignment": self.min_storage_buffer_offset_alignment,
            "max_storage_buffers_per_shader_stage": self.max_storage_buffers_per_shader_stage,
            "max_compute_workgroup_storage_size": self.max_compute_workgroup_storage_size,
            "max_compute_invocations_per_workgroup": self.max_compute_invocations_per_workgroup,
            "max_compute_workgroup_size_x": self.max_compute_workgroup_size_x,
            "max_compute_workgroup_size_y": self.max_compute_workgroup_size_y,
            "max_compute_workgroup_size_z": self.max_compute_workgroup_size_z,
            "max_compute_workgroups_per_dimension": self.max_compute_workgroups_per_dimension,
            "memory_budget_bytes": self.memory_budget_bytes,
        }


@dataclass(frozen=True)
class WebGPUDeviceCapabilities:
    """Optional WebGPU adapter/device feature gates.

    ``subgroups`` controls optional WGSL ``enable subgroups;`` reduction kernels
    with runtime ``subgroup_size`` handling. ``shader_f16`` is tracked as an
    independent opt-in precision capability and is never coupled to
    ``subgroups``.
    """

    subgroups: bool = False
    subgroup_min_size: int = 4
    subgroup_max_size: int = 128
    shader_f16: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.subgroups, bool):
            raise TypeError(f"subgroups must be bool, got {type(self.subgroups)}")
        if not isinstance(self.shader_f16, bool):
            raise TypeError(f"shader_f16 must be bool, got {type(self.shader_f16)}")
        min_sz = _require_pos_int(self.subgroup_min_size, "subgroup_min_size")
        max_sz = _require_pos_int(self.subgroup_max_size, "subgroup_max_size")
        for label, val in (
            ("subgroup_min_size", min_sz),
            ("subgroup_max_size", max_sz),
        ):
            if not (4 <= val <= 128) or not _is_power_of_two(val):
                raise ValueError(f"{label} must be a power of 2 in [4, 128], got {val}")
        if min_sz > max_sz:
            raise ValueError(
                f"subgroup_min_size ({min_sz}) must be <= subgroup_max_size ({max_sz})"
            )

    def to_payload(self) -> dict[str, typing.Any]:
        """Return canonical JSON-serializable capability dictionary."""
        return {
            "subgroups": self.subgroups,
            "subgroup_min_size": self.subgroup_min_size,
            "subgroup_max_size": self.subgroup_max_size,
            "shader_f16": self.shader_f16,
        }


@dataclass(frozen=True)
class WebGPULimitFailure:
    """Structured diagnostic identifying the first violated WebGPU resource limit."""

    failing_resource: str
    required_value: int
    limit_value: int
    reason: str
    step: int | None = None
    entry_point: str | None = None

    @property
    def required_bytes(self) -> int:
        """Alias for byte-denominated limit diagnostics."""
        return self.required_value

    def to_payload(self) -> dict[str, typing.Any]:
        return {
            "failing_resource": self.failing_resource,
            "required_value": self.required_value,
            "limit_value": self.limit_value,
            "reason": self.reason,
            "step": self.step,
            "entry_point": self.entry_point,
        }


@dataclass(frozen=True)
class WebGPUBatchIndependenceProof:
    """Result of proving whether a dynamic symbol is strictly row-independent."""

    splittable: bool
    batch_symbol: str
    reason: str | None = None
    failing_step: int | None = None
    failing_op: str | None = None
    input_batch_axes: dict[str, int] = None  # type: ignore[assignment]
    output_batch_axes: dict[str, int] = None  # type: ignore[assignment]
    immutable_weight_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.input_batch_axes is None:
            object.__setattr__(self, "input_batch_axes", {})
        if self.output_batch_axes is None:
            object.__setattr__(self, "output_batch_axes", {})

    def to_payload(self) -> dict[str, typing.Any]:
        return {
            "splittable": self.splittable,
            "batch_symbol": self.batch_symbol,
            "reason": self.reason,
            "failing_step": self.failing_step,
            "failing_op": self.failing_op,
            "input_batch_axes": dict(self.input_batch_axes),
            "output_batch_axes": dict(self.output_batch_axes),
            "immutable_weight_names": list(self.immutable_weight_names),
        }

    @classmethod
    def from_payload(
        cls, payload: Mapping[str, typing.Any]
    ) -> WebGPUBatchIndependenceProof:
        return cls(
            splittable=bool(payload["splittable"]),
            batch_symbol=str(payload["batch_symbol"]),
            reason=None if payload.get("reason") is None else str(payload["reason"]),
            failing_step=(
                None
                if payload.get("failing_step") is None
                else int(payload["failing_step"])
            ),
            failing_op=(
                None
                if payload.get("failing_op") is None
                else str(payload["failing_op"])
            ),
            input_batch_axes={
                str(k): int(v)
                for k, v in dict(payload.get("input_batch_axes", {})).items()
            },
            output_batch_axes={
                str(k): int(v)
                for k, v in dict(payload.get("output_batch_axes", {})).items()
            },
            immutable_weight_names=tuple(
                str(x) for x in payload.get("immutable_weight_names", ())
            ),
        )


class WebGPULimitError(ValueError):
    """Raised when no legal WebGPU execution or chunk schedule fits device limits."""

    def __init__(
        self,
        failure: WebGPULimitFailure,
        *,
        independence_proof: WebGPUBatchIndependenceProof | None = None,
    ) -> None:
        self.failure = failure
        self.independence_proof = independence_proof
        super().__init__(
            f"WebGPU limit exceeded on {failure.failing_resource}: "
            f"required={failure.required_value}, limit={failure.limit_value} "
            f"({failure.reason})"
        )

    @property
    def failing_resource(self) -> str:
        return self.failure.failing_resource

    @property
    def required_value(self) -> int:
        return self.failure.required_value

    @property
    def required_bytes(self) -> int:
        return self.failure.required_value

    @property
    def limit_value(self) -> int:
        return self.failure.limit_value

    @property
    def reason(self) -> str:
        return self.failure.reason


@dataclass(frozen=True)
class WebGPUChunkBufferTransfer:
    """Host <-> GPU streaming slice descriptor for one input or output in a chunk.

    Separates host byte layout (``host_itemsize``, ``host_byte_offset``,
    ``host_byte_length``) from packed WGSL device storage bytes
    (``byte_length``, ``device_encoding``) so non-32-bit host dtypes
    (``float64`` -> ``ds_f32``, ``int64`` -> ``i32``, ``bool`` -> ``u32``)
    declare explicit conversion requirements rather than raw byte copies.
    """

    name: str
    slot: int
    dtype: str
    batch_axis: int | None
    base_row: int
    valid_length: int
    element_count: int
    host_itemsize: int
    host_byte_offset: int
    host_byte_length: int
    byte_length: int
    arena_byte_offset: int
    device_encoding: str = "f32"
    requires_host_conversion: bool = False
    staging_byte_offset: int | None = None

    def to_payload(self) -> dict[str, typing.Any]:
        return {
            "name": self.name,
            "slot": self.slot,
            "dtype": self.dtype,
            "batch_axis": self.batch_axis,
            "base_row": self.base_row,
            "valid_length": self.valid_length,
            "element_count": self.element_count,
            "host_itemsize": self.host_itemsize,
            "host_byte_offset": self.host_byte_offset,
            "host_byte_length": self.host_byte_length,
            "byte_length": self.byte_length,
            "arena_byte_offset": self.arena_byte_offset,
            "device_encoding": self.device_encoding,
            "requires_host_conversion": self.requires_host_conversion,
            "staging_byte_offset": self.staging_byte_offset,
        }


@dataclass(frozen=True)
class WebGPUChunkDispatch:
    """One verified WebGPU dispatch inside a chunk execution."""

    kind: str
    module: str
    entry_point: str
    step: int
    workgroups: tuple[int, int, int]
    workgroup_size: tuple[int, int, int]
    workgroup_bytes: int
    total_elements: int
    base_row: int
    valid_length: int
    params_u32: tuple[int, ...]

    def to_payload(self) -> dict[str, typing.Any]:
        return {
            "kind": self.kind,
            "module": self.module,
            "entry_point": self.entry_point,
            "step": self.step,
            "workgroups": list(self.workgroups),
            "workgroup_size": list(self.workgroup_size),
            "workgroup_bytes": self.workgroup_bytes,
            "total_elements": self.total_elements,
            "base_row": self.base_row,
            "valid_length": self.valid_length,
            "params_u32": list(self.params_u32),
        }


@dataclass(frozen=True)
class WebGPUBatchChunk:
    """One bounded chunk slice with verified memory layout and dispatch grids."""

    chunk_index: int
    base_row: int
    valid_length: int
    is_tail: bool
    bound_extents: dict[str, int]
    work_arena_bytes: int
    work_arena_words: int
    weights_arena_bytes: int
    slot_meta_bytes: int
    staging_bytes: int
    total_device_bytes: int
    slot_byte_offsets: dict[int, int]
    slot_word_offsets: dict[int, int]
    slot_meta_u32: tuple[int, ...]
    input_transfers: tuple[WebGPUChunkBufferTransfer, ...]
    output_transfers: tuple[WebGPUChunkBufferTransfer, ...]
    dispatches: tuple[WebGPUChunkDispatch, ...]

    def to_payload(self) -> dict[str, typing.Any]:
        return {
            "chunk_index": self.chunk_index,
            "base_row": self.base_row,
            "valid_length": self.valid_length,
            "is_tail": self.is_tail,
            "bound_extents": dict(self.bound_extents),
            "work_arena_bytes": self.work_arena_bytes,
            "work_arena_words": self.work_arena_words,
            "weights_arena_bytes": self.weights_arena_bytes,
            "slot_meta_bytes": self.slot_meta_bytes,
            "staging_bytes": self.staging_bytes,
            "total_device_bytes": self.total_device_bytes,
            "slot_byte_offsets": {
                str(k): v for k, v in sorted(self.slot_byte_offsets.items())
            },
            "slot_word_offsets": {
                str(k): v for k, v in sorted(self.slot_word_offsets.items())
            },
            "slot_meta_u32": list(self.slot_meta_u32),
            "input_transfers": [t.to_payload() for t in self.input_transfers],
            "output_transfers": [t.to_payload() for t in self.output_transfers],
            "dispatches": [d.to_payload() for d in self.dispatches],
        }


@dataclass(frozen=True)
class WebGPUBatchChunkPlan:
    """Complete verified WebGPU execution plan (unchunked or batch-chunked)."""

    schema: str
    chunked: bool
    batch_symbol: str | None
    total_rows: int
    chunk_size: int
    bound_extents: dict[str, int]
    limits: WebGPUDeviceLimits
    capabilities: WebGPUDeviceCapabilities
    cache_key: str
    weights_arena_bytes: int
    slot_meta_bytes: int
    max_work_arena_bytes: int
    max_staging_bytes: int
    peak_device_bytes: int
    total_dispatches: int
    chunks: tuple[WebGPUBatchChunk, ...]
    independence_proof: WebGPUBatchIndependenceProof | None = None
    unchunked_failure: WebGPULimitFailure | None = None
    bundle: WebGpuDynamicBundle | None = None

    def to_payload(self) -> dict[str, typing.Any]:
        return {
            "schema": self.schema,
            "chunked": self.chunked,
            "batch_symbol": self.batch_symbol,
            "total_rows": self.total_rows,
            "chunk_size": self.chunk_size,
            "bound_extents": dict(self.bound_extents),
            "limits": self.limits.to_payload(),
            "capabilities": self.capabilities.to_payload(),
            "cache_key": self.cache_key,
            "weights_arena_bytes": self.weights_arena_bytes,
            "slot_meta_bytes": self.slot_meta_bytes,
            "max_work_arena_bytes": self.max_work_arena_bytes,
            "max_staging_bytes": self.max_staging_bytes,
            "peak_device_bytes": self.peak_device_bytes,
            "total_dispatches": self.total_dispatches,
            "chunks": [c.to_payload() for c in self.chunks],
            "independence_proof": (
                None
                if self.independence_proof is None
                else self.independence_proof.to_payload()
            ),
            "unchunked_failure": (
                None
                if self.unchunked_failure is None
                else self.unchunked_failure.to_payload()
            ),
        }

    def host_streaming_js(self) -> str:
        """Emit a WebGPU JS host streaming loop descriptor for this chunk plan.

        Key WebGPU runtime invariants enforced by this loop:
        - ``weights_arena`` stays immutable and resident across all chunks.
        - Per-chunk ``chunk.slot_meta_u32`` (encoding ``valid_length`` and
          repacked slot word offsets) is uploaded to ``buffers.slotMeta``
          before dispatching each chunk so odd tails read exact extents.
        - Per-dispatch ``StepParams`` (12 x ``u32`` = 48 B) are packed into
          ``buffers.paramsStaging`` once per chunk and copied into
          ``buffers.params`` via ``encoder.copyBufferToBuffer`` before each
          compute pass (avoiding ``queue.writeBuffer`` races inside one
          submitted ``GPUCommandEncoder``).
        - Host slices respect ``host_byte_offset`` / ``host_byte_length`` and
          explicitly convert non-32-bit host dtypes (``ds_f32``, ``i32``,
          ``u32``) while zero-copying native ``f32`` slices.
        """
        return (
            "// GQC WebGPU host-streamed batch chunk executor\n"
            f"// cache_key: {self.cache_key}\n"
            f"// chunked: {str(self.chunked).lower()}, total_rows: {self.total_rows}, "
            f"chunk_size: {self.chunk_size}, num_chunks: {len(self.chunks)}\n"
            "function packHostSliceToDevice(tr, hostBytes) {\n"
            "  const raw = hostBytes.subarray(tr.host_byte_offset, tr.host_byte_offset + tr.host_byte_length);\n"
            "  if (!tr.requires_host_conversion) return raw;\n"
            "  const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);\n"
            "  const out = new ArrayBuffer(tr.byte_length);\n"
            "  const outU32 = new Uint32Array(out);\n"
            "  const outF32 = new Float32Array(out);\n"
            "  const outI32 = new Int32Array(out);\n"
            "  if (tr.device_encoding === 'ds_f32') {\n"
            "    for (let i = 0; i < tr.element_count; i++) {\n"
            "      const v = dv.getFloat64(i * 8, true);\n"
            "      const hi = Math.fround(v);\n"
            "      outF32[2 * i] = hi;\n"
            "      outF32[2 * i + 1] = Math.fround(v - hi);\n"
            "    }\n"
            "  } else if (tr.device_encoding === 'i32') {\n"
            "    for (let i = 0; i < tr.element_count; i++) {\n"
            "      outI32[i] = Number(dv.getBigInt64(i * 8, true));\n"
            "    }\n"
            "  } else if (tr.device_encoding === 'u32') {\n"
            "    for (let i = 0; i < tr.element_count; i++) {\n"
            "      outU32[i] = raw[i] ? 1 : 0;\n"
            "    }\n"
            "  }\n"
            "  return new Uint8Array(out);\n"
            "}\n"
            "function unpackDeviceSliceToHost(tr, deviceBytes, hostBytes) {\n"
            "  if (!tr.requires_host_conversion) {\n"
            "    hostBytes.set(deviceBytes, tr.host_byte_offset);\n"
            "    return;\n"
            "  }\n"
            "  const srcDv = new DataView(deviceBytes.buffer, deviceBytes.byteOffset, deviceBytes.byteLength);\n"
            "  const dstDv = new DataView(hostBytes.buffer, hostBytes.byteOffset + tr.host_byte_offset, tr.host_byte_length);\n"
            "  if (tr.device_encoding === 'ds_f32') {\n"
            "    for (let i = 0; i < tr.element_count; i++) {\n"
            "      const hi = srcDv.getFloat32(i * 8, true);\n"
            "      const lo = srcDv.getFloat32(i * 8 + 4, true);\n"
            "      dstDv.setFloat64(i * 8, hi + lo, true);\n"
            "    }\n"
            "  } else if (tr.device_encoding === 'i32') {\n"
            "    for (let i = 0; i < tr.element_count; i++) {\n"
            "      dstDv.setBigInt64(i * 8, BigInt(srcDv.getInt32(i * 4, true)), true);\n"
            "    }\n"
            "  } else if (tr.device_encoding === 'u32') {\n"
            "    for (let i = 0; i < tr.element_count; i++) {\n"
            "      hostBytes[tr.host_byte_offset + i] = srcDv.getUint32(i * 4, true) ? 1 : 0;\n"
            "    }\n"
            "  }\n"
            "}\n"
            "export async function executeChunkPlan(device, pipelines, buffers, hostInputs, hostOutputs, chunkPlan) {\n"
            "  // weights_arena stays immutable and resident across all chunks.\n"
            "  for (const chunk of chunkPlan.chunks) {\n"
            "    device.queue.writeBuffer(buffers.slotMeta, 0, new Uint32Array(chunk.slot_meta_u32));\n"
            "    for (const tr of chunk.input_transfers) {\n"
            "      if (tr.byte_length === 0) continue;\n"
            "      const packed = packHostSliceToDevice(tr, hostInputs[tr.name]);\n"
            "      device.queue.writeBuffer(buffers.workArena, tr.arena_byte_offset, packed);\n"
            "    }\n"
            "    // Stage all per-dispatch StepParams (12 x u32 = 48 B each) before encoding\n"
            "    // so copyBufferToBuffer updates buffers.params in command-stream order.\n"
            "    const activeDispatches = chunk.dispatches.filter(\n"
            "      (d) => d.kind !== 'clear_slot' && d.workgroups[0] > 0 && d.workgroups[1] > 0 && d.workgroups[2] > 0,\n"
            "    );\n"
            "    if (activeDispatches.length > 0) {\n"
            "      const packedParams = new Uint32Array(activeDispatches.length * 12);\n"
            "      for (let i = 0; i < activeDispatches.length; i++) {\n"
            "        packedParams.set(activeDispatches[i].params_u32, i * 12);\n"
            "      }\n"
            "      device.queue.writeBuffer(buffers.paramsStaging, 0, packedParams);\n"
            "    }\n"
            "    const encoder = device.createCommandEncoder();\n"
            "    let paramIdx = 0;\n"
            "    for (const d of chunk.dispatches) {\n"
            "      if (d.kind === 'clear_slot') {\n"
            "        if (d.params_u32[1] > 0) {\n"
            "          encoder.clearBuffer(buffers.workArena, d.params_u32[0], d.params_u32[1]);\n"
            "        }\n"
            "        continue;\n"
            "      }\n"
            "      const [gx, gy, gz] = d.workgroups;\n"
            "      if (gx === 0 || gy === 0 || gz === 0) continue;\n"
            "      encoder.copyBufferToBuffer(buffers.paramsStaging, paramIdx * 48, buffers.params, 0, 48);\n"
            "      paramIdx += 1;\n"
            "      const pass = encoder.beginComputePass();\n"
            "      pass.setPipeline(pipelines[d.entry_point]);\n"
            "      pass.setBindGroup(0, buffers.bindGroup[d.module]);\n"
            "      pass.dispatchWorkgroups(gx, gy, gz);\n"
            "      pass.end();\n"
            "    }\n"
            "    for (const tr of chunk.output_transfers) {\n"
            "      if (tr.byte_length === 0) continue;\n"
            "      encoder.copyBufferToBuffer(\n"
            "        buffers.workArena, tr.arena_byte_offset,\n"
            "        buffers.staging, tr.staging_byte_offset, tr.byte_length,\n"
            "      );\n"
            "    }\n"
            "    device.queue.submit([encoder.finish()]);\n"
            "    if (chunk.staging_bytes > 0) {\n"
            "      await buffers.staging.mapAsync(GPUMapMode.READ);\n"
            "      const mapped = new Uint8Array(buffers.staging.getMappedRange());\n"
            "      for (const tr of chunk.output_transfers) {\n"
            "        if (tr.byte_length === 0) continue;\n"
            "        const slice = mapped.subarray(tr.staging_byte_offset, tr.staging_byte_offset + tr.byte_length);\n"
            "        unpackDeviceSliceToHost(tr, slice, hostOutputs[tr.name]);\n"
            "      }\n"
            "      buffers.staging.unmap();\n"
            "    }\n"
            "  }\n"
            "}\n"
        )


@dataclass(frozen=True)
class WebGPUChunkedExecutionResult:
    """Reference host-side chunked execution result for numerical parity tests."""

    outputs: dict[str, typing.Any]
    chunks_executed: int
    total_dispatches: int
    chunk_ranges: tuple[tuple[int, int], ...]
    immutable_weight_digests: dict[str, str]


# ---------------------------------------------------------------------------
# Batch-axis independence proof (fail-closed)
# ---------------------------------------------------------------------------


def _batch_axis_in_shape(
    shape: Sequence[SymDim], batch_symbol: str
) -> tuple[int | None, str | None]:
    """Return ``(axis, error)`` for ``batch_symbol`` in ``shape``.

    Accepts at most one axis carrying ``batch_symbol`` and requires unit factor
    (``factor == 1``) so each index along that axis corresponds 1:1 to a single
    batch row.
    """
    found: list[tuple[int, SymDim]] = [
        (ax, dim) for ax, dim in enumerate(shape) if dim.sym == batch_symbol
    ]
    if not found:
        return None, None
    if len(found) > 1:
        return None, f"multiple axes carry batch symbol {batch_symbol!r}"
    ax, dim = found[0]
    if dim.factor != 1:
        return (
            None,
            f"non-unit batch scaling factor {dim.factor}*{batch_symbol} on axis {ax}",
        )
    return ax, None


def prove_webgpu_batch_axis_independence(
    plan: TensorPlan,
    sym_shapes: Sequence[tuple[SymDim, ...]],
    batch_symbol: str,
    *,
    static_input_names: Iterable[str] = (),
    index_target_symbols: Mapping[str, str] | None = None,
) -> WebGPUBatchIndependenceProof:
    """Prove whether ``batch_symbol`` is strictly row-independent across ``plan``.

    Every step must preserve row independence along ``batch_symbol``:
    - Pure elementwise ops, casts, ``where``, ``cubic_spline_1d`` (with static
      spline table), per-row feature contractions (``einsum`` keeping the batch
      label in the output), and reductions strictly over non-batch axes are
      accepted.
    - Unproven gathers (``gather``, ``indexed_gather``,
      ``runtime_indexed_select``, ``runtime_cartesian_select``), scatters
      (``scatter_add``, ``runtime_indexed_scatter_add``,
      ``runtime_cartesian_scatter_add``, ``runtime_indexed_max``), CSR/segment
      ops (``segment_sum``, ``runtime_segment_sum``,
      ``runtime_segment_broadcast``), global reductions/contractions over the
      batch axis, batch-axis slices/concats/reshapes, and any unknown op
      touching ``batch_symbol`` are rejected.
    """
    static_names = frozenset(static_input_names)
    idx_targets = dict(index_target_symbols or {})
    step_batch_axis: dict[int, int | None] = {}
    immutable_weights: list[str] = []
    input_batch_axes: dict[str, int] = {}
    output_batch_axes: dict[str, int] = {}

    def _reject(
        reason: str, *, step_idx: int | None = None, op: str | None = None
    ) -> WebGPUBatchIndependenceProof:
        return WebGPUBatchIndependenceProof(
            splittable=False,
            batch_symbol=batch_symbol,
            reason=reason,
            failing_step=step_idx,
            failing_op=op,
            input_batch_axes=input_batch_axes,
            output_batch_axes=output_batch_axes,
            immutable_weight_names=tuple(immutable_weights),
        )

    for i, step in enumerate(plan.steps):
        node = step.node
        op = node.op
        out_shape = sym_shapes[i]
        out_bax, err = _batch_axis_in_shape(out_shape, batch_symbol)
        if err is not None:
            return _reject(
                f"step {i} ({op}): {err}",
                step_idx=i,
                op=op,
            )
        step_batch_axis[i] = out_bax

        in_baxes = [step_batch_axis[c] for c in step.inputs]
        touches_batch = (out_bax is not None) or any(b is not None for b in in_baxes)

        if op == "input":
            name = str(node.attrs["name"])
            if idx_targets.get(name) == batch_symbol:
                return _reject(
                    f"step {i} (input {name!r}): index table targets batch symbol {batch_symbol!r}",
                    step_idx=i,
                    op=op,
                )
            if name in static_names:
                if out_bax is not None:
                    return _reject(
                        f"step {i} (input {name!r}): immutable weight cannot carry dynamic batch symbol {batch_symbol!r}",
                        step_idx=i,
                        op=op,
                    )
                immutable_weights.append(name)
            elif out_bax is not None:
                if out_bax != 0:
                    return _reject(
                        f"step {i} (input {name!r}): batch symbol {batch_symbol!r} must be on leading axis 0 for contiguous host streaming, got axis {out_bax}",
                        step_idx=i,
                        op=op,
                    )
                input_batch_axes[name] = out_bax
            continue

        if op == "constant":
            if out_bax is not None:
                return _reject(
                    f"step {i} (constant): constant cannot carry dynamic batch symbol {batch_symbol!r}",
                    step_idx=i,
                    op=op,
                )
            continue

        if not touches_batch:
            continue

        # Explicitly reject unproven gathers, scatters, and CSR/segment ops.
        if op in _UNPROVEN_GATHER_OPS:
            return _reject(
                f"step {i} ({op}): cannot split batch symbol {batch_symbol!r} across unproven gather",
                step_idx=i,
                op=op,
            )
        if op in _SCATTER_OPS:
            return _reject(
                f"step {i} ({op}): cannot split batch symbol {batch_symbol!r} across scatter operation",
                step_idx=i,
                op=op,
            )
        if op in _SEGMENT_OPS:
            return _reject(
                f"step {i} ({op}): cannot split batch symbol {batch_symbol!r} across CSR/segment operation",
                step_idx=i,
                op=op,
            )

        # Elementwise operations: every batch-carrying operand must align with output batch axis.
        if op in _ELEMENTWISE_OPS:
            if out_bax is None:
                return _reject(
                    f"step {i} ({op}): output lost batch symbol {batch_symbol!r}",
                    step_idx=i,
                    op=op,
                )
            for c_idx, c_bax in zip(step.inputs, in_baxes, strict=True):
                if c_bax is not None and c_bax != out_bax:
                    return _reject(
                        f"step {i} ({op}): operand step {c_idx} batch axis {c_bax} != output batch axis {out_bax}",
                        step_idx=i,
                        op=op,
                    )
            continue

        if op == "cubic_spline_1d":
            # Operand 0 is evaluation coordinates x (may carry batch_symbol);
            # operand 1 is static spline coefficient table (must be batch-invariant).
            if in_baxes[1] is not None:
                return _reject(
                    f"step {i} (cubic_spline_1d): spline coefficient table cannot carry batch symbol {batch_symbol!r}",
                    step_idx=i,
                    op=op,
                )
            if in_baxes[0] != out_bax:
                return _reject(
                    f"step {i} (cubic_spline_1d): input batch axis {in_baxes[0]} != output batch axis {out_bax}",
                    step_idx=i,
                    op=op,
                )
            continue

        if op == "reduce":
            child_bax = in_baxes[0]
            reduced_axes = tuple(node.attrs["axes"])
            if child_bax is not None and child_bax in reduced_axes:
                return _reject(
                    f"step {i} (reduce): global reduction over batch axis {child_bax} ({batch_symbol!r}) couples all rows",
                    step_idx=i,
                    op=op,
                )
            continue

        if op == "einsum":
            labels_list: tuple[tuple[int, ...], ...] = node.attrs["labels"]
            out_labels: tuple[int, ...] = node.attrs["output"]
            batch_labels: set[int] = set()
            for c_step, c_bax, c_labels in zip(
                step.inputs, in_baxes, labels_list, strict=True
            ):
                if c_bax is None:
                    continue
                lbl = c_labels[c_bax]
                if c_labels.count(lbl) > 1:
                    return _reject(
                        f"step {i} (einsum): repeated batch label on operand step {c_step}",
                        step_idx=i,
                        op=op,
                    )
                batch_labels.add(lbl)
            if len(batch_labels) != 1:
                return _reject(
                    f"step {i} (einsum): batch symbol {batch_symbol!r} must map to one shared einsum label",
                    step_idx=i,
                    op=op,
                )
            batch_lbl = next(iter(batch_labels))
            # Reject any non-batch operand that happens to share batch_lbl.
            for c_step, c_bax, c_labels in zip(
                step.inputs, in_baxes, labels_list, strict=True
            ):
                if c_bax is None and batch_lbl in c_labels:
                    return _reject(
                        f"step {i} (einsum): non-batch operand step {c_step} shares batch label {batch_lbl}",
                        step_idx=i,
                        op=op,
                    )
            if batch_lbl not in out_labels:
                return _reject(
                    f"step {i} (einsum): global contraction/reduction over batch symbol {batch_symbol!r} couples all rows",
                    step_idx=i,
                    op=op,
                )
            if out_labels.count(batch_lbl) != 1:
                return _reject(
                    f"step {i} (einsum): duplicated batch label in output",
                    step_idx=i,
                    op=op,
                )
            if out_bax is None or out_labels[out_bax] != batch_lbl:
                return _reject(
                    f"step {i} (einsum): output batch axis {out_bax} does not match batch label {batch_lbl}",
                    step_idx=i,
                    op=op,
                )
            continue

        if op == "broadcast":
            bcast_axes: tuple[int, ...] = tuple(node.attrs["axes"])
            c_bax = in_baxes[0]
            if out_bax is None:
                return _reject(
                    f"step {i} (broadcast): output lost batch symbol {batch_symbol!r}",
                    step_idx=i,
                    op=op,
                )
            if c_bax is not None and bcast_axes[c_bax] != out_bax:
                return _reject(
                    f"step {i} (broadcast): input batch axis {c_bax} mapped to {bcast_axes[c_bax]} != output batch axis {out_bax}",
                    step_idx=i,
                    op=op,
                )
            if c_bax is None and out_bax in bcast_axes:
                return _reject(
                    f"step {i} (broadcast): batch axis {out_bax} collides with preserved input axis",
                    step_idx=i,
                    op=op,
                )
            continue

        if op == "transpose":
            perm: tuple[int, ...] = node.attrs["axes"]
            c_bax = in_baxes[0]
            if c_bax is None or out_bax is None or perm[out_bax] != c_bax:
                return _reject(
                    f"step {i} (transpose): invalid batch axis permutation for {batch_symbol!r}",
                    step_idx=i,
                    op=op,
                )
            continue

        if op == "slice":
            c_bax = in_baxes[0]
            if c_bax is not None:
                ranges: tuple[tuple[int, int], ...] = node.attrs["ranges"]
                start, stop = ranges[c_bax]
                src_trace_len = int(plan.steps[step.inputs[0]].node.spec.shape[c_bax])
                if start != 0 or stop != src_trace_len:
                    return _reject(
                        f"step {i} (slice): slicing along batch axis {c_bax} ({batch_symbol!r}) depends on global row indices",
                        step_idx=i,
                        op=op,
                    )
            continue

        if op == "reshape":
            c_bax = in_baxes[0]
            if c_bax is None or out_bax is None:
                return _reject(
                    f"step {i} (reshape): reshape altered batch symbol {batch_symbol!r}",
                    step_idx=i,
                    op=op,
                )
            in_shape = sym_shapes[step.inputs[0]]
            # Row-preserving reshape requires all non-batch dims around the batch
            # axis to be static with identical leading and trailing products.
            if not (
                all(d.is_static for d in in_shape[:c_bax])
                and all(d.is_static for d in in_shape[c_bax + 1 :])
                and all(d.is_static for d in out_shape[:out_bax])
                and all(d.is_static for d in out_shape[out_bax + 1 :])
            ):
                return _reject(
                    f"step {i} (reshape): non-static surrounding dimensions around batch axis {batch_symbol!r}",
                    step_idx=i,
                    op=op,
                )
            in_lead = math.prod(d.factor for d in in_shape[:c_bax])
            out_lead = math.prod(d.factor for d in out_shape[:out_bax])
            in_trail = math.prod(d.factor for d in in_shape[c_bax + 1 :])
            out_trail = math.prod(d.factor for d in out_shape[out_bax + 1 :])
            if in_lead != out_lead or in_trail != out_trail:
                return _reject(
                    f"step {i} (reshape): reshape mixes elements across batch axis {batch_symbol!r}",
                    step_idx=i,
                    op=op,
                )
            continue

        if op == "concat":
            concat_axis = int(node.attrs["axis"])
            if out_bax is None or concat_axis == out_bax:
                return _reject(
                    f"step {i} (concat): concatenation along batch axis ({batch_symbol!r}) couples chunks",
                    step_idx=i,
                    op=op,
                )
            if any(c_bax != out_bax for c_bax in in_baxes):
                return _reject(
                    f"step {i} (concat): operands disagree on batch axis for {batch_symbol!r}",
                    step_idx=i,
                    op=op,
                )
            continue

        # Fail-closed on all other / unproven operations touching batch_symbol.
        return _reject(
            f"step {i} ({op}): unproven operation on batch symbol {batch_symbol!r}",
            step_idx=i,
            op=op,
        )

    for out_name, step_idx in plan.outputs:
        bax = step_batch_axis[step_idx]
        if bax is not None:
            if bax != 0:
                return _reject(
                    f"output {out_name!r} (step {step_idx}): batch symbol {batch_symbol!r} "
                    f"must be on leading axis 0 for contiguous host streaming, got axis {bax}",
                    step_idx=step_idx,
                    op=plan.steps[step_idx].node.op,
                )
            output_batch_axes[out_name] = bax

    if not input_batch_axes and not output_batch_axes:
        return _reject(
            f"batch symbol {batch_symbol!r} does not appear on any dynamic input or output"
        )

    return WebGPUBatchIndependenceProof(
        splittable=True,
        batch_symbol=batch_symbol,
        reason=None,
        failing_step=None,
        failing_op=None,
        input_batch_axes=input_batch_axes,
        output_batch_axes=output_batch_axes,
        immutable_weight_names=tuple(immutable_weights),
    )


# ---------------------------------------------------------------------------
# Optional capability-gated subgroup reduction WGSL generator
# ---------------------------------------------------------------------------


def emit_webgpu_reduction_wgsl(
    op: str = "sum",
    *,
    capabilities: WebGPUDeviceCapabilities | None = None,
    workgroup_size: int = 128,
    entry_point: str | None = None,
    include_header: bool = True,
) -> str:
    """Emit standalone FP32 per-row reduction WGSL (portable or subgroup-enabled).

    When ``capabilities.subgroups`` is ``False`` (default), emits a portable
    WebGPU 1.0 shared-memory tree reduction using ``var<workgroup>`` and
    ``workgroupBarrier()`` with ZERO ``enable subgroups;`` and ZERO
    ``enable f16;`` directives.

    When ``capabilities.subgroups`` is ``True`` (strictly validated), emits
    ``enable subgroups;`` with ``subgroupAdd`` (``op="sum"``) or ``subgroupMax``
    (``op="max"``), dynamically adapting to ``@builtin(subgroup_size)`` across
    all legal WebGPU subgroup widths in ``[4, 128]`` and safely handling partial
    groups and odd chunk tails via ``params.u3`` (``base_row``) and
    ``params.u4`` (``valid_len``).
    """
    if op not in ("sum", "max"):
        raise ValueError(f"unsupported reduction op {op!r}; expected 'sum' or 'max'")
    caps = capabilities if capabilities is not None else WebGPUDeviceCapabilities()
    if not isinstance(caps, WebGPUDeviceCapabilities):
        raise TypeError("capabilities must be a WebGPUDeviceCapabilities instance")
    wg_sz = _require_pos_int(workgroup_size, "workgroup_size")
    if not _is_power_of_two(wg_sz) or wg_sz > 256:
        raise ValueError(
            f"workgroup_size must be a power of 2 <= 256, got {workgroup_size}"
        )

    ep = entry_point or (
        f"gqc_subgroup_reduce_{op}_f32"
        if caps.subgroups
        else f"gqc_workgroup_reduce_{op}_f32"
    )
    identity_expr = "0.0" if op == "sum" else "bitcast<f32>(0xff7fffffu)"
    combine_stmt = (
        "local_acc = local_acc + v;"
        if op == "sum"
        else "local_acc = max(local_acc, v);"
    )
    sg_builtin = "subgroupAdd" if op == "sum" else "subgroupMax"
    sg_tree_combine = (
        "gqc_sg_partials[tid] = gqc_sg_partials[tid] + gqc_sg_partials[tid + stride];"
        if op == "sum"
        else "gqc_sg_partials[tid] = max(gqc_sg_partials[tid], gqc_sg_partials[tid + stride]);"
    )
    tree_combine = (
        "gqc_red_smem[tid] = gqc_red_smem[tid] + gqc_red_smem[tid + stride];"
        if op == "sum"
        else "gqc_red_smem[tid] = max(gqc_red_smem[tid], gqc_red_smem[tid + stride]);"
    )
    # Worst-case subgroup count when subgroup_min_size == 4: power-of-2 ceil(wg_sz / 4).
    max_subgroups = max(1, (wg_sz + 3) // 4)

    parts: list[str] = []
    if caps.subgroups:
        parts.append("enable subgroups;\n")
    if include_header:
        parts.append(
            "struct StepParams {\n"
            "  u0: u32, u1: u32, u2: u32, u3: u32,\n"
            "  u4: u32, u5: u32, u6: u32, u7: u32,\n"
            "  u8: u32, u9: u32, u10: u32, u11: u32,\n"
            "};\n"
            "@group(0) @binding(0) var<uniform> params: StepParams;\n"
            "@group(0) @binding(1) var<storage, read> weights_arena: array<u32>;\n"
            "@group(0) @binding(2) var<storage, read_write> work_arena: array<u32>;\n"
            "@group(0) @binding(3) var<storage, read> slot_meta: array<u32>;\n"
        )

    if caps.subgroups:
        stage2_tree = ""
        if max_subgroups > 1:
            stage2_tree = (
                f"  if (tid < {max_subgroups}u && tid >= num_sgs) {{\n"
                f"    gqc_sg_partials[tid] = {identity_expr};\n"
                "  }\n"
                "  workgroupBarrier();\n"
                f"  for (var stride: u32 = {max_subgroups // 2}u; stride > 0u; stride = stride >> 1u) {{\n"
                "    if (tid < stride) {\n"
                f"      {sg_tree_combine}\n"
                "    }\n"
                "    workgroupBarrier();\n"
                "  }\n"
            )
        parts.append(
            f"var<workgroup> gqc_sg_partials: array<f32, {max_subgroups}>;\n"
            "var<workgroup> gqc_sg_count: atomic<u32>;\n\n"
            f"@compute @workgroup_size({wg_sz}, 1, 1)\n"
            f"fn {ep}(\n"
            "  @builtin(workgroup_id) wg_id: vec3<u32>,\n"
            "  @builtin(local_invocation_id) lid: vec3<u32>,\n"
            ") {\n"
            "  let out_idx: u32 = wg_id.y * params.u1 + wg_id.x;\n"
            "  if (out_idx >= params.u0) { return; }\n"
            "  let tid: u32 = lid.x;\n"
            "  if (tid == 0u) {\n"
            "    atomicStore(&gqc_sg_count, 0u);\n"
            "  }\n"
            "  workgroupBarrier();\n"
            "  let reduce_len: u32 = params.u5;\n"
            "  let in_base: u32 = params.u6 + out_idx * reduce_len;\n"
            "  let out_base: u32 = params.u7;\n"
            f"  var local_acc: f32 = {identity_expr};\n"
            f"  for (var idx: u32 = tid; idx < reduce_len; idx = idx + {wg_sz}u) {{\n"
            "    let v: f32 = bitcast<f32>(work_arena[in_base + idx]);\n"
            f"    {combine_stmt}\n"
            "  }\n"
            f"  let sg_val: f32 = {sg_builtin}(local_acc);\n"
            "  // Portable W3C WGSL subgroup collection: subgroupElect() picks one\n"
            "  // active invocation per subgroup regardless of hardware lane mapping\n"
            "  // or workgroup_size < subgroup_size.\n"
            "  if (subgroupElect()) {\n"
            "    let slot: u32 = atomicAdd(&gqc_sg_count, 1u);\n"
            "    gqc_sg_partials[slot] = sg_val;\n"
            "  }\n"
            "  workgroupBarrier();\n"
            "  let num_sgs: u32 = atomicLoad(&gqc_sg_count);\n"
            f"{stage2_tree}"
            "  if (tid == 0u) {\n"
            "    work_arena[out_base + out_idx] = bitcast<u32>(gqc_sg_partials[0u]);\n"
            "  }\n"
            "}\n"
        )
    else:
        parts.append(
            f"var<workgroup> gqc_red_smem: array<f32, {wg_sz}>;\n\n"
            f"@compute @workgroup_size({wg_sz}, 1, 1)\n"
            f"fn {ep}(\n"
            "  @builtin(workgroup_id) wg_id: vec3<u32>,\n"
            "  @builtin(local_invocation_id) lid: vec3<u32>,\n"
            ") {\n"
            "  let out_idx: u32 = wg_id.y * params.u1 + wg_id.x;\n"
            "  if (out_idx >= params.u0) { return; }\n"
            "  let reduce_len: u32 = params.u5;\n"
            "  let in_base: u32 = params.u6 + out_idx * reduce_len;\n"
            "  let out_base: u32 = params.u7;\n"
            "  let tid: u32 = lid.x;\n"
            f"  var local_acc: f32 = {identity_expr};\n"
            f"  for (var idx: u32 = tid; idx < reduce_len; idx = idx + {wg_sz}u) {{\n"
            "    let v: f32 = bitcast<f32>(work_arena[in_base + idx]);\n"
            f"    {combine_stmt}\n"
            "  }\n"
            "  gqc_red_smem[tid] = local_acc;\n"
            "  workgroupBarrier();\n"
            f"  for (var stride: u32 = {wg_sz // 2}u; stride > 0u; stride = stride >> 1u) {{\n"
            "    if (tid < stride) {\n"
            f"      {tree_combine}\n"
            "    }\n"
            "    workgroupBarrier();\n"
            "  }\n"
            "  if (tid == 0u) {\n"
            "    work_arena[out_base + out_idx] = bitcast<u32>(gqc_red_smem[0u]);\n"
            "  }\n"
            "}\n"
        )
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Cache keys & Bundle resolution
# ---------------------------------------------------------------------------


def _infer_dynamic_spec_from_plan(
    plan: TensorPlan,
    bound_extents: Mapping[str, int],
    *,
    dynamic_axes: Mapping[str, Mapping[int, DynamicAxisSpec]] | None,
    symbol_order: Sequence[str] | None,
    static_input_names: Iterable[str],
) -> tuple[
    dict[str, dict[int, DynamicAxisSpec]],
    tuple[str, ...],
    tuple[str, ...],
]:
    sym_order = (
        tuple(symbol_order) if symbol_order is not None else tuple(bound_extents.keys())
    )
    sym_set = set(sym_order)
    static_set = set(static_input_names)

    if dynamic_axes is not None:
        norm_dyn: dict[str, dict[int, DynamicAxisSpec]] = {
            str(name): dict(axes) for name, axes in dynamic_axes.items()
        }
    else:
        norm_dyn = {}
        for step_idx in plan.inputs:
            node = plan.steps[step_idx].node
            name = str(node.attrs["name"])
            if name in static_set:
                continue
            axes_map: dict[int, DynamicAxisSpec] = {}
            for ax, idx in enumerate(node.spec.indices):
                if idx.space.name in sym_set:
                    axes_map[ax] = idx.space.name
            if axes_map:
                norm_dyn[name] = axes_map
            elif node.spec.role in ("parameter", "weight", "constant"):
                static_set.add(name)

    return norm_dyn, sym_order, tuple(sorted(static_set))


def _resolve_bundle(
    bundle_or_program: typing.Any,
    bound_extents: Mapping[str, int],
    *,
    capabilities: WebGPUDeviceCapabilities,
    dynamic_axes: Mapping[str, Mapping[int, DynamicAxisSpec]] | None = None,
    symbol_order: Sequence[str] | None = None,
    static_input_names: Iterable[str] = (),
    index_target_symbols: Mapping[str, str] | None = None,
    weight_storage_dtype: str = "float32",
    reduction_strategy: str = "auto",
) -> WebGpuDynamicBundle:
    from .webgpu_emit import WebGpuDynamicBundle, emit_webgpu_dynamic_bundle

    if isinstance(bundle_or_program, WebGpuDynamicBundle):
        return bundle_or_program
    if isinstance(bundle_or_program, Program):
        plan = plan_cuda(
            bundle_or_program,
            _DEFAULT_WEBGPU_PLAN_TARGET,
            schedule=_DEFAULT_WEBGPU_SCHEDULE,
        )
    elif isinstance(bundle_or_program, TensorPlan):
        plan = bundle_or_program
    else:
        raise TypeError(
            "expected WebGpuDynamicBundle, TensorPlan, or Program, "
            f"got {type(bundle_or_program).__name__}"
        )

    dyn_axes, sym_order, inferred_static = _infer_dynamic_spec_from_plan(
        plan,
        bound_extents,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        static_input_names=static_input_names,
    )
    return emit_webgpu_dynamic_bundle(
        plan,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        static_input_names=inferred_static,
        index_target_symbols=index_target_symbols,
        weight_storage_dtype=weight_storage_dtype,
        capabilities=capabilities,
        reduction_strategy=reduction_strategy,
    )


def webgpu_plan_cache_key(
    bundle_or_program: typing.Any,
    *,
    bound_extents: Mapping[str, int] | None = None,
    limits: WebGPUDeviceLimits | None = None,
    capabilities: WebGPUDeviceCapabilities | None = None,
    batch_symbol: str | None = None,
    dynamic_axes: Mapping[str, Mapping[int, DynamicAxisSpec]] | None = None,
    symbol_order: Sequence[str] | None = None,
    static_input_names: Iterable[str] = (),
    reduction_strategy: str = "auto",
    max_chunk_rows: int | None = None,
) -> str:
    """Compute a deterministic cache key incorporating program, limits, and capabilities."""
    from .webgpu_emit import WebGpuDynamicBundle

    eff_limits = limits if limits is not None else WebGPUDeviceLimits()
    eff_caps = capabilities if capabilities is not None else WebGPUDeviceCapabilities()
    if max_chunk_rows is not None:
        _require_pos_int(max_chunk_rows, "max_chunk_rows")

    if isinstance(bundle_or_program, WebGpuDynamicBundle):
        identity: dict[str, typing.Any] = {
            "kind": "bundle",
            "plan_sha256": bundle_or_program.plan_sha256,
            "wgsl_sha256": bundle_or_program.wgsl_sha256,
        }
    elif isinstance(bundle_or_program, Program):
        identity = {
            "kind": "program",
            "program_hash": bundle_or_program.logical_hash,
            "dynamic_axes": (
                None
                if dynamic_axes is None
                else {
                    str(k): {str(ax): v for ax, v in axes.items()}
                    for k, axes in sorted(dynamic_axes.items())
                }
            ),
            "symbol_order": list(symbol_order) if symbol_order is not None else None,
            "static_input_names": sorted(static_input_names),
        }
    elif isinstance(bundle_or_program, TensorPlan):
        identity = {
            "kind": "tensor_plan",
            "program_hash": bundle_or_program.program.logical_hash,
            "step_count": len(bundle_or_program.steps),
            "dynamic_axes": (
                None
                if dynamic_axes is None
                else {
                    str(k): {str(ax): v for ax, v in axes.items()}
                    for k, axes in sorted(dynamic_axes.items())
                }
            ),
            "symbol_order": list(symbol_order) if symbol_order is not None else None,
            "static_input_names": sorted(static_input_names),
        }
    elif isinstance(bundle_or_program, str):
        identity = {"kind": "digest", "value": bundle_or_program}
    else:
        raise TypeError(
            "bundle_or_program must be WebGpuDynamicBundle, Program, TensorPlan, or str"
        )

    payload = {
        "schema": WEBGPU_CHUNK_PLAN_SCHEMA,
        "identity": identity,
        "limits": eff_limits.to_payload(),
        "capabilities": eff_caps.to_payload(),
        "reduction_strategy": reduction_strategy,
        "max_chunk_rows": max_chunk_rows,
        "batch_symbol": batch_symbol,
        "bound_extents": (
            None
            if bound_extents is None
            else {str(k): int(v) for k, v in sorted(bound_extents.items())}
        ),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# ---------------------------------------------------------------------------
# Limit evaluation & chunk planner
# ---------------------------------------------------------------------------


def _eval_sym_json(
    dim_json: Mapping[str, typing.Any],
    symbols: Sequence[str],
    extents: Mapping[str, int],
) -> int:
    sid = int(dim_json["sym_id"])
    factor = int(dim_json["factor"])
    if sid < 0:
        return factor
    return factor * extents[symbols[sid]]


def _dispatch_workgroup_shape(
    dispatch: Mapping[str, typing.Any],
) -> tuple[int, int, int]:
    kind = str(dispatch["kind"])
    if kind == "gemm_f32":
        return (16, 16, 1)
    if kind == "clear_slot":
        return (1, 1, 1)
    wg = int(dispatch.get("workgroup_size", 128))
    return (wg, 1, 1)


def _dispatch_workgroup_bytes(dispatch: Mapping[str, typing.Any]) -> int:
    if "workgroup_bytes" in dispatch:
        return int(dispatch["workgroup_bytes"])
    kind = str(dispatch["kind"])
    if kind == "gemm_f32":
        return 4096
    if kind == "subgroup_reduction":
        return 132
    if kind == "workgroup_reduction":
        return 512
    return 0


def _check_fixed_limits(
    plan_json: Mapping[str, typing.Any],
    limits: WebGPUDeviceLimits,
) -> tuple[int, int, WebGPULimitFailure | None]:
    """Validate chunk-invariant device resources (weights, slot_meta, shader limits).

    Returns ``(weights_arena_bytes, slot_meta_bytes, failure_or_none)``.
    """
    weights_words = int(plan_json["weights_arena_words"])
    weights_bytes = weights_words * 4
    n_syms = len(plan_json["symbols"])
    n_slots = len(plan_json["work_slots"])
    slot_meta_words = max(4, n_syms + n_slots)
    slot_meta_bytes = slot_meta_words * 4

    # 1. Immutable weights arena checks.
    if weights_words > WEBGPU_U32_MAX or weights_bytes > WEBGPU_U32_MAX:
        return (
            weights_bytes,
            slot_meta_bytes,
            WebGPULimitFailure(
                failing_resource="immutable_weights_u32_range",
                required_value=max(weights_words, weights_bytes),
                limit_value=WEBGPU_U32_MAX,
                reason=(
                    f"immutable weights_arena ({weights_bytes} B, {weights_words} words) "
                    "exceeds 32-bit u32 address range"
                ),
            ),
        )
    if weights_bytes > limits.max_storage_buffer_binding_size:
        return (
            weights_bytes,
            slot_meta_bytes,
            WebGPULimitFailure(
                failing_resource="immutable_weights_storage_binding",
                required_value=weights_bytes,
                limit_value=limits.max_storage_buffer_binding_size,
                reason=(
                    f"immutable weights_arena binding ({weights_bytes} B) exceeds "
                    f"max_storage_buffer_binding_size ({limits.max_storage_buffer_binding_size} B)"
                ),
            ),
        )
    if weights_bytes > limits.max_buffer_size:
        return (
            weights_bytes,
            slot_meta_bytes,
            WebGPULimitFailure(
                failing_resource="immutable_weights_buffer_size",
                required_value=weights_bytes,
                limit_value=limits.max_buffer_size,
                reason=(
                    f"immutable weights_arena buffer ({weights_bytes} B) exceeds "
                    f"max_buffer_size ({limits.max_buffer_size} B)"
                ),
            ),
        )

    # 2. slot_meta storage buffer checks.
    if slot_meta_words > WEBGPU_U32_MAX or slot_meta_bytes > WEBGPU_U32_MAX:
        return (
            weights_bytes,
            slot_meta_bytes,
            WebGPULimitFailure(
                failing_resource="slot_meta_u32_range",
                required_value=max(slot_meta_words, slot_meta_bytes),
                limit_value=WEBGPU_U32_MAX,
                reason="slot_meta buffer exceeds 32-bit u32 range",
            ),
        )
    if slot_meta_bytes > limits.max_storage_buffer_binding_size:
        return (
            weights_bytes,
            slot_meta_bytes,
            WebGPULimitFailure(
                failing_resource="slot_meta_storage_binding",
                required_value=slot_meta_bytes,
                limit_value=limits.max_storage_buffer_binding_size,
                reason="slot_meta exceeds max_storage_buffer_binding_size",
            ),
        )
    if slot_meta_bytes > limits.max_buffer_size:
        return (
            weights_bytes,
            slot_meta_bytes,
            WebGPULimitFailure(
                failing_resource="slot_meta_buffer_size",
                required_value=slot_meta_bytes,
                limit_value=limits.max_buffer_size,
                reason="slot_meta exceeds max_buffer_size",
            ),
        )

    # 3. Shader-stage storage buffer count.
    req_storage_bufs = int(plan_json.get("max_storage_buffers", 3))
    if req_storage_bufs > limits.max_storage_buffers_per_shader_stage:
        return (
            weights_bytes,
            slot_meta_bytes,
            WebGPULimitFailure(
                failing_resource="max_storage_buffers_per_shader_stage",
                required_value=req_storage_bufs,
                limit_value=limits.max_storage_buffers_per_shader_stage,
                reason=(
                    f"shader requires {req_storage_bufs} storage buffers, exceeding "
                    f"max_storage_buffers_per_shader_stage={limits.max_storage_buffers_per_shader_stage}"
                ),
            ),
        )

    # 4. Workgroup shared memory & invocation limits per kernel.
    max_wg_bytes = int(plan_json.get("max_workgroup_bytes", 0))
    if max_wg_bytes > limits.max_compute_workgroup_storage_size:
        return (
            weights_bytes,
            slot_meta_bytes,
            WebGPULimitFailure(
                failing_resource="max_compute_workgroup_storage_size",
                required_value=max_wg_bytes,
                limit_value=limits.max_compute_workgroup_storage_size,
                reason=(
                    f"kernel workgroup storage ({max_wg_bytes} B) exceeds "
                    f"max_compute_workgroup_storage_size ({limits.max_compute_workgroup_storage_size} B)"
                ),
            ),
        )
    for d in plan_json["dispatches"]:
        if d["kind"] == "clear_slot":
            continue
        wx, wy, wz = _dispatch_workgroup_shape(d)
        step_id = int(d["step"])
        ep = str(d.get("entry_point", ""))
        wg_bytes = _dispatch_workgroup_bytes(d)
        if wg_bytes > limits.max_compute_workgroup_storage_size:
            return (
                weights_bytes,
                slot_meta_bytes,
                WebGPULimitFailure(
                    failing_resource="max_compute_workgroup_storage_size",
                    required_value=wg_bytes,
                    limit_value=limits.max_compute_workgroup_storage_size,
                    reason=f"kernel {ep} requires {wg_bytes} B workgroup storage",
                    step=step_id,
                    entry_point=ep,
                ),
            )
        if wx > limits.max_compute_workgroup_size_x:
            return (
                weights_bytes,
                slot_meta_bytes,
                WebGPULimitFailure(
                    failing_resource="max_compute_workgroup_size_x",
                    required_value=wx,
                    limit_value=limits.max_compute_workgroup_size_x,
                    reason=f"kernel {ep} workgroup_size.x={wx} exceeds limit",
                    step=step_id,
                    entry_point=ep,
                ),
            )
        if wy > limits.max_compute_workgroup_size_y:
            return (
                weights_bytes,
                slot_meta_bytes,
                WebGPULimitFailure(
                    failing_resource="max_compute_workgroup_size_y",
                    required_value=wy,
                    limit_value=limits.max_compute_workgroup_size_y,
                    reason=f"kernel {ep} workgroup_size.y={wy} exceeds limit",
                    step=step_id,
                    entry_point=ep,
                ),
            )
        if wz > limits.max_compute_workgroup_size_z:
            return (
                weights_bytes,
                slot_meta_bytes,
                WebGPULimitFailure(
                    failing_resource="max_compute_workgroup_size_z",
                    required_value=wz,
                    limit_value=limits.max_compute_workgroup_size_z,
                    reason=f"kernel {ep} workgroup_size.z={wz} exceeds limit",
                    step=step_id,
                    entry_point=ep,
                ),
            )
        invoc = wx * wy * wz
        if invoc > limits.max_compute_invocations_per_workgroup:
            return (
                weights_bytes,
                slot_meta_bytes,
                WebGPULimitFailure(
                    failing_resource="max_compute_invocations_per_workgroup",
                    required_value=invoc,
                    limit_value=limits.max_compute_invocations_per_workgroup,
                    reason=f"kernel {ep} requires {invoc} invocations/workgroup",
                    step=step_id,
                    entry_point=ep,
                ),
            )

    # 5. Fixed memory budget check (weights + slot_meta alone).
    if limits.memory_budget_bytes is not None:
        fixed_total = weights_bytes + slot_meta_bytes
        if fixed_total > limits.memory_budget_bytes:
            return (
                weights_bytes,
                slot_meta_bytes,
                WebGPULimitFailure(
                    failing_resource="memory_budget_bytes",
                    required_value=fixed_total,
                    limit_value=limits.memory_budget_bytes,
                    reason=(
                        f"immutable weights_arena ({weights_bytes} B) + slot_meta "
                        f"({slot_meta_bytes} B) exceed memory_budget_bytes ({limits.memory_budget_bytes} B)"
                    ),
                ),
            )

    return weights_bytes, slot_meta_bytes, None


@dataclass(frozen=True)
class _TrialEvaluation:
    ok: bool
    failure: WebGPULimitFailure | None = None
    chunk: WebGPUBatchChunk | None = None


def _evaluate_chunk(
    plan_json: Mapping[str, typing.Any],
    trial_extents: Mapping[str, int],
    *,
    limits: WebGPUDeviceLimits,
    weights_arena_bytes: int,
    slot_meta_bytes: int,
    chunk_index: int,
    base_row: int,
    valid_length: int,
    is_tail: bool,
    batch_symbol: str | None,
    input_batch_axes: Mapping[str, int],
    output_batch_axes: Mapping[str, int],
) -> _TrialEvaluation:
    """Pack slots, verify every device limit, and build dispatches for one chunk."""
    symbols: list[str] = list(plan_json["symbols"])
    alignment = limits.min_storage_buffer_offset_alignment
    max_wg = limits.max_compute_workgroups_per_dimension

    # 1. Compute live work slot sizes and pack with minStorageBufferOffsetAlignment.
    intervals: list[ArenaInterval[int]] = []
    slot_raw_bytes: dict[int, int] = {}
    slot_raw_words: dict[int, int] = {}

    for slot_desc in plan_json["work_slots"]:
        slot_id = int(slot_desc["slot"])
        sid = int(slot_desc["sym_id"])
        wpu = int(slot_desc["words_per_unit"])
        raw_words = wpu if sid < 0 else wpu * trial_extents[symbols[sid]]
        raw_bytes = raw_words * 4
        slot_raw_words[slot_id] = raw_words
        slot_raw_bytes[slot_id] = raw_bytes

        if raw_words > WEBGPU_U32_MAX or raw_bytes > WEBGPU_U32_MAX:
            return _TrialEvaluation(
                ok=False,
                failure=WebGPULimitFailure(
                    failing_resource="work_slot_u32_range",
                    required_value=max(raw_words, raw_bytes),
                    limit_value=WEBGPU_U32_MAX,
                    reason=(
                        f"work slot {slot_id} (step {slot_desc['step']}) needs "
                        f"{raw_bytes} B ({raw_words} words), exceeding 32-bit u32 range"
                    ),
                    step=int(slot_desc["step"]),
                ),
            )
        if raw_bytes > limits.max_storage_buffer_binding_size:
            return _TrialEvaluation(
                ok=False,
                failure=WebGPULimitFailure(
                    failing_resource="work_slot_storage_binding",
                    required_value=raw_bytes,
                    limit_value=limits.max_storage_buffer_binding_size,
                    reason=(
                        f"work slot {slot_id} (step {slot_desc['step']}) requires "
                        f"{raw_bytes} B, exceeding max_storage_buffer_binding_size "
                        f"({limits.max_storage_buffer_binding_size} B)"
                    ),
                    step=int(slot_desc["step"]),
                ),
            )
        if raw_bytes > limits.max_buffer_size:
            return _TrialEvaluation(
                ok=False,
                failure=WebGPULimitFailure(
                    failing_resource="work_slot_buffer_size",
                    required_value=raw_bytes,
                    limit_value=limits.max_buffer_size,
                    reason=(
                        f"work slot {slot_id} requires {raw_bytes} B, exceeding "
                        f"max_buffer_size ({limits.max_buffer_size} B)"
                    ),
                    step=int(slot_desc["step"]),
                ),
            )

        aligned_bytes = _align_up(raw_bytes, alignment)
        intervals.append(
            ArenaInterval(
                key=slot_id,
                aligned_bytes=aligned_bytes,
                first_phase=int(slot_desc["first_step"]),
                last_phase=int(slot_desc["last_step"]),
            )
        )

    pack_res = pack_arena_intervals(intervals, alignment=alignment, base_offset=0)
    work_arena_bytes = pack_res.total_bytes
    work_arena_words = work_arena_bytes // 4
    slot_byte_offsets = dict(pack_res.offsets)
    slot_word_offsets = {k: off // 4 for k, off in slot_byte_offsets.items()}

    # Explicitly verify alignment invariant on every packed slot offset.
    for slot_id, off in slot_byte_offsets.items():
        if off % alignment != 0:
            return _TrialEvaluation(
                ok=False,
                failure=WebGPULimitFailure(
                    failing_resource="min_storage_buffer_offset_alignment",
                    required_value=off,
                    limit_value=alignment,
                    reason=f"slot {slot_id} byte offset {off} is not aligned to {alignment}",
                ),
            )

    if work_arena_words > WEBGPU_U32_MAX or work_arena_bytes > WEBGPU_U32_MAX:
        return _TrialEvaluation(
            ok=False,
            failure=WebGPULimitFailure(
                failing_resource="work_arena_u32_range",
                required_value=max(work_arena_words, work_arena_bytes),
                limit_value=WEBGPU_U32_MAX,
                reason=(
                    f"work_arena ({work_arena_bytes} B, {work_arena_words} words) "
                    "exceeds 32-bit u32 address range"
                ),
            ),
        )
    if work_arena_bytes > limits.max_storage_buffer_binding_size:
        return _TrialEvaluation(
            ok=False,
            failure=WebGPULimitFailure(
                failing_resource="work_arena_storage_binding",
                required_value=work_arena_bytes,
                limit_value=limits.max_storage_buffer_binding_size,
                reason=(
                    f"work_arena binding ({work_arena_bytes} B) exceeds "
                    f"max_storage_buffer_binding_size ({limits.max_storage_buffer_binding_size} B)"
                ),
            ),
        )
    if work_arena_bytes > limits.max_buffer_size:
        return _TrialEvaluation(
            ok=False,
            failure=WebGPULimitFailure(
                failing_resource="work_arena_buffer_size",
                required_value=work_arena_bytes,
                limit_value=limits.max_buffer_size,
                reason=(
                    f"work_arena buffer ({work_arena_bytes} B) exceeds "
                    f"max_buffer_size ({limits.max_buffer_size} B)"
                ),
            ),
        )

    # 2. Streaming I/O & readback staging buffer sizes (chunked per chunk so no
    #    oversized unchunked I/O buffer is ever required on the GPU).
    input_transfers: list[WebGPUChunkBufferTransfer] = []
    for name, meta in plan_json["inputs"].items():
        slot_id = int(meta["slot"])
        sid = int(meta["sym_id"])
        epu = int(meta["elements_per_unit"])
        wpe = int(meta["words_per_elem"])
        dt_str = str(meta["dtype"])
        host_itemsize = _HOST_DTYPE_ITEMSIZE.get(dt_str, wpe * 4)
        dev_encoding = _DEVICE_DTYPE_ENCODING.get(dt_str, "f32")
        needs_conv = dev_encoding != "f32"
        bax = input_batch_axes.get(name)
        elem_count = epu if sid < 0 else epu * trial_extents[symbols[sid]]
        chunk_bytes = elem_count * wpe * 4
        host_bytes = elem_count * host_itemsize
        if chunk_bytes > limits.max_buffer_size:
            return _TrialEvaluation(
                ok=False,
                failure=WebGPULimitFailure(
                    failing_resource="input_stream_buffer_size",
                    required_value=chunk_bytes,
                    limit_value=limits.max_buffer_size,
                    reason=f"input {name!r} chunk buffer ({chunk_bytes} B) exceeds max_buffer_size",
                ),
            )
        if chunk_bytes > limits.max_storage_buffer_binding_size:
            return _TrialEvaluation(
                ok=False,
                failure=WebGPULimitFailure(
                    failing_resource="input_stream_storage_binding",
                    required_value=chunk_bytes,
                    limit_value=limits.max_storage_buffer_binding_size,
                    reason=f"input {name!r} chunk binding ({chunk_bytes} B) exceeds max_storage_buffer_binding_size",
                ),
            )
        is_chunked_in = bax is not None and sid >= 0 and symbols[sid] == batch_symbol
        host_row_bytes = epu * host_itemsize if is_chunked_in else 0
        input_transfers.append(
            WebGPUChunkBufferTransfer(
                name=name,
                slot=slot_id,
                dtype=dt_str,
                batch_axis=bax,
                base_row=base_row if is_chunked_in else 0,
                valid_length=valid_length if is_chunked_in else 0,
                element_count=elem_count,
                host_itemsize=host_itemsize,
                host_byte_offset=base_row * host_row_bytes if is_chunked_in else 0,
                host_byte_length=host_bytes,
                byte_length=chunk_bytes,
                arena_byte_offset=slot_byte_offsets[slot_id],
                device_encoding=dev_encoding,
                requires_host_conversion=needs_conv,
            )
        )

    output_transfers: list[WebGPUChunkBufferTransfer] = []
    staging_cursor = 0
    for name, meta in plan_json["outputs"].items():
        slot_id = int(meta["slot"])
        sid = int(meta["sym_id"])
        epu = int(meta["elements_per_unit"])
        wpe = int(meta["words_per_elem"])
        dt_str = str(meta["dtype"])
        host_itemsize = _HOST_DTYPE_ITEMSIZE.get(dt_str, wpe * 4)
        dev_encoding = _DEVICE_DTYPE_ENCODING.get(dt_str, "f32")
        needs_conv = dev_encoding != "f32"
        bax = output_batch_axes.get(name)
        elem_count = epu if sid < 0 else epu * trial_extents[symbols[sid]]
        chunk_bytes = elem_count * wpe * 4
        host_bytes = elem_count * host_itemsize
        staging_off = _align_up(staging_cursor, 4)
        staging_cursor = staging_off + chunk_bytes
        if staging_cursor > WEBGPU_U32_MAX:
            return _TrialEvaluation(
                ok=False,
                failure=WebGPULimitFailure(
                    failing_resource="staging_u32_range",
                    required_value=staging_cursor,
                    limit_value=WEBGPU_U32_MAX,
                    reason="output readback staging buffer exceeds 32-bit u32 range",
                ),
            )
        if staging_cursor > limits.max_buffer_size:
            return _TrialEvaluation(
                ok=False,
                failure=WebGPULimitFailure(
                    failing_resource="staging_buffer_size",
                    required_value=staging_cursor,
                    limit_value=limits.max_buffer_size,
                    reason=(
                        f"chunk readback staging buffer ({staging_cursor} B) exceeds "
                        f"max_buffer_size ({limits.max_buffer_size} B)"
                    ),
                ),
            )
        is_chunked_out = bax is not None and sid >= 0 and symbols[sid] == batch_symbol
        host_row_bytes = epu * host_itemsize if is_chunked_out else 0
        output_transfers.append(
            WebGPUChunkBufferTransfer(
                name=name,
                slot=slot_id,
                dtype=dt_str,
                batch_axis=bax,
                base_row=base_row if is_chunked_out else 0,
                valid_length=valid_length if is_chunked_out else 0,
                element_count=elem_count,
                host_itemsize=host_itemsize,
                host_byte_offset=base_row * host_row_bytes if is_chunked_out else 0,
                host_byte_length=host_bytes,
                byte_length=chunk_bytes,
                arena_byte_offset=slot_byte_offsets[slot_id],
                device_encoding=dev_encoding,
                requires_host_conversion=needs_conv,
                staging_byte_offset=staging_off,
            )
        )

    staging_bytes = staging_cursor
    total_device_bytes = (
        weights_arena_bytes + slot_meta_bytes + work_arena_bytes + staging_bytes
    )
    if (
        limits.memory_budget_bytes is not None
        and total_device_bytes > limits.memory_budget_bytes
    ):
        return _TrialEvaluation(
            ok=False,
            failure=WebGPULimitFailure(
                failing_resource="memory_budget_bytes",
                required_value=total_device_bytes,
                limit_value=limits.memory_budget_bytes,
                reason=(
                    f"total device footprint ({total_device_bytes} B = weights {weights_arena_bytes} B "
                    f"+ slot_meta {slot_meta_bytes} B + work_arena {work_arena_bytes} B "
                    f"+ staging {staging_bytes} B) exceeds memory_budget_bytes ({limits.memory_budget_bytes} B)"
                ),
            ),
        )

    # 3. Verify per-dispatch workgroup grids and 32-bit u32 index ranges.
    chunk_dispatches: list[WebGPUChunkDispatch] = []
    # Encode u32 base_row safely for params (host streaming slices host memory at
    # 64-bit base_row, while kernel params carry u32 lower bits or local 0).
    base_row_u32 = base_row & WEBGPU_U32_MAX
    if valid_length > WEBGPU_U32_MAX:
        return _TrialEvaluation(
            ok=False,
            failure=WebGPULimitFailure(
                failing_resource="dispatch_u32_index_range",
                required_value=valid_length,
                limit_value=WEBGPU_U32_MAX,
                reason=f"chunk valid_length ({valid_length}) exceeds 32-bit u32 range",
            ),
        )

    for d in plan_json["dispatches"]:
        kind = str(d["kind"])
        step_id = int(d["step"])
        module = str(d.get("module", "main"))
        ep = str(d.get("entry_point", ""))
        wg_shape = _dispatch_workgroup_shape(d)
        wg_bytes = _dispatch_workgroup_bytes(d)

        if kind == "clear_slot":
            slot_id = int(d["slot"])
            off_b = slot_byte_offsets[slot_id]
            sz_b = slot_raw_bytes[slot_id]
            chunk_dispatches.append(
                WebGPUChunkDispatch(
                    kind=kind,
                    module="encoder",
                    entry_point="clear_slot",
                    step=step_id,
                    workgroups=(0, 0, 0),
                    workgroup_size=(1, 1, 1),
                    workgroup_bytes=0,
                    total_elements=slot_raw_words[slot_id],
                    base_row=base_row,
                    valid_length=valid_length,
                    params_u32=(off_b, sz_b),
                )
            )
            continue

        if kind == "gemm_f32":
            b_val = _eval_sym_json(d["batch"], symbols, trial_extents)
            m_val = _eval_sym_json(d["m"], symbols, trial_extents)
            n_val = _eval_sym_json(d["n"], symbols, trial_extents)
            k_val = _eval_sym_json(d["k"], symbols, trial_extents)
            a_off = (
                int(d["a_ref"])
                if bool(d["a_is_weight"])
                else slot_word_offsets[int(d["a_ref"])]
            )
            b_off = (
                int(d["b_ref"])
                if bool(d["b_is_weight"])
                else slot_word_offsets[int(d["b_ref"])]
            )
            c_off = slot_word_offsets[int(d["c_slot"])]

            for label, val in (
                ("a_end", a_off + b_val * m_val * k_val),
                ("b_end", b_off + b_val * k_val * n_val),
                ("c_end", c_off + b_val * m_val * n_val),
                ("b", b_val),
                ("m", m_val),
                ("n", n_val),
                ("k", k_val),
            ):
                if val > WEBGPU_U32_MAX:
                    return _TrialEvaluation(
                        ok=False,
                        failure=WebGPULimitFailure(
                            failing_resource="dispatch_u32_index_range",
                            required_value=val,
                            limit_value=WEBGPU_U32_MAX,
                            reason=f"GEMM step {step_id} {label}={val} exceeds 32-bit u32 range",
                            step=step_id,
                            entry_point=ep,
                        ),
                    )
            if b_val == 0 or m_val == 0 or n_val == 0:
                gx, gy, gz = 0, 0, 0
            else:
                gx = (n_val + 31) // 32
                gy = (m_val + 31) // 32
                gz = b_val
                for dim_name, g_val in (("x", gx), ("y", gy), ("z", gz)):
                    if g_val > max_wg:
                        return _TrialEvaluation(
                            ok=False,
                            failure=WebGPULimitFailure(
                                failing_resource="max_compute_workgroups_per_dimension",
                                required_value=g_val,
                                limit_value=max_wg,
                                reason=(
                                    f"GEMM step {step_id} workgroups.{dim_name}={g_val} exceeds "
                                    f"max_compute_workgroups_per_dimension={max_wg}"
                                ),
                                step=step_id,
                                entry_point=ep,
                            ),
                        )
            flags = (
                (1 if d["trans_a"] else 0)
                | (2 if d["trans_b"] else 0)
                | (4 if d["a_is_weight"] else 0)
                | (8 if d["b_is_weight"] else 0)
            )
            import struct

            alpha_bits = struct.unpack("<I", struct.pack("<f", float(d["alpha"])))[0]
            params_u32 = (
                a_off,
                b_off,
                c_off,
                flags,
                b_val,
                m_val,
                n_val,
                k_val,
                alpha_bits,
                base_row_u32,
                valid_length,
                0,
            )
            chunk_dispatches.append(
                WebGPUChunkDispatch(
                    kind=kind,
                    module=module,
                    entry_point=ep,
                    step=step_id,
                    workgroups=(gx, gy, gz),
                    workgroup_size=wg_shape,
                    workgroup_bytes=wg_bytes,
                    total_elements=b_val * m_val * n_val,
                    base_row=base_row,
                    valid_length=valid_length,
                    params_u32=params_u32,
                )
            )
            continue

        if kind in ("subgroup_reduction", "workgroup_reduction"):
            out_elems = _eval_sym_json(d["total"], symbols, trial_extents)
            red_len = _eval_sym_json(d["reduce_len"], symbols, trial_extents)
            for label, val in (
                ("out_elements", out_elems),
                ("reduce_len", red_len),
                ("total_reduced_elements", out_elems * red_len),
            ):
                if val > WEBGPU_U32_MAX:
                    return _TrialEvaluation(
                        ok=False,
                        failure=WebGPULimitFailure(
                            failing_resource="dispatch_u32_index_range",
                            required_value=val,
                            limit_value=WEBGPU_U32_MAX,
                            reason=f"reduction step {step_id} {label}={val} exceeds 32-bit u32 range",
                            step=step_id,
                            entry_point=ep,
                        ),
                    )
            if out_elems == 0:
                gx, gy, gz = 0, 0, 0
            else:
                gx = min(out_elems, max_wg)
                gy = (out_elems + gx - 1) // gx
                gz = 1
                if gy > max_wg:
                    return _TrialEvaluation(
                        ok=False,
                        failure=WebGPULimitFailure(
                            failing_resource="max_compute_workgroups_per_dimension",
                            required_value=gy,
                            limit_value=max_wg,
                            reason=(
                                f"reduction step {step_id} 2D workgroups.y={gy} exceeds "
                                f"max_compute_workgroups_per_dimension={max_wg}"
                            ),
                            step=step_id,
                            entry_point=ep,
                        ),
                    )
                # Ensure 2D workgroup index (wg_id.y * grid_x + wg_id.x) never wraps u32.
                max_wg_idx = gx * gy - 1
                if max_wg_idx > WEBGPU_U32_MAX:
                    return _TrialEvaluation(
                        ok=False,
                        failure=WebGPULimitFailure(
                            failing_resource="dispatch_u32_index_range",
                            required_value=max_wg_idx,
                            limit_value=WEBGPU_U32_MAX,
                            reason=(
                                f"reduction step {step_id} max 2D workgroup id {max_wg_idx} "
                                "overflows 32-bit u32"
                            ),
                            step=step_id,
                            entry_point=ep,
                        ),
                    )
            in_slot_raw = d.get("in_slot")
            out_slot_raw = d.get("out_slot")
            in_word_off = (
                slot_word_offsets[int(in_slot_raw)]
                if in_slot_raw is not None and int(in_slot_raw) in slot_word_offsets
                else 0
            )
            out_word_off = (
                slot_word_offsets[int(out_slot_raw)]
                if out_slot_raw is not None and int(out_slot_raw) in slot_word_offsets
                else 0
            )
            params_u32 = (
                out_elems,
                gx,
                0,
                base_row_u32,
                valid_length,
                red_len,
                in_word_off,
                out_word_off,
                0,
                0,
                0,
                0,
            )
            chunk_dispatches.append(
                WebGPUChunkDispatch(
                    kind=kind,
                    module=module,
                    entry_point=ep,
                    step=step_id,
                    workgroups=(gx, gy, gz),
                    workgroup_size=wg_shape,
                    workgroup_bytes=wg_bytes,
                    total_elements=out_elems,
                    base_row=base_row,
                    valid_length=valid_length,
                    params_u32=params_u32,
                )
            )
            continue

        # Elementwise or scatter_atomic dispatch with 2D workgroup grid.
        total_elems = _eval_sym_json(d["total"], symbols, trial_extents)
        wg_x = wg_shape[0]
        if total_elems > WEBGPU_U32_MAX:
            return _TrialEvaluation(
                ok=False,
                failure=WebGPULimitFailure(
                    failing_resource="dispatch_u32_index_range",
                    required_value=total_elems,
                    limit_value=WEBGPU_U32_MAX,
                    reason=(
                        f"dispatch {ep} (step {step_id}) total_elements={total_elems} "
                        "exceeds 32-bit u32 range"
                    ),
                    step=step_id,
                    entry_point=ep,
                ),
            )
        if total_elems == 0:
            gx, gy, gz = 0, 0, 0
        else:
            total_wgs = (total_elems + wg_x - 1) // wg_x
            gx = min(total_wgs, max_wg)
            gy = (total_wgs + gx - 1) // gx
            gz = 1
            if gy > max_wg:
                return _TrialEvaluation(
                    ok=False,
                    failure=WebGPULimitFailure(
                        failing_resource="max_compute_workgroups_per_dimension",
                        required_value=gy,
                        limit_value=max_wg,
                        reason=(
                            f"dispatch {ep} (step {step_id}) 2D workgroups.y={gy} exceeds "
                            f"max_compute_workgroups_per_dimension={max_wg}"
                        ),
                        step=step_id,
                        entry_point=ep,
                    ),
                )
            # Ensure the thread index formula (wg_id.y * grid_x + wg_id.x) * wg_x + lid.x
            # never wraps 32-bit u32 even for threads past total_elems in the final WG.
            max_thread_id = gx * gy * wg_x - 1
            if max_thread_id > WEBGPU_U32_MAX:
                return _TrialEvaluation(
                    ok=False,
                    failure=WebGPULimitFailure(
                        failing_resource="dispatch_u32_index_range",
                        required_value=max_thread_id,
                        limit_value=WEBGPU_U32_MAX,
                        reason=(
                            f"dispatch {ep} (step {step_id}) max 2D thread id {max_thread_id} "
                            "overflows 32-bit u32"
                        ),
                        step=step_id,
                        entry_point=ep,
                    ),
                )

        params_u32 = (
            total_elems,
            gx,
            0,
            base_row_u32,
            valid_length,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        )
        chunk_dispatches.append(
            WebGPUChunkDispatch(
                kind=kind,
                module=module,
                entry_point=ep,
                step=step_id,
                workgroups=(gx, gy, gz),
                workgroup_size=wg_shape,
                workgroup_bytes=wg_bytes,
                total_elements=total_elems,
                base_row=base_row,
                valid_length=valid_length,
                params_u32=params_u32,
            )
        )

    # Encode chunk-specific slot_meta table ([sym_extents..., slot_word_offsets...])
    # so odd tails and repacked arenas see exact per-chunk extents and offsets.
    slot_meta_words_list = [int(trial_extents[sym]) for sym in symbols]
    for slot_idx in range(len(plan_json["work_slots"])):
        slot_meta_words_list.append(slot_word_offsets[slot_idx])
    while len(slot_meta_words_list) < 4:
        slot_meta_words_list.append(0)
    for w_val in slot_meta_words_list:
        if w_val > WEBGPU_U32_MAX:
            return _TrialEvaluation(
                ok=False,
                failure=WebGPULimitFailure(
                    failing_resource="slot_meta_u32_range",
                    required_value=w_val,
                    limit_value=WEBGPU_U32_MAX,
                    reason=f"slot_meta entry {w_val} exceeds 32-bit u32 range",
                ),
            )
    slot_meta_u32 = tuple(slot_meta_words_list)

    chunk = WebGPUBatchChunk(
        chunk_index=chunk_index,
        base_row=base_row,
        valid_length=valid_length,
        is_tail=is_tail,
        bound_extents=dict(trial_extents),
        work_arena_bytes=work_arena_bytes,
        work_arena_words=work_arena_words,
        weights_arena_bytes=weights_arena_bytes,
        slot_meta_bytes=slot_meta_bytes,
        staging_bytes=staging_bytes,
        total_device_bytes=total_device_bytes,
        slot_byte_offsets=slot_byte_offsets,
        slot_word_offsets=slot_word_offsets,
        slot_meta_u32=slot_meta_u32,
        input_transfers=tuple(input_transfers),
        output_transfers=tuple(output_transfers),
        dispatches=tuple(chunk_dispatches),
    )
    return _TrialEvaluation(ok=True, chunk=chunk)


def _lookup_proof(
    plan_json: Mapping[str, typing.Any], batch_symbol: str
) -> WebGPUBatchIndependenceProof:
    proofs = plan_json.get("batch_axis_proofs")
    if isinstance(proofs, Mapping) and batch_symbol in proofs:
        return WebGPUBatchIndependenceProof.from_payload(proofs[batch_symbol])
    # Fail-closed when a bundle lacks an explicit independence proof.
    return WebGPUBatchIndependenceProof(
        splittable=False,
        batch_symbol=batch_symbol,
        reason=(
            f"missing batch-axis independence proof for symbol {batch_symbol!r} "
            "in WebGPU plan metadata"
        ),
    )


def plan_webgpu_batch_chunks(
    bundle_or_program: typing.Any,
    bound_extents: Mapping[str, int],
    *,
    limits: WebGPUDeviceLimits | None = None,
    capabilities: WebGPUDeviceCapabilities | None = None,
    batch_symbol: str | None = None,
    dynamic_axes: Mapping[str, Mapping[int, DynamicAxisSpec]] | None = None,
    symbol_order: Sequence[str] | None = None,
    static_input_names: Iterable[str] = (),
    index_target_symbols: Mapping[str, str] | None = None,
    weight_storage_dtype: str = "float32",
    reduction_strategy: str = "auto",
    max_chunk_rows: int | None = None,
) -> WebGPUBatchChunkPlan:
    """Plan a device-limit-verified unchunked or batch-chunked WebGPU schedule.

    Checks all device limits independently (storage buffer binding size, buffer
    size, offset alignment, 32-bit ``u32`` address/index bounds, shader stage
    storage buffer count, workgroup shared memory/invocations, per-dimension
    dispatch workgroup counts, immutable weights, staging, and optional
    ``memory_budget_bytes``).

    Preserves the portable unchunked plan unchanged (``chunked=False``) whenever
    it fits all limits (and ``max_chunk_rows`` if provided). When chunking is
    required, verifies batch-axis independence before computing the largest
    limit-compliant chunk size and emitting exact ``(base_row, valid_length)``
    chunk slices and per-chunk dispatches.
    """
    eff_limits = limits if limits is not None else WebGPUDeviceLimits()
    eff_caps = capabilities if capabilities is not None else WebGPUDeviceCapabilities()
    if not isinstance(eff_limits, WebGPUDeviceLimits):
        raise TypeError("limits must be a WebGPUDeviceLimits instance")
    if not isinstance(eff_caps, WebGPUDeviceCapabilities):
        raise TypeError("capabilities must be a WebGPUDeviceCapabilities instance")
    if max_chunk_rows is not None:
        _require_pos_int(max_chunk_rows, "max_chunk_rows")

    norm_extents: dict[str, int] = {
        str(k): _require_nonneg_int(v, f"bound_extents[{k!r}]")
        for k, v in bound_extents.items()
    }

    bundle = _resolve_bundle(
        bundle_or_program,
        norm_extents,
        capabilities=eff_caps,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        static_input_names=static_input_names,
        index_target_symbols=index_target_symbols,
        weight_storage_dtype=weight_storage_dtype,
        reduction_strategy=reduction_strategy,
    )
    plan_json = bundle.plan_json
    if bool(plan_json.get("uses_subgroups", False)) and not eff_caps.subgroups:
        raise WebGPULimitError(
            WebGPULimitFailure(
                failing_resource="capability_subgroups",
                required_value=1,
                limit_value=0,
                reason=(
                    "WebGPU bundle requires 'subgroups' capability (enable subgroups;), "
                    "which is disabled on target WebGPUDeviceCapabilities"
                ),
            )
        )
    if bool(plan_json.get("uses_f16", False)) and not eff_caps.shader_f16:
        raise WebGPULimitError(
            WebGPULimitFailure(
                failing_resource="capability_shader_f16",
                required_value=1,
                limit_value=0,
                reason=(
                    "WebGPU bundle requires 'shader_f16' capability (enable f16;), "
                    "which is disabled on target WebGPUDeviceCapabilities"
                ),
            )
        )
    symbols: list[str] = list(plan_json["symbols"])

    missing_syms = [s for s in symbols if s not in norm_extents]
    if missing_syms:
        raise ValueError(
            f"bound_extents is missing dynamic symbol(s): {', '.join(missing_syms)}"
        )

    # Determine candidate batch symbol.
    chosen_batch_sym: str | None = batch_symbol
    if chosen_batch_sym is None:
        if len(symbols) == 1:
            chosen_batch_sym = symbols[0]
        elif symbols:
            # Prefer the first provably splittable symbol if multiple symbols exist.
            for sym in symbols:
                if _lookup_proof(plan_json, sym).splittable:
                    chosen_batch_sym = sym
                    break
            if chosen_batch_sym is None:
                chosen_batch_sym = symbols[0]
    elif chosen_batch_sym not in symbols:
        raise ValueError(
            f"batch_symbol {chosen_batch_sym!r} not in bundle symbols {symbols!r}"
        )

    cache_key = webgpu_plan_cache_key(
        bundle,
        bound_extents=norm_extents,
        limits=eff_limits,
        capabilities=eff_caps,
        batch_symbol=chosen_batch_sym,
        reduction_strategy=reduction_strategy,
        max_chunk_rows=max_chunk_rows,
    )

    # Step 1: Validate chunk-invariant fixed resources first (e.g. immutable weights).
    weights_arena_bytes, slot_meta_bytes, fixed_failure = _check_fixed_limits(
        plan_json, eff_limits
    )
    if fixed_failure is not None:
        raise WebGPULimitError(fixed_failure)

    proof = (
        _lookup_proof(plan_json, chosen_batch_sym)
        if chosen_batch_sym is not None
        else None
    )
    input_batch_axes = proof.input_batch_axes if proof is not None else {}
    output_batch_axes = proof.output_batch_axes if proof is not None else {}
    total_rows = norm_extents[chosen_batch_sym] if chosen_batch_sym is not None else 0

    # Step 2: Empty batch 0-dispatch fast path ONLY when every output genuinely
    # depends on chosen_batch_sym (so every output has 0 elements) and no other
    # dynamic symbol or static work slot/dispatch produces non-zero work.
    if chosen_batch_sym is not None and total_rows == 0:
        all_outputs_empty = bool(plan_json["outputs"]) and all(
            int(meta["sym_id"]) >= 0
            and symbols[int(meta["sym_id"])] == chosen_batch_sym
            for meta in plan_json["outputs"].values()
        )
        all_slots_empty = all(
            (
                int(slot["words_per_unit"])
                if int(slot["sym_id"]) < 0
                else int(slot["words_per_unit"])
                * norm_extents[symbols[int(slot["sym_id"])]]
            )
            == 0
            for slot in plan_json["work_slots"]
        )
        all_dispatches_empty = True
        for d in plan_json["dispatches"]:
            kind = str(d["kind"])
            if kind == "clear_slot":
                continue
            if kind == "gemm_f32":
                b_v = _eval_sym_json(d["batch"], symbols, norm_extents)
                m_v = _eval_sym_json(d["m"], symbols, norm_extents)
                n_v = _eval_sym_json(d["n"], symbols, norm_extents)
                if b_v * m_v * n_v != 0:
                    all_dispatches_empty = False
                    break
            elif _eval_sym_json(d["total"], symbols, norm_extents) != 0:
                all_dispatches_empty = False
                break
        if all_outputs_empty and all_slots_empty and all_dispatches_empty:
            return WebGPUBatchChunkPlan(
                schema=WEBGPU_CHUNK_PLAN_SCHEMA,
                chunked=False,
                batch_symbol=chosen_batch_sym,
                total_rows=0,
                chunk_size=0,
                bound_extents=norm_extents,
                limits=eff_limits,
                capabilities=eff_caps,
                cache_key=cache_key,
                weights_arena_bytes=weights_arena_bytes,
                slot_meta_bytes=slot_meta_bytes,
                max_work_arena_bytes=0,
                max_staging_bytes=0,
                peak_device_bytes=weights_arena_bytes + slot_meta_bytes,
                total_dispatches=0,
                chunks=(),
                independence_proof=proof,
                unchunked_failure=None,
                bundle=bundle,
            )

    # Step 3: Evaluate unchunked execution first. Preserve unchanged if it fits!
    unchunked_eval = _evaluate_chunk(
        plan_json,
        norm_extents,
        limits=eff_limits,
        weights_arena_bytes=weights_arena_bytes,
        slot_meta_bytes=slot_meta_bytes,
        chunk_index=0,
        base_row=0,
        valid_length=total_rows,
        is_tail=False,
        batch_symbol=chosen_batch_sym,
        input_batch_axes=input_batch_axes,
        output_batch_axes=output_batch_axes,
    )
    forced_split = (
        max_chunk_rows is not None
        and chosen_batch_sym is not None
        and total_rows > max_chunk_rows
    )
    if unchunked_eval.ok and not forced_split:
        assert unchunked_eval.chunk is not None
        ch = unchunked_eval.chunk
        active_dispatches = sum(
            1
            for d in ch.dispatches
            if d.kind == "clear_slot" or d.workgroups != (0, 0, 0)
        )
        return WebGPUBatchChunkPlan(
            schema=WEBGPU_CHUNK_PLAN_SCHEMA,
            chunked=False,
            batch_symbol=chosen_batch_sym,
            total_rows=total_rows,
            chunk_size=total_rows,
            bound_extents=norm_extents,
            limits=eff_limits,
            capabilities=eff_caps,
            cache_key=cache_key,
            weights_arena_bytes=weights_arena_bytes,
            slot_meta_bytes=slot_meta_bytes,
            max_work_arena_bytes=ch.work_arena_bytes,
            max_staging_bytes=ch.staging_bytes,
            peak_device_bytes=ch.total_device_bytes,
            total_dispatches=active_dispatches,
            chunks=(ch,),
            independence_proof=proof,
            unchunked_failure=None,
            bundle=bundle,
        )

    # Step 4: Chunking is required. Require a valid batch symbol & independence proof!
    unchunked_failure = unchunked_eval.failure
    if chosen_batch_sym is None:
        assert unchunked_failure is not None
        raise WebGPULimitError(unchunked_failure)

    assert proof is not None
    if not proof.splittable:
        base_reason = proof.reason or "batch axis is not provably independent"
        if unchunked_failure is not None:
            detail = (
                f"unchunked execution failed on {unchunked_failure.failing_resource} "
                f"(required={unchunked_failure.required_value}, limit={unchunked_failure.limit_value}) "
                f"and batch chunking along {chosen_batch_sym!r} was rejected: {base_reason}"
            )
            req_val = unchunked_failure.required_value
            lim_val = unchunked_failure.limit_value
        else:
            detail = (
                f"batch chunking along {chosen_batch_sym!r} was rejected: {base_reason}"
            )
            req_val = total_rows
            lim_val = max_chunk_rows if max_chunk_rows is not None else total_rows
        raise WebGPULimitError(
            WebGPULimitFailure(
                failing_resource="batch_axis_independence",
                required_value=req_val,
                limit_value=lim_val,
                reason=detail,
                step=proof.failing_step,
            ),
            independence_proof=proof,
        )

    # Step 5: Verify chunk_rows == 1 fits before binary searching for max legal chunk size.
    def _try_rows(rows: int) -> _TrialEvaluation:
        trial = dict(norm_extents)
        trial[chosen_batch_sym] = rows
        return _evaluate_chunk(
            plan_json,
            trial,
            limits=eff_limits,
            weights_arena_bytes=weights_arena_bytes,
            slot_meta_bytes=slot_meta_bytes,
            chunk_index=0,
            base_row=0,
            valid_length=rows,
            is_tail=False,
            batch_symbol=chosen_batch_sym,
            input_batch_axes=input_batch_axes,
            output_batch_axes=output_batch_axes,
        )

    one_row_eval = _try_rows(1)
    if not one_row_eval.ok:
        assert one_row_eval.failure is not None
        raise WebGPULimitError(one_row_eval.failure, independence_proof=proof)

    hi = total_rows - 1
    if max_chunk_rows is not None:
        hi = min(hi, max_chunk_rows)
    lo = 1
    best_chunk = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        ev = _try_rows(mid)
        if ev.ok:
            best_chunk = mid
            lo = mid + 1
        else:
            hi = mid - 1

    # Step 6: Build and independently verify every emitted chunk (including odd tail).
    chunks: list[WebGPUBatchChunk] = []
    base = 0
    chunk_idx = 0
    total_dispatches = 0
    max_work_arena = 0
    max_staging = 0
    peak_device = weights_arena_bytes + slot_meta_bytes

    while base < total_rows:
        valid_len = min(best_chunk, total_rows - base)
        is_tail = valid_len < best_chunk
        trial = dict(norm_extents)
        trial[chosen_batch_sym] = valid_len
        ev = _evaluate_chunk(
            plan_json,
            trial,
            limits=eff_limits,
            weights_arena_bytes=weights_arena_bytes,
            slot_meta_bytes=slot_meta_bytes,
            chunk_index=chunk_idx,
            base_row=base,
            valid_length=valid_len,
            is_tail=is_tail,
            batch_symbol=chosen_batch_sym,
            input_batch_axes=input_batch_axes,
            output_batch_axes=output_batch_axes,
        )
        if not ev.ok or ev.chunk is None:
            assert ev.failure is not None
            raise WebGPULimitError(ev.failure, independence_proof=proof)
        ch = ev.chunk
        chunks.append(ch)
        max_work_arena = max(max_work_arena, ch.work_arena_bytes)
        max_staging = max(max_staging, ch.staging_bytes)
        peak_device = max(peak_device, ch.total_device_bytes)
        total_dispatches += sum(
            1
            for d in ch.dispatches
            if d.kind == "clear_slot" or d.workgroups != (0, 0, 0)
        )
        base += valid_len
        chunk_idx += 1

    return WebGPUBatchChunkPlan(
        schema=WEBGPU_CHUNK_PLAN_SCHEMA,
        chunked=True,
        batch_symbol=chosen_batch_sym,
        total_rows=total_rows,
        chunk_size=best_chunk,
        bound_extents=norm_extents,
        limits=eff_limits,
        capabilities=eff_caps,
        cache_key=cache_key,
        weights_arena_bytes=weights_arena_bytes,
        slot_meta_bytes=slot_meta_bytes,
        max_work_arena_bytes=max_work_arena,
        max_staging_bytes=max_staging,
        peak_device_bytes=peak_device,
        total_dispatches=total_dispatches,
        chunks=tuple(chunks),
        independence_proof=proof,
        unchunked_failure=unchunked_failure,
        bundle=bundle,
    )


# ---------------------------------------------------------------------------
# Host-side reference chunked execution simulator (lazy NumPy)
# ---------------------------------------------------------------------------


def _specialize_program_for_extents(
    program: Program,
    target_extents: Mapping[str, int],
    *,
    dynamic_axes: Mapping[str, Mapping[int, DynamicAxisSpec]] | None,
    symbol_order: Sequence[str] | None,
    static_input_names: Iterable[str],
) -> Program:
    """Clone ``program`` with every dynamic symbol in ``target_extents`` resized."""
    plan = plan_cuda(
        program,
        _DEFAULT_WEBGPU_PLAN_TARGET,
        schedule=TensorSchedule(views=False, fuse=False, direct_gemm=False),
    )
    dyn_axes, sym_order, _ = _infer_dynamic_spec_from_plan(
        plan,
        target_extents,
        dynamic_axes=dynamic_axes,
        symbol_order=symbol_order,
        static_input_names=static_input_names,
    )
    sym_shapes, _ = propagate_symbolic_shapes(plan, dyn_axes, sym_order)
    node_sym_shapes: dict[Node, tuple[SymDim, ...]] = {
        step.node: sym_shapes[i] for i, step in enumerate(plan.steps)
    }

    resized_syms = set(target_extents.keys())
    # Pick resized IndexSpace names that cannot collide with any static axis space
    # name (for example when a square trace shape (4, 4) reuses _array_extent_4).
    static_space_names: set[str] = set()
    for node, shape in node_sym_shapes.items():
        for idx, dim in zip(node.spec.indices, shape, strict=True):
            if dim.sym is None or dim.sym not in resized_syms:
                static_space_names.add(idx.space.name)

    remapped: dict[Node, Node] = {}
    for node in program.nodes:
        shape = node_sym_shapes[node]
        new_indices: list[Index] = []
        changed = False
        for idx, dim in zip(node.spec.indices, shape, strict=True):
            if dim.sym is not None and dim.sym in resized_syms:
                new_extent = dim.factor * target_extents[dim.sym]
                space_name = idx.space.name
                if space_name in static_space_names:
                    space_name = f"__chunk_{dim.sym}_{dim.factor}"
                new_space = IndexSpace(
                    space_name, idx.space.kind, new_extent, spin=idx.space.spin
                )
                new_indices.append(Index(idx.name, new_space, start=0, stop=new_extent))
                changed = True
            else:
                new_indices.append(idx)

        new_inputs = tuple(remapped[c] for c in node.inputs)
        new_attrs = node.attributes

        # Update full-axis slice ranges along any resized symbolic axis.
        if node.op == "slice" and node.inputs:
            in_shape = node_sym_shapes[node.inputs[0]]
            orig_ranges: tuple[tuple[int, int], ...] = node.attrs["ranges"]
            updated_ranges: list[tuple[int, int]] = []
            ranges_changed = False
            for ax, ((start, stop), in_dim) in enumerate(
                zip(orig_ranges, in_shape, strict=True)
            ):
                if in_dim.sym is not None and in_dim.sym in resized_syms:
                    orig_in_len = int(node.inputs[0].spec.shape[ax])
                    if start != 0 or stop != orig_in_len:
                        raise ValueError(
                            f"cannot specialize partial slice ({start}, {stop}) on dynamic axis {ax}"
                        )
                    updated_ranges.append(
                        (0, in_dim.factor * target_extents[in_dim.sym])
                    )
                    ranges_changed = True
                else:
                    updated_ranges.append((start, stop))
            if ranges_changed:
                attrs_dict = dict(node.attributes)
                attrs_dict["ranges"] = tuple(updated_ranges)
                new_attrs = tuple(sorted(attrs_dict.items()))
                changed = True

        # Resize uniform constant payloads if a constant carries a resized symbol.
        if node.op == "constant" and changed:
            vals = node.attrs["values"]
            new_size = math.prod(idx.extent for idx in new_indices)
            unique_vals = set(vals)
            if len(unique_vals) == 1:
                fill_val = vals[0]
                attrs_dict = dict(node.attributes)
                attrs_dict["values"] = tuple(fill_val for _ in range(new_size))
                new_attrs = tuple(sorted(attrs_dict.items()))
            elif new_size != len(vals):
                raise ValueError(
                    "cannot resize non-uniform constant payload along dynamic symbol"
                )

        if not changed and all(
            a is b for a, b in zip(new_inputs, node.inputs, strict=True)
        ):
            remapped[node] = node
        else:
            new_spec = TensorSpec(
                tuple(new_indices),
                dtype=node.spec.dtype,
                symmetries=node.spec.symmetries,
                role=node.spec.role,
                differentiable=node.spec.differentiable,
            )
            remapped[node] = Node(node.op, new_inputs, new_spec, new_attrs)

    return Program({name: remapped[node] for name, node in program.outputs.items()})


def execute_webgpu_batch_chunks_reference(
    program: Program,
    chunk_plan: WebGPUBatchChunkPlan,
    feeds: Mapping[str, typing.Any],
    *,
    dynamic_axes: Mapping[str, Mapping[int, DynamicAxisSpec]] | None = None,
    symbol_order: Sequence[str] | None = None,
    static_input_names: Iterable[str] = (),
) -> WebGPUChunkedExecutionResult:
    """Execute ``chunk_plan`` slice-by-slice via TensorIR CPU interpreter and reconstruct outputs.

    Verifies:
    - Chunk ranges partition ``[0, total_rows)`` contiguously with no gaps or overlap.
    - Immutable/static weight feeds stay byte-identical across every chunk.
    - Empty batches (``total_rows == 0``) either execute zero chunks when all
      outputs are 0-element arrays or execute the unchunked ``N = 0`` program so
      batch-reduced/non-batch outputs receive exact mathematical results (for
      example zeros for ``reduce_sum(x, (0,))``).
    """
    import numpy as np  # noqa: TID251

    from .interpreter import execute

    batch_sym = chunk_plan.batch_symbol
    proof = chunk_plan.independence_proof
    input_batch_axes = proof.input_batch_axes if proof is not None else {}
    output_batch_axes = proof.output_batch_axes if proof is not None else {}

    static_names = set(static_input_names)
    if proof is not None:
        static_names.update(proof.immutable_weight_names)

    # Snapshot immutable weight digests before running any chunk.
    weight_digests_before: dict[str, str] = {}
    for wname in sorted(static_names):
        if wname in feeds:
            arr = np.ascontiguousarray(np.asarray(feeds[wname]))
            weight_digests_before[wname] = hashlib.sha256(arr.tobytes()).hexdigest()

    # True 0-dispatch empty fast path: every output must have 0 elements!
    if not chunk_plan.chunks:
        if batch_sym is None or chunk_plan.total_rows != 0:
            raise ValueError("empty chunk list is only valid when total_rows == 0")
        empty_outputs: dict[str, typing.Any] = {}
        for out_name, out_node in program.outputs.items():
            shape = list(out_node.spec.shape)
            bax = output_batch_axes.get(out_name)
            if bax is None:
                raise ValueError(
                    f"0-dispatch empty fast path cannot omit non-batch output {out_name!r}"
                )
            shape[bax] = 0
            empty_outputs[out_name] = np.zeros(
                tuple(shape), dtype=np.dtype(out_node.spec.dtype)
            )
        return WebGPUChunkedExecutionResult(
            outputs=empty_outputs,
            chunks_executed=0,
            total_dispatches=0,
            chunk_ranges=(),
            immutable_weight_digests=weight_digests_before,
        )

    # Verify chunk ranges cover [0, total_rows) cleanly when batch_sym is present.
    if batch_sym is not None:
        cursor = 0
        for ch in chunk_plan.chunks:
            if ch.base_row != cursor:
                raise ValueError(
                    f"non-contiguous chunk base_row={ch.base_row}, expected {cursor}"
                )
            if ch.valid_length < 0 or (
                ch.valid_length == 0
                and not (chunk_plan.total_rows == 0 and len(chunk_plan.chunks) == 1)
            ):
                raise ValueError(
                    f"chunk {ch.chunk_index} must have positive valid_length, got {ch.valid_length}"
                )
            cursor += ch.valid_length
        if cursor != chunk_plan.total_rows:
            raise ValueError(
                f"chunks covered {cursor} rows, expected total_rows={chunk_plan.total_rows}"
            )

    # Cache specialized chunk programs by bound extents tuple so full chunks reuse
    # the same specialized Program while odd tails build their exact tail Program.
    prog_cache: dict[tuple[tuple[str, int], ...], Program] = {}
    reconstructed: dict[str, typing.Any] = {}
    chunk_ranges: list[tuple[int, int]] = []

    for ch in chunk_plan.chunks:
        valid_len = ch.valid_length
        if ch.bound_extents:
            ext_key = tuple(sorted(ch.bound_extents.items()))
            chunk_prog = prog_cache.get(ext_key)
            if chunk_prog is None:
                chunk_prog = _specialize_program_for_extents(
                    program,
                    ch.bound_extents,
                    dynamic_axes=dynamic_axes,
                    symbol_order=symbol_order,
                    static_input_names=static_names,
                )
                prog_cache[ext_key] = chunk_prog
        else:
            chunk_prog = program

        chunk_feeds: dict[str, typing.Any] = {}
        for name, val in feeds.items():
            arr = np.asarray(val)
            bax = input_batch_axes.get(name)
            if bax is not None and batch_sym is not None:
                slc = [slice(None)] * arr.ndim
                slc[bax] = slice(ch.base_row, ch.base_row + valid_len)
                chunk_feeds[name] = np.ascontiguousarray(arr[tuple(slc)])
            else:
                chunk_feeds[name] = arr

        exec_res = execute(chunk_prog, chunk_feeds)
        chunk_ranges.append((ch.base_row, valid_len))

        for out_name, out_val in exec_res.outputs.items():
            bax = output_batch_axes.get(out_name)
            if bax is not None and batch_sym is not None:
                if out_name not in reconstructed:
                    full_shape = list(out_val.shape)
                    full_shape[bax] = chunk_plan.total_rows
                    reconstructed[out_name] = np.empty(
                        tuple(full_shape), dtype=out_val.dtype
                    )
                dst_slc = [slice(None)] * out_val.ndim
                dst_slc[bax] = slice(ch.base_row, ch.base_row + valid_len)
                reconstructed[out_name][tuple(dst_slc)] = out_val
            else:
                reconstructed[out_name] = out_val.copy()

    # Verify immutable weights stayed completely unchanged across all chunks.
    for wname, digest_before in weight_digests_before.items():
        arr = np.ascontiguousarray(np.asarray(feeds[wname]))
        digest_after = hashlib.sha256(arr.tobytes()).hexdigest()
        if digest_after != digest_before:
            raise AssertionError(
                f"immutable weight {wname!r} mutated during chunked execution"
            )

    return WebGPUChunkedExecutionResult(
        outputs=reconstructed,
        chunks_executed=len(chunk_plan.chunks),
        total_dispatches=chunk_plan.total_dispatches,
        chunk_ranges=tuple(chunk_ranges),
        immutable_weight_digests=weight_digests_before,
    )
