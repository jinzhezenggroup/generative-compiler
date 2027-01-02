"""Read-only precision schedule inspection and provenance helpers for TensorIR.

Kept in Layer 1 (``ir``) so the reference interpreter (``ir.interpreter``) and
AD program builders (``ad.ad_program``) can inspect resolved precision metadata
without importing Layer 3 optimization passes (``opt.precision``). The full
precision lowering passes live in :mod:`generative_compiler.opt.precision`,
which re-exports all data types and inspection helpers defined here.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from ..common.precision import (
    DTYPES,
    STRICT_MATH_MODE,
    CastBoundary,
    ExecutionPrecisionSchedule,
    PrecisionDirective,
)
from .ir import BINARY_TRANSCENDENTALS, TRANSCENDENTALS
from .program import Program, _hash
from .types import checked_size

REDUCTION_OPS = frozenset(
    ("reduce", "einsum", "scatter_add", "segment_sum", "runtime_cartesian_scatter_add")
)
MIXED_ACCUMULATION_OPS = frozenset(("reduce", "einsum"))
MIXED_ACCUMULATION_SCHEMA = "generativeqc.tensor.precision-execution.v1"
SENSITIVE_OPS = (
    frozenset(("divide", "scaled_bilinear")) | TRANSCENDENTALS | BINARY_TRANSCENDENTALS
)
AUTO_FP32_OPS = frozenset(
    ("add", "multiply", "transpose", "reshape", "slice", "gather", "broadcast")
)


def _dtype(value: typing.Any, label: str) -> str:
    if value not in DTYPES:
        raise ValueError(f"{label} must be float32 or float64")
    return value


@dataclass(frozen=True)
class ValuePrecision:
    """Resolved storage/compute/accumulation semantics for one SSA value."""

    name: str
    op: str
    storage_dtype: str
    compute_dtype: str
    accumulation_dtype: str
    sensitivity: str
    math_mode: str = STRICT_MATH_MODE

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("precision value requires a stable node name")
        if not isinstance(self.op, str) or not self.op:
            raise ValueError("precision value requires an operation name")
        for label in ("storage_dtype", "compute_dtype", "accumulation_dtype"):
            _dtype(getattr(self, label), label)
        if self.sensitivity not in (
            "ordinary",
            "reduction",
            "sensitive",
            "cast",
        ):
            raise ValueError("invalid precision sensitivity class")
        if self.math_mode != STRICT_MATH_MODE:
            raise ValueError("unsupported TensorIR arithmetic mode")

    def to_payload(self) -> dict:
        return {
            "name": self.name,
            "op": self.op,
            "storage_dtype": self.storage_dtype,
            "compute_dtype": self.compute_dtype,
            "accumulation_dtype": self.accumulation_dtype,
            "sensitivity": self.sensitivity,
            "math_mode": self.math_mode,
        }


@dataclass(frozen=True)
class PrecisionSchedule:
    """Complete precision identity for one already-resolved TensorIR DAG.

    source_equation remains the scientific/source identity when a controller
    records it in provenance; lowered_equation is the concrete typed DAG.
    Strict FP64 audit/refinement remains an external method-controller gate and
    is deliberately not claimed by a compiler schedule alone.
    """

    source_equation: str
    lowered_equation: str
    values: tuple[ValuePrecision, ...]
    casts: tuple[CastBoundary, ...]
    strict_audit_dtype: str = "float64"
    audit_owner: str = "method-controller"
    math_mode: str = STRICT_MATH_MODE
    request_identity: str | None = None
    qualification_scope: tuple[tuple[str, str], ...] = ()
    execution_scope: tuple[tuple[str, str], ...] = ()
    parent_schedule_identity: str | None = None

    def __post_init__(self) -> None:
        _dtype(self.strict_audit_dtype, "strict audit dtype")
        if self.request_identity is not None and (
            not isinstance(self.request_identity, str)
            or len(self.request_identity) != 64
            or any(c not in "0123456789abcdef" for c in self.request_identity)
        ):
            raise ValueError("invalid precision request identity")
        if self.parent_schedule_identity is not None and (
            not isinstance(self.parent_schedule_identity, str)
            or len(self.parent_schedule_identity) != 64
            or any(c not in "0123456789abcdef" for c in self.parent_schedule_identity)
        ):
            raise ValueError("invalid parent precision schedule identity")
        if (
            self.qualification_scope or self.execution_scope
        ) and self.request_identity is None:
            raise ValueError(
                "precision qualification/execution scope requires a request identity"
            )
        value_names = {value.name for value in self.values}
        qualified_sources = {name for name, _ in self.qualification_scope}
        if (
            len({source for source, _ in self.execution_scope})
            != len(self.execution_scope)
            or len({lowered for _, lowered in self.execution_scope})
            != len(self.execution_scope)
            or any(
                source not in qualified_sources for source, _ in self.execution_scope
            )
            or any(lowered not in value_names for _, lowered in self.execution_scope)
        ):
            raise ValueError("invalid precision execution scope")
        if self.audit_owner != "method-controller":
            raise ValueError("TensorIR precision audit owner must be method-controller")
        if self.math_mode != STRICT_MATH_MODE:
            raise ValueError("unsupported TensorIR arithmetic mode")
        if len({value.name for value in self.values}) != len(self.values):
            raise ValueError("precision schedule node names must be unique")
        if any(value.math_mode != self.math_mode for value in self.values):
            raise ValueError("per-value and schedule arithmetic modes must agree")

    @property
    def cast_read_bytes(self) -> int:
        return checked_size(
            sum(cast.read_bytes for cast in self.casts), "cast read bytes"
        )

    @property
    def cast_write_bytes(self) -> int:
        return checked_size(
            sum(cast.write_bytes for cast in self.casts), "cast write bytes"
        )

    @property
    def maximum_cast_live_bytes(self) -> int:
        return max((cast.simultaneous_bytes for cast in self.casts), default=0)

    @property
    def execution_precision(self) -> ExecutionPrecisionSchedule:
        """Project TensorIR precision into the shared cross-IR contract."""
        qualification_by_source = dict(self.qualification_scope)
        source_by_lowered = {
            lowered: source for source, lowered in self.execution_scope
        }
        return ExecutionPrecisionSchedule(
            tuple(
                (
                    value.name,
                    PrecisionDirective(
                        storage_dtype=value.storage_dtype,
                        compute_dtype=value.compute_dtype,
                        accumulation_dtype=value.accumulation_dtype,
                        qualification=qualification_by_source.get(
                            source_by_lowered.get(value.name, "")
                        ),
                        math_mode=value.math_mode,
                    ),
                )
                for value in self.values
            ),
            strict_audit_dtype=self.strict_audit_dtype,
            audit_owner=self.audit_owner,
            math_mode=self.math_mode,
        )

    def to_payload(self) -> dict:
        return {
            "schema": "generativeqc.tensor.precision-schedule.v3",
            "precision_request_identity": self.request_identity,
            "parent_precision_schedule_identity": self.parent_schedule_identity,
            "qualification_scope": [
                {"source_value": name, "qualification": qualification}
                for name, qualification in self.qualification_scope
            ],
            "execution_scope": [
                {"source_value": source, "lowered_value": lowered}
                for source, lowered in self.execution_scope
            ],
            "source_equation": self.source_equation,
            "lowered_equation": self.lowered_equation,
            "strict_audit_dtype": self.strict_audit_dtype,
            "audit_owner": self.audit_owner,
            "math_mode": self.math_mode,
            "values": [value.to_payload() for value in self.values],
            "casts": [cast.to_payload() for cast in self.casts],
            "cast_read_bytes": self.cast_read_bytes,
            "cast_write_bytes": self.cast_write_bytes,
            "maximum_cast_live_bytes": self.maximum_cast_live_bytes,
            "promotion": "requires-independent-numerical-and-endpoint-evidence",
        }

    @property
    def identity(self) -> str:
        return _hash(self.to_payload())


def _sensitivity(op: str) -> str:
    if op == "cast":
        return "cast"
    if op in REDUCTION_OPS:
        return "reduction"
    if op in SENSITIVE_OPS:
        return "sensitive"
    return "ordinary"


def _execution_bindings(
    program: Program,
) -> tuple[dict[str, PrecisionDirective], tuple[tuple[str, str], ...]]:
    """Validate lowered mixed-accumulation bindings and return current directives."""
    provenance = program.provenance
    execution = provenance.get("precision_execution")
    if execution is None:
        return {}, ()
    if (
        not isinstance(execution, dict)
        or execution.get("schema") != MIXED_ACCUMULATION_SCHEMA
    ):
        raise ValueError("unsupported precision execution schema")
    request = provenance.get("precision_request")
    request_identity = provenance.get("precision_request_identity")
    if (
        not isinstance(request, dict)
        or request.get("schema") != "generativeqc.tensor.precision-request.v1"
        or request_identity != _hash(request)
        or execution.get("precision_request_identity") != request_identity
    ):
        raise ValueError("precision execution is not bound to its validated request")
    directives = request.get("directives")
    values = execution.get("values")
    if not isinstance(directives, dict) or not isinstance(values, dict):
        raise TypeError("precision execution requires directive/value mappings")
    names = program.debug_names
    live = {names[node]: node for node in program.live_nodes}
    result: dict[str, PrecisionDirective] = {}
    scope = []
    for name, binding in sorted(values.items()):
        if (
            not isinstance(name, str)
            or name not in live
            or not isinstance(binding, dict)
        ):
            raise ValueError("precision execution references an unknown live value")
        if set(binding) != {
            "source_value",
            "compute_dtype",
            "accumulation_dtype",
            "qualification",
        }:
            raise ValueError("invalid precision execution binding")
        source = binding["source_value"]
        payload = directives.get(source)
        if not isinstance(source, str) or not isinstance(payload, dict):
            raise TypeError("precision execution source directive is missing")
        directive = PrecisionDirective(**payload)
        node = live[name]
        if (
            node.op not in MIXED_ACCUMULATION_OPS
            or node.spec.dtype != "float32"
            or directive.storage_dtype != "float32"
            or directive.compute_dtype != "float32"
            or directive.accumulation_dtype != "float64"
            or binding["compute_dtype"] != directive.compute_dtype
            or binding["accumulation_dtype"] != directive.accumulation_dtype
            or binding["qualification"] != directive.qualification
        ):
            raise ValueError("invalid mixed-accumulation execution binding")
        result[name] = directive
        scope.append((source, name))
    return result, tuple(scope)


def _request_scope(
    program: Program, source: str
) -> tuple[str | None, tuple[tuple[str, str], ...]]:
    """Bind external qualification labels to source/value scope, not just provenance."""
    provenance = program.provenance
    request = provenance.get("precision_request")
    recorded = provenance.get("precision_request_identity")
    if request is None:
        if recorded is not None:
            raise ValueError("precision request identity has no request")
        return None, ()
    if (
        not isinstance(request, dict)
        or request.get("schema") != "generativeqc.tensor.precision-request.v1"
    ):
        raise ValueError("unsupported precision request schema")
    if request.get("source_equation") != source or recorded != _hash(request):
        raise ValueError("precision request scope or identity mismatch")
    parent = request.get("parent_precision_schedule_identity")
    if parent is not None and (
        not isinstance(parent, str)
        or len(parent) != 64
        or any(c not in "0123456789abcdef" for c in parent)
    ):
        raise ValueError("invalid parent precision request identity")
    directives = request.get("directives")
    if not isinstance(directives, dict) or any(
        not isinstance(name, str) for name in directives
    ):
        raise ValueError("precision request requires named directives")
    qualifications = []
    for name, payload in sorted(directives.items()):
        if not isinstance(payload, dict):
            raise TypeError("precision request directive must be an object")
        directive = PrecisionDirective(**payload)
        if directive.qualification is not None:
            qualifications.append((name, directive.qualification))
    return recorded, tuple(qualifications)


def describe_precision(
    program: Program, *, strict_audit_dtype: str | None = None
) -> PrecisionSchedule:
    """Resolve dtype/sensitivity/cast facts without inventing a promotion policy."""
    if not isinstance(program, Program):
        raise TypeError("precision scheduling requires a TensorIR Program")
    if strict_audit_dtype is None:
        request = program.provenance.get("precision_request")
        strict_audit_dtype = (
            request.get("strict_audit_dtype", "float64")
            if isinstance(request, dict)
            else "float64"
        )
    _dtype(strict_audit_dtype, "strict audit dtype")
    names = program.debug_names
    execution, execution_scope = _execution_bindings(program)
    values = []
    casts = []
    for node in program.live_nodes:
        if node.spec.dtype not in DTYPES:
            continue
        sensitivity = _sensitivity(node.op)
        binding = execution.get(names[node])
        accumulation_dtype = (
            node.spec.dtype if binding is None else binding.accumulation_dtype
        )
        values.append(
            ValuePrecision(
                names[node],
                node.op,
                node.spec.dtype,
                node.spec.dtype,
                accumulation_dtype,
                sensitivity,
            )
        )
        if node.op == "cast":
            source = node.inputs[0].spec
            read_bytes = checked_size(
                source.size * source.itemsize, "cast source bytes"
            )
            write_bytes = checked_size(
                node.spec.size * node.spec.itemsize, "cast target bytes"
            )
            casts.append(
                CastBoundary(
                    names[node],
                    source.dtype,
                    node.spec.dtype,
                    node.spec.size,
                    read_bytes,
                    write_bytes,
                )
            )
    provenance = program.provenance
    source = provenance.get("precision_source_equation", program.logical_hash)
    if not isinstance(source, str):
        raise TypeError("precision_source_equation provenance must be a string")
    request_identity, scope = _request_scope(program, source)
    return PrecisionSchedule(
        source,
        program.logical_hash,
        tuple(values),
        tuple(casts),
        strict_audit_dtype,
        request_identity=request_identity,
        qualification_scope=scope,
        execution_scope=execution_scope,
        parent_schedule_identity=provenance.get("precision_parent_schedule_identity"),
    )


def derivative_precision_provenance(program: Program) -> dict[str, str]:
    """Retain a parent's precision/evidence identity without qualifying its AD.

    Strict programs without explicit precision provenance stay unchanged. A
    qualified primal or derived program carries a stable schedule fingerprint
    into generated AD and subsequent precision lowering. This is identity
    partitioning, not a claim that primal evidence qualifies a derivative.
    """
    provenance = program.provenance
    if any(
        provenance.get(key) is not None
        for key in (
            "precision_request",
            "precision_request_identity",
            "precision_parent_schedule_identity",
        )
    ):
        return {
            "precision_parent_schedule_identity": describe_precision(program).identity
        }
    return {}


def check_homogeneous_strict_precision(
    precision: typing.Any,
    *,
    allowed_dtypes: tuple[str, ...],
    obligations_message: str,
    dtype_message: str,
    math_mode_message: str | None = None,
    require_binary_inputs: bool = True,
) -> str | None:
    """Validate strict homogeneous lowering precision for native dense providers."""
    directive = precision.directive
    if precision.casts or precision.refinement or precision.audit:
        return obligations_message
    if directive.math_mode != STRICT_MATH_MODE:
        return math_mode_message or dtype_message
    storage = directive.storage_dtype
    inputs_ok = (
        precision.input_dtypes == (storage, storage)
        if require_binary_inputs
        else all(dtype == storage for dtype in precision.input_dtypes)
    )
    if (
        storage not in allowed_dtypes
        or directive.compute_dtype != storage
        or directive.accumulation_dtype != storage
        or precision.publication_dtype != storage
        or not inputs_ok
    ):
        return dtype_message
    return None
