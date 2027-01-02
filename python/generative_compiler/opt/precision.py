"""Resolved precision schedules and explicit cast-cost provenance.

This module describes precision semantics already present in a TensorIR
program. It never silently rewrites an equation or promotes a low-precision
candidate. Method controllers may generate explicit cast DAGs and use this
schedule as the stable compiler/audit identity consumed by the existing
planner, tuner, cache, and evidence pipeline.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from generative_compiler.common.precision import (
    DTYPES,
    STRICT_MATH_MODE,
    CastBoundary,
    ExecutionPrecisionSchedule,
    PrecisionDirective,
)

from ..ir._precision_info import (
    AUTO_FP32_OPS,
    MIXED_ACCUMULATION_OPS,
    MIXED_ACCUMULATION_SCHEMA,
    REDUCTION_OPS,
    SENSITIVE_OPS,
    PrecisionSchedule,
    ValuePrecision,
    _dtype,
    _execution_bindings,
    _request_scope,  # noqa: F401
    _sensitivity,
    check_homogeneous_strict_precision,
    derivative_precision_provenance,
    describe_precision,
)
from ..ir.ir import Node, cast
from ..ir.program import Program, _hash

__all__ = [
    "AUTO_FP32_OPS",
    "MIXED_ACCUMULATION_OPS",
    "MIXED_ACCUMULATION_SCHEMA",
    "REDUCTION_OPS",
    "SENSITIVE_OPS",
    "CastBoundary",
    "ExecutionPrecisionSchedule",
    "PrecisionDirective",
    "PrecisionSchedule",
    "ValuePrecision",
    "check_homogeneous_strict_precision",
    "conservative_precision_variants",
    "derivative_precision_provenance",
    "describe_precision",
    "lower_precision",
    "precision_execution_contracts",
    "remap_precision_execution",
    "validate_dynamic_precision_schedule",
]


def precision_execution_contracts(
    program: Program,
) -> dict[Node, tuple[str, str, str, str]]:
    """Return rewrite-equivalence keys for explicit execution precision.

    Mathematical node identity intentionally excludes execution precision. Optimizer
    CSE therefore needs this separate key whenever a qualified accumulation contract
    is attached through provenance. Qualification labels do not change arithmetic and
    are deliberately excluded so equivalent qualified programs may still CSE.
    """
    execution, _ = _execution_bindings(program)
    if not execution:
        return {}
    names = program.debug_names
    result = {}
    for node in program.live_nodes:
        directive = execution.get(names[node])
        if directive is None:
            continue
        result[node] = (
            node.spec.dtype,
            directive.compute_dtype,
            directive.accumulation_dtype,
            directive.math_mode,
        )
    return result


def remap_precision_execution(
    program: Program,
    replacements: Mapping[Node, Node],
    outputs: Mapping[str, Node],
    definitions: tuple[Node, ...],
    *,
    allow_pruned: bool = False,
) -> dict:
    """Transport validated mixed-accumulation bindings through a rewrite.

    Precision execution is keyed by content-addressed debug names while optimizer
    rewrites may change those names without changing the requested arithmetic.
    Equivalent qualified nodes may merge, but incompatible contracts must never do so.
    """
    provenance = program.provenance
    execution = provenance.get("precision_execution")
    if execution is None:
        return provenance

    _execution_bindings(program)
    old_names = program.debug_names
    values = execution["values"]

    base = dict(provenance)
    base.pop("precision_execution", None)
    interim = Program(outputs, definitions, provenance=base)
    new_names = interim.debug_names
    remapped: dict[str, dict] = {}
    contracts: dict[str, tuple[str, str, str]] = {}

    for node in program.live_nodes:
        row = values.get(old_names[node])
        if row is None:
            continue
        target = replacements.get(node)
        # Only explicit output projection may intentionally discard bindings.
        # Ordinary rewrites must still account for every formerly live value.
        if target is None and allow_pruned:
            continue
        if target is None or target not in new_names:
            raise ValueError("optimizer dropped a precision-bound live value")
        new_name = new_names[target]
        contract = (
            target.spec.dtype,
            row["compute_dtype"],
            row["accumulation_dtype"],
        )
        previous_contract = contracts.get(new_name)
        if previous_contract is not None and previous_contract != contract:
            raise ValueError(
                "optimizer merged incompatible precision execution contracts"
            )
        contracts[new_name] = contract

        candidate = dict(row)
        previous = remapped.get(new_name)
        if previous is None or (
            candidate["source_value"],
            candidate.get("qualification") or "",
        ) < (previous["source_value"], previous.get("qualification") or ""):
            remapped[new_name] = candidate

    if remapped:
        base["precision_execution"] = {
            "schema": MIXED_ACCUMULATION_SCHEMA,
            "precision_request_identity": execution["precision_request_identity"],
            "values": remapped,
        }
    return base


def lower_precision(
    program: Program,
    directives: Mapping[str, PrecisionDirective],
    *,
    strict_audit_dtype: str = "float64",
) -> Program:
    """Lower explicit per-value precision requests into a typed cast DAG.

    External input/output dtypes remain unchanged. Qualified FP32 reductions
    may accumulate in FP64; every other distinct compute/accumulation contract
    fails closed rather than being silently approximated. Sensitive/reduction
    FP32 requests require an external qualification id.
    """
    if not isinstance(program, Program):
        raise TypeError("precision lowering requires a TensorIR Program")
    if not isinstance(directives, Mapping):
        raise TypeError("precision directives must be a mapping")
    _dtype(strict_audit_dtype, "strict audit dtype")
    names = program.debug_names
    live = {names[node]: node for node in program.live_nodes}
    inherited, _ = _execution_bindings(program)
    normalized: dict[str, PrecisionDirective] = dict(inherited)
    for name, directive in directives.items():
        if not isinstance(name, str) or name not in live:
            raise ValueError(f"unknown live precision value: {name!r}")
        if not isinstance(directive, PrecisionDirective):
            raise TypeError("precision directive values must be PrecisionDirective")
        node = live[name]
        if node.spec.dtype not in DTYPES:
            raise ValueError("precision directives cannot target non-floating values")
        if node.op in ("input", "constant", "cast"):
            raise ValueError("precision directives target computed non-cast values")
        if directive.compute_dtype != directive.accumulation_dtype and (
            node.op not in MIXED_ACCUMULATION_OPS
            or directive.storage_dtype != "float32"
            or directive.compute_dtype != "float32"
            or directive.accumulation_dtype != "float64"
        ):
            raise ValueError(
                "separate compute/accumulation dtype lowering supports only "
                "qualified FP32 storage/compute with FP64 accumulation on reductions"
            )
        sensitivity = _sensitivity(node.op)
        if (
            sensitivity in ("reduction", "sensitive")
            and any(
                dtype != "float64"
                for dtype in (
                    directive.storage_dtype,
                    directive.compute_dtype,
                    directive.accumulation_dtype,
                )
            )
            and directive.qualification is None
        ):
            raise ValueError(
                "sensitive/reduction FP32 lowering requires a qualification id"
            )
        normalized[name] = directive

    mapping: dict[Node, Node] = {}
    computed: dict[Node, Node] = {}
    cast_cache: dict[tuple[Node, str], Node] = {}

    def ensure_dtype(node: Node, dtype: str) -> Node:
        if node.spec.dtype == dtype:
            return node
        key = (node, dtype)
        converted = cast_cache.get(key)
        if converted is None:
            converted = cast(node, dtype)
            cast_cache[key] = converted
        return converted

    for node in program.nodes:
        if node.op in ("input", "constant"):
            mapping[node] = node
            continue
        if node.op == "cast":
            mapping[node] = cast(mapping[node.inputs[0]], node.attrs["dtype"])
            continue
        if node.spec.dtype not in DTYPES:
            mapping[node] = Node(
                node.op,
                tuple(
                    ensure_dtype(mapping[child], child.spec.dtype)
                    for child in node.inputs
                ),
                node.spec,
                node.attributes,
            )
            continue
        directive = normalized.get(names[node])
        compute_dtype = (
            node.spec.dtype if directive is None else directive.compute_dtype
        )
        storage_dtype = (
            node.spec.dtype if directive is None else directive.storage_dtype
        )
        if node.op in (
            "runtime_indexed_select",
            "runtime_cartesian_select",
            "runtime_cartesian_scatter_add",
        ):
            inputs = (
                ensure_dtype(mapping[node.inputs[0]], compute_dtype),
                *(mapping[child] for child in node.inputs[1:]),
            )
        elif node.op == "where":
            # Selection's result is real, but its predicate is typed Boolean data.
            inputs = (
                mapping[node.inputs[0]],
                *(
                    ensure_dtype(mapping[child], compute_dtype)
                    for child in node.inputs[1:]
                ),
            )
        else:
            inputs = tuple(
                ensure_dtype(mapping[child], compute_dtype) for child in node.inputs
            )
        declared = replace(
            node.spec,
            dtype=compute_dtype,
            role="intermediate",
        )
        rebuilt = Node(node.op, inputs, declared, node.attributes)
        computed[node] = rebuilt
        mapping[node] = ensure_dtype(rebuilt, storage_dtype)

    outputs = {
        name: ensure_dtype(mapping[node], node.spec.dtype)
        for name, node in program.outputs.items()
    }
    source_equation = program.provenance.get(
        "precision_source_equation", program.logical_hash
    )
    request = {
        "schema": "generativeqc.tensor.precision-request.v1",
        "parent_precision_schedule_identity": describe_precision(program).identity,
        "source_equation": source_equation,
        "strict_audit_dtype": strict_audit_dtype,
        "math_mode": STRICT_MATH_MODE,
        "directives": {
            name: directive.to_payload()
            for name, directive in sorted(normalized.items())
        },
    }
    request_identity = _hash(request)
    definitions = tuple(mapping[node] for node in program.definitions)
    provenance = {
        **program.provenance,
        "precision_source_equation": source_equation,
        "precision_request": request,
        "precision_request_identity": request_identity,
    }
    provenance.pop("precision_execution", None)
    interim = Program(outputs, definitions, provenance=provenance)
    lowered_names = interim.debug_names
    execution_values = {}
    for source_name, directive in sorted(normalized.items()):
        if directive.compute_dtype == directive.accumulation_dtype:
            continue
        source_node = live[source_name]
        lowered_node = computed[source_node]
        execution_values[lowered_names[lowered_node]] = {
            "source_value": source_name,
            "compute_dtype": directive.compute_dtype,
            "accumulation_dtype": directive.accumulation_dtype,
            "qualification": directive.qualification,
        }
    if execution_values:
        provenance["precision_execution"] = {
            "schema": MIXED_ACCUMULATION_SCHEMA,
            "precision_request_identity": request_identity,
            "values": execution_values,
        }
    return Program(outputs, definitions, provenance=provenance)


def conservative_precision_variants(program: Program) -> tuple[Program, ...]:
    """Return strict plus one opt-in FP32 ordinary-subgraph candidate.

    Reductions/contractions, quotient-like operations, transcendental
    operations, inputs, constants, and existing casts retain their source
    precision. This only generates a benchmark candidate; promotion still
    belongs to the existing endpoint/numerical evidence gate.
    """
    if not isinstance(program, Program):
        raise TypeError("precision variants require a TensorIR Program")
    names = program.debug_names
    directives = {
        names[node]: PrecisionDirective("float32", "float32", "float32")
        for node in program.live_nodes
        if node.spec.dtype == "float64" and node.op in AUTO_FP32_OPS
    }
    if not directives:
        return (program,)
    lowered = lower_precision(program, directives)
    if lowered.logical_hash == program.logical_hash:
        return (program,)
    return (program, lowered)


def _is_sha256_hex(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def validate_dynamic_precision_schedule(program: Program) -> PrecisionSchedule:
    """Resolve and enforce fail-closed precision contracts for dynamic lowering.

    Uniform FP64 programs return their resolved ``PrecisionSchedule`` directly.
    Any dynamic program carrying reduced-precision (``float32``) storage must
    originate from ``tensor.precision.lower_precision`` with an intact request
    identity, ``strict_audit_dtype == "float64"``, controller-owned audit,
    explicit qualification for every live reduced-precision computation, and
    (when inputs are externally narrowed at a native staging boundary) a
    distinct 64-hex ``fp64_source_equation`` paired with a matching
    ``native_precision_boundary`` qualification.
    """
    dtypes = {node.spec.dtype for node in program.live_nodes} - {"int64"}
    if len(dtypes) != 1 or not dtypes <= {"float32", "float64"}:
        raise ValueError("native dynamic schedules require uniform floating storage")
    schedule = describe_precision(program)
    if dtypes == {"float64"}:
        return schedule
    if schedule.request_identity is None:
        raise ValueError(
            "native FP32 schedules require a lowered tensor.precision request identity"
        )
    if schedule.strict_audit_dtype != "float64":
        raise ValueError(
            "native FP32 schedules must retain float64 strict audit ownership"
        )
    if schedule.audit_owner != "method-controller":
        raise ValueError(
            "native FP32 schedules must retain method-controller audit ownership"
        )
    qualified_values = dict(schedule.qualification_scope)
    names = program.debug_names
    unqualified = [
        names[node]
        for node in program.live_nodes
        if node.spec.dtype == "float32"
        and node.op not in ("input", "constant", "cast")
        and not qualified_values.get(names[node])
    ]
    if unqualified:
        raise ValueError(
            "native FP32 schedules require explicit precision qualification for every "
            f"computed value (missing: {', '.join(unqualified[:4])})"
        )
    if any(
        node.op == "input" and node.spec.dtype == "float32"
        for node in program.live_nodes
    ):
        fp64_source = program.provenance.get("fp64_source_equation")
        if not _is_sha256_hex(fp64_source) or fp64_source == program.logical_hash:
            raise ValueError(
                "externally narrowed native FP32 schedules require a distinct "
                "fp64_source_equation provenance hash"
            )
        boundary = program.provenance.get("native_precision_boundary")
        if not isinstance(boundary, str) or not boundary:
            raise ValueError(
                "externally narrowed native FP32 schedules require a "
                "native_precision_boundary provenance label"
            )
        qualifications = {
            qualification for _, qualification in schedule.qualification_scope
        }
        if qualifications != {boundary}:
            raise ValueError(
                "native_precision_boundary must match every precision qualification "
                "in the lowered schedule"
            )
    return schedule
