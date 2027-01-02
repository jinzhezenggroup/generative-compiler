"""Layer 1 structured differentiable region ops (`region_call` / `region_out`).

Provides model-agnostic hierarchical TensorIR regions that encapsulate a
self-contained sub-``Program`` (such as a single-hop CSR message-passing block
or a checkpointed activation block) with deterministic JSON-only attributes,
content-addressed hashing, and exact ``inline_regions()`` flattening back to
flat TensorIR SSA.

Strictly Layer 1: imports only stdlib and ``generative_compiler.ir`` (zero
NumPy, AD, optimizer, or backend dependencies).
"""

from __future__ import annotations

import json
import threading
import typing
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from .ir import Node, infer_node_spec
from .program import Program
from .types import TensorSpec, spec_from_payload, spec_to_payload

__all__ = [
    "REGION_KINDS",
    "RegionKind",
    "RegionPolicy",
    "deserialize_region_body",
    "inline_regions",
    "region_body_program",
    "region_call",
    "region_call_multi",
    "region_out",
    "region_policy",
]

RegionKind = typing.Literal["csr_tile_fwd", "csr_tile_vjp", "checkpoint_tile"]
REGION_KINDS: frozenset[str] = frozenset(
    ("csr_tile_fwd", "csr_tile_vjp", "checkpoint_tile")
)

_FLOAT_DTYPES: frozenset[str] = frozenset(
    ("float32", "float64", "complex64", "complex128")
)

_BODY_CACHE_LOCK = threading.Lock()
_BODY_CACHE_MAXSIZE = 256
_BODY_CACHE: OrderedDict[str, Program] = OrderedDict()

_POLICY_CACHE_LOCK = threading.Lock()
_POLICY_CACHE_MAXSIZE = 256
_POLICY_CACHE: OrderedDict[str, RegionPolicy] = OrderedDict()


def _canonical_json(value: typing.Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class RegionPolicy:
    """Target-independent lowering & AD policy attached to a ``region_call``."""

    kind: RegionKind = "checkpoint_tile"
    edge_sym: str | None = None
    node_sym: str | None = None
    dst_idx_input: int | None = None
    src_idx_input: int | None = None
    save_node_stats: bool = True
    remat_edge_intermediates: bool = True

    def __post_init__(self) -> None:
        if self.kind not in REGION_KINDS:
            raise ValueError(
                f"unsupported RegionPolicy kind {self.kind!r}; expected one of {sorted(REGION_KINDS)}"
            )
        for field_name in ("edge_sym", "node_sym"):
            val = getattr(self, field_name)
            if val is not None and (not isinstance(val, str) or not val.isidentifier()):
                raise ValueError(
                    f"RegionPolicy.{field_name} must be None or a valid identifier, got {val!r}"
                )
        for field_name in ("dst_idx_input", "src_idx_input"):
            val = getattr(self, field_name)
            if val is not None and (type(val) is not int or val < 0):
                raise ValueError(
                    f"RegionPolicy.{field_name} must be None or a non-negative int, got {val!r}"
                )
        if type(self.save_node_stats) is not bool:
            raise TypeError("RegionPolicy.save_node_stats must be a bool")
        if type(self.remat_edge_intermediates) is not bool:
            raise TypeError("RegionPolicy.remat_edge_intermediates must be a bool")

    def to_payload(self) -> dict[str, typing.Any]:
        """Serialize policy fields to a deterministic JSON-compatible dict."""
        return {
            "kind": self.kind,
            "edge_sym": self.edge_sym,
            "node_sym": self.node_sym,
            "dst_idx_input": self.dst_idx_input,
            "src_idx_input": self.src_idx_input,
            "save_node_stats": self.save_node_stats,
            "remat_edge_intermediates": self.remat_edge_intermediates,
        }

    def to_json(self) -> str:
        """Serialize policy to canonical compact JSON."""
        return _canonical_json(self.to_payload())

    @classmethod
    def from_payload(cls, payload: Mapping[str, typing.Any]) -> RegionPolicy:
        """Reconstruct and validate a :class:`RegionPolicy` from a JSON dict."""
        expected_keys = {
            "kind",
            "edge_sym",
            "node_sym",
            "dst_idx_input",
            "src_idx_input",
            "save_node_stats",
            "remat_edge_intermediates",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected_keys:
            raise ValueError("invalid RegionPolicy payload fields")
        return cls(
            kind=payload["kind"],
            edge_sym=payload["edge_sym"],
            node_sym=payload["node_sym"],
            dst_idx_input=payload["dst_idx_input"],
            src_idx_input=payload["src_idx_input"],
            save_node_stats=payload["save_node_stats"],
            remat_edge_intermediates=payload["remat_edge_intermediates"],
        )

    @classmethod
    def from_json(cls, source: str) -> RegionPolicy:
        """Deserialize a :class:`RegionPolicy` from canonical JSON (cached)."""
        with _POLICY_CACHE_LOCK:
            cached = _POLICY_CACHE.get(source)
            if cached is not None:
                _POLICY_CACHE.move_to_end(source)
                return cached
        policy = cls.from_payload(json.loads(source))
        with _POLICY_CACHE_LOCK:
            _POLICY_CACHE[source] = policy
            _POLICY_CACHE.move_to_end(source)
            while len(_POLICY_CACHE) > _POLICY_CACHE_MAXSIZE:
                _POLICY_CACHE.popitem(last=False)
        return policy


def deserialize_region_body(body_json: str, body_hash: str | None = None) -> Program:
    """Deserialize a ``region_call`` body ``Program`` with hash-keyed memoization."""
    cache_key = body_hash if body_hash is not None else body_json
    with _BODY_CACHE_LOCK:
        cached = _BODY_CACHE.get(cache_key)
        if cached is not None:
            _BODY_CACHE.move_to_end(cache_key)
            return cached
    program = Program.loads(body_json)
    if body_hash is not None and program.logical_hash != body_hash:
        raise ValueError(
            f"region_call body_hash mismatch: expected {body_hash!r}, got {program.logical_hash!r}"
        )
    with _BODY_CACHE_LOCK:
        _BODY_CACHE[program.logical_hash] = program
        _BODY_CACHE.move_to_end(program.logical_hash)
        while len(_BODY_CACHE) > _BODY_CACHE_MAXSIZE:
            _BODY_CACHE.popitem(last=False)
    return program


def region_body_program(node: Node) -> Program:
    """Return the memoized body ``Program`` of a ``region_call`` (or ``region_out``)."""
    target = node.inputs[0] if node.op == "region_out" else node
    if target.op != "region_call":
        raise TypeError(
            f"region_body_program requires a region_call or region_out node, got {node.op!r}"
        )
    a = target.attrs
    return deserialize_region_body(a["body_json"], a["body_hash"])


def region_policy(node: Node) -> RegionPolicy:
    """Return the :class:`RegionPolicy` of a ``region_call`` (or ``region_out``)."""
    target = node.inputs[0] if node.op == "region_out" else node
    if target.op != "region_call":
        raise TypeError(
            f"region_policy requires a region_call or region_out node, got {node.op!r}"
        )
    return RegionPolicy.from_json(target.attrs["policy_json"])


def _resolve_body_input_names(
    body_program: Program,
    inputs: tuple[Node, ...],
    input_names: Sequence[str] | None,
) -> tuple[str, ...]:
    """Bind positional call operands to named ``input`` nodes in ``body_program``."""
    all_body_inputs: dict[str, Node] = {
        nd.attrs["name"]: nd for nd in body_program.nodes if nd.op == "input"
    }
    live_body_inputs: dict[str, Node] = {
        nd.attrs["name"]: nd for nd in body_program.live_nodes if nd.op == "input"
    }
    if input_names is not None:
        resolved = tuple(input_names)
        if len(resolved) != len(inputs):
            raise ValueError(
                f"region_call input_names length ({len(resolved)}) must match inputs ({len(inputs)})"
            )
        if len(set(resolved)) != len(resolved):
            raise ValueError("region_call input_names must be unique")
        missing = [nm for nm in live_body_inputs if nm not in set(resolved)]
        if missing:
            raise ValueError(
                f"region_call is missing bindings for live body inputs: {sorted(missing)}"
            )
        unknown = [nm for nm in resolved if nm not in all_body_inputs]
        if unknown:
            raise ValueError(
                f"region_call input_names reference unknown body inputs: {sorted(unknown)}"
            )
        return resolved

    # When input_names is omitted, prefer exact name matching if every operand
    # is an input node forming a bijection with live (or all) body inputs;
    # otherwise fall back to deterministic sorted body input names.
    if all(inp.op == "input" for inp in inputs):
        outer_names = tuple(inp.attrs["name"] for inp in inputs)
        if len(set(outer_names)) == len(outer_names) and (
            set(outer_names) == set(live_body_inputs)
            or set(outer_names) == set(all_body_inputs)
        ):
            return outer_names

    if len(inputs) == len(live_body_inputs):
        return tuple(sorted(live_body_inputs))
    if len(inputs) == len(all_body_inputs):
        return tuple(sorted(all_body_inputs))
    raise ValueError(
        f"region_call received {len(inputs)} inputs, but body_program has "
        f"{len(live_body_inputs)} live inputs ({sorted(live_body_inputs)}); "
        "pass explicit input_names to disambiguate"
    )


def _propagate_body_differentiability(
    body_program: Program,
    input_diff_by_name: Mapping[str, bool],
    output_names: Sequence[str],
) -> tuple[bool, ...]:
    """Propagate exact differentiability through ``body_program`` from outer inputs."""
    diff_map: dict[Node, bool] = {}
    for nd in body_program.nodes:
        is_float = nd.spec.dtype in _FLOAT_DTYPES
        if nd.op == "input":
            diff_map[nd] = is_float and bool(
                input_diff_by_name.get(nd.attrs["name"], nd.spec.differentiable)
            )
        elif not is_float or nd.op in (
            "constant",
            "stop_gradient",
            "floor",
            "round",
            "compare",
        ):
            diff_map[nd] = False
        elif nd.op == "where":
            diff_map[nd] = diff_map.get(nd.inputs[1], False) or diff_map.get(
                nd.inputs[2], False
            )
        elif nd.op == "region_call":
            flags = nd.attrs["output_differentiable"]
            diff_map[nd] = bool(flags[0]) and any(
                diff_map.get(ch, False) for ch in nd.inputs
            )
        elif nd.op == "region_out":
            parent = nd.inputs[0]
            out_idx = int(nd.attrs["output_index"])
            flags = parent.attrs["output_differentiable"]
            diff_map[nd] = bool(flags[out_idx]) and any(
                diff_map.get(ch, False) for ch in parent.inputs
            )
        else:
            diff_map[nd] = any(diff_map.get(ch, False) for ch in nd.inputs)
    return tuple(diff_map[body_program.outputs[nm]] for nm in output_names)


def region_out(
    parent: Node,
    output_index: int,
    *,
    output_spec: TensorSpec | None = None,
) -> Node:
    """Reference auxiliary output slot ``output_index`` (``>= 1``) of a ``region_call``."""
    if not isinstance(parent, Node) or parent.op != "region_call":
        raise TypeError("region_out requires a parent region_call Node")
    idx = int(output_index)
    n_out = int(parent.attrs["n_outputs"])
    if not (1 <= idx < n_out):
        raise ValueError(
            f"region_out output_index must satisfy 1 <= output_index < {n_out}, got {idx}"
        )
    if output_spec is None:
        raw_spec = spec_from_payload(json.loads(parent.attrs["output_specs_json"][idx]))
    else:
        raw_spec = output_spec
    attrs: dict[str, typing.Any] = {"output_index": idx}
    declared = replace(raw_spec, role="intermediate", differentiable=False)
    spec = infer_node_spec("region_out", (parent,), attrs, declared)
    return Node("region_out", (parent,), spec, tuple(attrs.items()))


def region_call_multi(
    body_program: Program,
    inputs: Sequence[Node],
    *,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    policy: RegionPolicy | None = None,
    name: str | None = None,
    saved_stat_indices: Sequence[int] | None = None,
) -> tuple[Node, ...]:
    """Emit a multi-output ``region_call`` (slot 0) plus ``region_out`` nodes (slots ``1..k-1``).

    The body ``Program`` and :class:`RegionPolicy` are stored as canonical JSON
    strings in immutable node attributes so :func:`hash_node` and
    :meth:`Program.dumps` / :meth:`Program.loads` remain 100% deterministic.
    """
    if not isinstance(body_program, Program):
        raise TypeError("region_call requires a TensorIR Program body")
    in_nodes = tuple(inputs)
    if any(not isinstance(n, Node) for n in in_nodes):
        raise TypeError("region_call inputs must be TensorIR Node instances")

    resolved_policy = RegionPolicy() if policy is None else policy
    if not isinstance(resolved_policy, RegionPolicy):
        raise TypeError("region_call policy must be a RegionPolicy or None")
    if (
        resolved_policy.dst_idx_input is not None
        and resolved_policy.dst_idx_input >= len(in_nodes)
    ):
        raise ValueError(
            f"RegionPolicy.dst_idx_input={resolved_policy.dst_idx_input} out of range for {len(in_nodes)} inputs"
        )
    if (
        resolved_policy.src_idx_input is not None
        and resolved_policy.src_idx_input >= len(in_nodes)
    ):
        raise ValueError(
            f"RegionPolicy.src_idx_input={resolved_policy.src_idx_input} out of range for {len(in_nodes)} inputs"
        )

    resolved_in_names = _resolve_body_input_names(body_program, in_nodes, input_names)
    body_input_map = {
        nd.attrs["name"]: nd for nd in body_program.nodes if nd.op == "input"
    }
    for nm, outer_nd in zip(resolved_in_names, in_nodes, strict=True):
        body_in = body_input_map[nm]
        if outer_nd.spec.dtype != body_in.spec.dtype:
            raise ValueError(
                f"region_call input {nm!r} dtype mismatch: outer {outer_nd.spec.dtype!r} vs body {body_in.spec.dtype!r}"
            )
        if outer_nd.spec.shape != body_in.spec.shape:
            raise ValueError(
                f"region_call input {nm!r} shape mismatch: outer {outer_nd.spec.shape} vs body {body_in.spec.shape}"
            )

    if output_names is None:
        resolved_out_names = tuple(body_program.outputs.keys())
    else:
        resolved_out_names = tuple(output_names)
        if not resolved_out_names:
            raise ValueError("region_call requires at least one output name")
        if len(set(resolved_out_names)) != len(resolved_out_names):
            raise ValueError("region_call output_names must be unique")
        missing_out = [
            nm for nm in resolved_out_names if nm not in body_program.outputs
        ]
        if missing_out:
            raise ValueError(
                f"region_call output_names not found in body_program: {missing_out}"
            )

    out_specs = tuple(body_program.outputs[nm].spec for nm in resolved_out_names)
    out_dtypes = tuple(sp.dtype for sp in out_specs)
    out_specs_json = tuple(_canonical_json(spec_to_payload(sp)) for sp in out_specs)

    input_diff_by_name = {
        nm: outer_nd.spec.differentiable
        for nm, outer_nd in zip(resolved_in_names, in_nodes, strict=True)
    }
    out_diff = _propagate_body_differentiability(
        body_program, input_diff_by_name, resolved_out_names
    )

    body_json = _canonical_json(body_program.to_payload())
    body_hash = body_program.logical_hash
    # Populate the body cache immediately so subsequent lookups avoid re-parsing.
    with _BODY_CACHE_LOCK:
        _BODY_CACHE[body_hash] = body_program
        _BODY_CACHE.move_to_end(body_hash)
        while len(_BODY_CACHE) > _BODY_CACHE_MAXSIZE:
            _BODY_CACHE.popitem(last=False)

    attrs: dict[str, typing.Any] = {
        "body_json": body_json,
        "body_hash": body_hash,
        "input_names": resolved_in_names,
        "output_names": resolved_out_names,
        "n_outputs": len(resolved_out_names),
        "output_dtypes": out_dtypes,
        "output_specs_json": out_specs_json,
        "output_differentiable": out_diff,
        "policy_json": resolved_policy.to_json(),
    }
    if name is not None:
        if not isinstance(name, str) or not name:
            raise ValueError("region_call name must be a non-empty string")
        attrs["name"] = name
    if saved_stat_indices is not None:
        stat_idxs = tuple(int(i) for i in saved_stat_indices)
        if any(not (0 <= i < len(resolved_out_names)) for i in stat_idxs) or len(
            set(stat_idxs)
        ) != len(stat_idxs):
            raise ValueError(
                f"invalid saved_stat_indices {stat_idxs!r} for n_outputs={len(resolved_out_names)}"
            )
        attrs["saved_stat_indices"] = stat_idxs

    decl0 = replace(out_specs[0], role="intermediate", differentiable=False)
    spec0 = infer_node_spec("region_call", in_nodes, attrs, decl0)
    primary = Node("region_call", in_nodes, spec0, tuple(attrs.items()))

    outputs: list[Node] = [primary]
    for j in range(1, len(resolved_out_names)):
        outputs.append(region_out(primary, j, output_spec=out_specs[j]))
    return tuple(outputs)


def region_call(
    body_program: Program,
    inputs: Sequence[Node],
    *,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    policy: RegionPolicy | None = None,
    name: str | None = None,
    saved_stat_indices: Sequence[int] | None = None,
) -> Node:
    """Emit a ``region_call`` node and return its primary output (slot 0)."""
    return region_call_multi(
        body_program,
        inputs,
        input_names=input_names,
        output_names=output_names,
        policy=policy,
        name=name,
        saved_stat_indices=saved_stat_indices,
    )[0]


def _splice_region_body(
    body_program: Program,
    input_bindings: Mapping[str, Node],
    output_names: tuple[str, ...],
) -> tuple[Node, ...]:
    """Recursively splice ``body_program`` into flat TensorIR SSA using ``input_bindings``."""
    benv: dict[Node, Node] = {}
    nested_outs: dict[Node, tuple[Node, ...]] = {}

    for bnode in body_program.live_nodes:
        if bnode.op == "input":
            benv[bnode] = input_bindings[bnode.attrs["name"]]
        elif bnode.op == "constant":
            benv[bnode] = bnode
        elif bnode.op == "region_call":
            sub_inputs = tuple(benv[ch] for ch in bnode.inputs)
            sub_body = region_body_program(bnode)
            sub_bindings = {
                nm: inp
                for nm, inp in zip(bnode.attrs["input_names"], sub_inputs, strict=True)
            }
            spliced = _splice_region_body(
                sub_body, sub_bindings, tuple(bnode.attrs["output_names"])
            )
            nested_outs[bnode] = spliced
            benv[bnode] = spliced[0]
        elif bnode.op == "region_out":
            parent = bnode.inputs[0]
            benv[bnode] = nested_outs[parent][int(bnode.attrs["output_index"])]
        else:
            new_inputs = tuple(benv[ch] for ch in bnode.inputs)
            inferred = infer_node_spec(bnode.op, new_inputs, bnode.attrs, bnode.spec)
            if new_inputs == bnode.inputs and inferred == bnode.spec:
                benv[bnode] = bnode
            else:
                benv[bnode] = Node(bnode.op, new_inputs, inferred, bnode.attributes)

    return tuple(benv[body_program.outputs[nm]] for nm in output_names)


def inline_regions(program: Program) -> Program:
    """Recursively inline all ``region_call`` / ``region_out`` nodes into flat TensorIR SSA.

    Returns ``program`` unchanged if it contains no ``region_call`` nodes.
    """
    if not isinstance(program, Program):
        raise TypeError("inline_regions requires a TensorIR Program")
    if not any(nd.op == "region_call" for nd in program.live_nodes):
        return program

    env: dict[Node, Node] = {}
    region_outs: dict[Node, tuple[Node, ...]] = {}

    for node in program.live_nodes:
        if node.op in ("input", "constant"):
            env[node] = node
        elif node.op == "region_call":
            inlined_inputs = tuple(env[ch] for ch in node.inputs)
            body_prog = region_body_program(node)
            bindings = {
                nm: inp
                for nm, inp in zip(
                    node.attrs["input_names"], inlined_inputs, strict=True
                )
            }
            spliced = _splice_region_body(
                body_prog, bindings, tuple(node.attrs["output_names"])
            )
            region_outs[node] = spliced
            env[node] = spliced[0]
        elif node.op == "region_out":
            parent = node.inputs[0]
            env[node] = region_outs[parent][int(node.attrs["output_index"])]
        else:
            new_inputs = tuple(env[ch] for ch in node.inputs)
            inferred = infer_node_spec(node.op, new_inputs, node.attrs, node.spec)
            if new_inputs == node.inputs and inferred == node.spec:
                env[node] = node
            else:
                env[node] = Node(node.op, new_inputs, inferred, node.attributes)

    return Program(
        {name: env[out] for name, out in program.outputs.items()},
        provenance=program.provenance,
    )
