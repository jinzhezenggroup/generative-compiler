"""Planning, symbolic shape specs, GEMM packing, and shared helpers for runtime AOT.

Internal planning layer backing :mod:`generative_compiler.tensor.runtime_aot`,
:mod:`generative_compiler.tensor.runtime_aot_cpu`, and
:mod:`generative_compiler.tensor.runtime_aot_cuda`.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from string import ascii_letters
from typing import TYPE_CHECKING

from .cuda_gemm import GemmContract, gemm_contract
from .fusion import (
    ElementwiseFusionPlan,
    FusedElementwiseGroup,
    plan_elementwise_fusion,
)
from .gemm_lowering import match_direct_gemm
from .ir import Node, _infer, einsum, transpose
from .native_arena import SymbolicArenaPlan, plan_symbolic_arena
from .optimize import prepare_for_backend, rewrite
from .precision import precision_execution_contracts, remap_precision_execution
from .program import Program, hash_node
from .rational_power import emit_rational_power_statements
from .transpose_lowering import coalesce_symbolic_transpose
from .types import spec_to_payload

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from .types import Index, TensorSpec


_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z_0-9]*$")


def _check_ident(name: str, label: str) -> str:
    if not isinstance(name, str) or _IDENT_RE.fullmatch(name) is None:
        raise ValueError(f"{label} must be a valid C++ identifier, got {name!r}")
    return name


def _fraction_hex(pair: tuple[int, int]) -> str:
    value = float(Fraction(*pair))
    if not math.isfinite(value):
        raise ValueError(f"non-finite rational literal: {pair}")
    return value.hex()


@dataclass(frozen=True)
class SpacePartition:
    """Symbolic partition of a representative TensorIR IndexSpace.

    ``boundaries`` maps representative integer coordinates (including ``0``
    and the full representative size) to C++ ``std::size_t`` offset expressions
    (for example ``{0: "0", 2: "occ", 5: "obs", 9: "ri"}``).
    ``extents`` maps representative ``(start, stop)`` slice bounds to C++
    ``std::size_t`` extent expressions (for example ``{(0, 2): "occ",
    (2, 5): "vir", (0, 5): "obs", (5, 9): "cabs", (0, 9): "ri"}``).
    """

    boundaries: Mapping[int, str]
    extents: Mapping[tuple[int, int], str]

    def resolve_extent(self, start: int, stop: int) -> str:
        key = (start, stop)
        if key in self.extents:
            return self.extents[key]
        if start == stop:
            return "0"
        if start in self.boundaries and stop in self.boundaries:
            lo, hi = self.boundaries[start], self.boundaries[stop]
            return hi if lo == "0" else f"(({hi}) - ({lo}))"
        raise ValueError(f"unmapped symbolic slice bounds ({start}, {stop})")

    def resolve_offset(self, start: int) -> str:
        if start in self.boundaries:
            return self.boundaries[start]
        raise ValueError(f"unmapped symbolic slice start offset {start}")


def _emit_runtime_check_stmts(
    checks: Iterable[tuple[str, str]], *, indent: str = "  "
) -> list[str]:
    """Emit C++ ``std::invalid_argument`` guards for declarative dimension checks."""
    stmts: list[str] = []
    for cond, msg in checks:
        encoded = json.dumps(msg, ensure_ascii=True)
        stmts.append(f"{indent}if (!({cond})) throw std::invalid_argument({encoded});")
    return stmts


@dataclass(frozen=True)
class RuntimeShapeSpec:
    """Symbolic runtime-dimension contract for one AOT program family.

    ``dimensions`` are the explicit ``std::size_t`` parameters passed to every
    generated function. ``derived`` are ``(name, cpp_expr)`` pairs computed
    once on the host (e.g. ``obs = checked_add(occ, vir)``). ``runtime_checks``
    are ``(cpp_bool_expr, error_message)`` preconditions validated before any
    derived extent computation, arena query, or buffer access.
    """

    dimensions: tuple[str, ...]
    dimension_for_index: Callable[[Index], str]
    derived: tuple[tuple[str, str], ...] = ()
    offset_for_slice: Callable[[Index, int, int], str] | None = None
    runtime_checks: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.dimensions or len(set(self.dimensions)) != len(self.dimensions):
            raise ValueError("dimensions must be a non-empty tuple of unique names")
        for dim in self.dimensions:
            _check_ident(dim, "dimension name")
        seen = set(self.dimensions)
        for name, _ in self.derived:
            _check_ident(name, "derived dimension name")
            if name in seen:
                raise ValueError(f"duplicate derived dimension name {name!r}")
            seen.add(name)

    @property
    def all_dim_names(self) -> tuple[str, ...]:
        return (*self.dimensions, *(name for name, _ in self.derived))

    def dim_params(self) -> str:
        return ", ".join(f"std::size_t {d}" for d in self.dimensions)

    def all_dim_params(self) -> str:
        return ", ".join(f"std::size_t {d}" for d in self.all_dim_names)

    def all_dim_args(self) -> str:
        return ", ".join(self.all_dim_names)

    def runtime_check_stmts(self) -> list[str]:
        return _emit_runtime_check_stmts(self.runtime_checks)

    def derived_decls(self) -> list[str]:
        return [
            f"  [[maybe_unused]] const std::size_t {name} = {expr};"
            for name, expr in self.derived
        ]

    @classmethod
    def from_spaces(
        cls,
        dimensions: tuple[str, ...],
        *,
        derived: tuple[tuple[str, str], ...] = (),
        simple_spaces: Mapping[str, str] | None = None,
        partitions: Mapping[str, SpacePartition] | None = None,
        kind_fallback: Mapping[str, str] | None = None,
        runtime_checks: tuple[tuple[str, str], ...] = (),
    ) -> RuntimeShapeSpec:
        """Construct a declarative shape mapping from named spaces and partitions."""
        simple = dict(simple_spaces or {})
        parts = dict(partitions or {})
        kinds = dict(kind_fallback or {})

        def dim_of(index: Index) -> str:
            if index.selection is not None:
                raise ValueError(
                    f"selected axis {index} is not supported by symbolic runtime-shape mapping"
                )
            space_name = index.space.name
            if space_name in parts:
                stop = index.space.size if index.stop is None else index.stop
                return parts[space_name].resolve_extent(index.start, stop)
            if space_name in simple:
                if index.start != 0 or index.stop != index.space.size:
                    raise ValueError(
                        f"unexpected partial slice {index} on simple space {space_name!r}"
                    )
                return simple[space_name]
            if index.space.kind in kinds:
                if index.start != 0 or index.stop != index.space.size:
                    raise ValueError(
                        f"unexpected partial slice {index} on kind {index.space.kind!r}"
                    )
                return kinds[index.space.kind]
            raise ValueError(
                f"no symbolic runtime dimension registered for index {index}"
            )

        def offset_of(parent: Index, start: int, stop: int) -> str:
            del stop
            if parent.selection is not None:
                raise ValueError(
                    f"selected parent axis {parent} is not supported by symbolic slice offset"
                )
            space_name = parent.space.name
            if space_name in parts:
                part = parts[space_name]
                absolute = part.resolve_offset(parent.start + start)
                base = part.resolve_offset(parent.start)
                return absolute if base == "0" else f"(({absolute}) - ({base}))"
            if start == 0:
                return "0"
            raise ValueError(
                f"no symbolic slice offset registered for {parent} start={start}"
            )

        return cls(
            dimensions=dimensions,
            derived=derived,
            dimension_for_index=dim_of,
            offset_for_slice=offset_of,
            runtime_checks=runtime_checks,
        )


def _matrix_operand(
    value: Node,
    labels: tuple[int, ...],
    batch: tuple[int, ...],
    rows: tuple[int, ...],
    columns: tuple[int, ...],
) -> tuple[Node, tuple[int, ...]]:
    """Fold existing transposes into labels before deciding whether to pack."""
    while value.op == "transpose":
        axes = value.attrs["axes"]
        labels = tuple(labels[axes.index(axis)] for axis in range(len(axes)))
        value = value.inputs[0]
    order = batch + rows + columns
    if labels in (order, batch + columns + rows):
        return value, labels
    axes = tuple(labels.index(label) for label in order)
    return transpose(value, axes), order


def pack_gemm_contractions(program: Program, *, allow_batch: bool = True) -> Program:
    """Rewrite binary einsums into transpose-aware GEMM/batched-GEMM layouts.

    Preserves exact contraction semantics and reduction order; only inserts
    minimal transposes when an operand or output is not already grouped as
    ``(batch, M, K)`` / ``(batch, K, M)`` etc. Non-GEMM einsums (traces,
    inner products, diagonals, multi-operand contractions) stay unchanged.
    """
    mapped: dict[Node, Node] = {}
    for node in program.dependency_order:
        inputs = tuple(mapped[x] for x in node.inputs)
        current = (
            node
            if inputs == node.inputs
            else Node(
                node.op,
                inputs,
                _infer(node.op, inputs, node.attrs, node.spec),
                node.attributes,
            )
        )
        contract = gemm_contract(current)
        if (
            contract is None
            or (contract.batch_labels and not allow_batch)
            or not (contract.m_labels or contract.n_labels)
            or not contract.k_labels
        ):
            mapped[node] = current
            continue
        # Fast path: if operands and output already form a direct or swapped
        # permuted-group GEMM and neither operand is a foldable transpose,
        # keep the contraction with zero extra transposes.
        direct = (
            match_direct_gemm(contract, ignore_singletons=False, allow_swap=True)
            if all(inp.op != "transpose" for inp in current.inputs)
            else None
        )
        if direct is not None:
            if not direct.swapped:
                mapped[node] = current
                continue
            used = sorted(
                {*contract.a_labels, *contract.b_labels, *contract.output_labels}
            )
            if len(used) <= len(ascii_letters):
                letters = {label: ascii_letters[i] for i, label in enumerate(used)}
                eq = (
                    f"{''.join(letters[i] for i in contract.b_labels)},"
                    f"{''.join(letters[i] for i in contract.a_labels)}"
                    f"->{''.join(letters[i] for i in contract.output_labels)}"
                )
                mapped[node] = einsum(
                    eq,
                    current.inputs[1],
                    current.inputs[0],
                    coefficient=Fraction(*current.attrs["coefficient"]),
                )
                continue
        # When the target output order is (batch, n, m) rather than
        # (batch, m, n), swap the two operands so the GEMM writes directly into
        # (batch, n, m) with zero post-GEMM output transpose.  Because scalar
        # multiplication is commutative and k_labels order is preserved, this
        # rewrite is bit-exact.
        swap_operands = (
            bool(contract.m_labels)
            and bool(contract.n_labels)
            and contract.output_labels
            == contract.batch_labels + contract.n_labels + contract.m_labels
        )
        if swap_operands:
            left, a_labels = _matrix_operand(
                current.inputs[1],
                contract.b_labels,
                contract.batch_labels,
                contract.n_labels,
                contract.k_labels,
            )
            right, b_labels = _matrix_operand(
                current.inputs[0],
                contract.a_labels,
                contract.batch_labels,
                contract.k_labels,
                contract.m_labels,
            )
            out_order = contract.output_labels
        else:
            left, a_labels = _matrix_operand(
                current.inputs[0],
                contract.a_labels,
                contract.batch_labels,
                contract.m_labels,
                contract.k_labels,
            )
            right, b_labels = _matrix_operand(
                current.inputs[1],
                contract.b_labels,
                contract.batch_labels,
                contract.k_labels,
                contract.n_labels,
            )
            out_order = contract.c_order
        used = sorted({*a_labels, *b_labels, *out_order})
        if len(used) > len(ascii_letters):
            mapped[node] = current
            continue
        letters = {label: ascii_letters[i] for i, label in enumerate(used)}
        eq = (
            f"{''.join(letters[i] for i in a_labels)},"
            f"{''.join(letters[i] for i in b_labels)}"
            f"->{''.join(letters[i] for i in out_order)}"
        )
        product = einsum(
            eq, left, right, coefficient=Fraction(*current.attrs["coefficient"])
        )
        if out_order != contract.output_labels:
            out_axes = tuple(out_order.index(label) for label in contract.output_labels)
            product = transpose(product, out_axes)
        mapped[node] = product
    return Program(
        {name: mapped[out] for name, out in program.outputs.items()},
        provenance={**program.provenance, "gemm_packed": True},
    )


def _same_post_pack_node(left: Node, right: Node) -> bool:
    """Exact semantic equivalence guard for post-pack value numbering."""
    return (
        left.op == right.op
        and spec_to_payload(left.spec, logical=True)
        == spec_to_payload(right.spec, logical=True)
        and left.attributes == right.attributes
        and len(left.inputs) == len(right.inputs)
        and all(a is b for a, b in zip(left.inputs, right.inputs, strict=True))
    )


def _peak_safe_post_pack_cse(program: Program) -> Program:
    """Deduplicate post-packing nodes without inflating symbolic peak arena memory.

    Unbounded CSE on high-rank (rank >= 3) operand-packing transposes can extend
    a transposed buffer's live range across hundreds of intervening operations
    and increase peak arena memory on large VJP/Lambda graphs.  This pass:

    1. Collapses view chains (``transpose(transpose(...))`` and identity
       transposes) unconditionally.
    2. Computes the fusion-aware per-symbolic-shape live-count curve and peak
       along ``program.dependency_order``.
    3. Deduplicates non-transpose nodes (including duplicate GEMMs) and
       low-rank (rank <= 2) transposes unconditionally.
    4. Deduplicates identical high-rank (rank >= 3) transposes only when
       extending the earlier representative's live range across the intervening
       gap stays within the existing symbolic peak live count for that shape.
    """
    cur = rewrite(rewrite(program, "view_canonicalization"), "identity_transposes")
    nodes = cur.dependency_order
    if not nodes:
        return cur
    contracts = precision_execution_contracts(cur)
    pos = {node: idx for idx, node in enumerate(nodes)}
    outputs = frozenset(cur.outputs.values())
    n_nodes = len(nodes)
    fusion = plan_elementwise_fusion(cur, nodes)
    absorbed = fusion.absorbed

    def _shape_key(node: Node) -> tuple[tuple[str, int, bool, int], ...]:
        return tuple(
            sorted(
                (
                    idx.space.name,
                    idx.start,
                    idx.stop is None,
                    0 if idx.stop is None else idx.stop,
                )
                for idx in node.spec.indices
            )
        )

    # Expand effective reads through absorbed elementwise nodes identically to
    # plan_symbolic_arena so live curves reflect true materialized arena slots.
    expanded_reads: dict[Node, tuple[Node, ...]] = {}
    for node in nodes:
        reads: list[Node] = []
        seen_reads: set[Node] = set()
        for src in node.inputs:
            if src in absorbed:
                for transitive in expanded_reads[src]:
                    if transitive not in seen_reads:
                        seen_reads.add(transitive)
                        reads.append(transitive)
            elif src not in seen_reads:
                seen_reads.add(src)
                reads.append(src)
        expanded_reads[node] = tuple(reads)

    last_use: dict[Node, int] = {node: pos[node] for node in nodes}
    for idx, node in enumerate(nodes):
        if node in absorbed:
            continue
        for src in expanded_reads[node]:
            last_use[src] = max(last_use[src], idx)
    for out in outputs:
        last_use[out] = n_nodes - 1

    live_curves: dict[tuple[tuple[str, int, bool, int], ...], list[int]] = {}
    for node in nodes:
        if node.op == "input" or node in absorbed:
            continue
        sk = _shape_key(node)
        curve = live_curves.get(sk)
        if curve is None:
            curve = [0] * n_nodes
            live_curves[sk] = curve
        start, stop = pos[node], last_use[node]
        for step in range(start, stop + 1):
            curve[step] += 1
    peaks = {sk: (max(curve) if curve else 0) for sk, curve in live_curves.items()}

    def _extend_live_curve(
        sk: tuple[tuple[str, int, bool, int], ...],
        rep_last: int,
        curr_def: int,
        curr_last: int,
    ) -> None:
        curve = live_curves.get(sk)
        if curve is None:
            return
        for step in range(rep_last + 1, curr_def):
            curve[step] += 1
        overlap_end = min(rep_last, curr_last)
        for step in range(curr_def, overlap_end + 1):
            curve[step] -= 1

    replacements: dict[Node, Node] = {}
    hashes: dict[Node, str] = {}
    by_digest: dict[tuple[str, object], list[tuple[Node, int]]] = defaultdict(list)
    trans_reps: dict[tuple[str, object], list[tuple[Node, int]]] = defaultdict(list)
    changed = False

    for idx, node in enumerate(nodes):
        new_inputs = tuple(replacements[src] for src in node.inputs)
        updated = node
        if new_inputs != node.inputs:
            updated = Node(
                node.op,
                new_inputs,
                _infer(node.op, new_inputs, node.attrs, node.spec),
                node.attributes,
            )
            changed = True
        digest = hash_node(updated, hashes)
        bucket_key = (digest, contracts.get(node))
        # Keep single-consumer elementwise nodes absorbed by fusion untouched:
        # deduplicating two absorbed producers raises use count to >=2, breaking
        # elementwise fusion and materializing a new arena buffer.
        if node in absorbed:
            hashes[updated] = digest
            replacements[node] = updated
        elif updated.op == "transpose" and len(updated.spec.indices) >= 3:
            sk = _shape_key(updated)
            curve = live_curves.get(sk)
            peak = peaks.get(sk, 0)
            curr_last = last_use[node]
            chosen: Node | None = None
            reps = trans_reps[bucket_key]
            # Prefer the most recent semantically identical representative to
            # minimize live-range extension.
            for r_idx in range(len(reps) - 1, -1, -1):
                rep, rep_last = reps[r_idx]
                if not _same_post_pack_node(rep, updated):
                    continue
                gap_start = rep_last + 1
                gap_end = idx
                if (
                    curve is None
                    or gap_start >= gap_end
                    or all(
                        curve[step] + 1 <= peak for step in range(gap_start, gap_end)
                    )
                ):
                    _extend_live_curve(sk, rep_last, idx, curr_last)
                    reps[r_idx] = (rep, max(rep_last, curr_last))
                    chosen = rep
                    break
            if chosen is not None:
                replacements[node] = chosen
                changed = True
            else:
                hashes[updated] = digest
                reps.append((updated, curr_last))
                replacements[node] = updated
        else:
            curr_last = last_use[node]
            reps = by_digest[bucket_key]
            chosen_idx = next(
                (
                    r_idx
                    for r_idx, (cand, _) in enumerate(reps)
                    if _same_post_pack_node(cand, updated)
                ),
                None,
            )
            if chosen_idx is not None:
                rep, rep_last = reps[chosen_idx]
                if updated.op != "input":
                    _extend_live_curve(_shape_key(updated), rep_last, idx, curr_last)
                reps[chosen_idx] = (rep, max(rep_last, curr_last))
                replacements[node] = rep
                changed = True
            else:
                hashes[updated] = digest
                reps.append((updated, curr_last))
                replacements[node] = updated

    if not changed:
        return rewrite(cur, "dead_nodes")
    rebuilt_outputs = {name: replacements[out] for name, out in cur.outputs.items()}
    rebuilt = Program(
        rebuilt_outputs,
        provenance=remap_precision_execution(cur, replacements, rebuilt_outputs, ()),
    )
    return rewrite(rebuilt, "dead_nodes")


def prepare_runtime_program(
    program: Program,
    *,
    backend: str = "cpu",
    pack_gemm: bool = True,
    allow_batch_gemm: bool = True,
    preserve_reduction_order: bool = True,
) -> Program:
    """Optimize and GEMM-pack a TensorIR Program for runtime-shape AOT emission."""
    prepared = prepare_for_backend(
        program, backend, preserve_reduction_order=preserve_reduction_order
    )
    if pack_gemm:
        packed = pack_gemm_contractions(prepared, allow_batch=allow_batch_gemm)
        # Deduplicate identical operand-packing transposes (guarded so high-rank
        # live ranges never raise symbolic peak arena memory) and collapse
        # chained transposes across GEMM boundaries.  These exact passes
        # preserve every packed GEMM layout and reduction order bit-for-bit.
        packed = _peak_safe_post_pack_cse(packed)
        prepared = Program(
            packed.outputs,
            provenance={**prepared.provenance, **packed.provenance},
        )
    return Program(
        prepared.outputs,
        provenance={
            **prepared.provenance,
            "native_execution_order": "dependencies",
        },
    )


@dataclass(frozen=True)
class _PackedGemmRecipe:
    a_trans: bool
    b_trans: bool
    batch_expr: str
    m_expr: str
    n_expr: str
    k_expr: str
    batched: bool
    alpha_hex: str
    swapped: bool = False


def _label_dims(node: Node, shape_spec: RuntimeShapeSpec) -> dict[int, str]:
    dims: dict[int, str] = {}
    for operand, op_labels in zip(node.inputs, node.attrs["labels"], strict=True):
        for label, index in zip(op_labels, operand.spec.indices, strict=True):
            dim = shape_spec.dimension_for_index(index)
            if label in dims and dims[label] != dim:
                raise ValueError(
                    f"conflicting symbolic dims for einsum label {label}: {dims[label]} vs {dim}"
                )
            dims[label] = dim
    return dims


def _prod_expr(factors: Iterable[str], *, checked: bool) -> str:
    items = [f for f in factors if f != "1"]
    if not items:
        return "1"
    if len(items) == 1:
        return items[0]
    if checked:
        return "checked_product({" + ", ".join(items) + "})"
    return "(" + " * ".join(items) + ")"


def _spec_size(
    spec: TensorSpec, shape_spec: RuntimeShapeSpec, *, checked: bool = True
) -> str:
    if not spec.indices:
        return "1"
    return _prod_expr(
        (shape_spec.dimension_for_index(i) for i in spec.indices), checked=checked
    )


def _packed_gemm_recipe(
    node: Node, shape_spec: RuntimeShapeSpec
) -> _PackedGemmRecipe | None:
    contract: GemmContract | None = gemm_contract(node)
    if contract is None or not contract.k_labels:
        return None
    direct = match_direct_gemm(contract, ignore_singletons=False, allow_swap=True)
    if direct is None:
        return None
    dims = _label_dims(node, shape_spec)
    return _PackedGemmRecipe(
        a_trans=direct.left_trans,
        b_trans=direct.right_trans,
        batch_expr=_prod_expr((dims[i] for i in direct.batch_order), checked=True),
        m_expr=_prod_expr((dims[i] for i in direct.left_rows), checked=True),
        n_expr=_prod_expr((dims[i] for i in direct.right_cols), checked=True),
        k_expr=_prod_expr((dims[i] for i in direct.k_order), checked=True),
        batched=bool(direct.batch_order),
        alpha_hex=_fraction_hex(node.attrs["coefficient"]),
        swapped=direct.swapped,
    )


def _classify_constant(node: Node) -> tuple[str, float]:
    """Classify a TensorIR constant for dynamic-shape emission.

    Returns ``("scalar", val)``, ``("uniform", val)``, or ``("identity", 1.0)``.
    Explicit ``structure="identity"`` metadata from the IR producer takes
    precedence so 1x1 representative identities still expand diagonally at
    larger runtime dimensions without misclassifying genuine 1x1 uniform
    constants.
    """
    raw = node.attrs["values"]
    if not node.spec.indices:
        val = float(Fraction(*raw[0]))
        if not math.isfinite(val):
            raise ValueError("non-finite scalar constant")
        return ("scalar", val)
    floats = [float(Fraction(*pair)) for pair in raw]
    if any(not math.isfinite(v) for v in floats):
        raise ValueError("non-finite tensor constant")
    if node.attrs.get("structure") == "identity":
        return ("identity", 1.0)
    first = floats[0]
    if all(v == first for v in floats):
        return ("uniform", first)
    if len(node.spec.shape) == 2 and node.spec.shape[0] == node.spec.shape[1]:
        n = node.spec.shape[0]
        if all(
            floats[i * n + j] == (1.0 if i == j else 0.0)
            for i in range(n)
            for j in range(n)
        ):
            return ("identity", 1.0)
    raise ValueError(
        f"unsupported non-uniform constant tensor of shape {node.spec.shape} for runtime-shape AOT"
    )


def _contiguous_scatter_start(node: Node) -> int | None:
    positions = node.attrs["positions"]
    if not positions:
        return 0
    start = positions[0]
    if all(pos == start + i for i, pos in enumerate(positions)):
        return start
    return None


def _flat_coords_expr(
    coords: list[str], spec: TensorSpec, shape_spec: RuntimeShapeSpec
) -> str:
    if not coords:
        return "0"
    expr = coords[0]
    for coord, index in zip(coords[1:], spec.indices[1:], strict=True):
        dim = shape_spec.dimension_for_index(index)
        expr = f"(({expr}) * ({dim}) + ({coord}))"
    return expr


def _coalesce_symbolic_transpose(
    out_dims: Sequence[str], axes: Sequence[int]
) -> tuple[list[str], list[int]]:
    """Merge maximal contiguous axis runs in a symbolic transpose permutation.

    Delegates to :func:`coalesce_symbolic_transpose` so all symbolic backends
    share one canonical contiguous-run coalescer while retaining checked
    runtime dimension products.
    """
    return coalesce_symbolic_transpose(
        out_dims, axes, combine=lambda dims: _prod_expr(dims, checked=True)
    )


def _flat_dims_coords_expr(coords: Sequence[str], dims: Sequence[str]) -> str:
    """Emit Horner row-major flat offset from explicit symbolic dimension expressions."""
    if not coords:
        return "0"
    expr = coords[0]
    for dim, coord in zip(dims[1:], coords[1:], strict=True):
        expr = f"(({expr}) * ({dim}) + ({coord}))"
    return expr


def execution_nodes(program: Program) -> tuple[Node, ...]:
    """Return the canonical execution node order for runtime AOT codegen."""
    if program.provenance.get("native_execution_order") == "dependencies":
        return program.dependency_order
    return program.live_nodes


# Backwards-compatible alias for legacy callers importing ``_execution_nodes``.
_execution_nodes = execution_nodes


def ordered_outer_products(
    program: Program, nodes: tuple[Node, ...], arena: SymbolicArenaPlan
) -> dict[int, Node]:
    """Find adjacent, privately consumed outer-product and leading-axis sum chains.

    Accepts zero or more contiguous single-use identity ``add`` wrappers
    (``coefficients == ((1, 1),)``) between the rank-5 leading-axis outer
    product ``einsum`` and the leading-axis reduction ``einsum``. Keeps the
    materialized arena plan and rejects fusion whenever any intermediate has
    extra consumers or the final output slot aliases either product input.
    """
    uses = Counter(src for node in nodes for src in node.inputs)
    uses.update(program.outputs.values())
    slots = {nodes[i]: slot for i, slot in arena.node_slots.items()}
    products: dict[int, Node] = {}
    for i, total in enumerate(nodes):
        if (
            total.op != "einsum"
            or total.attrs["labels"] != ((0, 1, 2, 3, 4),)
            or total.attrs["output"] != (1, 2, 3, 4)
            or total.attrs["coefficient"] != (1, 1)
            or len(total.inputs) != 1
        ):
            continue
        cur = total.inputs[0]
        j = i - 1
        chain_ok = True
        while j >= 0 and nodes[j] is cur and cur.op == "add" and len(cur.inputs) == 1:
            if (
                cur.attrs["coefficients"] != ((1, 1),)
                or cur.spec != cur.inputs[0].spec
                or uses[cur] != 1
            ):
                chain_ok = False
                break
            cur = cur.inputs[0]
            j -= 1
        if not chain_ok or j < 0 or nodes[j] is not cur:
            continue
        product = cur
        if (
            product.op != "einsum"
            or product.attrs["labels"] != ((0, 1, 2), (0, 3, 4))
            or product.attrs["coefficient"] != (1, 1)
            or sorted(product.attrs["output"]) != [0, 1, 2, 3, 4]
            or product.attrs["output"][0] != 0
            or uses[product] != 1
            or any(slots.get(src) == slots[total] for src in product.inputs)
        ):
            continue
        products[i] = product
    return products


# Backwards-compatible alias for legacy callers importing ``_ordered_outer_products``.
_ordered_outer_products = ordered_outer_products


def _ordered_inputs(program: Program) -> tuple[str, ...]:
    return tuple(
        sorted(node.attrs["name"] for node in program.live_nodes if node.op == "input")
    )


def _input_field_decls(
    program: Program, *, scalar_type: str = "double"
) -> tuple[str, ...]:
    """Emit typed C++ input struct pointer fields (float64/float32 or int64 controls)."""
    input_nodes = {n.attrs["name"]: n for n in program.live_nodes if n.op == "input"}
    decls: list[str] = []
    for name in _ordered_inputs(program):
        ctype = (
            "const std::int64_t*"
            if input_nodes[name].spec.dtype == "int64"
            else f"const {scalar_type}*"
        )
        decls.append(f"  {ctype} {name}{{}};")
    return tuple(decls)


@dataclass(frozen=True)
class _GroupedGemmRecipe:
    """Matrix-multiply shape recipe for GEMM-shaped ``grouped_einsum`` nodes."""

    a_trans: bool
    b_trans: bool
    m_expr: str
    k_expr: str
    n_expr: str
    alpha_hex: str


def _grouped_gemm_recipe(
    node: Node, shape_spec: RuntimeShapeSpec
) -> _GroupedGemmRecipe | None:
    """Match 2D matrix-multiply ``grouped_einsum`` patterns across all 4 transposes.

    Recognizes ``mk,kn->mn``, ``mk,nk->mn``, ``km,kn->mn``, and ``km,nk->mn``
    (with arbitrary label names) so CPU can dispatch to ``HostGemmFn`` / OpenMP
    and CUDA can launch a bank-conflict-free 16x16 shared-memory tiled kernel.
    """
    if node.op != "grouped_einsum" or len(node.inputs) != 3:
        return None
    output = tuple(node.attrs["output"])
    if len(output) != 2 or output[0] == output[1]:
        return None
    m_lbl, n_lbl = output
    dims = _grouped_label_dims(node, shape_spec)
    reduced = [lbl for lbl in sorted(dims) if lbl not in output]
    if len(reduced) != 1:
        return None
    k_lbl = reduced[0]
    lhs_labels = tuple(node.attrs["labels"][0])
    rhs_labels = tuple(node.attrs["labels"][1])
    if lhs_labels == (m_lbl, k_lbl):
        a_trans = False
    elif lhs_labels == (k_lbl, m_lbl):
        a_trans = True
    else:
        return None
    if rhs_labels == (k_lbl, n_lbl):
        b_trans = False
    elif rhs_labels == (n_lbl, k_lbl):
        b_trans = True
    else:
        return None
    return _GroupedGemmRecipe(
        a_trans=a_trans,
        b_trans=b_trans,
        m_expr=dims[m_lbl],
        k_expr=dims[k_lbl],
        n_expr=dims[n_lbl],
        alpha_hex=_fraction_hex(node.attrs["coefficient"]),
    )


def _product_expr(dims: list[str]) -> str:
    if not dims:
        return "std::size_t{1}"
    if len(dims) == 1:
        return f"({dims[0]})"
    return "checked_product({" + ", ".join(dims) + "})"


def _grouped_label_dims(node: Node, shape_spec: RuntimeShapeSpec) -> dict[int, str]:
    lhs, rhs, _ = node.inputs
    labels = node.attrs["labels"]
    dims: dict[int, str] = {}
    for operand, op_labels in ((lhs, labels[0]), (rhs, labels[1])):
        for lbl, idx in zip(op_labels, operand.spec.indices[1:], strict=True):
            dims.setdefault(lbl, shape_spec.dimension_for_index(idx))
    return dims


def _is_finite_fraction(value: Fraction) -> bool:
    """Return True iff *value* converts to a finite IEEE-754 float64 without overflow."""
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


@dataclass(frozen=True)
class _GemmAccumOverride:
    """In-place GEMM accumulation parameters when a direct GEMM feeds an ``add``."""

    alpha_hex: str
    beta_hex: str


@dataclass(frozen=True)
class _ResidualAddPlan:
    """Remaining non-GEMM terms added in-place onto an accumulated ``add`` slot."""

    terms: tuple[tuple[Node, tuple[int, int]], ...]


@dataclass(frozen=True)
class _PreparedProgramPlan:
    """Ordered execution nodes, elementwise fusion, view/GEMM-accum aliases, and arena."""

    nodes: tuple[Node, ...]
    fusion: ElementwiseFusionPlan | None
    arena: SymbolicArenaPlan
    view_aliases: Mapping[Node, Node]
    gemm_overrides: Mapping[Node, _GemmAccumOverride]
    residual_adds: Mapping[Node, _ResidualAddPlan]


def _plan_runtime_program(
    program: Program,
    shape_spec: RuntimeShapeSpec,
    *,
    fuse_elementwise: bool = True,
    cross_size_reuse: bool = True,
) -> _PreparedProgramPlan:
    """Plan execution order, elementwise fusion, view/GEMM-add aliasing, and arena."""
    nodes = _execution_nodes(program)
    fusion = plan_elementwise_fusion(program, nodes) if fuse_elementwise else None
    fusion_absorbed = frozenset() if fusion is None else fusion.absorbed
    fusion_groups = {} if fusion is None else fusion.groups
    outputs_set = frozenset(program.outputs.values())
    pos = {node: idx for idx, node in enumerate(nodes)}
    uses: Counter[Node] = Counter(src for node in nodes for src in node.inputs)

    # Phase 1: Zero-copy view aliasing for FP64 reshape and stop_gradient nodes.
    # Reshape still emits its runtime element-count check; both skip copies and
    # share their canonical root's buffer/slot without allocating arena space.
    view_aliases: dict[Node, Node] = {}
    for node in nodes:
        if node in fusion_absorbed or node in fusion_groups:
            continue
        if node.op in ("reshape", "stop_gradient") and node.spec.dtype == "float64":
            src = node.inputs[0]
            if src.spec.dtype == "float64":
                root = view_aliases.get(src, src)
                if root not in fusion_absorbed:
                    view_aliases[node] = root
    view_alias_targets = frozenset(view_aliases.values())

    # Phase 2: Universal beta != 0 in-place GEMM-add accumulation.
    # Direct/swapped single-use GEMMs feeding an unfused add write directly into
    # the add's destination slot (or an in-place mutable seed chain's slot) with
    # beta = 0 / beta = c_seed / beta = 1, eliminating GEMM scratch buffers and
    # redundant add passes across CPU BLAS and CUDA cuBLAS.
    slot_aliases: dict[Node, Node] = dict(view_aliases)
    gemm_overrides: dict[Node, _GemmAccumOverride] = {}
    residual_adds: dict[Node, _ResidualAddPlan] = {}
    chain_root: dict[Node, Node] = {}
    mutated_seeds: set[Node] = set()

    for node in nodes:
        if node.op != "add" or node in fusion_absorbed or node.spec.dtype != "float64":
            continue
        in_fused_root = node in fusion_groups
        gemm_terms: list[tuple[Node, Fraction]] = []
        other_terms: list[tuple[Node, tuple[int, int]]] = []
        for src, coeff in zip(node.inputs, node.attrs["coefficients"], strict=True):
            if (
                src.op == "einsum"
                and len(src.inputs) == 2
                and uses[src] == 1
                and src not in outputs_set
                and src not in fusion_absorbed
                and src not in fusion_groups
                and src not in view_aliases
                and src not in view_alias_targets
                and _packed_gemm_recipe(src, shape_spec) is not None
            ):
                combined_alpha = Fraction(*src.attrs["coefficient"]) * Fraction(*coeff)
                if _is_finite_fraction(combined_alpha):
                    gemm_terms.append((src, combined_alpha))
                    continue
            other_terms.append((src, coeff))
        if not gemm_terms:
            continue
        gemm_terms.sort(key=lambda item: pos[item[0]])

        if not in_fused_root and not other_terms:
            for k, (g, alpha_frac) in enumerate(gemm_terms):
                slot_aliases[g] = node
                beta_pair = (0, 1) if k == 0 else (1, 1)
                gemm_overrides[g] = _GemmAccumOverride(
                    _fraction_hex((alpha_frac.numerator, alpha_frac.denominator)),
                    _fraction_hex(beta_pair),
                )
            residual_adds[node] = _ResidualAddPlan(terms=())
            continue

        if (
            not in_fused_root
            and len(other_terms) == 1
            and node not in view_alias_targets
        ):
            seed, c_seed = other_terms[0]
            beta_seed = Fraction(*c_seed)
            seed_root = chain_root.get(seed, seed)
            if (
                _is_finite_fraction(beta_seed)
                and uses[seed] == 1
                and seed not in outputs_set
                and seed.op != "input"
                and seed not in fusion_absorbed
                and seed not in view_aliases
                and seed not in view_alias_targets
                and seed not in mutated_seeds
                and seed_root not in slot_aliases
                and seed_root.op != "input"
                and seed_root not in view_alias_targets
                and all(pos[g] > pos[seed] for g, _ in gemm_terms)
            ):
                mutated_seeds.add(seed)
                slot_aliases[node] = seed_root
                chain_root[node] = seed_root
                for k, (g, alpha_frac) in enumerate(gemm_terms):
                    slot_aliases[g] = seed_root
                    beta_pair = (
                        (beta_seed.numerator, beta_seed.denominator)
                        if k == 0
                        else (1, 1)
                    )
                    gemm_overrides[g] = _GemmAccumOverride(
                        _fraction_hex((alpha_frac.numerator, alpha_frac.denominator)),
                        _fraction_hex(beta_pair),
                    )
                residual_adds[node] = _ResidualAddPlan(terms=())
                continue

        for k, (g, alpha_frac) in enumerate(gemm_terms):
            slot_aliases[g] = node
            beta_pair = (0, 1) if k == 0 else (1, 1)
            gemm_overrides[g] = _GemmAccumOverride(
                _fraction_hex((alpha_frac.numerator, alpha_frac.denominator)),
                _fraction_hex(beta_pair),
            )
        residual_adds[node] = _ResidualAddPlan(terms=tuple(other_terms))

    arena = plan_symbolic_arena(
        program,
        dimension_symbol=shape_spec.dimension_for_index,
        execution_nodes=nodes,
        absorbed_nodes=() if fusion is None else fusion.absorbed,
        slot_aliases=slot_aliases,
        cross_size_reuse=cross_size_reuse,
    )
    return _PreparedProgramPlan(
        nodes=nodes,
        fusion=fusion,
        arena=arena,
        view_aliases=view_aliases,
        gemm_overrides=gemm_overrides,
        residual_adds=residual_adds,
    )


def _lower_aot_power(
    var: str, exponent: tuple[int, int], *, cuda: bool, prefix: str
) -> tuple[list[str], str]:
    """Lower ``var ** exponent`` for positive finite ``var`` via shared rational lowering.

    Delegates to :func:`emit_rational_power_statements` so ``q in {1, 2, 3, 4, 6}``
    compile to ``sqrt``/``rsqrt``/``cbrt`` and minimal multiply chains across
    both standalone and fused CPU/CUDA AOT kernels, falling back to ``pow`` for
    higher denominators or large numerators.
    """
    exp_frac = Fraction(*exponent)
    lowered = emit_rational_power_statements(
        var,
        exp_frac,
        ctype="double",
        one_literal="1.0",
        mul=lambda a, b: f"({a} * {b})",
        div=lambda a, b: f"({a} / {b})",
        sqrt=(lambda x: f"sqrt({x})") if cuda else (lambda x: f"std::sqrt({x})"),
        cbrt=(lambda x: f"cbrt({x})") if cuda else (lambda x: f"std::cbrt({x})"),
        rsqrt=(lambda x: f"rsqrt({x})") if cuda else None,
        prefix=prefix,
    )
    if lowered is not None:
        return lowered
    pow_fn = "pow" if cuda else "std::pow"
    return [], f"{pow_fn}({var}, {float(exp_frac).hex()})"


def _broadcast_coord_decode_lines(
    iter_spec: TensorSpec,
    needed_axes: set[int],
    shape_spec: RuntimeShapeSpec,
    *,
    flat_var: str,
    indent: str,
) -> list[str]:
    """Emit minimal coordinate decoding for absorbed non-scalar broadcasts."""
    if not needed_axes:
        return []
    rank = len(iter_spec.indices)
    min_ax = min(needed_axes)
    lines = [f"{indent}std::size_t aot_rem = {flat_var};"]
    for axis in range(rank - 1, min_ax - 1, -1):
        dim = shape_spec.dimension_for_index(iter_spec.indices[axis])
        if axis in needed_axes:
            if axis == 0:
                lines.append(f"{indent}const std::size_t aot_c{axis} = aot_rem;")
            else:
                lines.append(
                    f"{indent}const std::size_t aot_c{axis} = aot_rem % ({dim});"
                )
        if axis > min_ax:
            lines.append(f"{indent}aot_rem /= ({dim});")
    return lines


@dataclass(frozen=True)
class RuntimeAotSpecialization:
    """Specialized TensorIR graph dispatched when a runtime condition holds.

    Its inputs and outputs must be subsets of the parent
    :class:`RuntimeAotFunction`'s inputs and outputs; omitted inputs are neither
    null-checked nor read, and omitted outputs return ``nullptr``.
    """

    suffix: str
    condition: str
    program: Program

    def __post_init__(self) -> None:
        _check_ident(self.suffix, "specialization suffix")
        if not self.condition.strip():
            raise ValueError("specialization condition must be non-empty")


@dataclass(frozen=True)
class RuntimeAotFunction:
    """One named TensorIR program to bundle into an emitted AOT header."""

    name: str
    program: Program
    inputs_struct: str | None = None
    outputs_struct: str | None = None
    runtime_checks: tuple[tuple[str, str], ...] = ()
    specializations: tuple[RuntimeAotSpecialization, ...] = ()
    fuse_ordered_outer_sums: bool = False

    def __post_init__(self) -> None:
        _check_ident(self.name, "AOT function name")
        if self.inputs_struct is not None:
            _check_ident(self.inputs_struct, "inputs struct name")
        if self.outputs_struct is not None:
            _check_ident(self.outputs_struct, "outputs struct name")
        seen_suffixes: set[str] = set()
        primary_inputs = set(_ordered_inputs(self.program))
        primary_outputs = set(self.program.outputs)
        for spec in self.specializations:
            if spec.suffix in seen_suffixes:
                raise ValueError(f"duplicate specialization suffix {spec.suffix!r}")
            seen_suffixes.add(spec.suffix)
            extra_in = set(_ordered_inputs(spec.program)) - primary_inputs
            if extra_in:
                raise ValueError(
                    f"specialization {spec.suffix!r} introduces inputs {sorted(extra_in)} absent from {self.name}"
                )
            extra_out = set(spec.program.outputs) - primary_outputs
            if extra_out:
                raise ValueError(
                    f"specialization {spec.suffix!r} introduces outputs {sorted(extra_out)} absent from {self.name}"
                )

    def runtime_check_stmts(self) -> list[str]:
        return _emit_runtime_check_stmts(self.runtime_checks)

    def all_programs(self) -> tuple[Program, ...]:
        return (self.program, *(spec.program for spec in self.specializations))


def _scaled_bilinear_cpu_helper() -> str:
    return r"""inline bool generated_scaled_bilinear(
    double a, double b, double c, double d, double e, double f, double& out) {
  if (e == 0.0 || f == 0.0) return false;
  int ea, eb, ec, ed, ee, ef;
  const double ma = std::frexp(a, &ea), mb = std::frexp(b, &eb);
  const double mc = std::frexp(c, &ec), md = std::frexp(d, &ed);
  const double me = std::frexp(e, &ee), mf = std::frexp(f, &ef);
  double p = ma * mb, q = mc * md;
  double pe = std::fma(ma, mb, -p), qe = std::fma(mc, md, -q);
  const int ep = ea + eb, eq = ec + ed;
  const int exponent = p == 0.0 ? eq : (q == 0.0 ? ep : std::max(ep, eq));
  constexpr int limit = 110;
  const int dp = ep - exponent, dq = eq - exponent;
  if (dp < -limit) { p = 0.0; pe = 0.0; } else { p = std::scalbn(p, dp); pe = std::scalbn(pe, dp); }
  if (dq < -limit) { q = 0.0; qe = 0.0; } else { q = std::scalbn(q, dq); qe = std::scalbn(qe, dq); }
  const double difference = p - q, tail = difference - p;
  const double residual = (p - (difference - tail)) - (q + tail);
  const double numerator = difference + ((pe - qe) + residual);
  out = std::scalbn(numerator / (me * mf), exponent - ee - ef);
  return std::isfinite(out);
}"""


def _common_preamble(namespace: str, *, include_scaled_bilinear: bool) -> list[str]:
    lines = [
        f"namespace {namespace} {{",
        "inline std::size_t checked_add(std::size_t a, std::size_t b) {",
        '  if (b > std::numeric_limits<std::size_t>::max() - a) throw std::length_error("AOT tensor size overflow");',
        "  return a + b;",
        "}",
        "inline std::size_t checked_product(std::initializer_list<std::size_t> values) {",
        "  for (auto v : values) {",
        "    if (v == 0) return 0;",
        "  }",
        "  std::size_t result = 1;",
        "  for (auto v : values) {",
        '    if (result > std::numeric_limits<std::size_t>::max() / v) throw std::length_error("AOT tensor size overflow");',
        "    result *= v;",
        "  }",
        "  return result;",
        "}",
    ]
    if include_scaled_bilinear:
        lines.append(_scaled_bilinear_cpu_helper())
    return lines


def _work_terms_lines(
    program: Program, shape_spec: RuntimeShapeSpec, *, indent: str = "  "
) -> list[str]:
    terms: Counter[tuple[str, ...]] = Counter()
    for node in _execution_nodes(program):
        if node.op == "einsum":
            dims = _label_dims(node, shape_spec)
            terms[tuple(sorted(dims.values()))] += 1
    lines = [f"{indent}std::size_t total = 0;"]
    for dims, count in sorted(terms.items()):
        factors = ", ".join((str(count), *dims))
        lines.append(
            f"{indent}total = checked_add(total, checked_product({{{factors}}}));"
        )
    lines.append(f"{indent}return total;")
    return lines


def _emit_work_query(fn: RuntimeAotFunction, shape_spec: RuntimeShapeSpec) -> list[str]:
    lines = [
        f"inline std::size_t {fn.name}_contraction_work({shape_spec.dim_params()}) {{",
        *(f"  (void){dim};" for dim in shape_spec.dimensions),
        *shape_spec.runtime_check_stmts(),
        *fn.runtime_check_stmts(),
        *shape_spec.derived_decls(),
    ]
    for spec in fn.specializations:
        lines.append(f"  if ({spec.condition}) {{")
        lines += _work_terms_lines(spec.program, shape_spec, indent="    ")
        lines.append("  }")
    lines += _work_terms_lines(fn.program, shape_spec, indent="  ")
    lines.append("}")
    return lines


def _arena_size_lines(arena: SymbolicArenaPlan, *, indent: str = "  ") -> list[str]:
    lines = [f"{indent}std::size_t required = 0;"]
    for size_expr in arena.sizes:
        lines.append(f"{indent}required = checked_add(required, {size_expr});")
    lines.append(f"{indent}return required;")
    return lines


def _emit_arena_query(
    fn: RuntimeAotFunction,
    arena: SymbolicArenaPlan,
    spec_arenas: Mapping[str, SymbolicArenaPlan],
    shape_spec: RuntimeShapeSpec,
) -> list[str]:
    lines = [
        f"inline std::size_t {fn.name}_arena_elements({shape_spec.dim_params()}) {{",
        *(f"  (void){dim};" for dim in shape_spec.dimensions),
        *shape_spec.runtime_check_stmts(),
        *fn.runtime_check_stmts(),
        *shape_spec.derived_decls(),
    ]
    for spec in fn.specializations:
        lines.append(f"  if ({spec.condition}) {{")
        lines += _arena_size_lines(spec_arenas[spec.suffix], indent="    ")
        lines.append("  }")
    lines += _arena_size_lines(arena, indent="  ")
    lines.append("}")
    return lines


def _validate_aot_bundle(
    fn_list: tuple[RuntimeAotFunction, ...], shape_spec: RuntimeShapeSpec
) -> None:
    """Validate bundle-wide symbol uniqueness and specialization I/O shape parity."""
    seen_symbols: set[str] = set()
    for fn in fn_list:
        if fn.name in seen_symbols:
            raise ValueError(f"duplicate AOT symbol name {fn.name!r} in bundle")
        seen_symbols.add(fn.name)
        primary_inputs = {
            n.attrs["name"]: tuple(
                shape_spec.dimension_for_index(idx) for idx in n.spec.indices
            )
            for n in fn.program.live_nodes
            if n.op == "input"
        }
        primary_outputs = {
            name: tuple(shape_spec.dimension_for_index(idx) for idx in out.spec.indices)
            for name, out in fn.program.outputs.items()
        }
        for spec in fn.specializations:
            spec_sym = f"{fn.name}_{spec.suffix}"
            if spec_sym in seen_symbols:
                raise ValueError(
                    f"AOT specialization symbol {spec_sym!r} collides with another symbol in bundle"
                )
            seen_symbols.add(spec_sym)
            for node in spec.program.live_nodes:
                if node.op != "input":
                    continue
                in_name = node.attrs["name"]
                spec_shape = tuple(
                    shape_spec.dimension_for_index(idx) for idx in node.spec.indices
                )
                if spec_shape != primary_inputs[in_name]:
                    raise ValueError(
                        f"specialization {spec_sym!r} input {in_name!r} shape {spec_shape} "
                        f"differs from primary shape {primary_inputs[in_name]}"
                    )
            for out_name, out_node in spec.program.outputs.items():
                spec_shape = tuple(
                    shape_spec.dimension_for_index(idx) for idx in out_node.spec.indices
                )
                if spec_shape != primary_outputs[out_name]:
                    raise ValueError(
                        f"specialization {spec_sym!r} output {out_name!r} shape {spec_shape} "
                        f"differs from primary shape {primary_outputs[out_name]}"
                    )


def _partition_functions(
    fn_list: tuple[RuntimeAotFunction, ...], shard_count: int
) -> tuple[tuple[RuntimeAotFunction, ...], ...]:
    """Deterministically bin-pack AOT functions into ``shard_count`` balanced shards.

    Assigns heaviest functions (by total live TensorIR nodes across primary and
    specialized programs) to the least-loaded shard first, then restores
    declaration order within each shard.
    """
    if shard_count < 1:
        raise ValueError(f"shard_count must be >= 1, got {shard_count}")
    if shard_count > len(fn_list):
        raise ValueError(
            f"shard_count ({shard_count}) exceeds function count ({len(fn_list)})"
        )
    weights = [
        sum(len(prog.live_nodes) for prog in fn.all_programs()) for fn in fn_list
    ]
    order = sorted(range(len(fn_list)), key=lambda idx: (-weights[idx], idx))
    loads = [0] * shard_count
    buckets: list[list[int]] = [[] for _ in range(shard_count)]
    for idx in order:
        target = min(range(shard_count), key=lambda s: (loads[s], s))
        buckets[target].append(idx)
        loads[target] += weights[idx]
    return tuple(tuple(fn_list[i] for i in sorted(bucket)) for bucket in buckets)


@dataclass(frozen=True)
class _FusedGroupDialect:
    """Backend-specific syntax hooks for shared fused elementwise body emission."""

    cuda: bool
    op_label: str
    flat_var: str
    indent: str
    nan_expr: str
    math_prefix: str
    scaled_bilinear_fn: str
    check_exp_finite: bool
    err_divide: str
    err_power: str
    err_sqrt: str
    err_log: str
    err_exp: str
    err_scaled_bilinear: str
    err_nonfinite: str


def _emit_fused_group_body(
    group: FusedElementwiseGroup,
    elem_members: Sequence[Node],
    shape_spec: RuntimeShapeSpec,
    *,
    dialect: _FusedGroupDialect,
    indexed_ref: Callable[[Node, str], str],
    scalar_broadcast_ref: Callable[[Node, Node], str],
    residual_add: _ResidualAddPlan | None,
    residual_out_ref: str,
) -> tuple[list[str], dict[Node, str]]:
    """Emit the per-element register body shared by CPU and CUDA fused groups."""
    indent = dialect.indent
    flat_var = dialect.flat_var
    mp = dialect.math_prefix
    nan = dialect.nan_expr
    local_var: dict[Node, str] = {}
    lines: list[str] = []

    def _ref(src: Node) -> str:
        if src in local_var:
            return local_var[src]
        return indexed_ref(src, flat_var)

    for k, member in enumerate(elem_members):
        v = f"aot_v{k}"
        local_var[member] = v
        mop = member.op
        if mop == "constant":
            _, val = _classify_constant(member)
            lines.append(f"{indent}const double {v} = {float(val).hex()};")
        elif mop == "broadcast":
            b_src = member.inputs[0]
            axes = tuple(member.attrs["axes"])
            if b_src in local_var:
                lines.append(f"{indent}const double {v} = {local_var[b_src]};")
            elif not axes:
                lines.append(
                    f"{indent}const double {v} = {scalar_broadcast_ref(member, b_src)};"
                )
            else:
                src_idx = _flat_coords_expr(
                    [f"aot_c{a}" for a in axes], b_src.spec, shape_spec
                )
                lines.append(
                    f"{indent}const double {v} = {indexed_ref(b_src, src_idx)};"
                )
        elif mop == "transpose":
            t_src = member.inputs[0]
            axes = tuple(member.attrs["axes"])
            src_coords = [""] * len(axes)
            for out_ax, src_ax in enumerate(axes):
                src_coords[src_ax] = f"aot_c{out_ax}"
            src_idx = _flat_coords_expr(src_coords, t_src.spec, shape_spec)
            lines.append(f"{indent}const double {v} = {indexed_ref(t_src, src_idx)};")
        elif mop == "stop_gradient":
            lines.append(f"{indent}const double {v} = {_ref(member.inputs[0])};")
        elif mop == "add":
            if member is group.root and residual_add is not None:
                terms = [
                    residual_out_ref,
                    *(
                        f"{_fraction_hex(coeff)} * {_ref(src)}"
                        for src, coeff in residual_add.terms
                    ),
                ]
            else:
                terms = [
                    f"{_fraction_hex(coeff)} * {_ref(src)}"
                    for src, coeff in zip(
                        member.inputs, member.attrs["coefficients"], strict=True
                    )
                ]
            lines.append(f"{indent}const double {v} = {' + '.join(terms)};")
        elif mop == "multiply":
            lines.append(
                f"{indent}const double {v} = {_ref(member.inputs[0])} * {_ref(member.inputs[1])};"
            )
        elif mop == "divide":
            a, b = _ref(member.inputs[0]), _ref(member.inputs[1])
            lines.append(f"{indent}const double aot_d{k} = {b};")
            lines.append(f"{indent}if (aot_d{k} == 0.0) {dialect.err_divide}")
            lines.append(
                f"{indent}const double {v} = (aot_d{k} == 0.0) ? {nan} : ({a} / aot_d{k});"
            )
        elif mop == "power":
            a = _ref(member.inputs[0])
            setup, expr = _lower_aot_power(
                f"aot_b{k}",
                member.attrs["exponent"],
                cuda=dialect.cuda,
                prefix=f"aot_pw{k}",
            )
            lines.append(f"{indent}const double aot_b{k} = {a};")
            lines.append(
                f"{indent}const bool aot_ok_p{k} = (aot_b{k} > 0.0) && {mp}isfinite(aot_b{k});"
            )
            lines.append(f"{indent}if (!aot_ok_p{k}) {dialect.err_power}")
            lines.append(f"{indent}double {v} = {nan};")
            lines.append(f"{indent}if (aot_ok_p{k}) {{")
            for stmt in setup:
                lines.append(f"{indent}  {stmt}")
            lines.append(f"{indent}  {v} = {expr};")
            lines.append(f"{indent}}}")
        elif mop == "sqrt":
            a = _ref(member.inputs[0])
            lines.append(f"{indent}const double aot_x{k} = {a};")
            lines.append(f"{indent}const bool aot_ok_s{k} = (aot_x{k} >= 0.0);")
            lines.append(f"{indent}if (!aot_ok_s{k}) {dialect.err_sqrt}")
            lines.append(
                f"{indent}const double {v} = aot_ok_s{k} ? {mp}sqrt(aot_x{k}) : {nan};"
            )
        elif mop == "log":
            a = _ref(member.inputs[0])
            lines.append(f"{indent}const double aot_x{k} = {a};")
            lines.append(f"{indent}const bool aot_ok_l{k} = (aot_x{k} > 0.0);")
            lines.append(f"{indent}if (!aot_ok_l{k}) {dialect.err_log}")
            lines.append(
                f"{indent}const double {v} = aot_ok_l{k} ? {mp}log(aot_x{k}) : {nan};"
            )
        elif mop == "exp":
            a = _ref(member.inputs[0])
            if dialect.check_exp_finite:
                lines.append(f"{indent}const double aot_x{k} = {a};")
                lines.append(
                    f"{indent}const bool aot_ok_e{k} = {mp}isfinite(aot_x{k});"
                )
                lines.append(f"{indent}if (!aot_ok_e{k}) {dialect.err_exp}")
                lines.append(
                    f"{indent}const double {v} = aot_ok_e{k} ? {mp}exp(aot_x{k}) : {nan};"
                )
            else:
                lines.append(f"{indent}const double {v} = {mp}exp({a});")
        elif mop == "scaled_bilinear":
            args = ", ".join(_ref(src) for src in member.inputs)
            lines.append(f"{indent}double {v} = 0.0;")
            lines.append(
                f"{indent}if (!{dialect.scaled_bilinear_fn}({args}, {v})) "
                f"{{ {dialect.err_scaled_bilinear} {v} = {nan}; }}"
            )
        else:
            raise ValueError(
                f"unsupported fused {dialect.op_label} elementwise op: {mop!r}"
            )
        if mop not in ("constant", "broadcast"):
            lines.append(f"{indent}if (!{mp}isfinite({v})) {dialect.err_nonfinite}")

    return lines, local_var
