"""Backend-agnostic symbolic extent propagation, arena packing, and weight serialization.

Shared substrate used by the CPU/WASM, CUDA, and WebGPU dynamic AOT emitters
and native JIT loader. Keeps pure-stdlib execution for all symbolic/planning
passes (NumPy is imported lazily only when packing non-empty ``weight_feeds``).
"""

from __future__ import annotations

import hashlib
import typing
from dataclasses import dataclass
from math import prod

from generative_compiler.common.arena_pack import ArenaInterval, pack_arena_intervals

from ._gemm_contract import gemm_contract
from ._index_tables import _index_table_values
from .ir import (
    BINARY_TRANSCENDENTALS,
    COMPARISONS,
    TRANSCENDENTALS,
)
from .ir import (
    uniform_constant_raw as _uniform_constant_value,
)

_PTR_OPERAND_OPS = frozenset(
    (
        "cholesky",
        "triangular_solve",
        "solve",
        "eigh_values",
        "eigh_vectors",
        "prng_uniform",
        "prng_normal",
        "conv_nd",
        "conv_nd_transpose",
        "external_call",
        "external_call_out",
        "region_call",
        "region_out",
    )
)


@dataclass(frozen=True)
class _RegionStepProxy:
    node: typing.Any
    inputs: tuple[int, ...]


@dataclass(frozen=True)
class _RegionPlanProxy:
    steps: tuple[_RegionStepProxy, ...]
    inputs: tuple[int, ...]


@dataclass(frozen=True)
class SymDim:
    """Linear symbolic extent: ``factor`` when ``sym is None``, else ``factor * sym``."""

    sym: str | None
    factor: int

    def __post_init__(self) -> None:
        if self.factor < 0:
            raise ValueError(f"SymDim factor must be non-negative, got {self.factor}")
        if self.sym is not None and self.factor == 0:
            raise ValueError("symbolic SymDim must have positive factor")

    @property
    def is_static(self) -> bool:
        return self.sym is None

    def concrete(self, trace_extents: typing.Mapping[str, int]) -> int:
        if self.sym is None:
            return self.factor
        return self.factor * trace_extents[self.sym]

    def cpp_expr(self, sym_ids: typing.Mapping[str, int]) -> str:
        if self.sym is None:
            return f"{self.factor}LL"
        sid = sym_ids[self.sym]
        if self.factor == 1:
            return f"static_cast<std::int64_t>(ctx->sym_extents[{sid}])"
        return f"({self.factor}LL * static_cast<std::int64_t>(ctx->sym_extents[{sid}]))"


def _sym_product(dims: typing.Sequence[SymDim]) -> SymDim:
    """Multiply a sequence of SymDims, rejecting non-linear symbol products."""
    sym: str | None = None
    factor = 1
    for d in dims:
        if d.sym is not None:
            if sym is not None:
                raise ValueError(
                    f"non-linear symbolic product {sym} * {d.sym} is not supported "
                    "by dynamic resident lowering"
                )
            sym = d.sym
        factor *= d.factor
    if factor == 0:
        return SymDim(None, 0)
    return SymDim(sym, factor)


def _sym_strides(shape: typing.Sequence[SymDim]) -> tuple[SymDim, ...]:
    out: list[SymDim] = []
    for axis in range(len(shape)):
        out.append(_sym_product(shape[axis + 1 :]))
    return tuple(out)


def _sym_coordinate(
    linear: str,
    shape: typing.Sequence[SymDim],
    axis: int,
    sym_ids: typing.Mapping[str, int],
) -> str:
    stride = _sym_product(shape[axis + 1 :])
    extent = shape[axis]
    if axis == 0:
        if stride.is_static and stride.factor == 1:
            return f"({linear})"
        return f"(({linear}) / ({stride.cpp_expr(sym_ids)}))"
    ext_expr = extent.cpp_expr(sym_ids)
    if stride.is_static and stride.factor == 1:
        return f"(({linear}) % ({ext_expr}))"
    return f"((({linear}) / ({stride.cpp_expr(sym_ids)})) % ({ext_expr}))"


def _sym_flat(
    coordinates: typing.Sequence[str],
    shape: typing.Sequence[SymDim],
    sym_ids: typing.Mapping[str, int],
) -> str:
    terms: list[str] = []
    for coord, stride in zip(coordinates, _sym_strides(shape), strict=True):
        if stride.is_static and stride.factor == 1:
            terms.append(f"({coord})")
        else:
            terms.append(f"(({coord}) * ({stride.cpp_expr(sym_ids)}))")
    return " + ".join(terms) or "0LL"


def _propagate_reshape(
    in_sym: tuple[SymDim, ...],
    out_trace_shape: tuple[int, ...],
    trace_extents: typing.Mapping[str, int],
) -> tuple[SymDim, ...]:
    """Propagate a single linear symbolic dimension across a reshape."""
    in_trace_shape = tuple(d.concrete(trace_extents) for d in in_sym)
    if out_trace_shape == in_trace_shape:
        return in_sym
    in_total = _sym_product(in_sym)
    if in_total.is_static:
        if 0 in out_trace_shape:
            # Preserve any symbolic axis on a zero-sized tensor across reshape.
            sym_dims = [d for d in in_sym if not d.is_static]
            if len(sym_dims) == 1:
                sd = sym_dims[0]
                t_ext = trace_extents[typing.cast("str", sd.sym)]
                cands = [
                    i for i, d in enumerate(out_trace_shape) if d == sd.factor * t_ext
                ]
                if len(cands) == 1:
                    return tuple(
                        sd if i == cands[0] else SymDim(None, d)
                        for i, d in enumerate(out_trace_shape)
                    )
        return tuple(SymDim(None, d) for d in out_trace_shape)

    sym = in_total.sym
    assert sym is not None
    t_ext = trace_extents[sym]
    if t_ext <= 0:
        raise ValueError(f"trace extent for symbol {sym!r} must be positive")

    # Greedily match static trailing axes and static leading axes from in_sym
    # against out_trace_shape, then resolve the single symbolic axis.
    sym_axes = [i for i, d in enumerate(in_sym) if d.sym is not None]
    assert len(sym_axes) == 1
    in_sym_ax = sym_axes[0]

    # Try exact leading/trailing static prefix/suffix alignment first.
    out_dims: list[SymDim | None] = [None] * len(out_trace_shape)
    lead_static = [d.factor for d in in_sym[:in_sym_ax]]
    trail_static = [d.factor for d in in_sym[in_sym_ax + 1 :]]

    lead_matched = 0
    for a, b in zip(lead_static, out_trace_shape, strict=False):
        if a == b:
            out_dims[lead_matched] = SymDim(None, a)
            lead_matched += 1
        else:
            break

    trail_matched = 0
    max_trail = len(out_trace_shape) - lead_matched
    for a, b in zip(
        reversed(trail_static), reversed(out_trace_shape[lead_matched:]), strict=False
    ):
        if trail_matched >= max_trail:
            break
        if a == b:
            out_dims[len(out_trace_shape) - 1 - trail_matched] = SymDim(None, a)
            trail_matched += 1
        else:
            break

    remaining = [i for i, v in enumerate(out_dims) if v is None]
    divisible = [i for i in remaining if out_trace_shape[i] % t_ext == 0]
    if len(divisible) == 1:
        chosen = divisible[0]
        for i in remaining:
            if i == chosen:
                out_dims[i] = SymDim(sym, out_trace_shape[i] // t_ext)
            else:
                out_dims[i] = SymDim(None, out_trace_shape[i])
        result = tuple(typing.cast("SymDim", d) for d in out_dims)
        if _sym_product(result) == in_total:
            return result

    # Fallback: match the unique axis in out_trace_shape whose extent is a
    # multiple of t_ext and leaves total product identical.
    candidates = [i for i, d in enumerate(out_trace_shape) if d > 0 and d % t_ext == 0]
    if len(candidates) == 1:
        chosen = candidates[0]
        result = tuple(
            SymDim(sym, d // t_ext) if i == chosen else SymDim(None, d)
            for i, d in enumerate(out_trace_shape)
        )
        if _sym_product(result) == in_total:
            return result

    # Last fallback when multiple axes are divisible by t_ext (e.g. if t_ext==1):
    # prefer axis 0 if divisible and preserving product.
    if out_trace_shape and out_trace_shape[0] % t_ext == 0:
        result = tuple(
            SymDim(sym, d // t_ext) if i == 0 else SymDim(None, d)
            for i, d in enumerate(out_trace_shape)
        )
        if _sym_product(result) == in_total:
            return result

    raise ValueError(
        f"cannot unambiguously propagate symbolic reshape {in_sym} -> {out_trace_shape} "
        f"(trace extent {sym}={t_ext}; trace with a distinct prime extent for {sym})"
    )


DynamicAxisSpec = str | tuple[str, int]


def _parse_dynamic_axis_spec(spec: DynamicAxisSpec) -> tuple[str, int]:
    """Normalize a dynamic axis declaration into ``(symbol_name, factor)``."""
    if isinstance(spec, str):
        return spec, 1
    if (
        isinstance(spec, tuple)
        and len(spec) == 2
        and isinstance(spec[0], str)
        and isinstance(spec[1], int)
        and not isinstance(spec[1], bool)
        and spec[1] > 0
    ):
        return spec[0], spec[1]
    raise ValueError(
        f"dynamic axis spec must be a symbol name or (symbol, positive_int), got {spec!r}"
    )


def propagate_symbolic_shapes(
    plan: typing.Any,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    symbol_order: typing.Sequence[str],
    *,
    index_target_symbols: typing.Mapping[str, str] | None = None,
) -> tuple[list[tuple[SymDim, ...]], dict[str, int]]:
    """Infer exact linear symbolic shapes for every step in a TensorPlan."""
    sym_shapes, trace_extents, _ = _propagate_symbolic_shapes_impl(
        plan,
        dynamic_axes,
        symbol_order,
        index_target_symbols=index_target_symbols,
    )
    return sym_shapes, trace_extents


def _propagate_symbolic_shapes_impl(
    plan: typing.Any,
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
    symbol_order: typing.Sequence[str],
    *,
    index_target_symbols: typing.Mapping[str, str] | None = None,
    inherited_trace_extents: typing.Mapping[str, int] | None = None,
    inherited_space_to_sym: typing.Mapping[str, str] | None = None,
    allow_unused_symbols: bool = False,
) -> tuple[list[tuple[SymDim, ...]], dict[str, int], dict[int, set[SymDim]]]:
    """Internal implementation returning symbolic shapes, extents, and map targets."""
    symbol_set = set(symbol_order)
    if len(symbol_set) != len(symbol_order):
        raise ValueError("symbol_order must contain unique symbol names")

    trace_extents: dict[str, int] = (
        dict(inherited_trace_extents) if inherited_trace_extents is not None else {}
    )
    space_to_sym: dict[str, str] = (
        dict(inherited_space_to_sym) if inherited_space_to_sym is not None else {}
    )

    # Pass 1: validate declared dynamic input axes and collect trace extents.
    input_names = {plan.steps[idx].node.attrs["name"] for idx in plan.inputs}
    unknown_dyn = set(dynamic_axes) - input_names
    if unknown_dyn:
        raise ValueError(
            f"dynamic_axes references unknown inputs: {sorted(unknown_dyn)}"
        )

    for idx in plan.inputs:
        node = plan.steps[idx].node
        name = node.attrs["name"]
        axis_map = dynamic_axes.get(name, {})
        for ax, raw_spec in axis_map.items():
            sym, factor = _parse_dynamic_axis_spec(raw_spec)
            if sym not in symbol_set:
                raise ValueError(f"dynamic axis symbol {sym!r} not in symbol_order")
            if not (0 <= ax < len(node.spec.shape)):
                raise ValueError(f"dynamic axis {ax} out of range for input {name!r}")
            ext = int(node.spec.shape[ax])
            if ext <= 0:
                raise ValueError(
                    f"trace extent for dynamic input {name!r} axis {ax} must be positive"
                )
            if ext % factor != 0:
                raise ValueError(
                    f"trace extent {ext} for dynamic input {name!r} axis {ax} is not "
                    f"divisible by declared factor {factor}"
                )
            base_ext = ext // factor
            if sym in trace_extents and trace_extents[sym] != base_ext:
                raise ValueError(
                    f"inconsistent trace extent for symbol {sym!r}: "
                    f"{trace_extents[sym]} vs {base_ext} on input {name!r}"
                )
            trace_extents[sym] = base_ext
            space_name = node.spec.indices[ax].space.name
            if factor == 1 and not space_name.startswith("_array_extent_"):
                space_to_sym[space_name] = sym

    # Track proven index-map target dimensions (from runtime_*_select and
    # explicitly/proven-bound scatters) rather than inferring axis identity
    # from trace extents alone.
    map_target_sym: dict[int, set[SymDim]] = {}
    if index_target_symbols:
        for idx in plan.inputs:
            name = plan.steps[idx].node.attrs["name"]
            if name in index_target_symbols:
                target_sym = index_target_symbols[name]
                if target_sym not in symbol_set:
                    raise ValueError(
                        f"index_target_symbols[{name!r}]={target_sym!r} not in symbol_order"
                    )
                map_target_sym.setdefault(idx, set()).add(SymDim(target_sym, 1))

    # Track which axes of each step carry no static per-index literal table
    # (broadcast-created axes, zero/uniform constants, and unbound scatter
    # target axes) and may therefore be unified with a proven symbolic peer
    # axis in downstream consumers (e.g. ``1 - tanh(x)^2`` or ``concat(h, agg)``).
    broadcast_created: list[set[int]] = [set() for _ in plan.steps]
    bc_reshape_map: dict[tuple[int, int], int] = {}
    region_out_sym_shapes: dict[int, tuple[tuple[SymDim, ...], ...]] = {}

    def _resolve_scatter_target_axis(
        step_idx: int,
        op_name: str,
        ax: int,
        extent: int,
        space_name: str,
        mapping: int,
    ) -> tuple[SymDim, bool]:
        """Resolve a scatter target axis via explicit binding or proven map target.

        Returns ``(dim, upgradeable)``. When neither an explicit ``space_to_sym``
        binding nor a proven ``map_target_sym`` relationship exists, keeps the
        axis fixed (``SymDim(None, extent)``) and marks it upgradeable if a
        downstream consumer later proves a symbolic peer.
        """
        if space_name in space_to_sym:
            return SymDim(space_to_sym[space_name], 1), False
        targets = map_target_sym.get(mapping, set())
        # Allow a symbol declared via index_target_symbols (whose direct node input
        # was dead-code eliminated, e.g. a species-independent edge MLIP) to bind its
        # trace extent directly from the first scatter target axis.
        unresolved_declared = [
            t
            for t in targets
            if t.sym is not None and t.sym not in trace_extents and t.factor == 1
        ]
        if len(unresolved_declared) == 1 and len(targets) == 1:
            t_new = unresolved_declared[0]
            assert t_new.sym is not None
            trace_extents[t_new.sym] = int(extent)
            return t_new, False
        matching = {
            t
            for t in targets
            if (t.sym is None or t.sym in trace_extents)
            and t.concrete(trace_extents) == extent
        }
        if len(matching) > 1:
            raise ValueError(
                f"step {step_idx} ({op_name}) axis {ax} has ambiguous target bindings "
                f"{matching} from index map step {mapping}"
            )
        if len(matching) == 1:
            return next(iter(matching)), False
        return SymDim(None, extent), True

    def _upgrade_broadcast_axis(step_idx: int, ax: int, target: SymDim) -> bool:
        """Promote a broadcast-created or zero-sized static axis to a matching SymDim."""
        step_obj = plan.steps[step_idx]
        if step_obj.node.spec.size != 0 and ax not in broadcast_created[step_idx]:
            return False
        cur = sym_shapes[step_idx][ax]
        if cur == target:
            return True
        if not cur.is_static or target.concrete(trace_extents) != cur.factor:
            return False
        updated = list(sym_shapes[step_idx])
        updated[ax] = target
        try:
            _sym_product(updated)
        except ValueError:
            return False
        if step_obj.node.spec.size == 0:
            sym_shapes[step_idx] = tuple(updated)
            return True
        # Recursively propagate to any child that also has this broadcast-created axis.
        if step_obj.node.op in (
            "add",
            "multiply",
            "divide",
            "scaled_bilinear",
            "cast",
            "stop_gradient",
            "floor",
            "round",
            "logical_not",
            "logical_and",
            "logical_or",
            "where",
            *COMPARISONS,
            *TRANSCENDENTALS,
            *BINARY_TRANSCENDENTALS,
        ):
            for ch in step_obj.inputs:
                if sym_shapes[ch][ax] != target and not _upgrade_broadcast_axis(
                    ch, ax, target
                ):
                    return False
        elif step_obj.node.op == "transpose":
            src_ax = step_obj.node.attrs["axes"][ax]
            if not _upgrade_broadcast_axis(step_obj.inputs[0], src_ax, target):
                return False
        elif step_obj.node.op == "slice":
            if not _upgrade_broadcast_axis(step_obj.inputs[0], ax, target):
                return False
        elif step_obj.node.op == "reshape":
            src_ax = bc_reshape_map.get((step_idx, ax))
            if src_ax is None or not _upgrade_broadcast_axis(
                step_obj.inputs[0], src_ax, target
            ):
                return False
        elif step_obj.node.op == "broadcast":
            if ax in step_obj.node.attrs["axes"]:
                src_ax = list(step_obj.node.attrs["axes"]).index(ax)
                if not _upgrade_broadcast_axis(step_obj.inputs[0], src_ax, target):
                    return False
        elif step_obj.node.op == "concat":
            if ax == step_obj.node.attrs["axis"]:
                return False
            for ch in step_obj.inputs:
                if sym_shapes[ch][ax] != target and not _upgrade_broadcast_axis(
                    ch, ax, target
                ):
                    return False
        elif step_obj.node.op == "cubic_spline_1d":
            # Last axis is the static spline channel width; all leading axes come from query.
            if ax == len(sym_shapes[step_idx]) - 1:
                return False
            if not _upgrade_broadcast_axis(step_obj.inputs[0], ax, target):
                return False
        elif step_obj.node.op in (
            "gather",
            "indexed_gather",
            "scatter_add",
            "segment_sum",
        ):
            if ax == step_obj.node.attrs["axis"]:
                positions = step_obj.node.attrs.get("positions", ())
                if not (
                    step_obj.node.op in ("gather", "indexed_gather")
                    and positions
                    and all(p == positions[0] for p in positions)
                ):
                    return False
            elif not _upgrade_broadcast_axis(step_obj.inputs[0], ax, target):
                return False
        elif step_obj.node.op == "reduce":
            kept_axes = [
                k
                for k in range(len(sym_shapes[step_obj.inputs[0]]))
                if k not in set(step_obj.node.attrs["axes"])
            ]
            if not _upgrade_broadcast_axis(step_obj.inputs[0], kept_axes[ax], target):
                return False
        elif step_obj.node.op in (
            "runtime_indexed_scatter_add",
            "runtime_cartesian_scatter_add",
        ):
            selected_axes = tuple(step_obj.node.attrs["axes"])
            selected_set = set(selected_axes)
            if ax in selected_set:
                maps_s = step_obj.inputs[1:]
                mapping = maps_s[selected_axes.index(ax)]
                map_target_sym.setdefault(mapping, set()).add(target)
            elif step_obj.node.op == "runtime_cartesian_scatter_add":
                if not _upgrade_broadcast_axis(step_obj.inputs[0], ax, target):
                    return False
            else:
                src_ax = 1 + sum(1 for k in range(ax) if k not in selected_set)
                if not _upgrade_broadcast_axis(step_obj.inputs[0], src_ax, target):
                    return False
        elif step_obj.node.op == "runtime_indexed_max":
            selected_axes = tuple(step_obj.node.attrs["axes"])
            selected_set = set(selected_axes)
            if not _upgrade_broadcast_axis(step_obj.inputs[0], ax, target):
                return False
            if ax in selected_set:
                maps_s = step_obj.inputs[2:]
                mapping = maps_s[selected_axes.index(ax)]
                map_target_sym.setdefault(mapping, set()).add(target)
            else:
                src_ax = 1 + sum(1 for k in range(ax) if k not in selected_set)
                if not _upgrade_broadcast_axis(step_obj.inputs[1], src_ax, target):
                    return False
        elif step_obj.node.op == "einsum":
            out_lbl = step_obj.node.attrs["output"][ax]
            for ch, labels in zip(
                step_obj.inputs, step_obj.node.attrs["labels"], strict=True
            ):
                for ch_ax, lbl in enumerate(labels):
                    if (
                        lbl == out_lbl
                        and sym_shapes[ch][ch_ax] != target
                        and not _upgrade_broadcast_axis(ch, ch_ax, target)
                    ):
                        return False
        sym_shapes[step_idx] = tuple(updated)
        return True

    sym_shapes: list[tuple[SymDim, ...]] = []
    for i, step in enumerate(plan.steps):
        node, a, args = step.node, step.node.attrs, step.inputs
        shape = node.spec.shape

        if node.op == "input":
            axis_map = dynamic_axes.get(a["name"], {})
            s = tuple(
                SymDim(*_parse_dynamic_axis_spec(axis_map[ax]))
                if ax in axis_map
                else SymDim(None, d)
                for ax, d in enumerate(shape)
            )
        elif node.op == "constant":
            s = tuple(SymDim(None, d) for d in shape)
            is_unif, _ = _uniform_constant_value(node)
            if node.spec.size == 0 or is_unif:
                # Zero-element and uniform-scalar constants carry no per-index payload
                # and may take any matching symbolic shape without resizing a table.
                broadcast_created[i].update(range(len(shape)))
        elif node.op in (
            "add",
            "multiply",
            "divide",
            "scaled_bilinear",
            "cast",
            "stop_gradient",
            "floor",
            "round",
            "logical_not",
            "logical_and",
            "logical_or",
            "where",
            *COMPARISONS,
            *TRANSCENDENTALS,
            *BINARY_TRANSCENDENTALS,
        ):
            # Unify any broadcast-created static axes with symbolic peers.
            merged: list[SymDim] = list(sym_shapes[args[0]])
            for ax in range(len(merged)):
                # Find any symbolic dim on this axis across operands.
                sym_candidates = {
                    sym_shapes[ch][ax]
                    for ch in args
                    if not sym_shapes[ch][ax].is_static
                }
                if len(sym_candidates) > 1:
                    raise ValueError(
                        f"step {i} ({node.op}) conflicting symbolic dims on axis {ax}: {sym_candidates}"
                    )
                if len(sym_candidates) == 1:
                    target = next(iter(sym_candidates))
                    for ch in args:
                        if sym_shapes[ch][ax] != target and not _upgrade_broadcast_axis(
                            ch, ax, target
                        ):
                            raise ValueError(
                                f"step {i} ({node.op}) mismatched symbolic operand shapes: "
                                f"{sym_shapes[ch]} vs {target} on axis {ax}"
                            )
                    merged[ax] = target
            s = tuple(merged)
            # An axis remains broadcast-created only if ALL operands had it broadcast-created.
            broadcast_created[i] = set.intersection(
                *(broadcast_created[ch] for ch in args)
            )
        elif node.op == "transpose":
            src_s = sym_shapes[args[0]]
            s = tuple(src_s[ax] for ax in a["axes"])
            broadcast_created[i] = {
                out_ax
                for out_ax, src_ax in enumerate(a["axes"])
                if src_ax in broadcast_created[args[0]]
            }
        elif node.op == "broadcast":
            src_s = sym_shapes[args[0]]
            kept = dict(zip(a["axes"], src_s, strict=True))
            kept_bc = {
                out_ax
                for src_ax, out_ax in enumerate(a["axes"])
                if src_ax in broadcast_created[args[0]]
            }
            dims_b: list[SymDim] = []
            for ax, d in enumerate(shape):
                if ax in kept:
                    dims_b.append(kept[ax])
                else:
                    space_name = node.spec.indices[ax].space.name
                    if space_name in space_to_sym:
                        dims_b.append(SymDim(space_to_sym[space_name], 1))
                    else:
                        # Keep broadcast-created axes fixed unless an explicit
                        # IndexSpace binding or a downstream symbolic peer proves
                        # otherwise; never infer axis identity from extent alone.
                        dims_b.append(SymDim(None, d))
                    broadcast_created[i].add(ax)
            broadcast_created[i].update(kept_bc)
            s = tuple(dims_b)
        elif node.op == "slice":
            src_s = sym_shapes[args[0]]
            src_trace = plan.steps[args[0]].node.spec.shape
            dims: list[SymDim] = []
            for ax, (start, stop) in enumerate(a["ranges"]):
                if start == 0 and stop == src_trace[ax]:
                    dims.append(src_s[ax])
                    if ax in broadcast_created[args[0]]:
                        broadcast_created[i].add(ax)
                else:
                    if not src_s[ax].is_static:
                        raise ValueError(
                            f"step {i} (slice) slices a symbolic axis {ax} ({src_s[ax]})"
                        )
                    dims.append(SymDim(None, stop - start))
            s = tuple(dims)
        elif node.op == "reshape":
            src_s = sym_shapes[args[0]]
            src_trace = plan.steps[args[0]].node.spec.shape
            s = _propagate_reshape(src_s, shape, trace_extents)
            # Preserve broadcast-created metadata for any axis whose extent and
            # leading/trailing element products match identically across reshape.
            if broadcast_created[args[0]]:
                for sax in broadcast_created[args[0]]:
                    if not src_s[sax].is_static:
                        continue
                    ext = src_trace[sax]
                    lead_p = prod(src_trace[:sax])
                    trail_p = prod(src_trace[sax + 1 :])
                    for dax, d in enumerate(shape):
                        if (
                            d == ext
                            and prod(shape[:dax]) == lead_p
                            and prod(shape[dax + 1 :]) == trail_p
                        ):
                            broadcast_created[i].add(dax)
                            bc_reshape_map[(i, dax)] = sax
                            break
        elif node.op == "concat":
            axis = a["axis"]
            # Unify non-concat axes when one operand has a broadcast-created static axis
            # (e.g. concat([x_dyn (N, 1, C), zeros (N, 3, C)], axis=1)).
            merged_nc: list[SymDim] = list(sym_shapes[args[0]])
            for ax in range(len(shape)):
                if ax == axis:
                    continue
                sym_cands = {
                    sym_shapes[ch][ax]
                    for ch in args
                    if not sym_shapes[ch][ax].is_static
                }
                if len(sym_cands) > 1:
                    raise ValueError(
                        f"step {i} (concat) non-concat axis {ax} conflicting symbols: {sym_cands}"
                    )
                if len(sym_cands) == 1:
                    target = next(iter(sym_cands))
                    for ch in args:
                        if sym_shapes[ch][ax] != target and not _upgrade_broadcast_axis(
                            ch, ax, target
                        ):
                            raise ValueError(
                                f"step {i} (concat) non-concat axis {ax} mismatch: "
                                f"{sym_shapes[ch]} vs {target}"
                            )
                    merged_nc[ax] = target
                if all(
                    plan.steps[ch].node.spec.size == 0 or ax in broadcast_created[ch]
                    for ch in args
                ):
                    broadcast_created[i].add(ax)
            concat_syms = {sym_shapes[ch][axis].sym for ch in args}
            if len(concat_syms) != 1:
                raise ValueError(
                    f"step {i} (concat) mixes incompatible symbolic dimensions on concat axis {axis}"
                )
            only_sym = next(iter(concat_syms))
            total_factor = sum(sym_shapes[ch][axis].factor for ch in args)
            s = tuple(
                SymDim(only_sym, total_factor) if ax == axis else merged_nc[ax]
                for ax in range(len(shape))
            )
        elif node.op in ("gather", "indexed_gather"):
            src_s = sym_shapes[args[0]]
            axis = a["axis"]
            if not src_s[axis].is_static:
                raise ValueError(
                    f"step {i} ({node.op}) cannot statically gather symbolic axis {axis}"
                )
            s = tuple(
                SymDim(None, shape[ax]) if ax == axis else src_s[ax]
                for ax in range(len(shape))
            )
            broadcast_created[i] = {
                ax for ax in broadcast_created[args[0]] if ax != axis
            }
            positions = a.get("positions", ())
            if positions and all(p == positions[0] for p in positions):
                broadcast_created[i].add(axis)
        elif node.op in ("scatter_add", "segment_sum"):
            src_s = sym_shapes[args[0]]
            axis = a["axis"]
            if not src_s[axis].is_static:
                raise ValueError(
                    f"step {i} ({node.op}) cannot statically scatter symbolic axis {axis}"
                )
            s = tuple(
                SymDim(None, shape[ax]) if ax == axis else src_s[ax]
                for ax in range(len(shape))
            )
            broadcast_created[i] = {
                ax for ax in broadcast_created[args[0]] if ax != axis
            }
        elif node.op == "sampled_contract":
            s0, s1 = sym_shapes[args[0]], sym_shapes[args[1]]
            batch_rank = len(s0) - 2
            if not (
                s0[-2].is_static
                and s0[-1].is_static
                and s1[-2].is_static
                and s1[-1].is_static
            ):
                raise ValueError(
                    f"step {i} (sampled_contract) requires static inner matrix axes"
                )
            batch_dims: list[SymDim] = []
            for ax in range(batch_rank):
                d0, d1 = s0[ax], s1[ax]
                if d0 == d1:
                    batch_dims.append(d0)
                elif d0.is_static and ax in broadcast_created[args[0]]:
                    batch_dims.append(d1)
                elif d1.is_static and ax in broadcast_created[args[1]]:
                    batch_dims.append(d0)
                else:
                    raise ValueError(
                        f"step {i} (sampled_contract) incompatible batch dims {d0} vs {d1} on axis {ax}"
                    )
            s = (*batch_dims, SymDim(None, shape[-1]))
            broadcast_created[i] = {
                ax
                for ax in range(batch_rank)
                if ax in broadcast_created[args[0]] and ax in broadcast_created[args[1]]
            }
        elif node.op == "reduce":
            src_s = sym_shapes[args[0]]
            red_axes = set(a["axes"])
            s = tuple(d for ax, d in enumerate(src_s) if ax not in red_axes)
            out_ax = 0
            for ax in range(len(src_s)):
                if ax not in red_axes:
                    if ax in broadcast_created[args[0]]:
                        broadcast_created[i].add(out_ax)
                    out_ax += 1
        elif node.op == "einsum":
            # First unify any broadcast-created static axes on shared labels.
            label_sym: dict[str, SymDim] = {}
            for ch, labels in zip(args, a["labels"], strict=True):
                for _ax, (lbl, d) in enumerate(
                    zip(labels, sym_shapes[ch], strict=True)
                ):
                    if not d.is_static:
                        if lbl in label_sym and label_sym[lbl] != d:
                            raise ValueError(
                                f"step {i} (einsum) label {lbl!r} conflicting symbols: {label_sym[lbl]} vs {d}"
                            )
                        label_sym[lbl] = d
            for ch, labels in zip(args, a["labels"], strict=True):
                for ax, lbl in enumerate(labels):
                    if (
                        lbl in label_sym
                        and sym_shapes[ch][ax] != label_sym[lbl]
                        and not _upgrade_broadcast_axis(ch, ax, label_sym[lbl])
                    ):
                        raise ValueError(
                            f"step {i} (einsum) label {lbl!r} mismatch: {sym_shapes[ch][ax]} vs {label_sym[lbl]}"
                        )
            label_dims: dict[str, SymDim] = {}
            for ch, labels in zip(args, a["labels"], strict=True):
                for lbl, d in zip(labels, sym_shapes[ch], strict=True):
                    if lbl in label_dims and label_dims[lbl] != d:
                        raise ValueError(
                            f"step {i} (einsum) label {lbl!r} mismatch: {label_dims[lbl]} vs {d}"
                        )
                    label_dims[lbl] = d
            s = tuple(label_dims[lbl] for lbl in a["output"])
            for out_ax, out_lbl in enumerate(a["output"]):
                if not s[out_ax].is_static:
                    continue
                carriers = [
                    (ch, ch_ax)
                    for ch, labels in zip(args, a["labels"], strict=True)
                    for ch_ax, lbl in enumerate(labels)
                    if lbl == out_lbl
                ]
                if carriers and all(
                    plan.steps[ch].node.spec.size == 0 or ch_ax in broadcast_created[ch]
                    for ch, ch_ax in carriers
                ):
                    broadcast_created[i].add(out_ax)
        elif node.op == "cubic_spline_1d":
            x_s = sym_shapes[args[0]]
            c_s = sym_shapes[args[1]]
            if not all(d.is_static for d in c_s):
                raise ValueError(
                    f"step {i} (cubic_spline_1d) requires a static (M, W, 4) coeffs table"
                )
            s = (*x_s, c_s[1])
            for ax in broadcast_created[args[0]]:
                broadcast_created[i].add(ax)
        elif node.op in ("cholesky", "eigh_values", "eigh_vectors"):
            a_s = sym_shapes[args[0]]
            if not (a_s[-2].is_static and a_s[-1].is_static):
                raise ValueError(
                    f"step {i} ({node.op}) requires static matrix dimensions on the last two axes"
                )
            s = a_s[:-1] if node.op == "eigh_values" else a_s
        elif node.op in ("triangular_solve", "solve"):
            a_s = sym_shapes[args[0]]
            b_s = sym_shapes[args[1]]
            if not (a_s[-2].is_static and a_s[-1].is_static):
                raise ValueError(
                    f"step {i} ({node.op}) requires static matrix dimensions on the last two axes"
                )
            is_vec_rhs = len(b_s) == len(a_s) - 1
            a_batch = a_s[:-2]
            b_batch = b_s[:-1] if is_vec_rhs else b_s[:-2]
            if a_batch != b_batch:
                raise ValueError(
                    f"step {i} ({node.op}) symbolic batch shape mismatch: "
                    f"matrix batch {a_batch} vs RHS batch {b_batch}"
                )
            if not b_s[-1 if is_vec_rhs else -2].is_static:
                raise ValueError(
                    f"step {i} ({node.op}) requires static RHS row dimension"
                )
            if not is_vec_rhs and not b_s[-1].is_static:
                raise ValueError(
                    f"step {i} ({node.op}) requires static RHS column count"
                )
            s = b_s
        elif node.op in ("prng_uniform", "prng_normal"):
            s = tuple(SymDim(None, d) for d in shape)
        elif node.op in ("external_call", "external_call_out"):
            out_sym_attr = a.get("output_sym_shape")
            if out_sym_attr is not None:
                dims_ext: list[SymDim] = []
                for ax, (sym_nm, fac) in enumerate(out_sym_attr):
                    d_ext = SymDim(sym_nm, int(fac))
                    if d_ext.sym is not None:
                        if d_ext.sym not in symbol_set:
                            raise ValueError(
                                f"step {i} ({node.op}): unknown symbol "
                                f"{d_ext.sym!r} not in symbol_order"
                            )
                        if d_ext.sym not in trace_extents:
                            if shape[ax] % d_ext.factor != 0:
                                raise ValueError(
                                    f"step {i} ({node.op}) axis {ax} extent "
                                    f"{shape[ax]} is not divisible by factor {d_ext.factor}"
                                )
                            trace_extents[d_ext.sym] = shape[ax] // d_ext.factor
                    dims_ext.append(d_ext)
                s = tuple(dims_ext)
            else:
                ref_steps = (
                    (args[0], *plan.steps[args[0]].inputs)
                    if node.op == "external_call_out"
                    else args
                )
                exact_match = next(
                    (
                        sym_shapes[ch]
                        for ch in ref_steps
                        if plan.steps[ch].node.spec.indices == node.spec.indices
                    ),
                    None,
                )
                if exact_match is not None:
                    s = exact_match
                else:
                    dims_inferred: list[SymDim] = []
                    for ax, dim_len in enumerate(shape):
                        out_dom = node.spec.indices[ax].domain
                        dom_cands = {
                            sym_shapes[ch][in_ax]
                            for ch in ref_steps
                            for in_ax, in_ix in enumerate(
                                plan.steps[ch].node.spec.indices
                            )
                            if in_ix.domain == out_dom
                        }
                        if len(dom_cands) == 1:
                            dims_inferred.append(next(iter(dom_cands)))
                            continue
                        pos_dyn_cands = {
                            sym_shapes[ch][ax]
                            for ch in ref_steps
                            if ax < len(sym_shapes[ch])
                            and not sym_shapes[ch][ax].is_static
                            and sym_shapes[ch][ax].concrete(trace_extents) == dim_len
                        }
                        if len(pos_dyn_cands) == 1:
                            dims_inferred.append(next(iter(pos_dyn_cands)))
                        else:
                            dims_inferred.append(SymDim(None, dim_len))
                    s = tuple(dims_inferred)
        elif node.op == "region_call":
            from .region import region_body_program, region_policy

            body_prog = region_body_program(node)
            pol = region_policy(node)
            body_nodes = body_prog.nodes
            body_node_to_idx: dict[typing.Any, int] = {}
            sub_steps: list[_RegionStepProxy] = []
            sub_input_steps: list[int] = []
            sub_input_step_by_name: dict[str, int] = {}
            for bnd in body_nodes:
                b_idx = len(sub_steps)
                body_node_to_idx[bnd] = b_idx
                b_ops = tuple(body_node_to_idx[ch] for ch in bnd.inputs)
                sub_steps.append(_RegionStepProxy(bnd, b_ops))
                if bnd.op == "input":
                    sub_input_steps.append(b_idx)
                    sub_input_step_by_name[bnd.attrs["name"]] = b_idx
            sub_plan = _RegionPlanProxy(tuple(sub_steps), tuple(sub_input_steps))

            sub_dyn_axes: dict[str, dict[int, DynamicAxisSpec]] = {}
            sub_idx_targets: dict[str, str] = {}
            in_names = a["input_names"]
            for pos, (in_name, ch) in enumerate(zip(in_names, args, strict=True)):
                if in_name not in sub_input_step_by_name:
                    continue
                in_sym = sym_shapes[ch]
                ax_map: dict[int, DynamicAxisSpec] = {}
                for ax_i, sd in enumerate(in_sym):
                    if sd.sym is not None:
                        ax_map[ax_i] = (
                            (sd.sym, sd.factor) if sd.factor != 1 else sd.sym
                        )
                if ax_map:
                    sub_dyn_axes[in_name] = ax_map
                if ch in map_target_sym and len(map_target_sym[ch]) == 1:
                    t_sd = next(iter(map_target_sym[ch]))
                    if t_sd.sym is not None and t_sd.factor == 1:
                        sub_idx_targets[in_name] = t_sd.sym
                elif (
                    pol.node_sym is not None
                    and pol.node_sym in symbol_set
                    and pos in (pol.dst_idx_input, pol.src_idx_input)
                ):
                    sub_idx_targets[in_name] = pol.node_sym

            sub_sym_shapes, sub_extents, sub_map_targets = (
                _propagate_symbolic_shapes_impl(
                    sub_plan,
                    sub_dyn_axes,
                    symbol_order,
                    index_target_symbols=sub_idx_targets or None,
                    inherited_trace_extents=trace_extents,
                    inherited_space_to_sym=space_to_sym,
                    allow_unused_symbols=True,
                )
            )
            for sym_k, ext_v in sub_extents.items():
                if sym_k in trace_extents and trace_extents[sym_k] != ext_v:
                    raise ValueError(
                        f"step {i} (region_call) inconsistent trace extent for {sym_k!r}: "
                        f"{trace_extents[sym_k]} vs {ext_v}"
                    )
                trace_extents[sym_k] = ext_v
            for in_name, ch in zip(in_names, args, strict=True):
                sub_st = sub_input_step_by_name.get(in_name)
                if sub_st is not None and sub_st in sub_map_targets:
                    map_target_sym.setdefault(ch, set()).update(sub_map_targets[sub_st])
            out_names = a["output_names"]
            out_syms = tuple(
                sub_sym_shapes[body_node_to_idx[body_prog.outputs[onm]]]
                for onm in out_names
            )
            region_out_sym_shapes[i] = out_syms
            s = out_syms[0]
        elif node.op == "region_out":
            parent_step = args[0]
            out_idx = int(a["output_index"])
            s = region_out_sym_shapes[parent_step][out_idx]
        elif node.op in ("conv_nd", "conv_nd_transpose"):
            x_s = sym_shapes[args[0]]
            w_s = sym_shapes[args[1]]
            if not all(d.is_static for d in x_s[1:]) or not all(
                d.is_static for d in w_s
            ):
                raise ValueError(
                    f"step {i} ({node.op}) requires static channel and spatial dimensions"
                )
            out_ch = w_s[0] if node.op == "conv_nd" else w_s[1]
            s = (x_s[0], out_ch, *(SymDim(None, d) for d in shape[2:]))
        elif node.op == "runtime_indexed_select":
            src_step = args[0]
            maps_sel = args[1:]
            map_s = sym_shapes[maps_sel[0]]
            for extra_map in maps_sel[1:]:
                if sym_shapes[extra_map] != map_s:
                    raise ValueError(
                        f"step {i} (runtime_indexed_select) maps have mismatched shapes"
                    )
            for ax, mapping in zip(a["axes"], maps_sel, strict=True):
                src_dim = sym_shapes[src_step][ax]
                if src_dim.is_static and ax in broadcast_created[src_step]:
                    targets = map_target_sym.get(mapping, set())
                    unresolved = [
                        t
                        for t in targets
                        if t.sym is not None
                        and t.sym not in trace_extents
                        and t.factor == 1
                    ]
                    if len(unresolved) == 1 and len(targets) == 1:
                        t_new = unresolved[0]
                        assert t_new.sym is not None
                        trace_extents[t_new.sym] = src_dim.factor
                        _upgrade_broadcast_axis(src_step, ax, t_new)
                    else:
                        matching_sym = {
                            t
                            for t in targets
                            if not t.is_static
                            and t.sym in trace_extents
                            and t.concrete(trace_extents) == src_dim.factor
                        }
                        if len(matching_sym) == 1 and len(targets) == 1:
                            _upgrade_broadcast_axis(
                                src_step, ax, next(iter(matching_sym))
                            )
                map_target_sym.setdefault(mapping, set()).add(sym_shapes[src_step][ax])
            src_s = sym_shapes[src_step]
            selected = set(a["axes"])
            s = (map_s[0],) + tuple(
                d for ax, d in enumerate(src_s) if ax not in selected
            )
        elif node.op == "runtime_indexed_max":
            init_step, src_step = args[0], args[1]
            maps_max = args[2:]
            init_s = list(sym_shapes[init_step])
            src_s = sym_shapes[src_step]
            selected_axes = tuple(a["axes"])
            selected_set = set(selected_axes)
            # Validate every index map matches the source domain symbolically so
            # the scatter loop cannot read past a differently-sized map.
            for mapping in maps_max:
                if sym_shapes[mapping][0] != src_s[0]:
                    if (
                        src_s[0].is_static
                        and not sym_shapes[mapping][0].is_static
                        and _upgrade_broadcast_axis(src_step, 0, sym_shapes[mapping][0])
                    ):
                        src_s = sym_shapes[src_step]
                    else:
                        raise ValueError(
                            f"step {i} (runtime_indexed_max) map step {mapping} domain "
                            f"{sym_shapes[mapping][0]} does not match source domain {src_s[0]}"
                        )
            # Validate unselected source axes match initializer destination axes.
            src_ax = 1
            for ax in range(len(init_s)):
                if ax in selected_set:
                    continue
                if init_s[ax] != src_s[src_ax]:
                    if (
                        init_s[ax].is_static
                        and not src_s[src_ax].is_static
                        and _upgrade_broadcast_axis(init_step, ax, src_s[src_ax])
                    ):
                        init_s[ax] = src_s[src_ax]
                    elif (
                        src_s[src_ax].is_static
                        and not init_s[ax].is_static
                        and _upgrade_broadcast_axis(src_step, src_ax, init_s[ax])
                    ):
                        src_s = sym_shapes[src_step]
                    else:
                        raise ValueError(
                            f"step {i} (runtime_indexed_max) unselected axis {ax} "
                            f"initializer dim {init_s[ax]} does not match source dim "
                            f"{src_s[src_ax]}"
                        )
                src_ax += 1
            for ax, mapping in zip(selected_axes, maps_max, strict=True):
                if init_s[ax].is_static:
                    resolved, upgradeable = _resolve_scatter_target_axis(
                        i,
                        "runtime_indexed_max",
                        ax,
                        shape[ax],
                        node.spec.indices[ax].space.name,
                        mapping,
                    )
                    if not resolved.is_static:
                        if _upgrade_broadcast_axis(init_step, ax, resolved):
                            init_s[ax] = resolved
                        else:
                            raise ValueError(
                                f"step {i} (runtime_indexed_max) axis {ax} cannot bind "
                                f"static initializer dim {init_s[ax]} to {resolved}"
                            )
                    elif upgradeable and ax in broadcast_created[init_step]:
                        broadcast_created[i].add(ax)
                if ax not in broadcast_created[i]:
                    map_target_sym.setdefault(mapping, set()).add(init_s[ax])
            s = tuple(init_s)
        elif node.op == "runtime_indexed_scatter_add":
            src_step = args[0]
            src_s = sym_shapes[src_step]
            maps_sc = args[1:]
            selected_axes = tuple(a["axes"])
            selected_set = set(selected_axes)
            axis_to_map = dict(zip(selected_axes, maps_sc, strict=True))
            # Validate every index map matches the source domain symbolically.
            for mapping in maps_sc:
                if sym_shapes[mapping][0] != src_s[0]:
                    if (
                        src_s[0].is_static
                        and not sym_shapes[mapping][0].is_static
                        and _upgrade_broadcast_axis(src_step, 0, sym_shapes[mapping][0])
                    ):
                        src_s = sym_shapes[src_step]
                    else:
                        raise ValueError(
                            f"step {i} (runtime_indexed_scatter_add) map step {mapping} domain "
                            f"{sym_shapes[mapping][0]} does not match source domain {src_s[0]}"
                        )
            dims_out: list[SymDim] = []
            src_ax = 1
            for ax, d in enumerate(shape):
                if ax in selected_set:
                    mapping = axis_to_map[ax]
                    resolved, upgradeable = _resolve_scatter_target_axis(
                        i,
                        "runtime_indexed_scatter_add",
                        ax,
                        d,
                        node.spec.indices[ax].space.name,
                        mapping,
                    )
                    dims_out.append(resolved)
                    if upgradeable:
                        broadcast_created[i].add(ax)
                    else:
                        map_target_sym.setdefault(mapping, set()).add(resolved)
                else:
                    dims_out.append(src_s[src_ax])
                    if src_ax in broadcast_created[args[0]]:
                        broadcast_created[i].add(ax)
                    src_ax += 1
            s = tuple(dims_out)
        elif node.op == "runtime_cartesian_select":
            src_step = args[0]
            axis_to_map = dict(zip(a["axes"], args[1:], strict=True))
            for ax, mapping in axis_to_map.items():
                src_dim = sym_shapes[src_step][ax]
                if src_dim.is_static and ax in broadcast_created[src_step]:
                    targets = map_target_sym.get(mapping, set())
                    unresolved = [
                        t
                        for t in targets
                        if t.sym is not None
                        and t.sym not in trace_extents
                        and t.factor == 1
                    ]
                    if len(unresolved) == 1 and len(targets) == 1:
                        t_new = unresolved[0]
                        assert t_new.sym is not None
                        trace_extents[t_new.sym] = src_dim.factor
                        _upgrade_broadcast_axis(src_step, ax, t_new)
                    else:
                        matching_sym = {
                            t
                            for t in targets
                            if not t.is_static
                            and t.sym in trace_extents
                            and t.concrete(trace_extents) == src_dim.factor
                        }
                        if len(matching_sym) == 1 and len(targets) == 1:
                            _upgrade_broadcast_axis(
                                src_step, ax, next(iter(matching_sym))
                            )
                map_target_sym.setdefault(mapping, set()).add(sym_shapes[src_step][ax])
            src_s = sym_shapes[src_step]
            s = tuple(
                sym_shapes[axis_to_map[ax]][0] if ax in axis_to_map else src_s[ax]
                for ax in range(len(shape))
            )
        elif node.op == "runtime_cartesian_scatter_add":
            src_s = sym_shapes[args[0]]
            selected_axes = tuple(a["axes"])
            selected_set = set(selected_axes)
            axis_to_map = dict(zip(selected_axes, args[1:], strict=True))
            # Validate each Cartesian map matches its corresponding source axis domain.
            for ax, mapping in axis_to_map.items():
                if sym_shapes[mapping][0] != src_s[ax]:
                    raise ValueError(
                        f"step {i} (runtime_cartesian_scatter_add) map step {mapping} domain "
                        f"{sym_shapes[mapping][0]} does not match source axis {ax} dim {src_s[ax]}"
                    )
            dims_out = []
            for ax, d in enumerate(shape):
                if ax in selected_set:
                    mapping = axis_to_map[ax]
                    resolved, upgradeable = _resolve_scatter_target_axis(
                        i,
                        "runtime_cartesian_scatter_add",
                        ax,
                        d,
                        node.spec.indices[ax].space.name,
                        mapping,
                    )
                    dims_out.append(resolved)
                    if upgradeable:
                        broadcast_created[i].add(ax)
                    else:
                        map_target_sym.setdefault(mapping, set()).add(resolved)
                else:
                    dims_out.append(src_s[ax])
                    if ax in broadcast_created[args[0]]:
                        broadcast_created[i].add(ax)
            s = tuple(dims_out)
        else:
            raise ValueError(
                f"unsupported primitive in symbolic shape propagation: {node.op}"
            )

        # Propagate index-map target symbols through pure int64 views
        # (e.g. `edge_index[1]` -> slice + reshape of a 2D `(2, E)` int64 input).
        if (
            node.spec.dtype == "int64"
            and node.op in ("slice", "reshape", "transpose", "broadcast", "gather")
            and args
            and args[0] in map_target_sym
        ):
            map_target_sym.setdefault(i, set()).update(map_target_sym[args[0]])

        # Validate linearity and exact trace-shape agreement.
        _sym_product(s)
        concrete = tuple(d.concrete(trace_extents) for d in s)
        if concrete != shape:
            raise ValueError(
                f"step {i} ({node.op}) symbolic shape {s} evaluates to {concrete}, "
                f"expected trace shape {shape}"
            )
        sym_shapes.append(s)

    if not allow_unused_symbols:
        missing_syms = [s for s in symbol_order if s not in trace_extents]
        if missing_syms:
            raise ValueError(f"unused symbols in symbol_order: {missing_syms}")

    return sym_shapes, trace_extents, map_target_sym


def _pack_static_arena(
    plan: typing.Any,
    is_dynamic_step: list[bool],
    uniform_constants: typing.Mapping[int, typing.Any],
    *,
    pinned_static_steps: typing.AbstractSet[int] = frozenset(),
) -> tuple[dict[int, int], dict[int, int], int]:
    """Assign 16-byte-aligned static-arena offsets for all static steps and index tables.

    Pinned index tables, static inputs/constants, and load-time static steps
    occupy a contiguous prefix at fixed offsets so external weight/table layout
    is preserved verbatim. Reusable static intermediates are packed above that
    prefix via :func:`pack_arena_intervals` for minimum peak footprint.
    """
    step_offsets: dict[int, int] = {}
    table_offsets: dict[int, int] = {}
    pinned_end = 0

    def _alloc_pinned(nbytes: int) -> int:
        nonlocal pinned_end
        if nbytes == 0:
            return 0
        aligned = (nbytes + 15) & ~15
        offset = pinned_end
        pinned_end += aligned
        return offset

    # Pin index tables for the entire plan lifetime.
    for i, step in enumerate(plan.steps):
        table_vals = _index_table_values(step.node)
        if table_vals:
            table_offsets[i] = _alloc_pinned(len(table_vals) * 8)

    # Allocate all full-lifetime pinned tensors (inputs, constants, and
    # load-time static steps) BEFORE reusable intermediates so earlier expired
    # runtime tensors can never overlap a later-numbered pinned tensor.
    static_steps: list[tuple[int, int, bool]] = []
    for i, step in enumerate(plan.steps):
        if step.virtual or is_dynamic_step[i] or i in uniform_constants:
            continue
        node = step.node
        nbytes = int(node.spec.size * node.spec.itemsize)
        is_pinned = node.op in ("input", "constant") or i in pinned_static_steps
        static_steps.append((i, nbytes, is_pinned))

    for i, nbytes, is_pinned in static_steps:
        if is_pinned:
            step_offsets[i] = _alloc_pinned(nbytes)

    reusable_intervals: list[ArenaInterval[int]] = []
    for i, nbytes, is_pinned in static_steps:
        if is_pinned:
            continue
        if nbytes == 0:
            step_offsets[i] = 0
            continue
        first_phase = (
            int(plan.steps[i].inputs[0])
            if plan.steps[i].node.op in ("external_call_out", "region_out")
            else i
        )
        reusable_intervals.append(
            ArenaInterval(
                key=i,
                aligned_bytes=(nbytes + 15) & ~15,
                first_phase=first_phase,
                last_phase=max(first_phase, int(plan.steps[i].last_use)),
            )
        )

    packed = pack_arena_intervals(
        reusable_intervals, alignment=16, base_offset=pinned_end
    )
    step_offsets.update(packed.offsets)
    return step_offsets, table_offsets, packed.total_bytes


def _gemm_sym_dims(
    plan: typing.Any,
    i: int,
    sym_shapes: list[tuple[SymDim, ...]],
) -> tuple[SymDim, SymDim, SymDim, SymDim]:
    """Compute symbolic (batch, m, n, k) for a direct GEMM einsum step."""
    step = plan.steps[i]
    node = step.node
    g = gemm_contract(node)
    if g is None:
        raise ValueError("direct GEMM step missing GemmContract")
    domains: dict[str, SymDim] = {}
    for ch, labels in zip(step.inputs, node.attrs["labels"], strict=True):
        domains.update(zip(labels, sym_shapes[ch], strict=True))
    left_labels, right_labels = node.attrs["labels"]
    out_labels = node.attrs["output"]
    left_set = set(left_labels)
    right_set = set(right_labels)
    out_set = set(out_labels)
    batch_lbls = [lbl for lbl in out_labels if lbl in left_set and lbl in right_set]
    m_lbls = [lbl for lbl in out_labels if lbl in left_set and lbl not in right_set]
    n_lbls = [lbl for lbl in out_labels if lbl in right_set and lbl not in left_set]
    k_lbls = [lbl for lbl in left_labels if lbl in right_set and lbl not in out_set]
    b_dim = _sym_product([domains[lbl] for lbl in batch_lbls])
    m_dim = _sym_product([domains[lbl] for lbl in m_lbls])
    n_dim = _sym_product([domains[lbl] for lbl in n_lbls])
    k_dim = _sym_product([domains[lbl] for lbl in k_lbls])
    return b_dim, m_dim, n_dim, k_dim


def pack_dynamic_weights_blob(
    plan: typing.Any,
    manifest: dict[str, typing.Any],
    weight_feeds: typing.Mapping[str, typing.Any] | None = None,
) -> bytes:
    """Serialize non-uniform constants, index tables, and external weights into a single blob.

    Shared by the CPU/WASM, WebGPU, and CUDA dynamic-extent emitters so all backends
    consume byte-identical ``weights.bin`` artifacts and SHA-256 digests.
    """
    import struct
    from fractions import Fraction

    weights = dict(weight_feeds or {})
    output_step_set = {idx for _, idx in plan.outputs}
    ptr_materialized_inputs = {
        ch for st in plan.steps if st.node.op in _PTR_OPERAND_OPS for ch in st.inputs
    }
    blob_parts: list[bytes] = []
    for step_idx, step in enumerate(plan.steps):
        node = step.node
        is_unif, _ = _uniform_constant_value(node)
        if (
            node.op == "constant"
            and node.spec.size
            and (
                not is_unif
                or step_idx in output_step_set
                or step_idx in ptr_materialized_inputs
            )
        ):
            dt = node.spec.dtype
            vals = node.attrs["values"]
            if dt == "bool":
                blob_parts.append(bytes(1 if v else 0 for v in vals))
            elif dt == "int64":
                blob_parts.append(
                    struct.pack(f"<{len(vals)}q", *(int(v) for v in vals))
                )
            elif dt == "float32":
                blob_parts.append(
                    struct.pack(
                        f"<{len(vals)}f", *(float(Fraction(*pair)) for pair in vals)
                    )
                )
            else:
                blob_parts.append(
                    struct.pack(
                        f"<{len(vals)}d", *(float(Fraction(*pair)) for pair in vals)
                    )
                )
        table_vals = _index_table_values(node)
        if table_vals:
            blob_parts.append(
                struct.pack(f"<{len(table_vals)}q", *(int(v) for v in table_vals))
            )

    weight_entries = manifest["weights_bin"]["weights"]
    if weight_entries:
        import numpy as np  # noqa: TID251
    for entry in weight_entries:
        name = entry["name"]
        raw_input = weights[name]
        dtype = entry["dtype"]
        storage_dtype = entry["storage_dtype"]
        raw_arr = np.asarray(raw_input)
        if dtype == "int64" and raw_arr.dtype != np.dtype("int64"):
            raise ValueError(f"weight {name!r} must be an int64 array")
        arr = np.asarray(raw_arr, dtype=np.dtype(dtype))
        if list(arr.shape) != entry["shape"]:
            raise ValueError(
                f"weight {name!r} shape mismatch: expected {entry['shape']}, got {list(arr.shape)}"
            )
        if dtype in ("float32", "float64") and not np.all(np.isfinite(arr)):
            raise ValueError(f"weight {name!r} contains non-finite values")
        if storage_dtype == "float16":
            packed = np.asarray(arr, dtype=np.float16)
            if not np.all(np.isfinite(packed)):
                raise ValueError(
                    f"weight {name!r} overflows float16 representation; use weight_storage_dtype='float32'"
                )
            raw = packed.tobytes()
        else:
            raw = arr.tobytes()
        if len(raw) != entry["blob_nbytes"]:
            raise ValueError(
                f"weight {name!r} byte length mismatch: expected {entry['blob_nbytes']}, got {len(raw)}"
            )
        blob_parts.append(raw)

    weights_blob = b"".join(blob_parts)
    if len(weights_blob) != manifest["weights_bin"]["nbytes"]:
        raise AssertionError("packed dynamic weights blob byte count mismatch")
    manifest["weights_bin"]["sha256"] = hashlib.sha256(weights_blob).hexdigest()
    return weights_blob
