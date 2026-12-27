"""Direct JAX ``ClosedJaxpr`` -> TensorIR -> dynamic ``(N, E)`` MLIP AOT tracing bridge.

Compiles unmodified JAX / Flax / Haiku / Equinox / GRACE / JAX-MD edge-graph
models into the exact same dynamic ``(N, E)``
:class:`~generative_compiler.mlip.array_api_trace.TracedMlipProgram` and
:class:`~generative_compiler.mlip.spec.MlipModelSpec` contract used by CUDA,
CPU, WASM, and WebGPU AOT emitters — with zero Array-API boilerplate and zero
JAX runtime dependency inside the compiled shared library.
"""

from __future__ import annotations

import inspect
import typing

import numpy as np

from ..array_api.array import SymbolicArray
from ..mlip.array_api_trace import (
    ArrayApiTracer,
    TracedMlipProgram,
    build_edge_energy_and_grad_program,
)
from ..mlip.spec import MlipModelSpec
from .lower import JaxprLowerer, _ensure_sym, _require_jax

_PRIMES = (7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107)


def _pick_distinct_prime(avoid: set[int], *, min_val: int = 7) -> int:
    """Pick a prime extent distinct from channel widths, species counts, and spatial dim 3."""
    for p in _PRIMES:
        if p >= min_val and p not in avoid:
            return p
    cand = max(min_val, max(avoid, default=min_val) + 1)
    while True:
        if cand not in avoid and all(cand % d != 0 for d in range(2, int(cand**0.5) + 1)):
            return cand
        cand += 1


def _infer_arity(fn: typing.Callable[..., typing.Any]) -> int:
    """Determine whether ``fn`` expects 4 or 6 positional edge-graph arguments."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return 4
    params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()):
        return 4
    return 6 if len(params) >= 6 else 4


def trace_jax_edge_mlip(
    fn: typing.Callable[..., typing.Any],
    *,
    rcut: float,
    species: typing.Sequence[str],
    architecture: str = "jax-mlip",
    trace_n_atoms: int | None = None,
    trace_n_edges: int | None = None,
    edge_dtype: str = "float32",
    include_src_idx: bool = True,
    weight_min_elements: int = 1,
    training_level: str = "",
    auto_tabulate_radial_rcut: float | None = None,
    auto_tabulate_spline_step: float = 0.01,
    extra_metadata: dict[str, typing.Any] | None = None,
) -> tuple[TracedMlipProgram, MlipModelSpec]:
    """Trace a pure JAX / Flax edge-graph MLIP directly into a dynamic ``(N, E)`` TensorIR program.

    Callers write zero Array-API code: pass any JAX-traceable callable (e.g.
    ``lambda ev, di, si, dt: module.apply(variables, ev, di, si, dt)``) taking
    either 4 positional arguments ``(edge_vec, dst_idx, src_idx, dst_type)`` or
    6 positional arguments ``(edge_vec, dst_idx, src_idx, dst_type, dst_type_e, src_type_e)``
    and returning ``total_energy`` (scalar) or ``(total_energy, atom_energy)``.

    The returned ``(TracedMlipProgram, MlipModelSpec)`` includes symbolic
    reverse-mode AD for conservative forces ``-dE/dR`` and virials and compiles
    directly via :func:`generative_compiler.mlip.cuda_export.compile_mlip_cuda_bundle`
    into a zero-JAX native CUDA / CPU / WASM shared library.
    """
    jax = _require_jax()
    import jax.numpy as jnp

    species_tuple = tuple(str(s) for s in species)
    if not species_tuple:
        raise ValueError("species must contain at least one element symbol")
    rc = float(rcut)
    if rc <= 0.0:
        raise ValueError(f"rcut must be strictly positive, got {rc}")
    if edge_dtype not in ("float32", "float64"):
        raise ValueError(f"edge_dtype must be 'float32' or 'float64', got {edge_dtype!r}")

    n_species = len(species_tuple)
    avoid = {1, 2, 3, 4, 8, 16, 32, 64, 128, 256, n_species}
    n_tr = int(trace_n_atoms) if trace_n_atoms is not None else _pick_distinct_prime(avoid, min_val=7)
    avoid.add(n_tr)
    e_tr = int(trace_n_edges) if trace_n_edges is not None else _pick_distinct_prime(avoid, min_val=max(17, n_tr + 2))
    if n_tr == e_tr:
        raise ValueError(f"trace_n_atoms ({n_tr}) and trace_n_edges ({e_tr}) must be distinct")

    arity = _infer_arity(fn)
    np_dt = np.float64 if edge_dtype == "float64" else np.float32

    # Construct concrete CPU trace inputs with valid in-cutoff edge vectors so
    # radial cutoffs and smooth L2 norms are exercised without NaNs or div-by-zero.
    rng = np.random.default_rng(42)
    dirs = rng.normal(size=(e_tr, 3))
    dirs /= np.maximum(np.linalg.norm(dirs, axis=-1, keepdims=True), 1e-6)
    radii = rng.uniform(0.25 * rc, 0.85 * rc, size=(e_tr, 1))
    ex_edge_vec = jnp.asarray((dirs * radii).astype(np_dt))
    ex_dst_idx = jnp.asarray(np.arange(e_tr, dtype=np.int32) % n_tr)
    ex_src_idx = jnp.asarray((np.arange(e_tr, dtype=np.int32) + 1) % n_tr)
    ex_dst_type = jnp.asarray(np.arange(n_tr, dtype=np.int32) % n_species)
    ex_dst_type_e = ex_dst_type[ex_dst_idx]
    ex_src_type_e = ex_dst_type[ex_src_idx]

    def _traced_entry(
        ev: typing.Any,
        di: typing.Any,
        si: typing.Any,
        dt: typing.Any,
        dte: typing.Any,
        ste: typing.Any,
    ) -> typing.Any:
        if arity >= 6:
            return fn(ev, di, si, dt, dte, ste)
        return fn(ev, di, si, dt)

    closed_jaxpr = jax.make_jaxpr(_traced_entry)(
        ex_edge_vec, ex_dst_idx, ex_src_idx, ex_dst_type, ex_dst_type_e, ex_src_type_e
    )

    tracer = ArrayApiTracer(weight_min_elements=weight_min_elements)
    edge_vec = tracer.register_input("edge_vec", (e_tr, 3), dtype=edge_dtype, differentiable=True)
    dst_idx = tracer.register_input("dst_idx", (e_tr,), dtype="int64")
    src_idx = tracer.register_input("src_idx", (e_tr,), dtype="int64")
    dst_type = tracer.register_input("dst_type", (n_tr,), dtype="int64", value_bound=n_species)
    dst_type_e = tracer.register_input("dst_type_e", (e_tr,), dtype="int64", value_bound=n_species)
    src_type_e = tracer.register_input("src_type_e", (e_tr,), dtype="int64", value_bound=n_species)
    tracer.register_gather_alias(dst_type, dst_idx, dst_type_e)
    tracer.register_gather_alias(dst_type, src_idx, src_type_e)

    # Zero anchors carry the exact symbolic dynamic axes (E,) and (N,) so any
    # broadcast_in_dim zero buffers (e.g. scatter-add / segment_sum targets)
    # inherit the dynamic SymDim rather than freezing to a static constant axis.
    with tracer.activate():
        zero_e = tracer.sum(edge_vec, axis=-1) * 0.0
        zero_n = tracer.scatter_add(
            tracer.zeros((n_tr,), dtype=edge_dtype), dst_idx, zero_e, axis=0
        )
        lowerer = JaxprLowerer(
            closed_jaxpr,
            tracer,
            default_float_dtype=edge_dtype,
            sym_zero_anchors=(zero_e, zero_n),
            nonneg_indices=(dst_idx, src_idx, dst_type, dst_type_e, src_type_e),
        )
        out = lowerer.run(edge_vec, dst_idx, src_idx, dst_type, dst_type_e, src_type_e)

    if isinstance(out, tuple):
        if len(out) != 2:
            raise ValueError(
                f"JAX MLIP must return total_energy or (total_energy, atom_energy); "
                f"got tuple of length {len(out)}"
            )
        total_energy = _ensure_sym(tracer, out[0], dtype=edge_dtype)
        atom_energy = _ensure_sym(tracer, out[1], dtype=edge_dtype) if out[1] is not None else None
    else:
        total_energy = _ensure_sym(tracer, out, dtype=edge_dtype)
        atom_energy = None

    if isinstance(total_energy, SymbolicArray) and total_energy.ndim > 0:
        total_energy = tracer.sum(total_energy)

    dyn_axes: dict[str, dict[int, str]] = {
        "edge_vec": {0: "E"},
        "dst_idx": {0: "E"},
        "dst_type": {0: "N"},
        "dst_type_e": {0: "E"},
        "src_type_e": {0: "E"},
    }
    index_targets: dict[str, str] = {"dst_idx": "N"}
    if include_src_idx:
        dyn_axes["src_idx"] = {0: "E"}
        index_targets["src_idx"] = "N"

    traced = build_edge_energy_and_grad_program(
        total_energy,
        atom_energy_node=atom_energy,
        edge_vec_name="edge_vec",
        weight_feeds=tracer.weights,
        dynamic_axes=dyn_axes,
        symbol_order=("N", "E"),
        index_target_symbols=index_targets,
        auto_tabulate_radial_rcut=auto_tabulate_radial_rcut,
        auto_tabulate_spline_step=auto_tabulate_spline_step,
    )
    spec = MlipModelSpec(
        architecture=str(architecture),
        type_map=species_tuple,
        rcut=rc,
        training_level=str(training_level),
        extra_metadata=dict(extra_metadata or {}),
    )
    return traced, spec
