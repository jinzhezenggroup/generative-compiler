"""Backward-compatible MLIP tracing module.

The model-agnostic :class:`ArrayApiTracer` now lives canonically in
:mod:`generative_compiler.array_api.tracer`. The MLIP-specific
:class:`TracedMlipProgram` and graph builders have migrated to
``generativemd.compiler.array_api_trace``; this module is retained in
``generative-compiler`` during the transition window for backwards
compatibility.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, field

from generative_compiler.array_api._symbolic_int import (
    DeferredIntGather as DeferredIntGather,
)
from generative_compiler.array_api._symbolic_int import (
    _compute_sliced_shape as _compute_sliced_shape,
)
from generative_compiler.array_api._symbolic_int import (
    _DeferredBoolAsInt as _DeferredBoolAsInt,
)
from generative_compiler.array_api._symbolic_int import (
    _DeferredIntGather as _DeferredIntGather,
)
from generative_compiler.array_api._symbolic_int import (
    _DeferredIntMasked as _DeferredIntMasked,
)
from generative_compiler.array_api._symbolic_int import (
    _DeferredIntSlice as _DeferredIntSlice,
)
from generative_compiler.array_api._symbolic_int import (
    _DeferredIntStaticTake as _DeferredIntStaticTake,
)
from generative_compiler.array_api._symbolic_int import (
    _DeferredIntTile as _DeferredIntTile,
)
from generative_compiler.array_api._symbolic_int import (
    _DeferredPairIndex as _DeferredPairIndex,
)
from generative_compiler.array_api._symbolic_int import (
    _IntExprMixin as _IntExprMixin,
)
from generative_compiler.array_api._symbolic_int import (
    _is_int64_like as _is_int64_like,
)
from generative_compiler.array_api._symbolic_int import (
    _SymbolicIntStack as _SymbolicIntStack,
)
from generative_compiler.array_api.array import SymbolicArray as SymbolicArray
from generative_compiler.array_api.tracer import (
    _FINITE_NEG_INF_F32 as _FINITE_NEG_INF_F32,
)
from generative_compiler.array_api.tracer import (
    _FINITE_NEG_INF_F64 as _FINITE_NEG_INF_F64,
)
from generative_compiler.array_api.tracer import (
    _MISSING as _MISSING,
)
from generative_compiler.array_api.tracer import (
    _TRACE_PATCH_LOCK as _TRACE_PATCH_LOCK,
)
from generative_compiler.array_api.tracer import (
    TRACE_PATCH_LOCK as TRACE_PATCH_LOCK,
)
from generative_compiler.array_api.tracer import (
    ArrayApiTracer as ArrayApiTracer,
)
from generative_compiler.array_api.tracer import (
    _norm_dtype as _norm_dtype,
)
from generative_compiler.array_api.tracer import (
    _to_exact_scalar as _to_exact_scalar,
)
from generative_compiler.array_api.tracer import (
    _TracerLinalg as _TracerLinalg,
)

if typing.TYPE_CHECKING:
    import numpy as np

    from generative_compiler.tensor import Program
    from generative_compiler.tensor.export import AbiBridge, ExportTarget

    from .spec import MlipModelSpec


@dataclass(frozen=True)
class TracedMlipProgram:
    """Traced TensorIR energy + conservative force program and externalized weights."""

    program: Program
    weight_feeds: dict[str, np.ndarray]
    dynamic_axes: dict[str, dict[int, str | tuple[str, int]]]
    symbol_order: tuple[str, ...]
    seed_input_name: str
    index_target_symbols: dict[str, str] = field(default_factory=dict)
    spec: MlipModelSpec | None = None
    pre_moment_push_variant: TracedMlipProgram | None = None
    moment_push_max_k: int = 0

    def default_abi_bridge(
        self,
        targets: tuple[ExportTarget, ...],
        *,
        name: str,
        precision_mode: str = "fp32",
    ) -> AbiBridge | None:
        """Auto-select the matching MLIP C-ABI bridge from graph signature and attached ``spec``."""
        if self.spec is None:
            return None
        from .bridges import lammps_abi_bridge, molecular_abi_bridge

        input_names = {
            nd.attrs["name"] for nd in self.program.nodes if nd.op == "input"
        }
        output_names = set(self.program.outputs)
        is_coord_ef = (
            "coords" in input_names
            and "atype" in input_names
            and "forces" in output_names
        )
        is_coord_hvp = (
            "coords" in input_names and "atype" in input_names and "hvp" in output_names
        )
        if (is_coord_ef or is_coord_hvp) and all(
            t in ("cpu", "wasm", "wasm_mt", "webgpu") for t in targets
        ):
            return molecular_abi_bridge(
                self.spec,
                kind="hvp" if (is_coord_hvp and not is_coord_ef) else "ef",
                exclusive_exports=False,
            )

        is_dense_nlist = (
            "extended_coord" in input_names
            and "energy" in output_names
            and "coord_grad" in output_names
        )
        is_edge_graph = (
            "edge_vec" in input_names
            and "energy" in output_names
            and "edge_grad" in output_names
        )
        if (is_edge_graph or is_dense_nlist) and any(
            t in ("cpu", "cuda", "universal") for t in targets
        ):
            supports_verlet = False
            if "cuda" in targets and is_edge_graph and not is_dense_nlist:
                from .cuda_export import _probe_smooth_cutoff_verlet_safe

                supports_verlet = _probe_smooth_cutoff_verlet_safe(
                    self, float(self.spec.rcut)
                )
            return lammps_abi_bridge(
                self.spec,
                model_id=name,
                precision_mode=precision_mode,
                supports_verlet_skin_reuse=supports_verlet,
                exclusive_exports=False,
            )
        return None


from ._graph_builders import (  # noqa: E402
    _prune_ad_zero_branches as _prune_ad_zero_branches,
)
from ._graph_builders import (  # noqa: E402
    auto_tabulate_1d_radial_subgraphs as auto_tabulate_1d_radial_subgraphs,
)
from ._graph_builders import (  # noqa: E402
    build_dense_nlist_energy_and_grad_program as build_dense_nlist_energy_and_grad_program,
)
from ._graph_builders import (  # noqa: E402
    build_edge_energy_and_grad_program as build_edge_energy_and_grad_program,
)
from ._graph_builders import (  # noqa: E402
    build_edge_training_program as build_edge_training_program,
)
from ._graph_builders import (  # noqa: E402
    build_energy_and_forces_program as build_energy_and_forces_program,
)
from ._graph_builders import (  # noqa: E402
    build_hvp_program as build_hvp_program,
)
from ._graph_builders import (  # noqa: E402
    fold_static_weight_subgraphs as fold_static_weight_subgraphs,
)
from ._graph_builders import (  # noqa: E402
    tabulate_1d_subprogram as tabulate_1d_subprogram,
)
