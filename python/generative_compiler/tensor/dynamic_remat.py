"""Backwards-compatibility shim for :mod:`generative_compiler.ad.dynamic_remat`.

The canonical implementation lives in :mod:`generative_compiler.ad.dynamic_remat`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.dynamic_remat``
imports and downstream build-system source tracking."""

from __future__ import annotations

import typing

from ..ad import dynamic_remat as _impl
from ..ad.dynamic_remat import (
    _CHEAP_ALU_OPS,  # noqa: F401
    _HIGH_COST_EW_OPS,  # noqa: F401
    _TRIVIAL_VIEW_OPS,  # noqa: F401
    AllowEinsumMode,
    _compute_fused_remat_roofline_ai,  # noqa: F401
    _compute_peak_bpu,  # noqa: F401
    _compute_phases,  # noqa: F401
    _dce_steps,  # noqa: F401
    _derive_tier0_remat_budgets,  # noqa: F401
    _dinic_min_cut,  # noqa: F401
    _emit_remat_cone_dfs,  # noqa: F401
    _find_fusable_phase_remat_einsums,  # noqa: F401
    _infer_step_sym_shapes,  # noqa: F401
    _is_fused_einsum_remat_enabled,  # noqa: F401
    _is_materialized_view,  # noqa: F401
    _per_unit_einsum_macs,  # noqa: F401
    _pick_fanout_symbol,  # noqa: F401
    _remat_op_flops,  # noqa: F401
    rematerialize_long_lived_dynamic_steps,
)

__all__ = [
    "AllowEinsumMode",
    "rematerialize_long_lived_dynamic_steps",
]


def __getattr__(name: str) -> typing.Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
