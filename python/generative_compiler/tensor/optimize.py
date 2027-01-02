"""Backwards-compatibility shim for :mod:`generative_compiler.opt.optimize`.

The canonical implementation lives in :mod:`generative_compiler.opt.optimize`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.optimize``
imports and downstream build-system source tracking."""

from __future__ import annotations

import typing

from ..opt import optimize as _impl
from ..opt.optimize import (
    PASSES,
    PRODUCTION_BACKENDS,
    _bound_add_liveness,  # noqa: F401
    _canonicalize_algebra,  # noqa: F401
    _canonicalize_contraction_sharing,  # noqa: F401
    _canonicalize_contractions,  # noqa: F401
    _canonicalize_view,  # noqa: F401
    _eliminate_sym_transposes,  # noqa: F401
    _factor_distributive_contractions,  # noqa: F401
    _fold,  # noqa: F401
    _is_direct_gemm_layout_labels,  # noqa: F401
    _is_packed_gemm_labels,  # noqa: F401
    _is_representable_fraction,  # noqa: F401
    _normalize_algebraic_adds,  # noqa: F401
    _prune_ad_zero_branches,  # noqa: F401
    _tensor_effect,  # noqa: F401
    _value_number,  # noqa: F401
    canonicalize_rational_powers,
    fold_static_weight_subgraphs,
    optimize,
    prepare_for_backend,
    prune_ad_zero_branches,
    rewrite,
)

__all__ = [
    "PASSES",
    "PRODUCTION_BACKENDS",
    "canonicalize_rational_powers",
    "fold_static_weight_subgraphs",
    "optimize",
    "prepare_for_backend",
    "prune_ad_zero_branches",
    "rewrite",
]


def __getattr__(name: str) -> typing.Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
