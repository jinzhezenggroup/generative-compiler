"""Backwards-compatibility shim for :mod:`generative_compiler.backends.cuda.cuda_resident_dynamic_plan`.

The canonical implementation lives in :mod:`generative_compiler.backends.cuda.cuda_resident_dynamic_plan`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.cuda_resident_dynamic_plan``
imports, monkeypatch targets, and downstream build-system source tracking.
"""

from __future__ import annotations

import sys as _sys
import typing as _typing

from ..backends.cuda import cuda_resident_dynamic_plan as _canonical
from ..backends.cuda.cuda_resident_dynamic_plan import *  # noqa: F403
from ..backends.cuda.cuda_resident_dynamic_plan import (
    _find_region_structural_cse,  # noqa: F401
    _hbm_node_offset_expr,  # noqa: F401
    _is_order_preserving_transpose,  # noqa: F401
    _local_eff_shape,  # noqa: F401
    _nonlead_sym_layout,  # noqa: F401
    _pack_smem_intervals,  # noqa: F401
    _simplify_reg_array_subscripts,  # noqa: F401
    _single_sym_axis,  # noqa: F401
    _unwrap_run_grouped_weight,  # noqa: F401
)


def __getattr__(name: str) -> _typing.Any:
    return getattr(_canonical, name)


_sys.modules[__name__] = _canonical
