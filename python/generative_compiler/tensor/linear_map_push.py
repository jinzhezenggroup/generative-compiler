"""Backwards-compatibility shim for :mod:`generative_compiler.opt.linear_map_push`.

The canonical implementation lives in :mod:`generative_compiler.opt.linear_map_push`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.linear_map_push``
imports and downstream build-system source tracking.
"""

from __future__ import annotations

import sys

from ..opt import linear_map_push as _impl
from ..opt.linear_map_push import (
    LinearMapPushStats,
    _AxisTag,  # noqa: F401
    _build_consumers,  # noqa: F401
    _classify_frozen_static_nodes,  # noqa: F401
    _eval_frozen_node,  # noqa: F401
    _generic_index,  # noqa: F401
    _infer_symbolic_shapes,  # noqa: F401
    _is_cardinality_expanding_select,  # noqa: F401
    _is_cardinality_reducing_scatter,  # noqa: F401
    _make_static_weight_input,  # noqa: F401
    _match_linear_einsum,  # noqa: F401
    _match_spec,  # noqa: F401
    _pass_shared_weight_batch_flatten,  # noqa: F401
    _propagate_view_tags,  # noqa: F401
    _rebuild_and_optimize,  # noqa: F401
    _unique_indices,  # noqa: F401
    push_linear_maps,
)

__all__ = [
    "LinearMapPushStats",
    "push_linear_maps",
]

sys.modules[__name__] = _impl
