"""Backwards-compatibility shim for :mod:`generative_compiler.opt.graph_macro_tile`.

The canonical implementation lives in :mod:`generative_compiler.opt.graph_macro_tile`.
This module remains on disk to preserve legacy ``generative_compiler.tensor.graph_macro_tile``
imports and downstream build-system source tracking."""

from __future__ import annotations

import sys

from ..opt import graph_macro_tile as _impl
from ..opt.graph_macro_tile import (
    GraphMessageMacroTile,
    MacroTileRematPlan,
    ReceiverBandReduction,
    _identify_message_passing_axes,  # noqa: F401
    analyze_graph_message_macro_tiles,
    compute_macro_tile_phases,
    compute_target_band_edge_cap,
    compute_target_l2_bytes,
    compute_target_roofline_ai,
    is_macro_tile_enabled,
    plan_and_apply_macro_tile_remat,
)

__all__ = [
    "GraphMessageMacroTile",
    "MacroTileRematPlan",
    "ReceiverBandReduction",
    "analyze_graph_message_macro_tiles",
    "compute_macro_tile_phases",
    "compute_target_band_edge_cap",
    "compute_target_l2_bytes",
    "compute_target_roofline_ai",
    "is_macro_tile_enabled",
    "plan_and_apply_macro_tile_remat",
]

sys.modules[__name__] = _impl
