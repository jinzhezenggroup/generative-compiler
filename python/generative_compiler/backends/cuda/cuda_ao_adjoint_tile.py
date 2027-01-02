"""Backward-compatible shim re-exporting :mod:`.cuda_panel_adjoint_tile`.

New callers should import :class:`PanelAdjointTile` and
:func:`emit_panel_adjoint_tile_support` from
:mod:`generative_compiler.tensor.cuda_panel_adjoint_tile`.
"""

# ruff: noqa: PLC0414

from __future__ import annotations

from .cuda_panel_adjoint_tile import (
    TILE_SUPPORT as TILE_SUPPORT,
)
from .cuda_panel_adjoint_tile import (
    PanelAdjointTile as AoAdjointTile,
)
from .cuda_panel_adjoint_tile import (
    PanelAdjointTile as PanelAdjointTile,
)
from .cuda_panel_adjoint_tile import (
    emit_panel_adjoint_tile_support as emit_ao_tile_support,
)
from .cuda_panel_adjoint_tile import (
    emit_panel_adjoint_tile_support as emit_panel_adjoint_tile_support,
)

__all__ = [
    "TILE_SUPPORT",
    "AoAdjointTile",
    "PanelAdjointTile",
    "emit_ao_tile_support",
    "emit_panel_adjoint_tile_support",
]
