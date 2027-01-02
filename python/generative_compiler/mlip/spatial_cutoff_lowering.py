"""Backwards-compatible re-export shim for :mod:`generative_compiler.spatial.cutoff_lowering`.

All 3D spatial cutoff detection, ``O(N^2) -> O(N)`` edge-graph lowering, and
CSR cell-list utilities now live canonically in
:mod:`generative_compiler.spatial.cutoff_lowering`. This module forwards all
public and internal symbols unchanged for zero-breaking-change compatibility.
"""

from __future__ import annotations

from generative_compiler.spatial.cutoff_lowering import (
    AllPairsCutoffMatch as AllPairsCutoffMatch,
)
from generative_compiler.spatial.cutoff_lowering import (
    _const_scalar as _const_scalar,
)
from generative_compiler.spatial.cutoff_lowering import (
    _const_vec3 as _const_vec3,
)
from generative_compiler.spatial.cutoff_lowering import (
    _is_pos_broadcast_axis as _is_pos_broadcast_axis,
)
from generative_compiler.spatial.cutoff_lowering import (
    build_spatial_cell_list_csr as build_spatial_cell_list_csr,
)
from generative_compiler.spatial.cutoff_lowering import (
    detect_all_pairs_cutoff as detect_all_pairs_cutoff,
)
from generative_compiler.spatial.cutoff_lowering import (
    detect_all_pairs_spatial_cutoff as detect_all_pairs_spatial_cutoff,
)
from generative_compiler.spatial.cutoff_lowering import (
    lower_all_pairs_o_n2_to_o_n as lower_all_pairs_o_n2_to_o_n,
)
from generative_compiler.spatial.cutoff_lowering import (
    lower_all_pairs_to_edge_graph as lower_all_pairs_to_edge_graph,
)

__all__ = [
    "AllPairsCutoffMatch",
    "build_spatial_cell_list_csr",
    "detect_all_pairs_spatial_cutoff",
    "lower_all_pairs_o_n2_to_o_n",
]
