"""Modular NodeLocal CUDA kernel emitters extracted from ``nodelocal_emit.py``."""

from .kernel_render import render_warp_region_kernel
from .reg_promote_smem import plan_reg_promotion_and_smem
from .scatter_epilogue_emit import prepare_warp_geometry_and_scatters
from .smem_stage import stage_smem_and_reg_operands
from .state import NodeLocalEmitContext, NodeLocalRegionState
from .vec_ew_emit import try_emit_vec_ew_or_lane_reg
from .warp_body_emit import emit_warp_region_body

__all__ = [
    "NodeLocalEmitContext",
    "NodeLocalRegionState",
    "emit_warp_region_body",
    "plan_reg_promotion_and_smem",
    "prepare_warp_geometry_and_scatters",
    "render_warp_region_kernel",
    "stage_smem_and_reg_operands",
    "try_emit_vec_ew_or_lane_reg",
]
