"""Generic fully-fused FP32 residual-MLP forward+backward compiler pass for TensorIR CUDA.

Detects per-node multi-layer SiLU residual MLP chains followed by a scalar linear
head (and optional per-node FP64 energy bias + total FP64 sum reduction) paired
with their exact Reverse-AD backward chain:

    Forward:
      h_0   = silu(X @ W_0 + b_0)
      h_l   = silu(h_{l-1} @ W_l + b_l) [+ h_{l-1}]        (l = 1 .. L-1)
      e_i   = float64(h_{L-1} @ w_out + b_out) [+ e_bias_i]
      E_tot = sum_i e_i                                     (optional)

    Backward (exact Reverse AD):
      dh_{L-1} = w_out_bwd
      dz_l     = dh_l * dsilu(z_l)                          (l = L-1 .. 0)
      dh_{l-1} = dz_l @ W_l^T [+ dh_l if residual_l]
      dX       = dz_0 @ W_0^T

When matched under ``gemm_precision == "fp32"``, the compiler emits a hybrid
strict IEEE FP32 execution engine with load-time pre-transposed ``W_l^T``:

- **Small-N regime (``n_nodes <= 1536``)**: ONE single fully-fused kernel
  (``cp.async`` double-buffered weight staging in SMEM, zero intermediate HBM
  allocation or traffic, ``BM = 4 / 8 / 16`` dispatch) eliminating launch
  latency and maximizing SM occupancy.
- **Large-N regime (``n_nodes > 1536``)**: ``2L`` warp-tiled ``8x8`` outer-product
  kernels (``BM=64, BN=64/128, BK=16``, overlapped ``cp.async`` weight pipeline +
  register-prefetched ``A`` + register-double-buffered ``LDS.128`` fragments)
  with fully fused bias/SiLU/dSiLU/residual/head/energy-reduction epilogues
  (zero separate elementwise/reduction kernels, sustaining 45-50 TFLOPs/s strict
  FP32 on RTX 5090).
"""

from __future__ import annotations

from ._cuda_dynamic.mlp_match import (
    FusedFp32MlpMatch as FusedFp32MlpMatch,
)
from ._cuda_dynamic.mlp_match import (
    FusedMlpLayer as FusedMlpLayer,
)
from ._cuda_dynamic.mlp_match import (
    _find_clip_candidates as _find_clip_candidates,
)
from ._cuda_dynamic.mlp_match import (
    _get_uniform_float as _get_uniform_float,
)
from ._cuda_dynamic.mlp_match import (
    _is_uniform_value as _is_uniform_value,
)
from ._cuda_dynamic.mlp_match import (
    _match_silu_backward as _match_silu_backward,
)
from ._cuda_dynamic.mlp_match import (
    _match_silu_forward as _match_silu_forward,
)
from ._cuda_dynamic.mlp_match import (
    _unwrap_identity_add as _unwrap_identity_add,
)
from ._cuda_dynamic.mlp_match import (
    _unwrap_neg as _unwrap_neg,
)
from ._cuda_dynamic.mlp_match import (
    _unwrap_static_1d as _unwrap_static_1d,
)
from ._cuda_dynamic.mlp_match import (
    match_fused_fp32_mlp_chain as match_fused_fp32_mlp_chain,
)
from ._cuda_dynamic.mlp_simt_fp32 import (
    can_emit_fused_fp32_mlp as can_emit_fused_fp32_mlp,
)
from ._cuda_dynamic.mlp_simt_fp32 import (
    emit_fused_fp32_mlp_kernels as emit_fused_fp32_mlp_kernels,
)
from ._cuda_dynamic.mlp_tc_fp32 import (
    FusedMlpSelectionDecision as FusedMlpSelectionDecision,
)
from ._cuda_dynamic.mlp_tc_fp32 import (
    can_emit_fused_fp32_tc_mlp as can_emit_fused_fp32_tc_mlp,
)
from ._cuda_dynamic.mlp_tc_fp32 import (
    emit_fused_fp32_tc_mlp_kernels as emit_fused_fp32_tc_mlp_kernels,
)
from ._cuda_dynamic.mlp_tc_fp32 import (
    required_smem_fused_fp32_tc_mlp as required_smem_fused_fp32_tc_mlp,
)
from ._cuda_dynamic.mlp_tc_fp32 import (
    select_fused_mlp_implementation as select_fused_mlp_implementation,
)
from ._cuda_dynamic.mlp_tc_lowp import (
    can_emit_fused_fp8_mlp as can_emit_fused_fp8_mlp,
)
from ._cuda_dynamic.mlp_tc_lowp import (
    can_emit_fused_fp16_mlp as can_emit_fused_fp16_mlp,
)
from ._cuda_dynamic.mlp_tc_lowp import (
    emit_fused_fp8_mlp_kernels as emit_fused_fp8_mlp_kernels,
)
from ._cuda_dynamic.mlp_tc_lowp import (
    emit_fused_fp16_mlp_kernels as emit_fused_fp16_mlp_kernels,
)

__all__ = [
    "FusedFp32MlpMatch",
    "FusedMlpLayer",
    "FusedMlpSelectionDecision",
    "can_emit_fused_fp8_mlp",
    "can_emit_fused_fp16_mlp",
    "can_emit_fused_fp32_mlp",
    "can_emit_fused_fp32_tc_mlp",
    "emit_fused_fp8_mlp_kernels",
    "emit_fused_fp16_mlp_kernels",
    "emit_fused_fp32_mlp_kernels",
    "emit_fused_fp32_tc_mlp_kernels",
    "match_fused_fp32_mlp_chain",
    "required_smem_fused_fp32_tc_mlp",
    "select_fused_mlp_implementation",
]
