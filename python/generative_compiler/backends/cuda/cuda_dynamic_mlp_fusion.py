"""Generic fully-fused FP32 residual-MLP forward+backward compiler pass for TensorIR CUDA.

Detects per-node multi-layer residual MLP chains using general pointwise
activations (``silu``, ``tanh``, ``sigmoid``, ``relu``, ``relu_ge``) followed
by a scalar linear head (and optional per-node FP64 bias + total reduction)
paired with their exact Reverse-AD backward chain:

    Forward:
      h_0   = act_0(X @ W_0 + b_0)
      h_l   = act_l(h_{l-1} @ W_l + b_l) [+ h_{l-1}]        (l = 1 .. L-1)
      e_i   = float64(h_{L-1} @ w_out + b_out) [+ e_bias_i]
      E_tot = sum_i e_i                                     (optional)

    Backward (exact Reverse AD):
      dh_{L-1} = w_out_bwd
      dz_l     = dh_l * dact_l(z_l)                         (l = L-1 .. 0)
      dh_{l-1} = dz_l @ W_l^T [+ dh_l if residual_l]
      dX       = dz_0 @ W_0^T

When matched, the compiler emits hybrid FP32 / Tensor Core execution engines
with load-time pre-transposed ``W_l^T`` across small-N and large-N regimes.
"""

# ruff: noqa: PLC0414

from __future__ import annotations

from ._cuda_dynamic.mlp_forward import (
    SUPPORTED_FORWARD_MLP_ACTIVATIONS as SUPPORTED_FORWARD_MLP_ACTIVATIONS,
)
from ._cuda_dynamic.mlp_forward import (
    FusedForwardMlpLayer as FusedForwardMlpLayer,
)
from ._cuda_dynamic.mlp_forward import (
    FusedFp32ForwardMlpMatch as FusedFp32ForwardMlpMatch,
)
from ._cuda_dynamic.mlp_forward import (
    emit_fused_fp32_forward_mlp_kernels as emit_fused_fp32_forward_mlp_kernels,
)
from ._cuda_dynamic.mlp_forward import (
    match_fused_fp32_forward_mlp_chain as match_fused_fp32_forward_mlp_chain,
)
from ._cuda_dynamic.mlp_match import (
    ACTIVATION_KIND_IDS as ACTIVATION_KIND_IDS,
)
from ._cuda_dynamic.mlp_match import (
    SUPPORTED_MLP_ACTIVATIONS as SUPPORTED_MLP_ACTIVATIONS,
)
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
    emit_mlp_act_cuda_expr as emit_mlp_act_cuda_expr,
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
    "SUPPORTED_FORWARD_MLP_ACTIVATIONS",
    "FusedForwardMlpLayer",
    "FusedFp32ForwardMlpMatch",
    "FusedFp32MlpMatch",
    "FusedMlpLayer",
    "FusedMlpSelectionDecision",
    "can_emit_fused_fp8_mlp",
    "can_emit_fused_fp16_mlp",
    "can_emit_fused_fp32_mlp",
    "can_emit_fused_fp32_tc_mlp",
    "emit_fused_fp8_mlp_kernels",
    "emit_fused_fp16_mlp_kernels",
    "emit_fused_fp32_forward_mlp_kernels",
    "emit_fused_fp32_mlp_kernels",
    "emit_fused_fp32_tc_mlp_kernels",
    "match_fused_fp32_forward_mlp_chain",
    "match_fused_fp32_mlp_chain",
    "required_smem_fused_fp32_tc_mlp",
    "select_fused_mlp_implementation",
]
