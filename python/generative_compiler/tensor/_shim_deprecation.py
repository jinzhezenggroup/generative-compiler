"""Deprecation policy and redirect registry for legacy ``tensor/`` shims.

Legacy ``generative_compiler.tensor.<mod>`` compatibility shims forward to their
canonical layered packages (``ir``, ``ad``, ``opt``, ``backends``). They are
formally deprecated starting in ``v0.2.0`` and scheduled for removal in
``v0.4.0``.

To guarantee zero surprise breakage for downstream callers running with
``python -Werror``, :func:`warn_legacy_tensor_shim` is silent by default and
emits a :class:`DeprecationWarning` only when ``force=True`` or when the
opt-in environment variable ``GENERATIVE_COMPILER_WARN_DEPRECATED=1`` is set.

This module is strictly standard-library only (never imports NumPy or optional
ML frameworks).
"""

from __future__ import annotations

import os
import warnings

SHIM_DEPRECATION_VERSION: str = "0.2.0"
SHIM_REMOVAL_VERSION: str = "0.4.0"
SHIM_DEPRECATION_ENV_VAR: str = "GENERATIVE_COMPILER_WARN_DEPRECATED"

_TRUTHY_ENV_VALUES: frozenset[str] = frozenset({"1", "true", "yes"})

# Verified 1-to-1 mapping from pure-forwarding legacy ``tensor.<mod>`` shims
# to their canonical layered module paths.
LEGACY_TENSOR_SHIM_REDIRECTS: dict[str, str] = {
    "generative_compiler.tensor._export_c_abi": "generative_compiler.backends._export_c_abi",
    "generative_compiler.tensor.ad_program": "generative_compiler.ad.ad_program",
    "generative_compiler.tensor.affine_passes": "generative_compiler.opt.affine_passes",
    "generative_compiler.tensor.autodiff": "generative_compiler.ad.autodiff",
    "generative_compiler.tensor.batch_schedule": "generative_compiler.opt.batch_schedule",
    "generative_compiler.tensor.complex_lowering": "generative_compiler.ir.complex_lowering",
    "generative_compiler.tensor.complexity": "generative_compiler.opt.complexity",
    "generative_compiler.tensor.contraction_egraph": "generative_compiler.opt.contraction_egraph",
    "generative_compiler.tensor.contracts": "generative_compiler.ir.contracts",
    "generative_compiler.tensor.conv_codegen": "generative_compiler.ir.conv_codegen",
    "generative_compiler.tensor.cpu": "generative_compiler.backends.cpu.cpu",
    "generative_compiler.tensor.cpu_bundle": "generative_compiler.backends.cpu.cpu_bundle",
    "generative_compiler.tensor.cpu_emit": "generative_compiler.backends.cpu.cpu_emit",
    "generative_compiler.tensor.cpu_resident_dynamic_emit": "generative_compiler.backends.cpu.cpu_resident_dynamic_emit",
    "generative_compiler.tensor.cpu_resident_emit": "generative_compiler.backends.cpu.cpu_resident_emit",
    "generative_compiler.tensor.cuda_affine": "generative_compiler.backends.cuda.cuda_affine",
    "generative_compiler.tensor.cuda_ao_adjoint_tile": "generative_compiler.backends.cuda.cuda_ao_adjoint_tile",
    "generative_compiler.tensor.cuda_batch": "generative_compiler.backends.cuda.cuda_batch",
    "generative_compiler.tensor.cuda_compiler_identity": "generative_compiler.backends.cuda.cuda_compiler_identity",
    "generative_compiler.tensor.cuda_cublaslt": "generative_compiler.backends.cuda.cuda_cublaslt",
    "generative_compiler.tensor.cuda_cutensor": "generative_compiler.backends.cuda.cuda_cutensor",
    "generative_compiler.tensor.cuda_cutlass": "generative_compiler.backends.cuda.cuda_cutlass",
    "generative_compiler.tensor.cuda_dag_schedule": "generative_compiler.backends.cuda.cuda_dag_schedule",
    "generative_compiler.tensor.cuda_dtype": "generative_compiler.backends.cuda.cuda_dtype",
    "generative_compiler.tensor.cuda_dynamic_bilinear_scatter": "generative_compiler.backends.cuda.cuda_dynamic_bilinear_scatter",
    "generative_compiler.tensor.cuda_dynamic_bss_inline_edge": "generative_compiler.backends.cuda.cuda_dynamic_bss_inline_edge",
    "generative_compiler.tensor.cuda_dynamic_edge_demat": "generative_compiler.backends.cuda.cuda_dynamic_edge_demat",
    "generative_compiler.tensor.cuda_dynamic_edge_demat_subwarp": "generative_compiler.backends.cuda.cuda_dynamic_edge_demat_subwarp",
    "generative_compiler.tensor.cuda_dynamic_edge_fusion": "generative_compiler.backends.cuda.cuda_dynamic_edge_fusion",
    "generative_compiler.tensor.cuda_dynamic_edge_gemm_csr": "generative_compiler.backends.cuda.cuda_dynamic_edge_gemm_csr",
    "generative_compiler.tensor.cuda_dynamic_mlp_fusion": "generative_compiler.backends.cuda.cuda_dynamic_mlp_fusion",
    "generative_compiler.tensor.cuda_emit": "generative_compiler.backends.cuda.cuda_emit",
    "generative_compiler.tensor.cuda_execute": "generative_compiler.backends.cuda.cuda_execute",
    "generative_compiler.tensor.cuda_fixtures": "generative_compiler.backends.cuda.cuda_fixtures",
    "generative_compiler.tensor.cuda_gemm": "generative_compiler.backends.cuda.cuda_gemm",
    "generative_compiler.tensor.cuda_gmres": "generative_compiler.backends.cuda.cuda_gmres",
    "generative_compiler.tensor.cuda_inline": "generative_compiler.backends.cuda.cuda_inline",
    "generative_compiler.tensor.cuda_layout": "generative_compiler.backends.cuda.cuda_layout",
    "generative_compiler.tensor.cuda_panel_adjoint_tile": "generative_compiler.backends.cuda.cuda_panel_adjoint_tile",
    "generative_compiler.tensor.cuda_plan": "generative_compiler.backends.cuda.cuda_plan",
    "generative_compiler.tensor.cuda_providers": "generative_compiler.backends.cuda.cuda_providers",
    "generative_compiler.tensor.cuda_reduction": "generative_compiler.backends.cuda.cuda_reduction",
    "generative_compiler.tensor.cuda_resident": "generative_compiler.backends.cuda.cuda_resident",
    "generative_compiler.tensor.cuda_resident_dynamic_emit": "generative_compiler.backends.cuda.cuda_resident_dynamic_emit",
    "generative_compiler.tensor.cuda_resident_dynamic_expr": "generative_compiler.backends.cuda.cuda_resident_dynamic_expr",
    "generative_compiler.tensor.cuda_resident_dynamic_plan": "generative_compiler.backends.cuda.cuda_resident_dynamic_plan",
    "generative_compiler.tensor.cuda_resident_emit": "generative_compiler.backends.cuda.cuda_resident_emit",
    "generative_compiler.tensor.cuda_search": "generative_compiler.backends.cuda.cuda_search",
    "generative_compiler.tensor.cuda_tune": "generative_compiler.backends.cuda.cuda_tune",
    "generative_compiler.tensor.cuda_workspace_budget": "generative_compiler.backends.cuda.cuda_workspace_budget",
    "generative_compiler.tensor.domain_ir": "generative_compiler.ir.domain_ir",
    "generative_compiler.tensor.dynamic_remat": "generative_compiler.ad.dynamic_remat",
    "generative_compiler.tensor.dynamic_symbolic": "generative_compiler.ir.dynamic_symbolic",
    "generative_compiler.tensor.export": "generative_compiler.backends.export",
    "generative_compiler.tensor.fft_codegen": "generative_compiler.backends.fft_codegen",
    "generative_compiler.tensor.fused_loop": "generative_compiler.backends.fused_loop",
    "generative_compiler.tensor.fusion": "generative_compiler.opt.fusion",
    "generative_compiler.tensor.gemm_lowering": "generative_compiler.opt.gemm_lowering",
    "generative_compiler.tensor.graph_macro_tile": "generative_compiler.opt.graph_macro_tile",
    "generative_compiler.tensor.implicit_ad": "generative_compiler.ad.implicit_ad",
    "generative_compiler.tensor.interpreter": "generative_compiler.ir.interpreter",
    "generative_compiler.tensor.ir": "generative_compiler.ir.ir",
    "generative_compiler.tensor.iteration_reuse": "generative_compiler.opt.iteration_reuse",
    "generative_compiler.tensor.linalg_codegen": "generative_compiler.backends.linalg_codegen",
    "generative_compiler.tensor.linear_map_push": "generative_compiler.opt.linear_map_push",
    "generative_compiler.tensor.lowering": "generative_compiler.opt.lowering",
    "generative_compiler.tensor.materialization": "generative_compiler.opt.materialization",
    "generative_compiler.tensor.math_ir": "generative_compiler.opt.math_ir",
    "generative_compiler.tensor.native_arena": "generative_compiler.backends.native_arena",
    "generative_compiler.tensor.native_dynamic": "generative_compiler.backends.native_dynamic",
    "generative_compiler.tensor.native_dynamic_common": "generative_compiler.backends.native_dynamic_common",
    "generative_compiler.tensor.native_dynamic_cpu": "generative_compiler.backends.cpu.native_dynamic_cpu",
    "generative_compiler.tensor.native_jit": "generative_compiler.backends.native_jit",
    "generative_compiler.tensor.optimize": "generative_compiler.opt.optimize",
    "generative_compiler.tensor.ordered_history": "generative_compiler.backends.ordered_history",
    "generative_compiler.tensor.ordered_history_emit": "generative_compiler.backends.ordered_history_emit",
    "generative_compiler.tensor.ordered_history_gram": "generative_compiler.backends.ordered_history_gram",
    "generative_compiler.tensor.packed_symmetric": "generative_compiler.opt.packed_symmetric",
    "generative_compiler.tensor.precision": "generative_compiler.opt.precision",
    "generative_compiler.tensor.precision_search": "generative_compiler.opt.precision_search",
    "generative_compiler.tensor.prng": "generative_compiler.ir.prng",
    "generative_compiler.tensor.program": "generative_compiler.ir.program",
    "generative_compiler.tensor.rational_power": "generative_compiler.backends.rational_power",
    "generative_compiler.tensor.runtime_aot_cpu": "generative_compiler.backends.cpu.runtime_aot_cpu",
    "generative_compiler.tensor.scalar_cpp": "generative_compiler.backends.cpu.scalar_cpp",
    "generative_compiler.tensor.separable_contraction": "generative_compiler.opt.separable_contraction",
    "generative_compiler.tensor.special_ad": "generative_compiler.ad.special_ad",
    "generative_compiler.tensor.static_support": "generative_compiler.opt.static_support",
    "generative_compiler.tensor.transpose_lowering": "generative_compiler.ir.transpose_lowering",
    "generative_compiler.tensor.types": "generative_compiler.ir.types",
    "generative_compiler.tensor.wasm_compile": "generative_compiler.backends.wasm.wasm_compile",
    "generative_compiler.tensor.webgpu_emit": "generative_compiler.backends.webgpu.webgpu_emit",
    "generative_compiler.tensor.weighted_gram": "generative_compiler.backends.weighted_gram",
    "generative_compiler.tensor.weighted_gram_emit": "generative_compiler.backends.weighted_gram_emit",
    "generative_compiler.tensor.woodbury": "generative_compiler.opt.woodbury",
}


def warn_legacy_tensor_shim(
    legacy_module: str,
    canonical_module: str,
    *,
    force: bool = False,
) -> None:
    """Emit an opt-in :class:`DeprecationWarning` for a legacy ``tensor/`` shim.

    Args:
        legacy_module: Dotted import path of the legacy shim module
            (for example ``"generative_compiler.tensor.program"``).
        canonical_module: Canonical replacement module path
            (for example ``"generative_compiler.ir.program"``).
        force: If ``True``, emit the warning unconditionally regardless of
            ``GENERATIVE_COMPILER_WARN_DEPRECATED``.
    """
    env_flag = os.environ.get(SHIM_DEPRECATION_ENV_VAR, "").strip().lower()
    if not force and env_flag not in _TRUTHY_ENV_VALUES:
        return
    warnings.warn(
        (
            f"{legacy_module!r} is a backwards-compatibility shim deprecated in "
            f"generative-compiler {SHIM_DEPRECATION_VERSION} and scheduled for "
            f"removal in {SHIM_REMOVAL_VERSION}; import {canonical_module!r} "
            "instead."
        ),
        DeprecationWarning,
        stacklevel=2,
    )


__all__ = [
    "LEGACY_TENSOR_SHIM_REDIRECTS",
    "SHIM_DEPRECATION_ENV_VAR",
    "SHIM_DEPRECATION_VERSION",
    "SHIM_REMOVAL_VERSION",
    "warn_legacy_tensor_shim",
]
