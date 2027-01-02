"""Generalized runtime-shape AOT C++ and CUDA/cuBLAS lowering for TensorIR.

This module bridges audited TensorIR Programs (and compiler-derived JVP/VJP
programs from :mod:`generative_compiler.tensor.ad_program`) to build-time
AOT C++ (host BLAS) and CUDA (cuBLAS) evaluators with arbitrary runtime
extents.

Design invariants:
- Reuses existing TensorIR passes (:func:`prepare_for_backend`,
  :func:`gemm_contract`, :func:`plan_symbolic_arena`, and
  :func:`emit_scaled_bilinear`); introduces no second mathematical IR or
  differentiation engine.
- Emits checked runtime arena capacity queries (``*_arena_elements``) and
  exact scalar contraction work counts (``*_contraction_work``). No hidden
  dynamic allocations, runtime JIT compilation, or Python orchestration appear
  in generated native code.
- Binary contractions matching :func:`gemm_contract` lower to transpose-aware
  row-major GEMM / batched GEMM callbacks on CPU and ``cublasDgemm`` /
  ``cublasDgemmStridedBatched`` on CUDA, avoiding O(N^3) scalar loops.
- Contiguous ``slice`` and its reverse-mode adjoint ``scatter_add`` lower with
  symbolic runtime offsets so block-partitioned spaces (such as orbital +
  virtual + CABS extended RI frames) differentiate cleanly at runtime shapes.
"""

from __future__ import annotations

from .runtime_aot_cpu import (
    _emit_cpu_bundle_declarations as _emit_cpu_bundle_declarations,
)
from .runtime_aot_cpu import (
    _emit_cpu_function_definition as _emit_cpu_function_definition,
)
from .runtime_aot_cpu import (
    _emit_cpu_fused_group as _emit_cpu_fused_group,
)
from .runtime_aot_cpu import (
    _emit_cpu_gemm_helper as _emit_cpu_gemm_helper,
)
from .runtime_aot_cpu import (
    _emit_cpu_node as _emit_cpu_node,
)
from .runtime_aot_cpu import (
    _emit_cpu_program_body as _emit_cpu_program_body,
)
from .runtime_aot_cpu import (
    _emit_nested_loops as _emit_nested_loops,
)
from .runtime_aot_cpu import (
    emit_runtime_aot_cpu as emit_runtime_aot_cpu,
)
from .runtime_aot_cpu import (
    emit_runtime_aot_cpu_split as emit_runtime_aot_cpu_split,
)
from .runtime_aot_cuda import (
    _emit_cublas_scope_decls as _emit_cublas_scope_decls,
)
from .runtime_aot_cuda import (
    _emit_cuda_fused_group as _emit_cuda_fused_group,
)
from .runtime_aot_cuda import (
    _emit_cuda_helpers as _emit_cuda_helpers,
)
from .runtime_aot_cuda import (
    _emit_cuda_node as _emit_cuda_node,
)
from .runtime_aot_cuda import (
    _emit_cuda_program_body as _emit_cuda_program_body,
)
from .runtime_aot_cuda import (
    _emit_cuda_stage_slice as _emit_cuda_stage_slice,
)
from .runtime_aot_cuda import (
    emit_runtime_aot_cuda as emit_runtime_aot_cuda,
)
from .runtime_aot_cuda import (
    emit_runtime_aot_cuda_split as emit_runtime_aot_cuda_split,
)
from .runtime_aot_plan import (
    _IDENT_RE as _IDENT_RE,
)
from .runtime_aot_plan import (
    RuntimeAotFunction as RuntimeAotFunction,
)
from .runtime_aot_plan import (
    RuntimeAotSpecialization as RuntimeAotSpecialization,
)
from .runtime_aot_plan import (
    RuntimeShapeSpec as RuntimeShapeSpec,
)
from .runtime_aot_plan import (
    SpacePartition as SpacePartition,
)
from .runtime_aot_plan import (
    _arena_size_lines as _arena_size_lines,
)
from .runtime_aot_plan import (
    _broadcast_coord_decode_lines as _broadcast_coord_decode_lines,
)
from .runtime_aot_plan import (
    _check_ident as _check_ident,
)
from .runtime_aot_plan import (
    _classify_constant as _classify_constant,
)
from .runtime_aot_plan import (
    _coalesce_symbolic_transpose as _coalesce_symbolic_transpose,
)
from .runtime_aot_plan import (
    _common_preamble as _common_preamble,
)
from .runtime_aot_plan import (
    _contiguous_scatter_start as _contiguous_scatter_start,
)
from .runtime_aot_plan import (
    _emit_arena_query as _emit_arena_query,
)
from .runtime_aot_plan import (
    _emit_runtime_check_stmts as _emit_runtime_check_stmts,
)
from .runtime_aot_plan import (
    _emit_work_query as _emit_work_query,
)
from .runtime_aot_plan import (
    _execution_nodes as _execution_nodes,
)
from .runtime_aot_plan import (
    _flat_coords_expr as _flat_coords_expr,
)
from .runtime_aot_plan import (
    _flat_dims_coords_expr as _flat_dims_coords_expr,
)
from .runtime_aot_plan import (
    _fraction_hex as _fraction_hex,
)
from .runtime_aot_plan import (
    _GemmAccumOverride as _GemmAccumOverride,
)
from .runtime_aot_plan import (
    _grouped_gemm_recipe as _grouped_gemm_recipe,
)
from .runtime_aot_plan import (
    _grouped_label_dims as _grouped_label_dims,
)
from .runtime_aot_plan import (
    _GroupedGemmRecipe as _GroupedGemmRecipe,
)
from .runtime_aot_plan import (
    _input_field_decls as _input_field_decls,
)
from .runtime_aot_plan import (
    _is_finite_fraction as _is_finite_fraction,
)
from .runtime_aot_plan import (
    _label_dims as _label_dims,
)
from .runtime_aot_plan import (
    _lower_aot_power as _lower_aot_power,
)
from .runtime_aot_plan import (
    _matrix_operand as _matrix_operand,
)
from .runtime_aot_plan import (
    _ordered_inputs as _ordered_inputs,
)
from .runtime_aot_plan import (
    _ordered_outer_products as _ordered_outer_products,
)
from .runtime_aot_plan import (
    _packed_gemm_recipe as _packed_gemm_recipe,
)
from .runtime_aot_plan import (
    _PackedGemmRecipe as _PackedGemmRecipe,
)
from .runtime_aot_plan import (
    _partition_functions as _partition_functions,
)
from .runtime_aot_plan import (
    _peak_safe_post_pack_cse as _peak_safe_post_pack_cse,
)
from .runtime_aot_plan import (
    _plan_runtime_program as _plan_runtime_program,
)
from .runtime_aot_plan import (
    _PreparedProgramPlan as _PreparedProgramPlan,
)
from .runtime_aot_plan import (
    _prod_expr as _prod_expr,
)
from .runtime_aot_plan import (
    _product_expr as _product_expr,
)
from .runtime_aot_plan import (
    _ResidualAddPlan as _ResidualAddPlan,
)
from .runtime_aot_plan import (
    _same_post_pack_node as _same_post_pack_node,
)
from .runtime_aot_plan import (
    _scaled_bilinear_cpu_helper as _scaled_bilinear_cpu_helper,
)
from .runtime_aot_plan import (
    _spec_size as _spec_size,
)
from .runtime_aot_plan import (
    _validate_aot_bundle as _validate_aot_bundle,
)
from .runtime_aot_plan import (
    _work_terms_lines as _work_terms_lines,
)
from .runtime_aot_plan import (
    execution_nodes as execution_nodes,
)
from .runtime_aot_plan import (
    ordered_outer_products as ordered_outer_products,
)
from .runtime_aot_plan import (
    pack_gemm_contractions as pack_gemm_contractions,
)
from .runtime_aot_plan import (
    prepare_runtime_program as prepare_runtime_program,
)

__all__ = [
    "RuntimeAotFunction",
    "RuntimeAotSpecialization",
    "RuntimeShapeSpec",
    "SpacePartition",
    "emit_runtime_aot_cpu",
    "emit_runtime_aot_cpu_split",
    "emit_runtime_aot_cuda",
    "emit_runtime_aot_cuda_split",
    "execution_nodes",
    "ordered_outer_products",
    "pack_gemm_contractions",
    "prepare_runtime_program",
]
