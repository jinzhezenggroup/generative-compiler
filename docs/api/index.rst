API Reference
=============

This section documents the public Python API of ``generative-compiler``,
extracted directly from source docstrings via ``sphinx.ext.autodoc``.

Optimization Rules Registry (``generative_compiler.rules``)
-----------------------------------------------------------

.. automodule:: generative_compiler.rules
   :members:

Core TensorIR & Compilation (``generative_compiler.tensor``)
------------------------------------------------------------

Program, Types & IR Factories
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: generative_compiler.tensor.types.IndexSpace
   :members:

.. autoclass:: generative_compiler.tensor.types.Index
   :members:

.. autoclass:: generative_compiler.tensor.types.Symmetry
   :members:

.. autoclass:: generative_compiler.tensor.types.TensorSpec
   :members:

.. autoclass:: generative_compiler.tensor.ir.Node
   :members:

.. autoclass:: generative_compiler.tensor.program.Program
   :members:

Optimization & Complexity Planning
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: generative_compiler.tensor.optimize.optimize
.. autofunction:: generative_compiler.tensor.optimize.rewrite
.. autofunction:: generative_compiler.tensor.optimize.prepare_for_backend
.. autofunction:: generative_compiler.tensor.complexity.analyze_complexity
.. autofunction:: generative_compiler.tensor.complexity.reassociate_einsums
.. autofunction:: generative_compiler.tensor.materialization.plan_materializations
.. autofunction:: generative_compiler.tensor.fusion.plan_elementwise_fusion
.. autofunction:: generative_compiler.tensor.iteration_reuse.analyze_iteration_reuse
.. autofunction:: generative_compiler.tensor.iteration_reuse.invariant_frontier

Automatic Differentiation
~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: generative_compiler.tensor.ad_program.linearize
.. autofunction:: generative_compiler.tensor.ad_program.transpose_program
.. autoclass:: generative_compiler.tensor.ad_program.JVPProgram
   :members:
.. autoclass:: generative_compiler.tensor.ad_program.VJPProgram
   :members:
.. autofunction:: generative_compiler.tensor.autodiff.jvp
.. autofunction:: generative_compiler.tensor.autodiff.vjp
.. autofunction:: generative_compiler.tensor.autodiff.dot_test
.. autofunction:: generative_compiler.tensor.special_ad.recognize_special_derivatives
.. autofunction:: generative_compiler.tensor.special_ad.analyze_polynomial_degrees
.. autofunction:: generative_compiler.tensor.special_ad.detect_variational_stationarity
.. autofunction:: generative_compiler.tensor.special_ad.hellmann_feynman_derivative

Reference Execution & Dynamic AOT Backends
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: generative_compiler.tensor.interpreter.execute
.. autofunction:: generative_compiler.tensor.dynamic_compile.compile_dynamic_program
.. autoclass:: generative_compiler.tensor.cuda_plan.TensorSchedule
   :members:
.. autofunction:: generative_compiler.tensor.cuda_plan.plan_cuda
.. autoclass:: generative_compiler.tensor.affine_passes.AffineTargetConfig
   :members:
.. autoclass:: generative_compiler.tensor.affine_passes.AffineSchedulePolicy
   :members:
.. autofunction:: generative_compiler.tensor.affine_passes.plan_affine_schedule
.. autofunction:: generative_compiler.tensor.complex_lowering.lower_complex_to_real
.. autofunction:: generative_compiler.tensor.precision.describe_precision
.. autofunction:: generative_compiler.tensor.precision.lower_precision

Array API Frontend (``generative_compiler.array_api``)
------------------------------------------------------

.. autofunction:: generative_compiler.array_api.trace.trace
.. autofunction:: generative_compiler.array_api.trace.input_array
.. autofunction:: generative_compiler.array_api.capabilities.capabilities
.. autofunction:: generative_compiler.array_api.interop.import_dlpack
.. autofunction:: generative_compiler.array_api.interop.dlpack_device

PyTorch Core ATen FX Frontend (``generative_compiler.torch_fx``)
----------------------------------------------------------------

.. autofunction:: generative_compiler.torch_fx.backend.lower_fx_to_tensor_ir
.. autofunction:: generative_compiler.torch_fx.backend.torch_compile_backend
.. autofunction:: generative_compiler.torch_fx.backend.make_torch_compile_backend
.. autofunction:: generative_compiler.torch_fx.backend.get_last_torch_compile_execution
.. autofunction:: generative_compiler.torch_fx.backend.enable_differentiable_inputs
.. autofunction:: generative_compiler.torch_fx.backend.build_energy_force_program
.. autofunction:: generative_compiler.torch_fx.backend.build_ef_training_program
.. autofunction:: generative_compiler.torch_fx.mlip_export.trace_torch_edge_mlip
.. autofunction:: generative_compiler.torch_fx.mlip_export.unscript_e3nn_module

JAX ``ClosedJaxpr`` Frontend (``generative_compiler.jax_jaxpr``)
----------------------------------------------------------------

.. autofunction:: generative_compiler.jax_jaxpr.lower.lower_jaxpr_to_tensor_ir
.. autofunction:: generative_compiler.jax_jaxpr.mlip_export.trace_jax_edge_mlip

MLIP Graph Tracing (``generative_compiler.mlip``)
-------------------------------------------------

.. autofunction:: generative_compiler.mlip.array_api_trace.fold_static_weight_subgraphs
.. autoclass:: generative_compiler.mlip.spec.MlipModelSpec
   :members:

Shared Compiler Infrastructure (``generative_compiler.common``)
---------------------------------------------------------------

.. autoclass:: generative_compiler.common.pass_manager.PassStage
   :members:
.. autoclass:: generative_compiler.common.pass_manager.PassManager
   :members:
.. autoclass:: generative_compiler.common.pass_manager.PassRecord
   :members:
.. autoclass:: generative_compiler.common.pass_manager.PassRun
   :members:
.. autofunction:: generative_compiler.common.program_optimize.cleanup_program_ir
.. autofunction:: generative_compiler.common.arena_pack.pack_arena_intervals
.. autofunction:: generative_compiler.common.arena_pack.verify_arena_pack

Structured Low-Level Tile/Loop IR (``generative_compiler.low_ir``)
------------------------------------------------------------------

.. autoclass:: generative_compiler.low_ir.ir.KernelFunc
   :members:
.. autoclass:: generative_compiler.low_ir.ir.LowIrModule
   :members:
.. autoclass:: generative_compiler.low_ir.verify.LowIrKernelStats
   :members:
.. autofunction:: generative_compiler.low_ir.verify.verify_kernel
.. autofunction:: generative_compiler.low_ir.verify.verify_module
.. autofunction:: generative_compiler.low_ir.passes.optimize_kernel
.. autofunction:: generative_compiler.low_ir.passes.optimize_module
.. autofunction:: generative_compiler.low_ir.lower_tensor.lower_tensor_program
.. autofunction:: generative_compiler.low_ir.lower_tensor.supports_low_ir_lowering
.. autoclass:: generative_compiler.low_ir.schedule.TargetProfile
   :members:
.. autoclass:: generative_compiler.low_ir.schedule.GemmSchedule
   :members:
.. autofunction:: generative_compiler.low_ir.schedule.select_best_gemm_schedule
.. autofunction:: generative_compiler.low_ir.schedule.build_tiled_gemm_kernel
.. autofunction:: generative_compiler.low_ir.schedule.build_dynk_gemm_kernel
.. autofunction:: generative_compiler.low_ir.schedule.build_warp_reduction_kernel
.. autoclass:: generative_compiler.low_ir.sparse_kernels.CsrEdgeSchedule
   :members:
.. autoclass:: generative_compiler.low_ir.sparse_kernels.NodeLocalMlpSchedule
   :members:
.. autofunction:: generative_compiler.low_ir.sparse_kernels.build_csr_edge_aggregate_kernel
.. autofunction:: generative_compiler.low_ir.sparse_kernels.build_nodelocal_fused_mlp_kernel
.. autoclass:: generative_compiler.low_ir.autotune.AutotuneCache
   :members:
.. autoclass:: generative_compiler.low_ir.autotune.AutotuneResult
   :members:
.. autofunction:: generative_compiler.low_ir.autotune.autotune_gemm_schedule
.. autofunction:: generative_compiler.low_ir.dynamic_bridge.compile_dynamic_program_via_low_ir
.. autofunction:: generative_compiler.low_ir.emit_cuda.emit_cuda_module
.. autofunction:: generative_compiler.low_ir.emit_cpp.emit_cpp_module
.. autofunction:: generative_compiler.low_ir.emit_wgsl.emit_wgsl_module
.. autofunction:: generative_compiler.low_ir.emit_hip.emit_hip_module
.. autofunction:: generative_compiler.low_ir.emit_metal.emit_metal_module
.. autofunction:: generative_compiler.low_ir.emit_metal.emit_metal_host_launcher
.. autofunction:: generative_compiler.low_ir.emit_metal.compile_metal_source_to_metallib
.. autoclass:: generative_compiler.low_ir.legalize.TargetCapabilities
   :members:
.. autoclass:: generative_compiler.low_ir.legalize.LegalizationReport
   :members:
.. autofunction:: generative_compiler.low_ir.legalize.legalize_kernel_for_capabilities
.. autofunction:: generative_compiler.low_ir.legalize.lower_fp64_to_dekker_df64
.. autofunction:: generative_compiler.low_ir.legalize.prefers_destination_centric_csr
.. autoclass:: generative_compiler.low_ir.mma.MmaShape
   :members:
.. autoclass:: generative_compiler.low_ir.mma.TileMmaSpec
   :members:
.. autofunction:: generative_compiler.low_ir.mma.build_tile_mma_kernel
.. autoclass:: generative_compiler.low_ir.target_backend.TargetCodegenArtifact
   :members:
.. autoclass:: generative_compiler.low_ir.target_backend.TargetBackend
   :members:
.. autofunction:: generative_compiler.low_ir.target_backend.register_target_backend
.. autofunction:: generative_compiler.low_ir.target_backend.compile_low_ir_for_target
.. autofunction:: generative_compiler.low_ir.legacy_kernels.build_tiled_transpose_kernel
.. autofunction:: generative_compiler.low_ir.legacy_kernels.build_batched_axis_reduction_kernel
.. autofunction:: generative_compiler.low_ir.legacy_kernels.build_cubic_spline_1d_kernel
.. autofunction:: generative_compiler.low_ir.legacy_kernels.build_segmented_gather_scatter_kernel

Dynamic CUDA Fusion Pipeline (``backends.cuda._cuda_dynamic.fusion_pipeline``)
------------------------------------------------------------------------------

.. autoclass:: generative_compiler.backends.cuda._cuda_dynamic.fusion_pipeline.FusionCostEstimate
   :members:
.. autoclass:: generative_compiler.backends.cuda._cuda_dynamic.fusion_pipeline.FusionPassConfig
   :members:
.. autoclass:: generative_compiler.backends.cuda._cuda_dynamic.fusion_pipeline.RegionClaimTable
   :members:
.. autoclass:: generative_compiler.backends.cuda._cuda_dynamic.fusion_pipeline.PassDecision
   :members:
.. autoclass:: generative_compiler.backends.cuda._cuda_dynamic.fusion_pipeline.DynamicFusionPass
   :members:
.. autoclass:: generative_compiler.backends.cuda._cuda_dynamic.fusion_pipeline.DynamicFusionPipeline
   :members:
