Backends & Compilation Targets
==============================

Generative Compiler compiles a single TensorIR :class:`~generative_compiler.tensor.Program`
to multiple native targets with shared symbolic-axis propagation, lifetime
arena packing, and byte-identical ``weights.bin`` serialization.

Unified Dynamic AOT Compilation (``compile_dynamic_program``)
-------------------------------------------------------------

:func:`~generative_compiler.tensor.compile_dynamic_program` is the recommended
high-level entry point for dynamic-extent programs (such as MLIPs, dynamic-grid
DFT functionals, or PyTorch FX models with runtime batch/node/edge dimensions
``N``, ``E``):

.. code-block:: python

   from generative_compiler.tensor import compile_dynamic_program
   from generative_compiler.tensor.cuda_plan import TensorSchedule

   # 1. Standalone zero-LibTorch CUDA C++ + external weights.bin
   cuda_bundle = compile_dynamic_program(
       prog,
       backend="cuda",
       target="sm_89",                  # e.g. sm_80, sm_89, sm_90, sm_120
       gemm_precision="fp32",           # "fp32", "tf32", or "fp16"
       enable_csr_edge_fusion=True,     # FUS005 / FUS006 / FUS007
       enable_node_local_fusion=True,   # FUS004
   )

   # 2. Portable C++17 / WASM-SIMD dynamic resident bundle
   cpu_bundle = compile_dynamic_program(prog, backend="cpu")

   # 3. WebGPU 1.0 WGSL compute shaders + webgpu_plan.json
   webgpu_bundle = compile_dynamic_program(prog, backend="webgpu")

For direct in-process native JIT compilation and cached execution from Python
(supporting dynamic extents, batched dense linear algebra, Philox-4x32-10 PRNG,
1D/2D/3D convolutions, and structured :class:`~generative_compiler.tensor.ScanProgram`
/ :class:`~generative_compiler.tensor.WhileLoopProgram` loops with :math:`O(\sqrt{T})`
checkpointed reverse-mode AD), use
:func:`~generative_compiler.tensor.compile_and_load`:

.. code-block:: python

   from generative_compiler.tensor import compile_and_load

   runner = compile_and_load(prog, backend="cpu")  # or backend="cuda"
   outputs = runner.run({"x": x_np})
   runner.close()

All three backends share:

- The exact same :func:`~generative_compiler.tensor.cuda_plan.plan_cuda` IR and
  :mod:`~generative_compiler.tensor.dynamic_symbolic` symbolic-axis propagation.
- Byte-identical ``weights.bin`` serialization (zero duplicated model downloads
  between CPU/WASM and WebGPU).
- Offline multi-strategy arena interval packing (:ref:`MEM001 <rule-MEM001>`).
- Algebraic rational-power strength reduction (:ref:`LOW002 <rule-LOW002>`).
- Standalone C ABI header ``<generative_compiler/c_api/mlip_cuda.h>`` (with
  ``<generativeqc/c_api/mlip_cuda.h>`` retained as a backwards-compatible
  forwarding header) for zero-LibTorch native MD consumers.

Target-Specific Highlights
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Backend
     - Key Lowering & Optimization Capabilities
   * - ``cuda``
     - Zero-LibTorch standalone CUDA C++, CUDA Graph body capture & CUDA 12.4
       device-side conditional ``WHILE`` graphs
       (:func:`~generative_compiler.tensor.compile_resident_scan`,
       :func:`~generative_compiler.tensor.compile_resident_while`), tiered
       inline + ``cuSOLVER`` / ``cuBLAS`` dense linear algebra, native
       ``cuFFT`` N-D FFT (:func:`~generative_compiler.tensor.compile_native_fft`),
       Im2Col + ``cublasGemmEx`` convolutions, multi-stream DAG lane scheduling
       (:ref:`LOW003 <rule-LOW003>`), NodeLocal ``float4`` / warp-SMEM fusion
       (:ref:`FUS004 <rule-FUS004>`), unified CSR / BSS / inline-edge fusion
       (:ref:`FUS005 <rule-FUS005>`), fused
       residual MLP chains (:ref:`FUS008 <rule-FUS008>`), and direct
       ``cublasGemmEx`` / ``cublasGemmStridedBatchedEx`` (:ref:`LOW001 <rule-LOW001>`).
   * - ``cpu``
     - Portable C++17 / WASM-SIMD resident dynamic bundle with BLAS GEMM
       lowering, OpenMP parallelism & runtime LAPACK dispatch for large dense
       linear algebra, Cooley-Tukey / Bluestein :math:`O(N\log N)` native FFT,
       native C++ resident ``scan``/``while`` loops, symbolic arena coloring
       (:ref:`MEM002 <rule-MEM002>`), and elementwise DAG fusion
       (:ref:`FUS001 <rule-FUS001>`).
   * - ``webgpu``
     - Portable WebGPU 1.0 WGSL compute shaders (``<= 3`` storage buffers per
       stage, 32x32x16 tiled ``f32`` GEMM, single ``queue.submit()`` dispatch)
       plus Dekker Double-Single ``vec2<f32>`` emulation for FP64 tensors and
       total-energy sums (:ref:`LOW007 <rule-LOW007>`).

Fine-Grained CUDA Planning (``plan_cuda`` & ``TensorSchedule``)
---------------------------------------------------------------

When tuning memory vs. compute trade-offs on fixed-budget GPU workloads, pass
an explicit :class:`~generative_compiler.tensor.cuda_plan.TensorSchedule` to
:func:`~generative_compiler.tensor.cuda_plan.plan_cuda`:

.. code-block:: python

   from generative_compiler.common.cuda_target import cuda_target_info
   from generative_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda

   schedule = TensorSchedule(
       views=True,                   # FUS002: virtual view elision
       fuse=True,                    # FUS002: elementwise expression fusion
       direct_gemm=True,             # LOW001: direct cuBLAS GEMM
       inplace_donation=True,        # MEM004: last-use in-place buffer donation
       recompute=False,              # MEM005: cross-root recomputation
       stream_reductions=False,      # FUS003: streaming higher-rank reductions
       layouts=False,                # MEM006: FP64 producer/consumer layout search
   )
   plan = plan_cuda(prog, cuda_target_info("sm_80"), max_bytes=4 * 1024**3, schedule=schedule)

Affine Middle-End Scheduling (``plan_affine_schedule``)
-------------------------------------------------------

For runtime-sized FP64 affine TensorIR kernels (such as quantum-chemistry SCF,
CP-SCF, and multi-RHS linear-response routines), use
:func:`~generative_compiler.tensor.plan_affine_schedule` with either a preset
policy (:data:`~generative_compiler.tensor.AFFINE_STANDARD_CUDA_POLICY`,
:data:`~generative_compiler.tensor.AFFINE_STANDARD_HOST_POLICY`) or a custom
:class:`~generative_compiler.tensor.AffineSchedulePolicy`:

.. code-block:: python

   from generative_compiler.tensor import (
       AFFINE_STANDARD_CUDA_POLICY,
       AffineSchedulePolicy,
       AffineTargetConfig,
       plan_affine_schedule,
   )

   # Use calibrated target limits for a specific GPU architecture
   target_cfg = AffineTargetConfig.for_cuda_target("sm_90")
   policy = AffineSchedulePolicy(
       cse=True,
       fuse_elementwise=True,
       fuse_contraction_epilogues=True,
       tiled_matrix_products=True,
       reuse_intermediate_storage=True,
       cross_size_arena_reuse=True,
       inplace_add=True,
       interleave_epilogue_reductions=True,
       target=target_cfg,
   )

See the :ref:`Affine Middle-End Scheduling Passes <rules-category-affine-schedule>`
category (:ref:`AFF002 <rule-AFF002>`--:ref:`AFF007 <rule-AFF007>`, with CSE
delegating to :ref:`OPT007 <rule-OPT007>`) for details
on every stage.

Precision Control & Complex Lowering
------------------------------------

- **Mixed Precision** (:ref:`LOW006 <rule-LOW006>`): Use
  :func:`~generative_compiler.tensor.describe_precision` and
  :func:`~generative_compiler.tensor.lower_precision` to attach explicit cast
  boundaries and auditable :class:`~generative_compiler.tensor.PrecisionSchedule`
  identities.
- **Complex Tensors** (:ref:`LOW005 <rule-LOW005>`): Use
  :func:`~generative_compiler.tensor.lower_complex_to_real`,
  :func:`~generative_compiler.tensor.split_complex_feeds`, and
  :func:`~generative_compiler.tensor.combine_complex_outputs` to lower
  ``complex64``/``complex128`` programs onto the full real optimizer and
  backend stack.
