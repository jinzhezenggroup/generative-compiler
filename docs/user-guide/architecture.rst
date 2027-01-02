.. _compiler-architecture:

Compiler Architecture & Structured ``low_ir``
=============================================

Generative Compiler is organized as a **strict 7-layer directed acyclic graph
(DAG)** enforced continuously by ``tools/check_compiler_boundaries.py``. Every
layer imports only from lower layers, remains lightweight and **NumPy-free** on
import for ahead-of-time compilation, and keeps domain libraries (such as
``mlip``) and ML frameworks strictly outside the compiler core.

7-Layer Compiler Pipeline
-------------------------

.. raw:: html

   <svg class="gc-diagram" viewBox="0 0 760 456" role="img"
        aria-label="Generative Compiler 7-layer architecture DAG">
     <defs>
       <marker id="gc-arch-arrow" viewBox="0 0 10 10" refX="8" refY="5"
               markerWidth="6" markerHeight="6" orient="auto-start-reverse">
         <path d="M 0 1 L 10 5 L 0 9 z" class="gc-svg-edge-tip"/>
       </marker>
       <marker id="gc-arch-accent-arrow" viewBox="0 0 10 10" refX="8" refY="5"
               markerWidth="6" markerHeight="6" orient="auto-start-reverse">
         <path d="M 0 1 L 10 5 L 0 9 z" class="gc-svg-transform-tip"/>
       </marker>
     </defs>

     <!-- Layer 6: Frontends -->
     <rect x="20" y="12" width="720" height="52" rx="8" class="gc-svg-node gc-svg-node-accent"/>
     <text x="36" y="32" class="gc-svg-label">Layer 6 — Zero-Rewrite Frontends</text>
     <text x="36" y="50" class="gc-svg-sub">array_api (2025.12)  ·  torch_fx (torch.compile / Core ATen)  ·  jax_jaxpr  ·  pt2_export  ·  tf_graphdef</text>

     <line x1="380" y1="64" x2="380" y2="82" class="gc-svg-transform" marker-end="url(#gc-arch-accent-arrow)"/>

     <!-- Layer 1: IR -->
     <rect x="20" y="84" width="224" height="58" rx="8" class="gc-svg-node gc-svg-node-neutral"/>
     <text x="34" y="106" class="gc-svg-label">Layer 1 — ir</text>
     <text x="34" y="124" class="gc-svg-sub">TensorIR, Program, SymDim</text>

     <!-- Layer 2: AD -->
     <rect x="268" y="84" width="224" height="58" rx="8" class="gc-svg-node gc-svg-node-neutral"/>
     <text x="282" y="106" class="gc-svg-label">Layer 2 — ad</text>
     <text x="282" y="124" class="gc-svg-sub">JVP, VJP, Hessian, Remat</text>

     <!-- Layer 3: Opt -->
     <rect x="516" y="84" width="224" height="58" rx="8" class="gc-svg-node gc-svg-node-neutral"/>
     <text x="530" y="106" class="gc-svg-label">Layer 3 — opt</text>
     <text x="530" y="124" class="gc-svg-sub">optimize, precision, rules</text>

     <line x1="244" y1="113" x2="266" y2="113" class="gc-svg-edge" marker-end="url(#gc-arch-arrow)"/>
     <line x1="492" y1="113" x2="514" y2="113" class="gc-svg-edge" marker-end="url(#gc-arch-arrow)"/>

     <!-- Arrow down to Layer 4 -->
     <line x1="380" y1="142" x2="380" y2="164" class="gc-svg-transform" marker-end="url(#gc-arch-accent-arrow)"/>

     <!-- Layer 4: low_ir -->
     <rect x="20" y="166" width="720" height="66" rx="8" class="gc-svg-node gc-svg-node-ok"/>
     <text x="36" y="188" class="gc-svg-label">Layer 4 — Structured Low-Level Tile/Loop IR &amp; Pluggable Targets (generative_compiler.low_ir)</text>
     <text x="36" y="206" class="gc-svg-sub">AST Builders + TileMMA  →  Static Verifier  →  FMA/LICM/CSE/DCE  →  Capability Legalizer (df64 / Sync / Tree)</text>
     <text x="36" y="222" class="gc-svg-sub">TargetBackend Plugins: CUDA  ·  CPU C++17  ·  WebGPU WGSL  ·  AMD HIP  ·  Apple Metal  ·  Custom NPU</text>

     <!-- Fan-out to Layer 5 Backends -->
     <line x1="108" y1="232" x2="108" y2="254" class="gc-svg-edge" marker-end="url(#gc-arch-arrow)"/>
     <line x1="290" y1="232" x2="290" y2="254" class="gc-svg-edge" marker-end="url(#gc-arch-arrow)"/>
     <line x1="472" y1="232" x2="472" y2="254" class="gc-svg-edge" marker-end="url(#gc-arch-arrow)"/>
     <line x1="652" y1="232" x2="652" y2="254" class="gc-svg-edge" marker-end="url(#gc-arch-arrow)"/>

     <!-- Layer 5: Target-Isolated Backends -->
     <rect x="20" y="256" width="174" height="84" rx="8" class="gc-svg-node gc-svg-node-neutral"/>
     <text x="32" y="278" class="gc-svg-label">backends.cpu</text>
     <text x="32" y="296" class="gc-svg-sub">C++17 / OpenMP</text>
     <text x="32" y="312" class="gc-svg-sub">Dynamic resident arena</text>
     <text x="32" y="328" class="gc-svg-sub">CUDA-isolated</text>

     <rect x="204" y="256" width="174" height="84" rx="8" class="gc-svg-node gc-svg-node-accent"/>
     <text x="216" y="278" class="gc-svg-label">backends.cuda</text>
     <text x="216" y="296" class="gc-svg-sub">Pass-driven FusionPipeline</text>
     <text x="216" y="312" class="gc-svg-sub">step_emitters &amp; nodelocal</text>
     <text x="216" y="328" class="gc-svg-sub">cuBLAS / WMMA / Graphs</text>

     <rect x="388" y="256" width="174" height="84" rx="8" class="gc-svg-node gc-svg-node-neutral"/>
     <text x="400" y="278" class="gc-svg-label">backends.wasm</text>
     <text x="400" y="296" class="gc-svg-sub">WASM32 / SIMD128</text>
     <text x="400" y="312" class="gc-svg-sub">Emscripten export</text>
     <text x="400" y="328" class="gc-svg-sub">CUDA-isolated</text>

     <rect x="572" y="256" width="168" height="84" rx="8" class="gc-svg-node gc-svg-node-neutral"/>
     <text x="584" y="278" class="gc-svg-label">backends.webgpu</text>
     <text x="584" y="296" class="gc-svg-sub">WGSL 1.0 shaders</text>
     <text x="584" y="312" class="gc-svg-sub">Shared weights.bin</text>
     <text x="584" y="328" class="gc-svg-sub">CUDA-isolated</text>

     <!-- Layer 0: common -->
     <line x1="380" y1="340" x2="380" y2="366" class="gc-svg-edge" marker-end="url(#gc-arch-arrow)"/>
     <rect x="20" y="368" width="720" height="58" rx="8" class="gc-svg-kernel-frame"/>
     <text x="36" y="390" class="gc-svg-label">Layer 0 — Shared Zero-Dependency Infrastructure (generative_compiler.common)</text>
     <text x="36" y="408" class="gc-svg-sub">Target profiles  ·  Arena interval packing  ·  PassManager  ·  Provenance &amp; cache keys  ·  Zero upward imports</text>
     <text x="380" y="446" text-anchor="middle" class="gc-svg-caption">Canonical implementations live in ir/, ad/, opt/, low_ir/, and backends/; legacy tensor/*.py files are thin re-export shims.</text>
   </svg>

Canonical Package Map
---------------------

.. list-table::
   :header-rows: 1
   :widths: 10 28 62

   * - Layer
     - Package
     - Responsibility
   * - **0**
     - :mod:`generative_compiler.common`
     - Hardware target profiles, arena lifetime packing, pass manager, provenance, and ABI helpers. Strictly zero upward imports.
   * - **1**
     - :mod:`generative_compiler.ir`
     - Canonical ``TensorIR`` types (:class:`~generative_compiler.tensor.types.IndexSpace`, :class:`~generative_compiler.tensor.types.Index`, :class:`~generative_compiler.tensor.types.TensorSpec`), graph ops, :class:`~generative_compiler.tensor.program.Program`, symbolic shape propagation, and lazy NumPy ``execute``.
   * - **2**
     - :mod:`generative_compiler.ad`
     - Forward-mode ``linearize`` (JVP), reverse-mode ``transpose_program`` (VJP), ``hessian_program``, and dynamic activation rematerialization.
   * - **3**
     - :mod:`generative_compiler.opt`
     - Target-independent ``optimize`` / ``rewrite`` passes, precision lowering, materialization planning, and contraction complexity reassociation.
   * - **4**
     - :mod:`generative_compiler.low_ir`
     - Structured low-level tile/loop kernel IR with static safety verification, FMA/LICM/CSE/DCE passes, and CUDA/C++17/WGSL emitters.
   * - **5**
     - :mod:`generative_compiler.backends`
     - Target-isolated ``backends.cpu``, ``backends.cuda``, ``backends.wasm``, and ``backends.webgpu`` plus the unified ``compile_dynamic_program`` / ``export_program`` facade.
   * - **6**
     - Frontends
     - ``array_api``, ``torch_fx``, ``jax_jaxpr``, ``pt2_export``, and ``tf_graphdef``.

Structured Low-Level Tile/Loop IR (``low_ir``)
----------------------------------------------

:mod:`generative_compiler.low_ir` sits between high-level ``TensorIR`` graphs
and target-specific code emitters. Instead of assembling target strings
directly inside backend loops, kernels are represented as immutable typed AST
nodes (:class:`~generative_compiler.low_ir.ir.KernelFunc` and
:class:`~generative_compiler.low_ir.ir.LowIrModule`):

- **Static Verification** (:func:`~generative_compiler.low_ir.verify.verify_kernel`,
  :func:`~generative_compiler.low_ir.verify.verify_module`):
  Checks variable scoping, readonly buffer write protection, shared-memory byte
  budgets, legal vector/warp widths, and **divergent barrier safety** (rejecting
  ``Barrier`` nodes nested inside non-uniform ``IfStmt`` branches).
- **Composable Optimization Passes**
  (:func:`~generative_compiler.low_ir.passes.optimize_kernel`,
  :func:`~generative_compiler.low_ir.passes.optimize_module`):
  Fixed-point runner executing algebraic simplification & FMA contraction,
  loop-invariant code motion (LICM), block-scoped CSE, constant-branch folding,
  and unused-binding DCE.
- **Parameterized Schedules & Cost Model**
  (:mod:`generative_compiler.low_ir.schedule`):
  :class:`~generative_compiler.low_ir.schedule.TargetProfile` hardware presets
  (``cuda_sm80`` / ``sm89`` / ``sm90`` / ``sm120``, ``cpu_avx2`` / ``avx512``,
  ``webgpu_default``), analytical occupancy & shared-memory cost selection
  (:func:`~generative_compiler.low_ir.schedule.select_best_gemm_schedule`), and
  pure-AST kernel builders
  (:func:`~generative_compiler.low_ir.schedule.build_tiled_gemm_kernel`,
  :func:`~generative_compiler.low_ir.schedule.build_dynk_gemm_kernel`,
  :func:`~generative_compiler.low_ir.schedule.build_warp_reduction_kernel`).
- **Sparse / CSR & Fused NodeLocal MLP Builders**
  (:mod:`generative_compiler.low_ir.sparse_kernels`):
  Pure-AST builders for destination-centric CSR edge aggregation
  (:func:`~generative_compiler.low_ir.sparse_kernels.build_csr_edge_aggregate_kernel`)
  and CTA-cooperative shared-memory 2-layer fused NodeLocal MLPs
  (:func:`~generative_compiler.low_ir.sparse_kernels.build_nodelocal_fused_mlp_kernel`),
  plus ``runtime_indexed_scatter_add`` and ``runtime_segment_sum`` lowering in
  :func:`~generative_compiler.low_ir.lower_tensor.lower_tensor_program`.
- **Hardware-in-the-Loop Persistent Autotuner**
  (:mod:`generative_compiler.low_ir.autotune`):
  :class:`~generative_compiler.low_ir.autotune.AutotuneCache` and
  :func:`~generative_compiler.low_ir.autotune.autotune_gemm_schedule` benchmark
  candidate schedules on real CPU (``g++``) or CUDA GPU (``nvcc`` + CUDA
  events) hardware, persist winning schedules atomically to JSON cache, and
  fall back cleanly to the analytical cost model when hardware is unavailable.
- **Production Dynamic Bridge & ``use_low_ir="auto"``**
  (:func:`~generative_compiler.low_ir.dynamic_bridge.compile_dynamic_program_via_low_ir`):
  Pass ``use_low_ir=True`` or ``use_low_ir="auto"`` (plus optional
  ``autotune_cache_dir``) to ``compile_dynamic_program`` to lower eligible
  dynamic ``TensorIR`` programs through verified, optimized ``low_ir`` into
  drop-in CPU, CUDA, and WebGPU bundles sharing the standard C ABI and
  ``weights.bin``.
- **Multi-Target Pluggable Backends & Capability-Driven Legalization**
  (:mod:`generative_compiler.low_ir.target_backend`,
  :mod:`generative_compiler.low_ir.legalize`,
  :mod:`generative_compiler.low_ir.mma`):
  Every hardware architecture declares a :class:`~generative_compiler.low_ir.legalize.TargetCapabilities`
  contract (FP64/FP16/BF16, ``fp64_policy``, ``unified_memory``, shared-memory
  budget, subgroup reduction width, async copy, MMA shapes, and atomic support)
  and implements the minimal 4-method
  :class:`~generative_compiler.low_ir.target_backend.TargetBackend` protocol.
  Calling :func:`~generative_compiler.low_ir.target_backend.compile_low_ir_for_target`
  runs ``verify`` → ``optimize`` → capability legalization
  (:func:`~generative_compiler.low_ir.legalize.lower_async_copy_to_sync`,
  :func:`~generative_compiler.low_ir.legalize.lower_fp64_to_fp32`,
  :func:`~generative_compiler.low_ir.legalize.lower_fp64_to_dekker_df64`,
  :func:`~generative_compiler.low_ir.legalize.lower_warp_reduce_to_shared`,
  :func:`~generative_compiler.low_ir.legalize.scalarize_vector_loads`) →
  post-legalization ``verify`` → thin emission for all five built-in targets
  (``cuda``, ``cpp``, ``wgsl``, ``hip``, ``metal``) plus any custom plugin
  registered with
  :func:`~generative_compiler.low_ir.target_backend.register_target_backend`.
- **Graded FP64 Policy & Apple Metal Unified Memory Runtime**
  (:mod:`generative_compiler.low_ir.emit_metal`,
  :mod:`generative_compiler.low_ir.emit_hip`):
  Targets without native hardware FP64 (Apple Silicon Metal and WebGPU) choose
  between fast ``fp64_policy="demote_f32"`` and high-precision
  ``fp64_policy="dekker_df64"`` (~48-bit significand via pure-AST Knuth
  ``TwoSum`` + FMA ``TwoProd`` pairs).
  :func:`~generative_compiler.low_ir.legalize.prefers_destination_centric_csr`
  guides lowering to atomic-free destination-centric CSR aggregation when native
  FP64/FP32 atomics are unavailable, and
  :func:`~generative_compiler.low_ir.emit_metal.emit_metal_host_launcher` /
  :func:`~generative_compiler.low_ir.emit_metal.compile_metal_source_to_metallib`
  provide Apple Silicon ``MTLResourceStorageModeShared`` Unified Memory zero-copy
  launchers and ``xcrun metal`` AOT compilation (tested continuously on GitHub
  Actions ``macos-15``).
- **Production Legacy Kernel Migration**:
  Production kernels across ``backends.cuda._cuda_dynamic`` (auto-CSR utilities,
  batched static zeroing, standalone pointwise, inner/outer reductions, and pure
  elementwise NodeLocal regions), ``backends.cpu.cpu_resident_dynamic_emit``,
  ``backends.webgpu.webgpu_emit``, and ``backends.fused_loop`` now emit through
  verified, optimized ``low_ir`` AST builders
  (:mod:`generative_compiler.low_ir.legacy_kernels`) and record their emitted
  kernels in ``manifest["low_ir_kernels"]``.

Example: Compiling One ``LowIrModule`` to CUDA, HIP, Metal, WGSL, and C++17
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from generative_compiler.ir import (
       Index,
       IndexSpace,
       Program,
       TensorSpec,
       add,
       einsum,
       input_tensor,
       multiply,
       reduce_sum,
       tanh,
   )
   from generative_compiler.low_ir import (
       APPLE_M3_DF64_CAPABILITIES,
       compile_low_ir_for_target,
       lower_tensor_program,
   )
   from generative_compiler.opt import optimize

   i = Index("i", IndexSpace("N", "batch", 8))
   j = Index("j", IndexSpace("D", "component", 4))
   k = Index("k", IndexSpace("M", "auxiliary", 3))

   x = input_tensor("x", TensorSpec((i, j), "float32", role="input"))
   w = input_tensor("w", TensorSpec((j, k), "float32", role="input"))
   h = tanh(add(multiply(x, x), x))
   row_sum = reduce_sum(einsum("ij,jk->ik", h, w), (1,))
   prog = optimize(Program(outputs={"row_sum": row_sum}))

   lowered = lower_tensor_program(prog, dynamic_axes={"x": {0: "N"}}, symbol_order=("N",))
   cuda_art = compile_low_ir_for_target(lowered.module, "cuda", emit_launch_wrappers=True)
   hip_art = compile_low_ir_for_target(lowered.module, "hip", emit_launch_wrappers=True)
   metal_art = compile_low_ir_for_target(
       lowered.module, "metal", capabilities=APPLE_M3_DF64_CAPABILITIES
   )
   cpp_art = compile_low_ir_for_target(lowered.module, "cpp")
   wgsl_art = compile_low_ir_for_target(lowered.module, "wgsl")

Modular Dynamic CUDA Emitter & ``DynamicFusionPipeline``
--------------------------------------------------------

The dynamic CUDA resident backend lives canonically under
``generative_compiler.backends.cuda._cuda_dynamic`` (with transparent
``tensor/_cuda_dynamic`` compatibility shims) and decomposes code generation
into cohesive modules communicating through explicit typed dataclass contexts:

- ``fusion_pipeline.py`` & ``pipeline_passes.py`` — Pass-driven
  :class:`~generative_compiler.backends.cuda._cuda_dynamic.fusion_pipeline.DynamicFusionPipeline`,
  :class:`~generative_compiler.backends.cuda._cuda_dynamic.fusion_pipeline.FusionPassConfig`,
  :class:`~generative_compiler.backends.cuda._cuda_dynamic.fusion_pipeline.FusionCostEstimate`,
  :class:`~generative_compiler.backends.cuda._cuda_dynamic.fusion_pipeline.RegionClaimTable`,
  and :class:`~generative_compiler.backends.cuda._cuda_dynamic.fusion_pipeline.PassDecision`
  enforcing strict disjoint ownership across primary passes, supporting
  per-pass disabling (``disabled_fusion_passes``) and pass bisection
  (``max_fusion_passes``), and recording the full decision & cost trail in
  ``manifest["fusion_pipeline"]``.
- ``nodelocal_segment.py``, ``nodelocal_emit.py`` & ``nodelocal_emitters/`` —
  Per-node region segmentation, rematerialization splitting, inline MMA/SIMT
  absorption, and modular vectorized ``float4`` / warp-cooperative SMEM kernel
  emission.
- ``gemm_fusion_match.py``, ``dynk_prologue.py``, ``warp_matmul.py``, &
  ``dynk_gemm_templates.py`` — Concat/slice/interleaved GEMM fusion, dynamic-K
  operand prologues, warp-cooperative matmuls, and WMMA/SIMT CUDA kernel
  templates.
- ``step_emit.py`` & ``step_emitters/``, ``dag_chunk_emit.py``, &
  ``manifest_builder.py`` — Modular op-family step emitters (GEMM, dynamic-K,
  batched GEMM, scatter, reduction/einsum, linalg/conv, generic fallback),
  symbolic-axis DAG coalescing, L2 chunking, receiver-band macro-tiling,
  multi-lane stream scheduling, and host/manifest assembly.

Automated Boundary Enforcement
------------------------------

Run the architectural boundary verifier locally at any time:

.. code-block:: bash

   python3 tools/check_compiler_boundaries.py

This check enforces:

1. **7-Layer DAG Direction**: AST inspection rejects forbidden upward or
   cross-layer imports across ``common``, ``ir``, ``ad``, ``opt``, ``low_ir``,
   and ``backends``.
2. **Backend Target Isolation**: ``backends.cpu``, ``backends.wasm``, and
   ``backends.webgpu`` cannot import CUDA modules.
3. **Zero-NumPy AOT Core**: Importing all canonical packages and running
   end-to-end IR → AD → Optimize → ``low_ir`` → CPU/CUDA/WASM/WebGPU AOT
   codegen succeeds with ``numpy`` disabled.
4. **Zero-Domain Core**: Core compiler packages and generic frontends never
   import ``generative_compiler.mlip`` or optional ML frameworks.
