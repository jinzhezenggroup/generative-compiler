Generative Compiler Documentation
=================================

**Generative Compiler** (``generative-compiler``) is a domain-agnostic
**TensorIR**, **composable automatic differentiation**, **Array API 2025.12**,
**PyTorch Core ATen FX** (``torch.compile``), **JAX Jaxpr**, and **dynamic AOT
CUDA / CPU / WASM / WebGPU** compiler powering scientific computing workloads
across `GenerativeQC <https://github.com/jinzhezenggroup/generativeqc>`_ and
`GenerativeMD <https://github.com/jinzhezenggroup/generativemd>`_.

Key Capabilities
----------------

- **Immutable Typed TensorIR** (:mod:`generative_compiler.tensor`):
  Symbolic dynamic-shape (``N``, ``E``, ...) SSA tensor graphs with exact
  rational coefficients, explicit index-space semantics, declared symmetries,
  content-addressed hashing, and data-only replay.
- **Composable Automatic Differentiation** (:mod:`generative_compiler.tensor.ad_program`):
  Pure IR-to-IR forward-mode ``linearize`` (JVP) and reverse-mode
  ``transpose_program`` (VJP) — supporting conservative forces
  (:math:`\mathbf{F} = -\nabla_{\mathbf{R}} E`), complex Wirtinger/R-linear AD,
  and automatic special-derivative recognition (:ref:`SAD001 <rule-SAD001>`, :ref:`SAD005 <rule-SAD005>`, :ref:`SAD011 <rule-SAD011>`, :ref:`SAD012 <rule-SAD012>`).
- **Zero-Rewrite Frontends**:
  Trace standard Array API 2025.12 functions (:mod:`generative_compiler.array_api`),
  use PyTorch ``torch.compile(..., backend="generative_compiler")`` or direct FX
  lowering (:mod:`generative_compiler.torch_fx`), or lower pure JAX / Flax
  functions via ``jax.make_jaxpr`` (:mod:`generative_compiler.jax_jaxpr`).
- **Structured Low-Level Tile/Loop IR** (:mod:`generative_compiler.low_ir`):
  Immutable typed kernel AST with static safety verification (divergent-barrier
  and shared-memory budget checks), composable FMA/LICM/CSE/DCE optimization
  passes, and unified CUDA / C++17 / WGSL emitters.
- **Multi-Backend Dynamic AOT Codegen** (:func:`generative_compiler.backends.compile_dynamic_program`):
  Compile one TensorIR graph to standalone zero-LibTorch **CUDA C++** (with
  NodeLocal ``float4``/SMEM fusion, CSR edge fusion, fused residual MLPs,
  ``cublasGemmEx``, and multi-stream CUDA Graphs), **CPU / WASM-SIMD C++17**,
  or **WebGPU 1.0 WGSL** sharing a byte-identical ``weights.bin``.
- **Deterministic Optimization & Inspection** (:ref:`optimization-rules`):
  Every compiler optimization rule is documented with its preservation contract
  (bit-exact, algebraic, or schedule), safety invariants, and pass-bisection
  controls.

Where to Start
--------------

- **New to Generative Compiler?** Start with :doc:`user-guide/installation`,
  :doc:`user-guide/quickstart`, and :doc:`user-guide/architecture`.
- **Using PyTorch, JAX, or Array API?** See :doc:`user-guide/frontends` and
  :doc:`user-guide/autodiff`.
- **Looking up an optimization pass or debugging a rewrite?** Browse the
  auto-generated :doc:`rules/index` catalog and
  :doc:`user-guide/optimization-and-debugging`.
- **Targeting CUDA, CPU/WASM, or WebGPU?** Read :doc:`user-guide/backends`.

.. toctree::
   :maxdepth: 2
   :caption: Documentation

   user-guide/index
   rules/index
   reference/primitives
   api/index
   changelog
