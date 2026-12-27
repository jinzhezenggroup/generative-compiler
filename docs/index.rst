Generative Compiler Documentation
=================================

**Generative Compiler** (``generative-compiler``) is a domain-agnostic
**TensorIR**, **composable higher-order automatic differentiation**, **Array API**,
**PyTorch Core ATen FX** (``torch.compile``), and **dynamic AOT CUDA / CPU /
WASM / WebGPU** compiler powering scientific computing workloads across
`GenerativeQC <https://github.com/jinzhezenggroup/generativeqc>`_,
`GenerativeMD <https://github.com/jinzhezenggroup/generativemd>`_, and
`DeePMD-kit <https://github.com/deepmodeling/deepmd-kit>`_.

Key Capabilities
----------------

- **Immutable Typed TensorIR** (:mod:`generative_compiler.tensor`):
  Symbolic dynamic-shape (``N``, ``E``, ...) SSA tensor graphs with exact
  rational coefficients, explicit index-space semantics, declared symmetries,
  content-addressed hashing, and data-only replay.
- **Composable Higher-Order AD** (:mod:`generative_compiler.tensor.ad_program`):
  Arbitrary composition of forward-mode ``linearize`` (JVP) and reverse-mode
  ``transpose_program`` (VJP) — supporting 1st-order forces
  (:math:`\mathbf{F} = -\nabla_{\mathbf{R}} E`), 2nd-order Hessian-vector
  products (:math:`H\mathbf{v}`), and 3rd-order joint :math:`E+F+H` training
  with :math:`O(1)` arena VRAM reuse.
- **Zero-Rewrite Frontends**:
  Trace standard Array API functions (:mod:`generative_compiler.array_api`) or
  lower unmodified PyTorch modules via ``make_fx`` + Core ATen decompositions
  (:mod:`generative_compiler.torch_fx`).
- **Multi-Backend Dynamic AOT Codegen** (:func:`generative_compiler.tensor.compile_dynamic_program`):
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

- **New to Generative Compiler?** Start with :doc:`user-guide/installation` and
  :doc:`user-guide/quickstart`.
- **Using PyTorch or Array API?** See :doc:`user-guide/frontends` and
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
