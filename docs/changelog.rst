.. _changelog:

Changelog
=========

All notable changes to **Generative Compiler** are documented in this file.
Versioning follows `Semantic Versioning <https://semver.org/>`_.

Unreleased / v0.2.0
-------------------

Architecture & Package Governance
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- **7-Layer DAG Package Architecture**: Reorganized the compiler into seven
  strictly layered packages enforced continuously by
  ``tools/check_compiler_boundaries.py``:

  - Layer 0: :mod:`generative_compiler.common` (target profiles, arena lifetime
    packing, pass manager, provenance; strictly zero upward imports).
  - Layer 1: :mod:`generative_compiler.ir` (immutable ``TensorIR``,
    ``Program``, symbolic dynamic shapes, contracts).
  - Layer 2: :mod:`generative_compiler.ad` (forward/reverse/Hessian IR-to-IR
    AD, special-derivative rules, dynamic rematerialization).
  - Layer 3: :mod:`generative_compiler.opt` (algebraic/exact optimization,
    e-graph contraction search, precision policies, fusion).
  - Layer 4: :mod:`generative_compiler.low_ir` (structured tile/loop IR,
    verifier, optimization passes, capability legalization, target emitters).
  - Layer 5: :mod:`generative_compiler.backends` (target-isolated
    ``backends.cpu``, ``backends.cuda``, ``backends.wasm``, and
    ``backends.webgpu`` packages).
  - Layer 6: Zero-rewrite frontends (:mod:`generative_compiler.array_api`,
    :mod:`generative_compiler.torch_fx`, :mod:`generative_compiler.jax_jaxpr`,
    :mod:`generative_compiler.pt2_export`,
    :mod:`generative_compiler.tf_graphdef`).

- **Zero-NumPy Core Package & Self-Hosted CPU Runtime**: Removed ``numpy`` and
  ``array-api-compat`` from required core dependencies (now optional under the
  ``[numpy]``, ``[torch]``, and ``[jax]`` extras). Added pure-stdlib
  :class:`~generative_compiler.backends.cpu.HostTensor`, self-hosted zero-NumPy
  native CPU execution (:func:`~generative_compiler.backends.cpu.compile_selfhosted_cpu`,
  :func:`~generative_compiler.backends.cpu.compile_selfhosted_low_ir`,
  :func:`~generative_compiler.backends.cpu.eval_program_selfhosted`),
  zero-NumPy ``weights.bin`` packing, NumPy-free FFT codegen/CPU execution, and
  self-hosted 1D cubic/quintic (DP-compress) Hermite tabulation
  (:func:`~generative_compiler.backends.cpu.tabulate_radial_mlp_program_selfhosted`).

- **Public API Snapshot Contract**: Added SemVer backwards-compatibility
  contract tests across the 8 canonical public packages
  (``generative_compiler``, ``ir``, ``ad``, ``opt``, ``low_ir``, ``backends``,
  ``rules``, ``array_api``) verifying export retention and callable signature
  compatibility.

Structured ``low_ir`` Hardware Primitives & Backends
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- **Domain-Agnostic Hardware Primitives Across 5 Targets**: Completed
  structured ``low_ir`` primitives including :class:`~generative_compiler.low_ir.AtomicOp`
  (``cas``, ``and``, ``exch``, ``add``, ``or``, ``max``, ``min``),
  :class:`~generative_compiler.low_ir.WarpShuffle` (including ``up``, ``down``,
  ``idx``, and ``xor``), :class:`~generative_compiler.low_ir.WarpVote`,
  :class:`~generative_compiler.low_ir.WarpScan`, integer bit intrinsics
  (``clz`` / ``ffs``), and strict IEEE-754 ``rounding="rn"`` arithmetic across
  all five codegen targets: **CUDA**, **AMD ROCm HIP**, **Apple Silicon
  Metal**, **WebGPU WGSL**, and **CPU C++17 SPMD**.
- **Pluggable Hardware Backend Registry & Real Apple Silicon Metal Execution**:
  Introduced the :class:`~generative_compiler.low_ir.TargetBackend` protocol,
  :class:`~generative_compiler.low_ir.TargetCapabilities` descriptors,
  :func:`~generative_compiler.low_ir.compile_low_ir_for_target`, capability-driven
  legalization (including Dekker ``df64`` emulated FP64), and real Apple
  Silicon Metal AOT compilation and execution.

Optimization Rules & Deprecation Schedule
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- **Universal Optimization Rules & Ruff-Style Redirects**: Consolidated
  compiler optimization rules in :mod:`generative_compiler.rules` across the
  ``OPT``, ``ALG``, ``AFF``, ``FUS``, ``MEM``, ``LOW`` (and ``SAD``)
  categories, with permanent Ruff-style deprecated rule redirects
  (:data:`~generative_compiler.rules.RULE_REDIRECTS`) so legacy rule codes and
  documentation anchors remain resolvable.
- **Legacy ``tensor/`` Shim Deprecation Policy**: Legacy compatibility shims
  under ``generative_compiler.tensor.*`` are formally deprecated in ``v0.2.0``
  and scheduled for removal in ``v0.4.0``. Zero breaking changes are introduced
  for existing callers (including ``python -Werror`` runs); opt-in deprecation
  audits can be enabled with ``GENERATIVE_COMPILER_WARN_DEPRECATED=1`` via
  ``generative_compiler.tensor._shim_deprecation``.

v0.1.8 (2026-12-29)
-------------------

- Baseline release prior to the 7-layer package architecture, pluggable
  ``low_ir`` target registry, and multi-target hardware primitive expansion.
- Includes core ``TensorIR``, forward/reverse AD, Array API / PyTorch FX / JAX
  Jaxpr frontends, and dynamic AOT code generation for CUDA, CPU/WASM, and
  WebGPU.
