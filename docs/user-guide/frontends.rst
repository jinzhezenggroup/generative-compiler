Frontends: Array API, PyTorch FX, JAX Jaxpr & TensorIR
======================================================

Generative Compiler accepts computations through four frontends—all lowering
into the exact same immutable :class:`~generative_compiler.tensor.Program` IR
so optimization, AD, and multi-backend codegen are 100% shared.

1. Array API 2025.12 Frontend (``generative_compiler.array_api``)
-----------------------------------------------------------------

The symbolic Array API 2025.12 frontend implements ``__array_namespace__``,
``__array_api_version__ = "2025.12"``, ``__array_namespace_info__()``, and
over 110 standard operations (real & complex elementwise math including
``cbrt``, ``asinh``/``acosh``/``atanh``, ``logaddexp``, ``hypot``, ``real``/
``imag``/``conj``/``angle``; reductions & cumulative scans ``std``, ``all``,
``any``, ``cumulative_sum``, ``cumulative_prod``, ``diff``, ``count_nonzero``;
creation & shapes ``linspace``, ``tril``, ``triu``, ``unstack``, ``meshgrid``;
and ``linalg`` helpers ``cross``, ``vector_norm``, ``matrix_norm``, ``outer``,
``diagonal``, ``trace``, ``matmul``, ``tensordot``, ``vecdot``).

.. code-block:: python

   from generative_compiler.array_api import capabilities, trace
   from generative_compiler.array_api import namespace as xp
   from generative_compiler.tensor import Index, IndexSpace, TensorSpec

   n = IndexSpace("n", "batch", 8)
   c = IndexSpace("c", "matrix", 4)
   spec = TensorSpec((Index("i", n), Index("j", c)), dtype="float64", role="input")

   def fn(a, b):
       return {
           "sum": xp.sum(xp.add(a, b), axis=1),
           "norm2": xp.sum(xp.multiply(a, a)),
       }

   prog = trace(fn, {"a": spec, "b": spec})
   print("Supported functions:", len(capabilities()["functions"]))

See :doc:`/reference/primitives` for the full auto-generated table of
supported Array API functions.

Zero-copy DLPack Interop
~~~~~~~~~~~~~~~~~~~~~~~~

Use :func:`~generative_compiler.array_api.import_dlpack` and
:func:`~generative_compiler.array_api.dlpack_device` to inspect and import
external array buffers via the DLPack protocol without copying data.

2. PyTorch Core ATen FX Frontend (``generative_compiler.torch_fx``)
-------------------------------------------------------------------

Install with ``pip install "generative-compiler[torch]"`` to lower unmodified
PyTorch ``nn.Module`` or functional models via
``make_fx(functionalize(fn), decomposition_table=core_aten_decompositions())``.

Using ``torch.compile``
~~~~~~~~~~~~~~~~~~~~~~~

Generative Compiler registers a ``torch_dynamo_backends`` entry point named
``"generative_compiler"`` (:func:`~generative_compiler.torch_fx.torch_compile_backend`),
so you can invoke ``torch.compile`` directly by name without extra imports:

.. code-block:: python

   import torch

   model = torch.nn.Sequential(
       torch.nn.Linear(8, 16),
       torch.nn.SiLU(),
       torch.nn.Linear(16, 1),
   )
   compiled = torch.compile(model, backend="generative_compiler")
   out = compiled(torch.randn(10, 8))

   # Optional configuration via options=
   compiled_f64 = torch.compile(
       model.double(),
       backend="generative_compiler",
       options={
           "default_float_dtype": "float64",
           "execution": "native_cpu",      # "auto" | "native_cpu" | "native_cuda" | "interpreter"
           "enable_autograd": True,        # native reverse-mode TensorIR VJP backward()
       },
   )

You can also construct the backend callable explicitly with
:func:`~generative_compiler.torch_fx.make_torch_compile_backend`.

Direct Lowering to TensorIR for AD & AOT Export
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For standalone CUDA/CPU/WebGPU AOT compilation or reverse-mode AD
(such as conservative forces), lower a PyTorch callable explicitly with
:func:`~generative_compiler.torch_fx.lower_fx_to_tensor_ir`:

.. code-block:: python

   import torch
   from generative_compiler.torch_fx import (
       build_energy_force_program,
       lower_fx_to_tensor_ir,
   )

   def energy_model(coord):
       return (coord ** 2).sum()

   prog_e, tracer = lower_fx_to_tensor_ir(
       energy_model,
       (torch.randn(5, 3),),
       input_names=("coord",),
       differentiable_inputs={"coord"},
   )

   # Reverse-mode VJP: (energy, grad_coord)
   prog_ef = build_energy_force_program(prog_e, energy_output="out", coord_input="coord")

All static PyTorch parameters captured during tracing are externalized in
``tracer.weights`` so they serialize directly into ``weights.bin``.

3. JAX ``ClosedJaxpr`` Frontend (``generative_compiler.jax_jaxpr``)
-------------------------------------------------------------------

Install with ``pip install "generative-compiler[jax]"`` to lower pure JAX /
Flax / Haiku / Equinox functions via ``jax.make_jaxpr`` into symbolic TensorIR
using :func:`~generative_compiler.jax_jaxpr.lower_jaxpr_to_tensor_ir`, compile
them directly into standalone native CPU/CUDA callables via
:func:`~generative_compiler.jax_jaxpr.compile_jax_function`, or export dynamic
``(N, E)`` edge-graph MLIPs with
:func:`~generative_compiler.jax_jaxpr.trace_jax_edge_mlip`:

.. code-block:: python

   import jax.numpy as jnp
   from generative_compiler.jax_jaxpr import trace_jax_edge_mlip

   def pair_energy(edge_vec, dst_idx, src_idx, dst_type):
       r2 = jnp.sum(edge_vec * edge_vec, axis=-1)
       return jnp.sum(jnp.exp(-r2))

   traced, spec = trace_jax_edge_mlip(pair_energy, rcut=5.0, species=["H", "O"])

4. Direct TensorIR Construction (``generative_compiler.tensor``)
----------------------------------------------------------------

When you need explicit index-space kinds (for example ``occupied``,
``virtual``, ``ao``, ``auxiliary``), declared permutation/Hermitian
:class:`~generative_compiler.tensor.Symmetry` annotations, or exact rational
coefficients, construct a :class:`~generative_compiler.tensor.Program` directly
with the primitive factories in :mod:`generative_compiler.tensor.ir`:

.. code-block:: python

   from fractions import Fraction
   from generative_compiler.tensor import (
       Index,
       IndexSpace,
       Program,
       Symmetry,
       TensorSpec,
       add,
       einsum,
       input_tensor,
   )

   ao = IndexSpace("ao", "ao", 6)
   i, j, k = Index("i", ao), Index("j", ao), Index("k", ao)
   sym2 = (Symmetry((1, 0), sign=1),)

   D = input_tensor("D", TensorSpec((i, j), dtype="float64", role="input", symmetries=sym2))
   F = input_tensor("F", TensorSpec((j, k), dtype="float64", role="input", symmetries=sym2))
   G = einsum("ij,jk->ik", D, F, coefficient=Fraction(1, 2))
   out = add(G, F, coefficients=(1, 1))
   prog = Program({"out": out})

5. Zero-Code-Change Potential Acceleration (``gc.accelerate``)
--------------------------------------------------------------

For unmodified :math:`O(N^2)` pairwise cutoff potentials written in JAX /
JAX-MD or PyTorch, :func:`generative_compiler.accelerate` provides a single
lazy wrapper and decorator returning an
:class:`~generative_compiler.mlip.AcceleratedPotential`:

- Automatically detects JAX/JAX-MD vs PyTorch on first invocation (including
  inside ``jax.jit``, ``jax.value_and_grad``, and ``jax.lax.fori_loop``).
- Automatically extracts the spatial cutoff ``rcut`` and periodic box
  dimensions (scalar cubic or 3-vector orthorhombic) from minimum-image
  wrapping in the traced graph.
- Compiles and caches a fused :math:`O(N)` native C++17 (OpenMP) or zero-sync
  CUDA cell-list + Verlet skin + edge-dematerialized kernel, registered via
  XLA FFI (``jax.ffi``) for JAX and direct device pointers for PyTorch CUDA.

.. code-block:: python

   import jax
   from jax_md import energy, space
   import generative_compiler as gc

   # One-line drop-in acceleration for unmodified jax_md potentials:
   disp_fn, shift_fn = space.periodic(box_l)
   energy_fn = gc.accelerate(
       energy.morse_pair(
           disp_fn, r_onset=4.0, r_cutoff=5.0, sigma=2.5, epsilon=0.35, alpha=1.4
       )
   )
   force_fn = jax.jit(jax.grad(lambda r: -energy_fn(r)))

   # Decorator form for custom PyTorch or JAX potentials:
   @gc.accelerate
   def custom_pair_potential(pos):
       ...

   # Optional explicit controls (box, backend, rcut, cuda_arch):
   @gc.accelerate(box=box_l, backend="auto", rcut=5.0)
   def explicit_potential(pos):
       ...

   # Inspect compiler metadata cleanly via attributes:
   print(energy_fn.backend)               # "cuda" or "cpu"
   print(energy_fn.stats)                 # edge_demat_fused, jax_ffi_enabled, rcut, box, ...
   print(energy_fn.match.inferred_box)    # (Lx, Ly, Lz) or None

6. MLIP Graph Tracing & Static Weight Folding (``generative_compiler.mlip``)
----------------------------------------------------------------------------

For atomistic machine-learning interatomic potentials (MLIPs) using the
Array API protocol, :class:`~generative_compiler.mlip.ArrayApiTracer`
externalizes model weights automatically and pairs with
:func:`~generative_compiler.mlip.fold_static_weight_subgraphs` (:ref:`ALG010 <rule-ALG010>`)
and :func:`~generative_compiler.mlip._prune_ad_zero_branches` (:ref:`ALG009 <rule-ALG009>`)
before dynamic CUDA/WASM export.
