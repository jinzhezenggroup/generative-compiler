Frontends: Array API, PyTorch FX & TensorIR
===========================================

Generative Compiler accepts computations through three frontends—all lowering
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

:func:`~generative_compiler.torch_fx.make_torch_compile_backend` plugs
Generative Compiler directly into PyTorch's ``torch.compile``:

.. code-block:: python

   import torch
   from generative_compiler.torch_fx import make_torch_compile_backend

   model = torch.nn.Sequential(
       torch.nn.Linear(8, 16),
       torch.nn.SiLU(),
       torch.nn.Linear(16, 1),
   )
   compiled = torch.compile(model, backend=make_torch_compile_backend())
   out = compiled(torch.randn(10, 8))

Direct Lowering to TensorIR for Higher-Order AD & AOT Export
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For standalone CUDA/CPU/WebGPU AOT compilation or 1st/2nd/3rd-order AD
(forces, Hessian-vector products, and ``E+F`` / ``E+F+H`` training), lower a
PyTorch callable explicitly with
:func:`~generative_compiler.torch_fx.lower_fx_to_tensor_ir`:

.. code-block:: python

   import torch
   from generative_compiler.torch_fx import (
       build_ef_training_program,
       build_efh_training_program,
       build_energy_force_program,
       build_hvp_program,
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

   # Order 1: (energy, grad_coord) via reverse-mode VJP
   prog_ef = build_energy_force_program(prog_e, energy_output="out", coord_input="coord")

   # Order 2: (energy, grad_coord, d_grad_coord = H @ v) via JVP-over-VJP
   prog_efh_fwd = build_hvp_program(prog_ef, coord_input="coord")

   # Order 2/3 training programs for parameters theta_names:
   # prog_ef_train, active = build_ef_training_program(prog_ef, theta_names)
   # prog_efh_train, active = build_efh_training_program(prog_efh_fwd, theta_names)

All static PyTorch parameters captured during tracing are externalized in
``tracer.weights`` so they serialize directly into ``weights.bin``.

3. Direct TensorIR Construction (``generative_compiler.tensor``)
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

4. MLIP Graph Tracing & Static Weight Folding (``generative_compiler.mlip``)
----------------------------------------------------------------------------

For atomistic machine-learning interatomic potentials (MLIPs) using the
Array API protocol, :class:`~generative_compiler.mlip.ArrayApiTracer`
externalizes model weights automatically and pairs with
:func:`~generative_compiler.mlip.fold_static_weight_subgraphs` (:ref:`ALG010 <rule-ALG010>`)
and :func:`~generative_compiler.mlip._prune_ad_zero_branches` (:ref:`ALG009 <rule-ALG009>`)
before dynamic CUDA/WASM export.
