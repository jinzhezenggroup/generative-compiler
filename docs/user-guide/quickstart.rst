Quickstart
==========

This walkthrough shows the end-to-end user workflow in **Generative Compiler**:

1. Define or trace a symbolic computation into an immutable TensorIR ``Program``.
2. Evaluate it on the CPU reference interpreter.
3. Optimize the graph and inspect optimization provenance.
4. Derive 1st- and 2nd-order derivatives automatically.
5. Compile the optimized program to standalone CUDA, CPU/WASM, or WebGPU code.

Step 1: Trace a Computation with the Array API Frontend
-------------------------------------------------------

Regular users do not need to construct low-level IR nodes by hand. Describe
your input tensor types with :class:`~generative_compiler.tensor.IndexSpace`,
:class:`~generative_compiler.tensor.Index`, and
:class:`~generative_compiler.tensor.TensorSpec`, then trace an ordinary
Array API function with :func:`~generative_compiler.array_api.trace`:

.. code-block:: python

   import numpy as np
   from generative_compiler.array_api import namespace as xp
   from generative_compiler.array_api import trace
   from generative_compiler.tensor import (
       Index,
       IndexSpace,
       TensorSpec,
       execute,
       optimize,
   )

   # Declare explicit symbolic index spaces
   n_space = IndexSpace("n", "batch", 4)
   d_space = IndexSpace("d", "matrix", 3)

   x_spec = TensorSpec(
       (Index("i", n_space), Index("j", d_space)),
       dtype="float64",
       role="input",
       differentiable=True,
   )
   w_spec = TensorSpec(
       (Index("j", d_space), Index("k", d_space)),
       dtype="float64",
       role="input",
       differentiable=True,
   )

   def energy_fn(x, w):
       h = xp.matmul(x, w)
       return xp.sum(xp.multiply(h, h))

   prog = trace(energy_fn, {"x": x_spec, "w": w_spec}, output_name="energy")

Step 2: Run the Reference CPU Interpreter
-----------------------------------------

:func:`~generative_compiler.tensor.execute` evaluates any TensorIR ``Program``
using NumPy without mutating caller inputs:

.. code-block:: python

   rng = np.random.default_rng(0)
   feeds = {
       "x": rng.standard_normal((4, 3)),
       "w": rng.standard_normal((3, 3)),
   }
   res = execute(prog, feeds)
   print("Energy:", res.outputs["energy"])

Step 3: Optimize the Program
----------------------------

:func:`~generative_compiler.tensor.optimize` runs the deterministic, bit-exact
core pass pipeline (:data:`~generative_compiler.tensor.PASSES`) and records
full pass-by-pass diagnostics in ``opt.provenance``:

.. code-block:: python

   opt = optimize(prog)
   print("Nodes before:", opt.provenance["optimizer_diagnostics"]["nodes_before"])
   print("Nodes after:", opt.provenance["optimizer_diagnostics"]["nodes_after"])

   # Verify numerical agreement against the unoptimized reference program
   assert np.allclose(execute(opt, feeds).outputs["energy"], res.outputs["energy"])

Step 4: Differentiate with JVP & VJP
------------------------------------

Use :func:`~generative_compiler.tensor.transpose_program` for reverse-mode
gradients (VJP) and :func:`~generative_compiler.tensor.linearize` for
forward-mode tangents (JVP). Both return ordinary TensorIR ``Program`` objects
that can be optimized, composed, or compiled to native code:

.. code-block:: python

   from generative_compiler.tensor import linearize, transpose_program

   # 1st-order reverse-mode VJP: d(energy)/dx and d(energy)/dw
   vjp = transpose_program(opt, ("energy",), inputs=("x", "w"))
   grad_prog = optimize(vjp.program)

   vjp_res = execute(
       grad_prog,
       {**feeds, "bar_energy": np.array(1.0, dtype=np.float64)},
   )
   print("dE/dx shape:", vjp_res.outputs["bar_x"].shape)

   # Forward-over-reverse directional 2nd derivative via linearize(VJP)
   d2 = linearize(grad_prog, ("x",), outputs=("bar_x",))
   d2_prog = optimize(d2.program)
   d2_res = execute(
       d2_prog,
       {
           **feeds,
           "bar_energy": np.array(1.0, dtype=np.float64),
           "d_x": np.ones_like(feeds["x"]),
       },
   )
   print("d(dE/dx)[v] shape:", d2_res.outputs["d_bar_x"].shape)

Step 5: Compile to Standalone CUDA, CPU/WASM, or WebGPU
-------------------------------------------------------

Once you have a TensorIR ``Program`` (primal or differentiated),
:func:`~generative_compiler.tensor.compile_dynamic_program` plans and emits a
self-contained AOT bundle for CUDA, CPU/WASM, or WebGPU:

.. code-block:: python

   from generative_compiler.tensor import compile_dynamic_program

   # Emit standalone zero-LibTorch CUDA C++ + weights.bin
   cuda_bundle = compile_dynamic_program(grad_prog, backend="cuda", target="sm_80")
   print("CUDA source length:", len(cuda_bundle.cuda_source))

   # Emit portable C++17 / WASM-SIMD bundle
   cpu_bundle = compile_dynamic_program(grad_prog, backend="cpu")

   # Emit WebGPU 1.0 WGSL compute shaders + execution manifest
   webgpu_bundle = compile_dynamic_program(grad_prog, backend="webgpu")

One-Line Zero-Code-Change Acceleration (``gc.accelerate``)
----------------------------------------------------------

If you already have an unmodified JAX / JAX-MD or PyTorch all-pairs cutoff
potential, :func:`generative_compiler.accelerate` lowers it automatically from
:math:`O(N^2)` to :math:`O(N)` native C++17 (OpenMP) or zero-sync CUDA FFI
kernels on first call—inferring the cutoff radius, periodic box, and active
device without changing your physics code:

.. code-block:: python

   import jax
   from jax_md import energy, space
   import generative_compiler as gc

   disp_fn, shift_fn = space.periodic(box_l)
   energy_fn = gc.accelerate(
       energy.morse_pair(disp_fn, r_onset=4.0, r_cutoff=5.0, sigma=2.5, epsilon=0.35, alpha=1.4)
   )
   force_fn = jax.jit(jax.grad(lambda r: -energy_fn(r)))

   # Inspect compiled backend and fusion provenance without tuple unpacking:
   print(energy_fn.backend, energy_fn.stats["edge_demat_fused"], energy_fn.match.rcut)

Next Steps
----------

- Explore all four frontends (Array API 2025.12, PyTorch FX / ``torch.compile``,
  JAX Jaxpr, and direct TensorIR) in :doc:`frontends`.
- Learn more about JVP/VJP, complex AD, and special-derivative recognition in
  :doc:`autodiff`.
- Browse every compiler optimization rule in :doc:`/rules/index`.
