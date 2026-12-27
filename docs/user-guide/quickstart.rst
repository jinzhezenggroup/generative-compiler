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

Step 4: Differentiate to Arbitrary Order
----------------------------------------

Use :func:`~generative_compiler.tensor.transpose_program` for reverse-mode
gradients (VJP) and :func:`~generative_compiler.tensor.linearize` for
forward-mode tangents (JVP). Both return ordinary TensorIR ``Program`` objects
that can be optimized, composed again for 2nd/3rd-order derivatives, or
compiled to native code:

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

   # 2nd-order Hessian-vector product: linearize(VJP) gives H @ v
   hvp = linearize(grad_prog, ("x",), outputs=("bar_x",))
   hvp_prog = optimize(hvp.program)
   hvp_res = execute(
       hvp_prog,
       {
           **feeds,
           "bar_energy": np.array(1.0, dtype=np.float64),
           "d_x": np.ones_like(feeds["x"]),
       },
   )
   print("H @ v shape:", hvp_res.outputs["d_bar_x"].shape)

Step 5: Compile to Standalone CUDA, CPU/WASM, or WebGPU
-------------------------------------------------------

Once you have a TensorIR ``Program`` (primal, gradient, or higher-order AD),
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

Next Steps
----------

- Explore all three frontends (Array API, PyTorch FX / ``torch.compile``, and
  direct TensorIR) in :doc:`frontends`.
- Learn how to compose 1st-, 2nd-, and 3rd-order AD in :doc:`autodiff`.
- Browse every compiler optimization rule in :doc:`/rules/index`.
