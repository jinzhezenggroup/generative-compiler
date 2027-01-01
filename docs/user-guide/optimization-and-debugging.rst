Optimization Pipelines, Provenance & Pass Bisection
===================================================

Generative Compiler separates **bit-exact canonicalization**, **algebraic
contraction rewriting**, and **target scheduling/fusion** into explicit,
deterministic, inspectable pipelines. Every rule across all layers is
documented in the auto-generated :doc:`/rules/index` reference.

Default Exact Optimization (``optimize``)
-----------------------------------------

Calling :func:`~generative_compiler.tensor.optimize` runs the conservative
bit-exact :class:`~generative_compiler.common.pass_manager.PassManager`
pipeline (``tensor.optimize``):

1. ``dead_nodes`` (:ref:`OPT001 <rule-OPT001>`)
2. ``identity_transposes`` (backwards-compatible alias of :ref:`OPT003 <rule-OPT003>`)
3. ``view_canonicalization`` (:ref:`OPT003 <rule-OPT003>`)
4. ``algebraic_canonicalization`` (:ref:`OPT004 <rule-OPT004>`)
5. ``contraction_canonicalization`` (exact mode: :ref:`OPT006 <rule-OPT006>`)
6. ``exact_cse`` (:ref:`OPT007 <rule-OPT007>`)
7. ``scalar_constants`` (:ref:`OPT008 <rule-OPT008>`)
8. ``post_fold_exact_cse`` (:ref:`OPT007 <rule-OPT007>`)
9. ``post_fold_dead_nodes`` (:ref:`OPT001 <rule-OPT001>`)

None of these default stages reassociate floating-point reductions or assume
undeclared tensor symmetries: the unoptimized :class:`~generative_compiler.tensor.Program`
always remains the mathematical reference.

Algebraic Contraction Rewriting & Backend Preparation
-----------------------------------------------------

For production CPU, CUDA, and portable lowering,
:func:`~generative_compiler.tensor.prepare_for_backend` enables compiler-proven
algebraic contraction optimizations:

- Symbolic-degree contraction tree reassociation (:ref:`ALG006 <rule-ALG006>`)
- Declared-symmetry transpose elimination (:ref:`ALG001 <rule-ALG001>`)
- Overflow-checked rational scale lifting (:ref:`ALG002 <rule-ALG002>`)
- Linear-sum normalization & duplicate-term merging (:ref:`ALG003 <rule-ALG003>`)
- Distributive contraction factoring (:ref:`ALG004 <rule-ALG004>`)
- Bounded live-window add re-chaining (:ref:`ALG005 <rule-ALG005>`)

To retain strict bit-exact floating-point reduction order during backend
preparation (for example, when verifying strict bit-level reproducibility),
pass ``preserve_reduction_order=True``:

.. code-block:: python

   from generative_compiler.tensor import optimize, prepare_for_backend

   # Production preparation (enables contraction reassociation & algebraic factoring)
   prod = prepare_for_backend(prog, "cuda")

   # Strict bit-exact preparation (preserves original reduction order)
   exact = prepare_for_backend(prog, "cuda", preserve_reduction_order=True)

   # Or enable reassociation directly in optimize()
   reassoc = optimize(prog, reassociate_contractions=True)

Output Demand Specialization
----------------------------

If a ``Program`` exposes multiple outputs (for example ``energy``, ``forces``,
and diagnostic intermediates) and you only need a subset, pass
``requested_outputs`` to prune unreachable inputs and subgraphs before
lowering:

.. code-block:: python

   energy_only = optimize(prog, requested_outputs=("energy",))
   print(energy_only.provenance["pruning_diagnostics"])

Inspecting Provenance & Pass-by-Pass Fingerprints
-------------------------------------------------

Every optimized ``Program`` carries structured JSON provenance recording:

- ``optimizer_identity``: canonical SHA-256 hash of the active pass pipeline.
- ``optimizer_passes``: per-stage ``changed`` flag, before/after fingerprints,
  and invalidated analyses.
- ``optimizer_diagnostics``: node counts before/after, value-numbering hits,
  and any diagnostic bisection controls.
- ``pruning_diagnostics``: removed outputs, removed inputs, and minimality check.
- ``complexity_diagnostics`` (when ``reassociate_contractions=True``): symbolic
  complexity summaries before/after reassociation and post-CSE.

.. code-block:: python

   opt = optimize(prog, reassociate_contractions=True)
   for rec in opt.provenance["optimizer_passes"]:
       print(f"{rec['name']:30s} changed={rec['changed']}")

Diagnostic Pass Bisection (``disabled_passes`` and ``stop_after``)
------------------------------------------------------------------

When diagnosing a numerical difference or performance regression, you can
bisect individual passes without changing code using ``disabled_passes`` or
``stop_after``:

.. code-block:: python

   # Disable one or more passes
   no_cse = optimize(prog, disabled_passes=("exact_cse", "post_fold_exact_cse"))

   # Stop after a specific prefix stage
   prefix = optimize(prog, stop_after="view_canonicalization")

   # prepare_for_backend automatically inherits diagnostic controls from an
   # already-bisected input program so downstream emitters do not erase them!
   prepared = prepare_for_backend(no_cse, "cuda")

Non-default diagnostic controls are automatically hashed into
``optimizer_identity`` so bisected artifacts can never collide with canonical
production builds in caches.

Querying Optimization Rules Programmatically
--------------------------------------------

Every rule shown in :doc:`/rules/index` is also queryable at runtime via
:mod:`generative_compiler.rules`:

.. code-block:: python

   from generative_compiler import rules

   # Look up by rule code or kebab-case name
   r = rules.get_rule("ALG004")
   print(r.name, "->", r.summary)

   # Find all rules tied to a pass name
   for item in rules.rules_for_pass("contraction_canonicalization"):
       print(item.code, item.semantics, item.name)

   # Filter rules by category, semantics, or backend
   cuda_fusion = rules.list_rules(category="FUS", backend="cuda")
   exact_rules = rules.list_rules(semantics="bit-exact")
