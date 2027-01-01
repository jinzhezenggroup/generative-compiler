"""Canonical catalog of Generative Compiler optimization rules and passes.

This module is the single source of truth for compiler optimization rules,
analogous to Ruff's structured rule registry.  It serves two purposes:

1. **Runtime introspection**: users and diagnostic tooling can look up any
   optimization rule by its stable code (for example ``"OPT005"``), kebab-case
   name (for example ``"exact-pow2-reciprocal"``), or pipeline pass name
   (for example ``"algebraic_canonicalization"``).
2. **Automatic Sphinx documentation generation**: the Sphinx extension in
   ``docs/_ext/compiler_docgen.py`` reads :data:`RULE_CATEGORIES` and
   :data:`OPTIMIZATION_RULES` directly from this module to generate the master
   rule index and per-rule reference pages without manually maintained docs.

Keep this module dependency-light (standard library only at import time) so
importing :mod:`generative_compiler` never loads NumPy, native libraries, or
CUDA drivers.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

SemanticsKind = typing.Literal["bit-exact", "algebraic", "schedule"]
DefaultPolicy = typing.Literal["default", "backend-default", "opt-in"]
RuleScope = typing.Literal["general", "domain-pattern"]


@dataclass(frozen=True)
class RuleCategory:
    """Logical grouping of optimization rules sharing a 3-letter code prefix.

    Attributes:
        prefix: Stable 3-letter uppercase rule prefix (e.g. ``"OPT"``).
        slug: URL/anchor-friendly category identifier.
        title: Human-readable category heading shown in documentation.
        description: Concise overview of what passes in this category govern.
    """

    prefix: str
    slug: str
    title: str
    description: str


@dataclass(frozen=True)
class OptimizationRule:
    """Structured specification of one compiler optimization or lowering rule.

    Attributes:
        code: Stable unique rule identifier ``<PREFIX><NNN>`` (e.g. ``"OPT001"``).
        name: Unique kebab-case rule name (e.g. ``"dead-node-elimination"``).
        category: Category prefix matching a :class:`RuleCategory` entry.
        pass_name: Exact pass, stage, or policy identifier in the compiler
            pipeline (used to cross-check coverage against code constants such
            as ``PASSES`` and ``AFFINE_SCHEDULE_PASSES``).
        semantics: Preservation contract of the transform:
            ``"bit-exact"`` (strict IEEE-754 bitwise preservation),
            ``"algebraic"`` (mathematically exact but may alter floating-point
            reduction/summation order), or
            ``"schedule"`` (execution, fusion, memory, or lowering schedule
            preserving node-level arithmetic semantics).
        default_policy: Whether the rule runs by default in ``optimize()``, is
            enabled by default in production backend preparation/compilation, or
            requires explicit opt-in.
        backends: Target backends where this rule applies (for example
            ``("all",)`` or ``("cuda",)``).
        source: Canonical ``"module:symbol"`` implementation reference verified
            by unit tests so documentation cannot drift from the codebase.
        summary: One-line summary displayed in the master rules table.
        what_it_does: Detailed explanation of the pattern matched and rewritten.
        why_it_helps: Motivation in terms of FLOPs, memory traffic, arena VRAM,
            kernel launches, or codegen quality.
        safety_and_invariants: Preconditions, guards, and fail-closed contracts
            that ensure correctness.
        example_before: Concise before-optimization snippet or IR sketch.
        example_after: Concise after-optimization snippet or IR sketch.
        controls: How users enable, disable, or bisect this rule.
        related: Optional tuple of related rule codes.
        scope: Generality classification of the matched pattern:
            ``"general"`` (domain-neutral tensor/AD/schedule optimization
            applicable to arbitrary workloads) or ``"domain-pattern"``
            (structural IR pattern matcher targeting specialized scientific /
            geometric message-passing topologies while failing closed on
            unrelated graphs).
    """

    code: str
    name: str
    category: str
    pass_name: str
    semantics: SemanticsKind
    default_policy: DefaultPolicy
    backends: tuple[str, ...]
    source: str
    summary: str
    what_it_does: str
    why_it_helps: str
    safety_and_invariants: str
    example_before: str
    example_after: str
    controls: str
    related: tuple[str, ...] = ()
    scope: RuleScope = "general"

    @property
    def module_path(self) -> str:
        """Return the Python module path portion of :attr:`source`."""
        return self.source.split(":", 1)[0]

    @property
    def symbol_name(self) -> str:
        """Return the attribute/symbol name portion of :attr:`source`."""
        return self.source.split(":", 1)[1]


RULE_CATEGORIES: tuple[RuleCategory, ...] = (
    RuleCategory(
        prefix="OPT",
        slug="core-exact",
        title="Core IR Canonicalization & Exact Rewrites",
        description=(
            "Bit-exact, conservative rewrites on immutable TensorIR and ProgramIR "
            "graphs. These passes never reassociate floating-point reductions or "
            "infer undeclared symmetries."
        ),
    ),
    RuleCategory(
        prefix="ALG",
        slug="algebraic-contraction",
        title="Algebraic, Contraction & Graph Rewrites",
        description=(
            "Mathematically exact rewrites that transform contraction trees, "
            "linear combinations, declared symmetries, AD zero branches, or "
            "static weight subgraphs. Because summation or contraction order "
            "may change, algebraic TensorIR rewrites are explicitly gated."
        ),
    ),
    RuleCategory(
        prefix="AFF",
        slug="affine-schedule",
        title="Affine Middle-End Scheduling Passes",
        description=(
            "The seven composable PassManager stages in "
            "``generative_compiler.tensor.affine_passes`` governing runtime-sized "
            "FP64 affine TensorIR lowering across CUDA and CPU host emitters."
        ),
    ),
    RuleCategory(
        prefix="FUS",
        slug="kernel-fusion",
        title="Kernel & Subgraph Fusion",
        description=(
            "Register-, shared-memory-, and CSR-level fusion passes that eliminate "
            "intermediate global-memory traffic and kernel launch overhead across "
            "elementwise chains, reductions, graph edges, and residual MLPs."
        ),
    ),
    RuleCategory(
        prefix="MEM",
        slug="memory-layout",
        title="Memory, Arena Packing, Layout & Reuse",
        description=(
            "Compile-time storage analyses and allocation passes that minimize "
            "peak VRAM/RAM via offline interval packing, symbolic arena coloring, "
            "in-place donation, recomputation, layout selection, and epoch reuse."
        ),
    ),
    RuleCategory(
        prefix="LOW",
        slug="backend-lowering",
        title="Backend Lowering, Precision & Multi-Stream Scheduling",
        description=(
            "Target lowering and scheduling rules translating high-level TensorIR "
            "constructs into direct BLAS GEMMs, optimal rational powers, parallel "
            "CUDA Graph lanes, inline expressions, real-split complex graphs, "
            "mixed precision, and WebGPU double-single arithmetic."
        ),
    ),
    RuleCategory(
        prefix="SAD",
        slug="special-derivatives",
        title="Special Derivative Auto-Recognition",
        description=(
            "Automatic graph-level recognition of numerically stable composite "
            "derivatives, removable singularities, symmetric quadratic forms, "
            "affine zero-second-derivative subgraphs, and variational Hellmann--Feynman "
            "stationarity inside ``linearize`` and ``transpose_program``."
        ),
    ),
)


OPTIMIZATION_RULES: tuple[OptimizationRule, ...] = (
    # ------------------------------------------------------------------
    # OPT: Core IR Canonicalization & Exact Rewrites
    # ------------------------------------------------------------------
    OptimizationRule(
        code="OPT001",
        name="dead-node-elimination",
        category="OPT",
        pass_name="dead_nodes",
        semantics="bit-exact",
        default_policy="default",
        backends=("all",),
        source="generative_compiler.tensor.optimize:rewrite",
        summary="Prune unreachable definitions and unrequested output branches.",
        what_it_does=(
            "Projects the program onto ``requested_outputs`` (when specified) and "
            "removes every SSA node and retained ``Program.definitions`` entry "
            "that is not reachable from the active output roots. Runs both at the "
            "start of the TensorIR optimizer (``dead_nodes``) and after constant "
            "folding and CSE (``post_fold_dead_nodes``)."
        ),
        why_it_helps=(
            "Eliminates dead intermediates left behind by AD generation, "
            "output specialization (such as evaluating only energy without forces), "
            "or earlier rewrite passes before storage planning and codegen."
        ),
        safety_and_invariants=(
            "All TensorIR primitives are pure immutable SSA values; removing "
            "unreachable nodes never affects live output values. When diagnostic "
            "bisection (``disabled_passes`` or ``stop_after``) is inactive, "
            "``optimize()`` verifies that ``after.nodes == after.live_nodes`` and "
            "no new external inputs were introduced."
        ),
        example_before=(
            "# Program computes both energy and unused diagnostic trace\n"
            "prog = Program({'energy': e_node, 'diag': d_node}, definitions=(..., unused))\n"
            "opt = optimize(prog, requested_outputs=('energy',))"
        ),
        example_after=(
            "# Only nodes reachable from 'energy' survive; unused inputs and\n"
            "# definitions are pruned and recorded in pruning_diagnostics."
        ),
        controls=(
            "Enabled by default in ``optimize()`` and ``prepare_for_backend()``. "
            "Select outputs via ``requested_outputs=(...)`` or bisect with "
            "``disabled_passes=('dead_nodes', 'post_fold_dead_nodes')``."
        ),
        related=("OPT007", "OPT010", "ALG009"),
    ),
    OptimizationRule(
        code="OPT002",
        name="identity-transpose-elimination",
        category="OPT",
        pass_name="identity_transposes",
        semantics="bit-exact",
        default_policy="default",
        backends=("all",),
        source="generative_compiler.tensor.optimize:rewrite",
        summary="Remove trivial identity axis permutations ``transpose(x, (0, 1, ...))``.",
        what_it_does=(
            "Replaces any ``transpose`` node whose ``axes`` attribute equals "
            "``(0, 1, ..., rank - 1)`` directly with its input operand."
        ),
        why_it_helps=(
            "Avoids redundant view nodes and spurious copy steps, and exposes "
            "underlying producers directly to downstream CSE and contraction rules."
        ),
        safety_and_invariants=(
            "An identity permutation preserves shape, index domains, values, and "
            "IEEE-754 bit patterns identically."
        ),
        example_before="y = transpose(x, (0, 1, 2))",
        example_after="y = x",
        controls=(
            "Enabled by default in ``optimize()``. Disable for bisection with "
            "``disabled_passes=('identity_transposes',)``."
        ),
        related=("OPT003", "ALG001"),
    ),
    OptimizationRule(
        code="OPT003",
        name="view-canonicalization",
        category="OPT",
        pass_name="view_canonicalization",
        semantics="bit-exact",
        default_policy="default",
        backends=("all",),
        source="generative_compiler.tensor.optimize:_canonicalize_view",
        summary="Collapse representation-only chains across views, casts, concats, and unary einsums.",
        what_it_does=(
            "Simplifies pure data-movement and representation chains without "
            "changing any arithmetic evaluation order:\n\n"
            "- Flattens nested ``concat`` nodes along the same axis (within ``MAX_CONCAT_INPUTS``).\n"
            "- Lowers unit-coefficient unary ``einsum`` with distinct input/output labels to identity or ``transpose``.\n"
            "- Removes no-op ``cast`` (same dtype), nested or identity ``reshape``, duplicate ``stop_gradient``, and double ``logical_not``.\n"
            "- Composes consecutive ``transpose`` nodes (cancelling inverses to identity).\n"
            "- Folds ``transpose(broadcast(x))`` and un-sliced ``slice(broadcast(x))`` directly into a single ``broadcast``.\n"
            "- Composes nested ``slice``, ``gather`` (same axis), and ``broadcast`` chains, and removes full-range slices, identity gathers, and identity broadcasts."
        ),
        why_it_helps=(
            "Collapses multi-hop view chains produced by Array API tracing, "
            "PyTorch FX lowering, and AD rules into minimal canonical views, "
            "unlocking zero-copy aliasing, GEMM matching, and tiled transpose kernels."
        ),
        safety_and_invariants=(
            "Never alters floating-point arithmetic. Respects explicit "
            "``precision_execution`` contracts on ``einsum`` nodes and preserves "
            "declared ``TensorSpec.symmetries`` and index domains before rewriting."
        ),
        example_before=(
            "t1 = transpose(x, (1, 0))\n"
            "t2 = transpose(t1, (1, 0))\n"
            "y = cast(reshape(t2, x.spec.indices), x.spec.dtype)"
        ),
        example_after="y = x",
        controls=(
            "Enabled by default in ``optimize()``. Disable for bisection with "
            "``disabled_passes=('view_canonicalization',)``."
        ),
        related=("OPT002", "OPT006", "FUS002"),
    ),
    OptimizationRule(
        code="OPT004",
        name="algebraic-identity-canonicalization",
        category="OPT",
        pass_name="algebraic_canonicalization",
        semantics="bit-exact",
        default_policy="default",
        backends=("all",),
        source="generative_compiler.tensor.optimize:_canonicalize_algebra",
        summary="Eliminate IEEE-safe multiplicative and divisive unit identities.",
        what_it_does=(
            "Rewrites ``1 * x`` -> ``x``, ``x * 1`` -> ``x``, and ``x / 1`` -> ``x`` "
            "when the constant operand is a uniform scalar constant (or broadcast "
            "of a uniform constant) equal to exact rational ``1`` and the value "
            "specification matches."
        ),
        why_it_helps=(
            "Removes unit-scale multiplications and divisions frequently emitted "
            "by generic AD rules and frontend broadcast helpers without losing "
            "IEEE-754 signed-zero or NaN semantics."
        ),
        safety_and_invariants=(
            "Only removes multiplicative/divisive ``1`` when ``_same_value_type`` "
            "confirms matching dtype, shape, index domains, and symmetries. "
            "Deliberately does NOT unwrap ``add(1 * x)`` -> ``x`` because "
            "TensorIR seeded accumulation defines ``0.0 + 1.0 * (-0.0) == +0.0``."
        ),
        example_before="y = divide(multiply(x, const_one), const_one)",
        example_after="y = x",
        controls=(
            "Enabled by default in ``optimize()``. Disable for bisection with "
            "``disabled_passes=('algebraic_canonicalization',)``."
        ),
        related=("OPT005", "OPT008"),
    ),
    OptimizationRule(
        code="OPT005",
        name="exact-pow2-reciprocal",
        category="OPT",
        pass_name="algebraic_canonicalization",
        semantics="bit-exact",
        default_policy="default",
        backends=("all",),
        source="generative_compiler.tensor.optimize:_exact_pow2_reciprocal",
        summary="Strength-reduce division by an exact normal power of two into multiplication.",
        what_it_does=(
            "Rewrites ``divide(x, c)`` into ``multiply(x, 1 / c)`` whenever ``c`` "
            "is a uniform exact rational constant of the form ``+/- 2^k`` such "
            "that both ``c`` and ``1 / c`` are normal numbers in the node's "
            "IEEE-754 dtype (``|k| <= 125`` for ``float32``, ``|k| <= 1021`` for ``float64``)."
        ),
        why_it_helps=(
            "Replaces expensive hardware floating-point division (high latency, "
            "low throughput on both CPU and GPU) with a single-cycle multiply "
            "while remaining 100% bit-identical."
        ),
        safety_and_invariants=(
            "Multiplying by ``+/- 2^-k`` only shifts the binary exponent with "
            "zero mantissa rounding, so ``x / c == x * (1 / c)`` is bit-exact "
            "across finite values, subnormals, signed zeros, infinities, and NaNs. "
            "Non-power-of-two divisors (such as ``3`` or ``10``) are never rewritten."
        ),
        example_before="y = divide(x, constant(4))   # x / 4.0",
        example_after="y = multiply(x, constant(Fraction(1, 4)))  # x * 0.25",
        controls=(
            "Enabled by default inside ``algebraic_canonicalization``. Disable "
            "with ``disabled_passes=('algebraic_canonicalization',)``."
        ),
        related=("OPT004", "LOW002"),
    ),
    OptimizationRule(
        code="OPT006",
        name="exact-contraction-sharing",
        category="OPT",
        pass_name="contraction_canonicalization",
        semantics="bit-exact",
        default_policy="default",
        backends=("all",),
        source="generative_compiler.tensor.optimize:_canonicalize_contractions",
        summary="Canonicalize equivalent contractions modulo pure transposes and binary commutativity.",
        what_it_does=(
            "In default exact mode (``allow_algebraic_rewrites=False``), performs "
            "two bit-exact transformations:\n\n"
            "1. Folds layout-safe multi-use pure ``transpose`` operands into consuming ``einsum`` labels when every consumer is an ``einsum`` and folding preserves both GEMM packability and reduction order.\n"
            "2. Canonicalizes multi-member equivalence classes of ``einsum`` nodes sharing identical signed coefficients modulo pure transpose views and binary operand commutativity, choosing a GEMM-packable canonical representative so downstream ``exact_cse`` deduplicates them."
        ),
        why_it_helps=(
            "Eliminates duplicate contractions written with transposed or swapped "
            "operands (common across coupled-cluster residuals and AD adjoints) "
            "without perturbing floating-point reduction order or degrading BLAS GEMMs."
        ),
        safety_and_invariants=(
            "Strictly preserves multi-axis reduction traversal order in exact mode; "
            "leaves singleton contractions untouched; never unfolds an intentional "
            "GEMM-packing transpose; respects ``precision_execution`` contracts."
        ),
        example_before=(
            "c1 = einsum('ij,jk->ik', A, B)\n"
            "c2 = einsum('jk,ij->ik', B, A)   # same reduction order"
        ),
        example_after=(
            "c1 = einsum('ij,jk->ik', A, B)\nc2 = c1   # merged by exact_cse"
        ),
        controls=(
            "Exact mode runs by default in ``optimize()``. Disable with "
            "``disabled_passes=('contraction_canonicalization',)``."
        ),
        related=("OPT007", "ALG001", "ALG002", "LOW001"),
    ),
    OptimizationRule(
        code="OPT007",
        name="exact-value-numbering",
        category="OPT",
        pass_name="exact_cse",
        semantics="bit-exact",
        default_policy="default",
        backends=("all",),
        source="generative_compiler.tensor.optimize:_value_number",
        summary="Eliminate structurally identical pure TensorIR subexpressions via GVN.",
        what_it_does=(
            "Runs copy propagation combined with effect-aware Global Value "
            "Numbering (:class:`~generative_compiler.common.value_numbering.ValueNumberTable`) "
            "over the topological DAG. Uses content-addressed node hashes keyed "
            "by primitive version, op, logical ``TensorSpec``, attributes, input "
            "identities, and precision execution contracts. Runs both before and "
            "after constant folding (``exact_cse`` and ``post_fold_exact_cse``)."
        ),
        why_it_helps=(
            "Deduplicates repeated subexpressions across primal/tangent/cotangent "
            "graphs and multi-output equations, reducing compute and arena footprint "
            "with zero numerical change."
        ),
        safety_and_invariants=(
            "Bucket collisions are guarded by complete structural equality "
            "(``_same_semantic_value``). Nodes with distinct ``precision_execution`` "
            "contracts are never merged. Only validated pure TensorIR primitives "
            "are deduplicated."
        ),
        example_before=("u = multiply(a, b)\nv = multiply(a, b)\nout = add(u, v)"),
        example_after=("u = multiply(a, b)\nout = add(u, u)"),
        controls=(
            "Enabled by default in ``optimize()``. Inspect statistics in "
            "``prog.provenance['optimizer_diagnostics']['value_numbering']``; "
            "bisect with ``disabled_passes=('exact_cse', 'post_fold_exact_cse')``."
        ),
        related=("OPT001", "OPT006", "OPT009", "AFF001"),
    ),
    OptimizationRule(
        code="OPT008",
        name="bitwise-constant-folding",
        category="OPT",
        pass_name="scalar_constants",
        semantics="bit-exact",
        default_policy="default",
        backends=("all",),
        source="generative_compiler.tensor.optimize:_fold",
        summary="Fold constant arithmetic only when exact rational evaluation matches IEEE-754 bits.",
        what_it_does=(
            "Evaluates ``add``, ``multiply``, and ``divide`` nodes whose inputs "
            "are all ``constant`` nodes using exact ``Fraction`` arithmetic, then "
            "compares the IEEE-754 rounded bytes of the folded constant against "
            "step-by-step dtype-rounded evaluation. Replaces the node only on a "
            "bitwise match."
        ),
        why_it_helps=(
            "Collapses compile-time constant subexpressions (such as rational "
            "scaling factors or constant AD coefficients) without ever altering "
            "floating-point rounding or masking division-by-zero errors."
        ),
        safety_and_invariants=(
            "Guarded by bitwise float32/float64 equality (``before == after``). "
            "Preserves division-by-zero nodes for runtime diagnostics and leaves "
            "non-finite or non-bitwise-identical expressions untouched."
        ),
        example_before="c = multiply(constant(Fraction(1, 2)), constant(Fraction(1, 4)))",
        example_after="c = constant(Fraction(1, 8))",
        controls=(
            "Enabled by default in ``optimize()``. Disable with "
            "``disabled_passes=('scalar_constants',)``."
        ),
        related=("OPT004", "OPT007", "ALG010"),
    ),
    OptimizationRule(
        code="OPT009",
        name="program-ir-effect-gvn",
        category="OPT",
        pass_name="effect_aware_gvn",
        semantics="bit-exact",
        default_policy="opt-in",
        backends=("all",),
        source="generative_compiler.common.program_optimize:_value_number_program",
        summary="Deduplicate equivalent proven-pure provider calls in serial ProgramIR graphs.",
        what_it_does=(
            "Value-numbers ``PlanCall`` entries in a ``ProgramIR`` graph using "
            "provider identity, remapped input buffer names, and physical output "
            "buffer contracts (bytes, space, layout, itemsize) while ignoring "
            "debug call/buffer names."
        ),
        why_it_helps=(
            "Eliminates redundant multi-kernel or solver provider invocations "
            "and their temporary buffers across composed scientific workflows."
        ),
        safety_and_invariants=(
            "Fail-closed effect discipline: any provider absent from the caller's "
            "``effects`` mapping defaults to ``EffectKind.OPAQUE`` and is never "
            "deduplicated. Calls writing exported ``ProgramIR.outputs`` act as "
            "barriers so public output ABI ownership is never aliased."
        ),
        example_before=(
            "call_1: provider='kernel_a', reads=('x',), writes=('t1',)\n"
            "call_2: provider='kernel_a', reads=('x',), writes=('t2',)\n"
            "call_3: provider='kernel_b', reads=('t1', 't2'), writes=('out',)"
        ),
        example_after=(
            "call_1: provider='kernel_a', reads=('x',), writes=('t1',)\n"
            "call_3: provider='kernel_b', reads=('t1', 't1'), writes=('out',)"
        ),
        controls=(
            "Invoked via ``cleanup_program_ir(program, effects={'provider': EffectKind.PURE})``."
        ),
        related=("OPT007", "OPT010"),
    ),
    OptimizationRule(
        code="OPT010",
        name="program-ir-effect-dce",
        category="OPT",
        pass_name="effect_aware_dce",
        semantics="bit-exact",
        default_policy="opt-in",
        backends=("all",),
        source="generative_compiler.common.program_optimize:_eliminate_dead_calls",
        summary="Remove proven-pure ProgramIR calls and buffers that never reach exports or barriers.",
        what_it_does=(
            "Walks ``ProgramIR.calls`` in reverse order tracking live buffers "
            "needed by exported outputs and non-pure barriers, removing dead "
            "``EffectKind.PURE`` calls and unreferenced intermediate buffers."
        ),
        why_it_helps=(
            "Cleans up dead provider calls and frees intermediate workspace "
            "buffers after ProgramIR GVN or partial graph specialization."
        ),
        safety_and_invariants=(
            "Unlisted providers default to ``OPAQUE`` and are retained as live "
            "barriers. Fails closed if pruning would remove every call in a "
            "ProgramIR (which requires at least one call)."
        ),
        example_before=(
            "call_dead: PURE provider writing unreferenced buffer 'tmp'\n"
            "call_live: PURE provider writing exported 'out'"
        ),
        example_after="call_live: PURE provider writing exported 'out'",
        controls=(
            "Runs as stage 2 of ``cleanup_program_ir(program, effects=...)`` "
            "after ``effect_aware_gvn``."
        ),
        related=("OPT001", "OPT009"),
    ),
    # ------------------------------------------------------------------
    # ALG: Algebraic, Contraction & Graph Rewrites
    # ------------------------------------------------------------------
    OptimizationRule(
        code="ALG001",
        name="symmetry-transpose-elimination",
        category="ALG",
        pass_name="contraction_canonicalization",
        semantics="algebraic",
        default_policy="backend-default",
        backends=("cpu", "cuda", "portable"),
        source="generative_compiler.tensor.optimize:_eliminate_sym_transposes",
        summary="Eliminate transposes proven redundant by declared ``TensorSpec.symmetries``.",
        what_it_does=(
            "Generates the bounded signed permutation group from a tensor's "
            "declared non-conjugating ``TensorSpec.symmetries`` (rank <= 8, "
            "group size <= 64). Whenever a ``transpose(T, axes)`` lies in the "
            "group with sign ``+1`` and preserves logical spec semantics, "
            "replaces the transpose directly with ``T``."
        ),
        why_it_helps=(
            "Removes unnecessary transpose kernels and unlocks contraction "
            "sharing across symmetric tensors (such as two-electron integrals, "
            "density matrices, and symmetric operator blocks)."
        ),
        safety_and_invariants=(
            "Never infers symmetry from tensor shape—uses only explicitly "
            "declared ``TensorSpec.symmetries``. Skips conjugating (Hermitian) "
            "generators, fails closed on contradictory generator signs, and is "
            "gated behind explicit algebraic opt-in because runtime symmetry "
            "validation is tolerance-based."
        ),
        example_before="# D declared symmetric: D[i, j] == D[j, i]\nDt = transpose(D, (1, 0))",
        example_after="Dt = D",
        controls=(
            "Enabled by ``optimize(..., allow_algebraic_contraction_rewrites=True)`` "
            "or ``reassociate_contractions=True``, and enabled by default in "
            "``prepare_for_backend`` unless ``preserve_reduction_order=True``."
        ),
        related=("OPT002", "OPT006", "ALG002"),
    ),
    OptimizationRule(
        code="ALG002",
        name="contraction-scale-lifting",
        category="ALG",
        pass_name="contraction_canonicalization",
        semantics="algebraic",
        default_policy="backend-default",
        backends=("cpu", "cuda", "portable"),
        source="generative_compiler.tensor.optimize:_canonicalize_contraction_sharing",
        summary="Lift rational ``einsum`` scalar factors into consuming ``add`` nodes to share contractions.",
        what_it_does=(
            "When multiple equivalent contractions differ only by rational scalar "
            "coefficients (or symmetry signs) and feed exclusively into ``add`` "
            "consumers (directly or through linear views ``transpose``, ``reshape``, "
            "``slice``, ``broadcast``, ``gather``), emits one unit-coefficient "
            "``einsum`` and folds each branch's exact rational weight into its "
            "consuming ``add``."
        ),
        why_it_helps=(
            "Merges contractions like ``2 * einsum(A, B)`` and ``-1 * einsum(A, B)`` "
            "into a single GEMM/contraction instead of computing the same tensor "
            "product multiple times."
        ),
        safety_and_invariants=(
            "Every lifted rational product is validated against a 4096-bit "
            "budget and target-dtype float representability (no overflow or "
            "nonzero underflow). Never lifts scales across downstream ``einsum`` "
            "products, preserves GEMM packability, and retains exact scaled "
            "replacements for any dead ``Program.definitions``."
        ),
        example_before=(
            "c1 = einsum('ik,kj->ij', A, B, coefficient=2)\n"
            "c2 = einsum('ik,kj->ij', A, B, coefficient=-1)\n"
            "y = add(c1, transpose(c2, (1, 0)))"
        ),
        example_after=(
            "c = einsum('ik,kj->ij', A, B, coefficient=1)\n"
            "y = add(c, transpose(c, (1, 0)), coefficients=(2, -1))"
        ),
        controls=(
            "Enabled under algebraic contraction canonicalization "
            "(``allow_algebraic_contraction_rewrites=True`` or ``prepare_for_backend`` "
            "with ``preserve_reduction_order=False``)."
        ),
        related=("OPT006", "ALG003", "ALG004"),
    ),
    OptimizationRule(
        code="ALG003",
        name="linear-sum-normalization",
        category="ALG",
        pass_name="contraction_canonicalization",
        semantics="algebraic",
        default_policy="backend-default",
        backends=("cpu", "cuda", "portable"),
        source="generative_compiler.tensor.optimize:_normalize_algebraic_adds",
        summary="Flatten single-use nested ``add`` chains and combine duplicate SSA terms.",
        what_it_does=(
            "Inlines single-consumer nested ``add`` operands (multiplying exact "
            "rational coefficients) and merges duplicate SSA terms in first-seen "
            "order whenever their combined exact rational weight stays within "
            "bit-length and dtype representability bounds."
        ),
        why_it_helps=(
            "Exposes the full flat linear combination of contractions (especially "
            "in reverse-mode AD accumulation trees) so duplicate terms cancel "
            "and distributive factoring can discover global shared operands."
        ),
        safety_and_invariants=(
            "Runs only under algebraic opt-in (summation order changes). Retains "
            "exact zero-summed terms with coefficient ``0`` so bound precision "
            "contracts and domain/finiteness checks are never silently dropped. "
            "If combining overflows the bit/dtype budget, leaves all occurrences "
            "in their original positions."
        ),
        example_before="y = add(add(a, b, coefficients=(2, 1)), a, coefficients=(1, -1))",
        example_after="y = add(a, b, coefficients=(1, 1))",
        controls=(
            "Runs inside algebraic ``contraction_canonicalization`` when a graph "
            "contains at least two live ``einsum`` nodes. Disable via "
            "``preserve_reduction_order=True``."
        ),
        related=("ALG002", "ALG004", "ALG005"),
    ),
    OptimizationRule(
        code="ALG004",
        name="distributive-contraction-factoring",
        category="ALG",
        pass_name="contraction_canonicalization",
        semantics="algebraic",
        default_policy="backend-default",
        backends=("cpu", "cuda", "portable"),
        source="generative_compiler.tensor.optimize:_factor_distributive_contractions",
        summary="Factor shared operands out of sums of binary contractions.",
        what_it_does=(
            "Identifies single-use binary ``einsum`` terms inside an ``add`` "
            "that share an operand (modulo commutativity, pure transpose views, "
            "and declared symmetries) and rewrites "
            "``c1 * einsum(A, B1) + c2 * einsum(A, B2)`` into "
            "``einsum(A, c1 * B1 + c2 * B2)``, running up to two bounded rounds."
        ),
        why_it_helps=(
            "Replaces ``m`` expensive high-degree contractions with one lower-degree "
            "linear combination plus a single contraction, cutting FLOPs by up to "
            "``m``-fold in coupled-cluster and higher-order AD equations."
        ),
        safety_and_invariants=(
            "Profitability-gated: requires a strict symbolic-degree or concrete-FLOP "
            "reduction. Preserves GEMM packability/direct-layout tier by choosing "
            "among unwrapped and materialized views of ``A``. The summed operand "
            "matches an existing ``B_t`` shape, so virtual-axis bounds and "
            "``MAX_ELEMENTS`` never increase."
        ),
        example_before="y = add(einsum('ij,jk->ik', A, B1), einsum('ij,jk->ik', A, B2))",
        example_after="y = einsum('ij,jk->ik', A, add(B1, B2))",
        controls=(
            "Enabled under algebraic ``contraction_canonicalization`` "
            "(``reassociate_contractions=True`` or ``allow_algebraic_contraction_rewrites=True``)."
        ),
        related=("ALG003", "ALG005", "ALG006", "ALG008"),
    ),
    OptimizationRule(
        code="ALG005",
        name="bounded-add-liveness-rechaining",
        category="ALG",
        pass_name="contraction_canonicalization",
        semantics="algebraic",
        default_policy="backend-default",
        backends=("cpu", "cuda", "portable"),
        source="generative_compiler.tensor.optimize:_bound_add_liveness",
        summary="Re-chain wide flattened ``add`` nodes into bounded live-window chunks.",
        what_it_does=(
            "After linear-sum normalization and distributive factoring, splits "
            "non-scalar ``add`` nodes with many exclusive computed operands into "
            "a chain of smaller ``add`` steps keeping already-live leaves first "
            "and streaming at most ``max_computed_per_step=2`` exclusive terms "
            "per step."
        ),
        why_it_helps=(
            "Prevents 100+ term AD accumulation trees from holding dozens of "
            "exclusive intermediate tensors simultaneously live in backend arenas, "
            "keeping peak VRAM/RAM small while retaining 100% of distributive "
            "contraction savings."
        ),
        safety_and_invariants=(
            "Only the final root retains declared output symmetries; partial "
            "accumulators infer only symmetries shared by their own operands. "
            "Never mutates precision-contracted nodes."
        ),
        example_before="y = add(t0, t1, t2, t3, t4, t5)   # 6 exclusive tensors live at once",
        example_after=(
            "acc1 = add(t0, t1, t2)\n"
            "acc2 = add(acc1, t3, t4)\n"
            "y = add(acc2, t5)               # <= 2 new exclusive tensors per step"
        ),
        controls=(
            "Runs automatically at the end of algebraic ``contraction_canonicalization``."
        ),
        related=("ALG003", "ALG004", "MEM001"),
    ),
    OptimizationRule(
        code="ALG006",
        name="einsum-tree-reassociation",
        category="ALG",
        pass_name="reassociate_einsums",
        semantics="algebraic",
        default_policy="backend-default",
        backends=("cpu", "cuda", "portable"),
        source="generative_compiler.tensor.complexity:reassociate_einsums",
        summary="Plan optimal binary contraction trees for multi-operand ``einsum`` nodes.",
        what_it_does=(
            "Applies subset dynamic programming with Pareto-frontier pruning to "
            "3..8-operand ``einsum`` nodes, minimizing lexicographically "
            "(maximum symbolic complexity degree, concrete FLOPs, peak intermediate "
            "elements, deterministic tie-breaker). By default, commits a binary "
            "tree only when it strictly lowers asymptotic symbolic degree."
        ),
        why_it_helps=(
            "Turns naive high-order contractions (for example ``O(N^5)`` or "
            "``O(N^6)`` multi-tensor products) into optimal binary GEMM trees "
            "and exposes shared binary sub-contractions for post-reassociation CSE."
        ),
        safety_and_invariants=(
            "Reasons strictly from declared index-space populations—never assumes "
            "sparsity or domain-specific identities. Supports optional "
            "``max_intermediate_axes`` constraints (e.g. bounding virtual axes in "
            "DF-CCSD) and rejects explicit ``precision_execution`` programs until "
            "intermediate precision is defined."
        ),
        example_before="y = einsum('ab,bc,cd->ad', A, B, C)   # 3-operand contraction",
        example_after=(
            "t = einsum('ab,bc->ac', A, B)\n"
            "y = einsum('ac,cd->ad', t, C)         # optimal binary GEMM tree"
        ),
        controls=(
            "Standalone via ``reassociate_einsums(prog, max_operands=6, "
            "max_intermediate_axes=..., require_degree_reduction=True)``, or "
            "via ``optimize(prog, reassociate_contractions=True)``. Enabled in "
            "``prepare_for_backend`` unless ``preserve_reduction_order=True``."
        ),
        related=("ALG004", "ALG007", "LOW001"),
    ),
    OptimizationRule(
        code="ALG007",
        name="single-consumer-einsum-materialization",
        category="ALG",
        pass_name="single-consumer-einsum",
        semantics="algebraic",
        default_policy="opt-in",
        backends=("all",),
        source="generative_compiler.tensor.materialization:plan_materializations",
        summary="Substitute single-consumer intermediate contractions to re-plan consumer trees.",
        what_it_does=(
            "When an intermediate ``einsum`` feeds a single consumer ``einsum``, "
            "substitutes its operands into the consumer contraction and re-runs "
            "the bounded binary contraction-tree planner to find a lower-storage "
            "or lower-work factorization."
        ),
        why_it_helps=(
            "Avoids materializing oversized high-rank intermediates (such as "
            "4-index tensors reconstructed from density-fitting factors) when "
            "re-associating across the producer/consumer boundary is asymptotically "
            "cheaper."
        ),
        safety_and_invariants=(
            "Strictly opt-in through ``plan_materializations``; never enabled by "
            "ordinary ``prepare_for_backend``. Verifies dense logical storage "
            "and work footprints against explicit ``MaterializationRuleRequest`` "
            "constraints."
        ),
        example_before=(
            "T = einsum('Pab,Pcd->abcd', L1, L2)   # O(N^4) intermediate\n"
            "y = einsum('abcd,cd->ab', T, X)"
        ),
        example_after=(
            "s = einsum('Pcd,cd->P', L2, X)        # O(A N^2)\n"
            "y = einsum('Pab,P->ab', L1, s)"
        ),
        controls=(
            "Opt in via ``plan_materializations(program, requests=(MaterializationRuleRequest(...),))``."
        ),
        related=("ALG006", "ALG008"),
    ),
    OptimizationRule(
        code="ALG008",
        name="distributive-add-einsum-materialization",
        category="ALG",
        pass_name="distribute-add-einsum",
        semantics="algebraic",
        default_policy="opt-in",
        backends=("all",),
        source="generative_compiler.tensor.materialization:plan_materializations",
        summary="Distribute a consumer contraction across an ``add`` intermediate to avoid materializing it.",
        what_it_does=(
            "When an ``add`` of contractions feeds a single consumer ``einsum`` "
            "and materializing the sum violates storage bounds or has higher "
            "symbolic complexity than contracting each addend separately, "
            "distributes the consumer contraction over the sum and re-plans each "
            "branch."
        ),
        why_it_helps=(
            "Eliminates huge intermediate sums (such as antisymmetrized or "
            "combined 4-index intermediates) by contracting factorized terms "
            "directly before accumulating into the smaller output."
        ),
        safety_and_invariants=(
            "Strictly opt-in via ``plan_materializations`` with rule "
            "``'distribute-add-einsum'``. Every candidate is priced against the "
            "explicit ``MaterializationFootprint`` storage and work model."
        ),
        example_before=("S = add(einsum(A, B), einsum(C, D))\ny = einsum(S, X)"),
        example_after="y = add(einsum(A, B, X), einsum(C, D, X))  # then reassociated",
        controls=(
            "Opt in via ``plan_materializations(program, ...)`` with rule "
            "``'distribute-add-einsum'``."
        ),
        related=("ALG004", "ALG007"),
    ),
    OptimizationRule(
        code="ALG009",
        name="ad-zero-branch-pruning",
        category="ALG",
        pass_name="prune_ad_zero_branches",
        semantics="algebraic",
        default_policy="backend-default",
        backends=("all",),
        source="generative_compiler.tensor.optimize:prune_ad_zero_branches",
        summary="Eliminate dead AD zero branches created by ``_zero_like`` ``add(x, x, (0, 0))``.",
        what_it_does=(
            "Originates zero markers exclusively from ``add`` terms with exact "
            "rational coefficient ``(0, 1)``, strips zero terms from ``add`` "
            "nodes, propagates AD zeros through linear/shape/scatter/multiply/"
            "einsum operations, and rebuilds the reachable DAG."
        ),
        why_it_helps=(
            "Removes dead tangent and cotangent subgraphs (such as unused JVP "
            "scatter-add and GEMM chains in 2nd/3rd-order AD) that the "
            "conservative core optimizer intentionally retains for domain checks."
        ),
        safety_and_invariants=(
            "Originates zeros only from exact ``(0, 1)`` ``add`` coefficients, "
            "leaving intentional dynamic-axis shape anchors such as ``x * 0.0`` "
            "untouched so symbolic shape propagation remains exact."
        ),
        example_before=(
            "z = add(x, x, coefficients=(0, 0))\n"
            "dz = einsum('ij,jk->ik', z, W)\n"
            "out = add(real_grad, dz)"
        ),
        example_after="out = real_grad",
        controls=(
            "Applied automatically by PyTorch FX AD builders "
            "(``build_energy_force_program``, ``build_ef_training_program``, "
            "and higher-order AD builders) and "
            "Array API tracing pipelines; directly callable via "
            "``generative_compiler.tensor.optimize.prune_ad_zero_branches``."
        ),
        related=("OPT001", "ALG010"),
    ),
    OptimizationRule(
        code="ALG010",
        name="static-weight-subgraph-folding",
        category="ALG",
        pass_name="fold_static_weight_subgraphs",
        semantics="algebraic",
        default_policy="backend-default",
        backends=("cpu", "cuda", "webgpu"),
        source="generative_compiler.tensor.optimize:fold_static_weight_subgraphs",
        summary="Precompute maximal subgraphs depending solely on static constants and model weights.",
        what_it_does=(
            "Identifies maximal subgraphs whose ancestors are exclusively static "
            "``constant`` nodes and static weight inputs, evaluates them once at "
            "compile time, and replaces each boundary node with a precomputed "
            "weight input stored directly in ``weights.bin``."
        ),
        why_it_helps=(
            "Eliminates repeated runtime evaluation of static embedding, "
            "FiLM, and parameter-projection tables on every execution step "
            "across arbitrary models without model-specific frontend code."
        ),
        safety_and_invariants=(
            "Never folds ``broadcast`` or uniform-position ``gather`` nodes "
            "because dynamic shape propagation may upgrade them to runtime "
            "symbolic axes. Inputs named in ``exclude_names`` or marked "
            "``differentiable=True`` (and any subgraph transitively depending "
            "on them) are excluded so trainable parameters remain live runtime "
            "inputs. Restricted to floating-point boundaries."
        ),
        example_before=(
            "# Evaluated every step at runtime:\n"
            "proj_table = mlp(static_embed, static_weights)"
        ),
        example_after=(
            "# Precomputed once at compile time and serialized in weights.bin:\n"
            "proj_table = input_tensor('w_folded_0', ...)"
        ),
        controls=(
            "Enabled by default in ``compile_dynamic_program`` and "
            "``export_program`` whenever ``weight_feeds`` is provided "
            "(opt out via ``fold_static_weights=False``); also directly "
            "callable via ``generative_compiler.tensor.optimize.fold_static_weight_subgraphs``."
        ),
        related=("OPT008", "MEM007"),
    ),
    # ------------------------------------------------------------------
    # AFF: Affine Middle-End Scheduling Passes
    # ------------------------------------------------------------------
    OptimizationRule(
        code="AFF001",
        name="affine-cse-and-canonicalize",
        category="AFF",
        pass_name="cse_and_canonicalize",
        semantics="bit-exact",
        default_policy="opt-in",
        backends=("cpu", "cuda"),
        source="generative_compiler.tensor.affine_passes:_pass_cse_and_canonicalize",
        summary="Exact value-numbering CSE on affine TensorIR preserving AD primal definitions.",
        what_it_does=(
            "Stage 1 of ``plan_affine_schedule``: when ``policy.cse=True``, runs "
            "exact CSE on the affine program before ordering, tiling, fusion, "
            "and arena planning while keeping AD primal ``Program.definitions`` "
            "and FP64 summation order intact."
        ),
        why_it_helps=(
            "Eliminates duplicated affine intermediates before downstream fusion "
            "and arena allocation, reducing both arithmetic and memory slots."
        ),
        safety_and_invariants=(
            "Preserves exact FP64 summation order and never drops retained primal "
            "definitions needed for AD replay."
        ),
        example_before="policy = AffineSchedulePolicy(cse=False)",
        example_after=(
            "schedule = plan_affine_schedule(\n"
            "    prog, name='fock', extents=extents, policy=AFFINE_STANDARD_CUDA_POLICY\n"
            ")"
        ),
        controls=(
            "Enabled by ``AffineSchedulePolicy(cse=True)`` (included in "
            "``AFFINE_STANDARD_CUDA_POLICY`` and ``AFFINE_STANDARD_HOST_POLICY``). "
            "Bisect via ``disabled_passes=('cse_and_canonicalize',)``."
        ),
        related=("OPT007", "AFF002"),
    ),
    OptimizationRule(
        code="AFF002",
        name="affine-order-and-validate",
        category="AFF",
        pass_name="order_and_validate",
        semantics="schedule",
        default_policy="default",
        backends=("cpu", "cuda"),
        source="generative_compiler.tensor.affine_passes:_pass_order_and_validate",
        summary="Validate affine primitive admission and build priority-root topological order.",
        what_it_does=(
            "Stage 2 of ``plan_affine_schedule``: admits only supported FP64 "
            "affine primitives (``input``, ``constant``, ``add``, ``multiply``, "
            "``einsum``, ``reduce``, ``transpose``, ``broadcast``) and orders "
            "nodes deterministically prioritizing ``first_outputs``."
        ),
        why_it_helps=(
            "Establishes a deterministic, memory-friendly execution schedule "
            "so early-finished priority roots release their intermediate storage "
            "before later output subgraphs begin."
        ),
        safety_and_invariants=(
            "Fails closed on unsupported ops, non-FP64 dtypes, or invalid "
            "symbolic extent mappings. Required predecessor for all downstream "
            "affine scheduling stages."
        ),
        example_before="plan_affine_schedule(prog, name='k', extents=ext, first_outputs=())",
        example_after="plan_affine_schedule(prog, name='k', extents=ext, first_outputs=('J',))",
        controls=(
            "Mandatory stage in ``plan_affine_schedule``; configure priority "
            "roots with ``first_outputs=(...)``."
        ),
        related=("AFF001", "AFF003", "AFF007"),
    ),
    OptimizationRule(
        code="AFF003",
        name="affine-batch-invariance",
        category="AFF",
        pass_name="batch_invariance",
        semantics="schedule",
        default_policy="default",
        backends=("cpu", "cuda"),
        source="generative_compiler.tensor.affine_passes:_pass_batch_invariance",
        summary="Partition multi-RHS affine graphs into shared invariant vs. lane-varying subgraphs.",
        what_it_does=(
            "Stage 3 of ``plan_affine_schedule``: given ``right_inputs`` that "
            "vary across batched RHS lanes, classifies every node as either "
            "shared across all lanes or lane-varying, and identifies shared "
            "values that must remain live across lane evaluation."
        ),
        why_it_helps=(
            "Hoists lane-invariant contractions out of multi-RHS loops so shared "
            "matrices are computed once and stored in a disjoint shared arena."
        ),
        safety_and_invariants=(
            "Purely dependency-driven; any node transitively depending on a "
            "``right_inputs`` tensor is conservatively marked lane-varying."
        ),
        example_before="# Recompute shared intermediates for every RHS lane",
        example_after=(
            "schedule = plan_affine_schedule(\n"
            "    prog, name='cpscf', extents=ext, right_inputs=('X_rhs',)\n"
            ")"
        ),
        controls=(
            "Activated automatically in ``plan_affine_schedule`` whenever "
            "``right_inputs`` is non-empty."
        ),
        related=("AFF002", "AFF007", "MEM007"),
    ),
    OptimizationRule(
        code="AFF004",
        name="affine-tile-and-reduction-plan",
        category="AFF",
        pass_name="tile_and_reduction_plan",
        semantics="schedule",
        default_policy="opt-in",
        backends=("cuda",),
        source="generative_compiler.tensor.affine_passes:_pass_tile_and_reduction_plan",
        summary="Plan bank-conflict-padded 2D SMEM matrix tiles and block-cooperative reductions.",
        what_it_does=(
            "Stage 4 of ``plan_affine_schedule``: selects eligible 2D matrix "
            "contractions for bank-conflict-padded ``(T, T + 1)`` shared-memory "
            "tiling, selects batched matrix-panel adjoint tiles "
            "(``PanelAdjointTileSpec``), and selects 1D/scalar reductions "
            "for power-of-two block-cooperative reduction under explicit "
            "``AffineTargetConfig`` shared-memory limits."
        ),
        why_it_helps=(
            "Replaces uncached global-memory matrix reads with bank-conflict-free "
            "shared-memory tiles and parallelizes reduction tails across thread "
            "blocks."
        ),
        safety_and_invariants=(
            "Explicitly prices static shared memory against "
            "``target.max_shared_bytes`` (default 48 KiB or calibrated via "
            "``AffineTargetConfig.for_cuda_target('sm_80')``); fails closed to "
            "untiled emission if a candidate exceeds budget."
        ),
        example_before="policy = AffineSchedulePolicy(tiled_matrix_products=False)",
        example_after=(
            "policy = AffineSchedulePolicy(\n"
            "    tiled_matrix_products=True,\n"
            "    parallel_scalar_reduction=True,\n"
            "    target=AffineTargetConfig.for_cuda_target('sm_90'),\n"
            ")"
        ),
        controls=(
            "Controlled by ``tiled_matrix_products``, ``tiled_ao_adjoints``, "
            "``parallel_scalar_reduction``, ``parallel_output_reduction``, and "
            "``AffineTargetConfig``."
        ),
        related=("AFF005", "AFF006", "LOW001"),
    ),
    OptimizationRule(
        code="AFF005",
        name="affine-fusion-plan",
        category="AFF",
        pass_name="fusion_plan",
        semantics="schedule",
        default_policy="opt-in",
        backends=("cpu", "cuda"),
        source="generative_compiler.tensor.affine_passes:_pass_fusion_plan",
        summary="Fuse single-consumer elementwise chains, contraction epilogues, and I/O.",
        what_it_does=(
            "Stage 5 of ``plan_affine_schedule``: absorbs single-consumer "
            "elementwise producers, fuses contraction epilogues into owning "
            "roots, optionally fuses I/O views, and computes the exact set of "
            "remaining materialized boundary nodes."
        ),
        why_it_helps=(
            "Eliminates standalone elementwise/epilogue kernels and intermediate "
            "global-memory buffers while composing cleanly with matrix tiling, "
            "multi-RHS batching, and arena slot reuse."
        ),
        safety_and_invariants=(
            "Respects tiled-contraction and cooperative-reduction boundaries, "
            "never fuses across shared-vs-varying batch partitions, and preserves "
            "exact materialized boundaries for public outputs."
        ),
        example_before="policy = AffineSchedulePolicy()",
        example_after=(
            "policy = AffineSchedulePolicy(\n"
            "    fuse_elementwise=True,\n"
            "    fuse_contraction_epilogues=True,\n"
            "    fuse_io=True,\n"
            ")"
        ),
        controls=(
            "Controlled by ``fuse_elementwise``, ``fuse_contraction_epilogues``, "
            "and ``fuse_io`` on ``AffineSchedulePolicy``."
        ),
        related=("AFF004", "AFF006", "FUS001"),
    ),
    OptimizationRule(
        code="AFF006",
        name="affine-register-and-tile-split",
        category="AFF",
        pass_name="register_and_tile_split_plan",
        semantics="schedule",
        default_policy="opt-in",
        backends=("cuda",),
        source="generative_compiler.tensor.affine_passes:_pass_register_and_tile_split_plan",
        summary="Split interleaved epilogues and batched matrix-panel adjoint tile groups under register budgets.",
        what_it_does=(
            "Stage 6 of ``plan_affine_schedule``: computes the maximum concurrent "
            "FP64 accumulators permitted by ``AffineTargetConfig`` "
            "(``max_registers_per_thread``, ``base_registers_per_thread``, "
            "``registers_per_accumulator``) and partitions oversized interleaved "
            "epilogue loops and batched matrix-panel adjoint tile launches "
            "(``PanelAdjointTileGroup``) into register-safe groups."
        ),
        why_it_helps=(
            "Prevents local-memory register spilling in multi-accumulator fused "
            "FP64 CUDA kernels, sustaining high SM occupancy without changing "
            "mathematical output."
        ),
        safety_and_invariants=(
            "Splitting changes only loop/launch partitioning, never the "
            "mathematical formula. Tightening any register or shared-memory "
            "budget deterministically splits groups further."
        ),
        example_before="# 20 live FP64 accumulators in one loop -> severe register spill",
        example_after=(
            "# Split into 3 register-bounded groups of <= 8 FP64 accumulators\n"
            "target = AffineTargetConfig(max_registers_per_thread=64, max_accumulators_per_loop=8)"
        ),
        controls=(
            "Controlled by ``interleave_epilogue_reductions`` and register limits "
            "on ``AffineTargetConfig``."
        ),
        related=("AFF004", "AFF005"),
    ),
    OptimizationRule(
        code="AFF007",
        name="affine-arena-reuse-plan",
        category="AFF",
        pass_name="arena_reuse_plan",
        semantics="schedule",
        default_policy="opt-in",
        backends=("cpu", "cuda"),
        source="generative_compiler.tensor.affine_passes:_pass_arena_reuse_plan",
        summary="Assign liveness-reused, cross-size coalesced, and in-place donated affine arena slots.",
        what_it_does=(
            "Stage 7 of ``plan_affine_schedule``: runs lifetime analysis over "
            "post-fusion materialized nodes to recycle expired arena slots, "
            "optionally coalesces non-overlapping slots of different symbolic "
            "sizes (``cross_size_arena_reuse``), enables race-free in-place "
            "``add`` donation (``inplace_add``), and separates shared vs. "
            "per-lane partitions for multi-RHS schedules."
        ),
        why_it_helps=(
            "Dramatically shrinks peak intermediate scratch memory for large "
            "runtime-sized affine programs without runtime malloc/free overhead."
        ),
        safety_and_invariants=(
            "In-place ``add`` donation requires the donor buffer to be at its "
            "last read with identical shape and non-output ownership. "
            "``inplace_add`` and ``cross_size_arena_reuse`` require "
            "``reuse_intermediate_storage=True``."
        ),
        example_before="policy = AffineSchedulePolicy()  # 1 unique slot per materialized node",
        example_after=(
            "policy = AffineSchedulePolicy(\n"
            "    reuse_intermediate_storage=True,\n"
            "    cross_size_arena_reuse=True,\n"
            "    inplace_add=True,\n"
            ")"
        ),
        controls=(
            "Controlled by ``reuse_intermediate_storage``, "
            "``cross_size_arena_reuse``, and ``inplace_add`` on "
            "``AffineSchedulePolicy``."
        ),
        related=("AFF003", "MEM001", "MEM002", "MEM004"),
    ),
    # ------------------------------------------------------------------
    # FUS: Kernel & Subgraph Fusion
    # ------------------------------------------------------------------
    OptimizationRule(
        code="FUS001",
        name="elementwise-dag-fusion",
        category="FUS",
        pass_name="plan_elementwise_fusion",
        semantics="schedule",
        default_policy="backend-default",
        backends=("cpu", "cuda"),
        source="generative_compiler.tensor.fusion:plan_elementwise_fusion",
        summary="Fuse single-consumer elementwise producer/consumer chains into register-resident kernels.",
        what_it_does=(
            "Backend-neutral fusion planner identifying maximal single-consumer "
            "chains over ``FUSIBLE_ELEMENTWISE_OPS`` (``add``, ``multiply``, "
            "``divide``, ``power``, ``sqrt``, ``exp``, ``log``, "
            "``scaled_bilinear``, ``stop_gradient``), uniform constants, "
            "coordinate-decoded ``broadcast``/``transpose`` views, and full "
            "scalar ``reduce`` roots."
        ),
        why_it_helps=(
            "Computes entire elementwise DAGs in registers/scalar temporaries, "
            "eliminating kernel launches, HBM/RAM traffic, and intermediate "
            "arena slots via ``plan_symbolic_arena``."
        ),
        safety_and_invariants=(
            "Preserves exact SSA evaluation order (no algebraic reassociation) "
            "and retains fail-closed domain checks for ``divide``, ``power``, "
            "``sqrt``, ``log``, and ``scaled_bilinear``. Never absorbs general "
            "dense constant tables or multi-consumer nodes."
        ),
        example_before=(
            "# 3 separate kernels + 2 intermediate buffers\n"
            "t1 = multiply(x, x)\n"
            "t2 = add(t1, eps)\n"
            "y = sqrt(t2)"
        ),
        example_after=(
            "# 1 fused loop/kernel; t1 and t2 stay in registers\n"
            "plan = plan_elementwise_fusion(prog)"
        ),
        controls=(
            "Invoked via ``plan_elementwise_fusion(program, ...)`` and consumed "
            "automatically by ``runtime_aot`` CPU/CUDA emitters."
        ),
        related=("AFF005", "FUS002", "FUS004", "MEM002"),
    ),
    OptimizationRule(
        code="FUS002",
        name="virtual-view-and-expression-fusion",
        category="FUS",
        pass_name="plan_cuda:views+fuse",
        semantics="schedule",
        default_policy="backend-default",
        backends=("cpu", "cuda", "webgpu"),
        source="generative_compiler.tensor.cuda_plan:plan_cuda",
        summary="Mark views and single-use elementwise expressions virtual inside ``plan_cuda``.",
        what_it_does=(
            "When ``TensorSchedule(views=True, fuse=True)`` is set (the default "
            "for ``compile_dynamic_program``), marks pure views (``transpose``, "
            "``reshape``, ``slice``, ``broadcast``) and fusible elementwise "
            "producers as virtual steps whose index expressions are folded "
            "directly into their consuming kernels without allocating buffers."
        ),
        why_it_helps=(
            "Removes intermediate view copies and elementwise passes across all "
            "three dynamic backends (CUDA, CPU/WASM, and WebGPU) sharing the "
            "single ``plan_cuda`` IR."
        ),
        safety_and_invariants=(
            "Preserves exact scalar evaluation order and finite checks of every "
            "virtualized node; public outputs and pinned ABI boundaries remain "
            "materialized."
        ),
        example_before="plan = plan_cuda(prog, target, schedule=TensorSchedule(views=False, fuse=False))",
        example_after="plan = plan_cuda(prog, target, schedule=TensorSchedule(views=True, fuse=True))",
        controls=(
            "Controlled by ``TensorSchedule(views=True, fuse=True)`` passed to "
            "``plan_cuda`` or ``compile_dynamic_program``."
        ),
        related=("OPT003", "FUS001", "FUS003"),
    ),
    OptimizationRule(
        code="FUS003",
        name="streaming-reduction-fusion",
        category="FUS",
        pass_name="plan_cuda:stream_reductions",
        semantics="schedule",
        default_policy="opt-in",
        backends=("cuda",),
        source="generative_compiler.tensor.cuda_plan:plan_cuda",
        summary="Stream fully-consumed higher-rank producers directly inside reduction loops.",
        what_it_does=(
            "When ``TensorSchedule(stream_reductions=True)`` is enabled, avoids "
            "materializing high-rank intermediate tensors that are immediately "
            "consumed by reductions (and optionally GEMM reductions via "
            "``streamed_gemm_reduction=True`` or shared producers via "
            "``shared_streamed_reductions=True``), evaluating slices on demand "
            "over a small materialized frontier."
        ),
        why_it_helps=(
            "Cuts peak GPU device memory dramatically for high-rank tensor "
            "contractions and reductions that would otherwise exceed VRAM."
        ),
        safety_and_invariants=(
            "Opt-in memory schedule requiring ``stream_reductions=True`` before "
            "enabling ``streamed_gemm_reduction`` or ``shared_streamed_reductions``. "
            "Because streaming virtualizes reduction-feeding contraction chains "
            "(bypassing direct BLAS/cuBLAS GEMM dispatch on MLP-like graphs), "
            "it stays opt-in for high-rank memory-bound workloads. Exact "
            "arithmetic and finite checks are preserved."
        ),
        example_before="# Materialize full (B, M, N, K) tensor before reducing over K",
        example_after=(
            "schedule = TensorSchedule(\n"
            "    views=True, fuse=True, stream_reductions=True,\n"
            "    streamed_gemm_reduction=True,\n"
            ")"
        ),
        controls=(
            "Opt in via ``TensorSchedule(stream_reductions=True, "
            "streamed_gemm_reduction=..., shared_streamed_reductions=...)``."
        ),
        related=("FUS002", "MEM005"),
    ),
    OptimizationRule(
        code="FUS004",
        name="node-local-vectorized-and-smem-fusion",
        category="FUS",
        pass_name="node_local_fusion",
        semantics="schedule",
        default_policy="backend-default",
        backends=("cuda",),
        source="generative_compiler.tensor.cuda_resident_dynamic_emit:pack_cuda_resident_dynamic_bundle",
        summary="Fuse per-node dynamic CUDA subgraphs into ``float4`` register or warp-SMEM kernels.",
        what_it_does=(
            "Groups contiguous per-node dynamic-axis ``(N, ...)`` operations in "
            "the dynamic CUDA emitter into ``NodeLocal`` regions:\n\n"
            "- Pure uniform-width elementwise chains emit 128-bit vectorized "
            "``float4`` register-fused kernels (zero SMEM, zero intermediate write-back).\n"
            "- General per-node contraction, gather, scatter, and concat subgraphs "
            "emit ``NodeWidth=8`` warp-cooperative shared-memory kernels with "
            "intra-region SMEM lifetime packing and ``__syncwarp()`` synchronization."
        ),
        why_it_helps=(
            "Collapses dozens of small per-atom/per-node kernels into a handful "
            "of memory-coalesced GPU launches with zero HBM traffic for internal "
            "node intermediates and zero ``__syncthreads()`` stalls."
        ),
        safety_and_invariants=(
            "Packs per-row SMEM offsets using exact intra-region live intervals "
            "and falls back to standalone dynamic kernels whenever SMEM capacity "
            "or region legality constraints are exceeded."
        ),
        example_before="compile_dynamic_program(prog, backend='cuda', enable_node_local_fusion=False)",
        example_after="compile_dynamic_program(prog, backend='cuda', enable_node_local_fusion=True)",
        controls=(
            "Enabled by default in ``compile_dynamic_program(..., backend='cuda')``; "
            "toggle via ``enable_node_local_fusion=True/False``."
        ),
        related=("FUS001", "FUS005", "FUS008", "MEM001"),
    ),
    OptimizationRule(
        code="FUS005",
        name="factorized-csr-edge-fusion",
        category="FUS",
        pass_name="factorized_csr_edge_fusion",
        semantics="schedule",
        default_policy="backend-default",
        backends=("cuda",),
        source="generative_compiler.tensor.cuda_dynamic_edge_fusion:match_factorized_csr_edge_regions",
        summary="Fuse factorized CSR spline-affine-directional edge forward/backward regions into warp kernels.",
        what_it_does=(
            "Detects dynamic ``E -> N`` ``runtime_indexed_scatter_add`` forward "
            "regions (``cubic_spline_1d`` on edge distance + 2D pair-table "
            "``runtime_indexed_select`` + directional basis) and their reverse-mode "
            "AD ``N -> E`` backward regions, lowering them to warp-cooperative "
            "``EdgeWidth=8`` kernels with coalesced ``float4`` spline loads, "
            "distributive per-source-type register slotting, and 64-bit "
            "fixed-point atomic force scatter."
        ),
        why_it_helps=(
            "Eliminates multi-gigabyte ``[E, C]`` edge-feature and edge-gradient "
            "HBM materializations in graph-structured MLIPs and cuts kernel launch "
            "overhead dramatically."
        ),
        safety_and_invariants=(
            "Validates structural equivalence of the matched ``E``-axis sub-DAG "
            "before absorbing steps; uses deterministic 64-bit fixed-point atomic "
            "accumulation for source forces and FP64 accumulation for virials."
        ),
        example_before="# Materialize [E, M, C] messages and [E, M, C] cotangents in HBM",
        example_after=(
            "compile_dynamic_program(\n"
            "    prog, backend='cuda', enable_csr_edge_fusion=True\n"
            ")"
        ),
        controls=(
            "Enabled by default in ``compile_dynamic_program(..., backend='cuda')``; "
            "toggle via ``enable_csr_edge_fusion=True/False``."
        ),
        related=("FUS004", "FUS006", "FUS007"),
        scope="domain-pattern",
    ),
    OptimizationRule(
        code="FUS006",
        name="bilinear-spline-scatter-fusion",
        category="FUS",
        pass_name="bilinear_spline_scatter_fusion",
        semantics="schedule",
        default_policy="backend-default",
        backends=("cuda",),
        source="generative_compiler.tensor.cuda_dynamic_bilinear_scatter:match_bilinear_spline_scatter_regions",
        summary="Fuse general ``R_spline * H_table * B`` bilinear-spline edge scatter/gather regions.",
        what_it_does=(
            "Detects forward ``runtime_indexed_scatter_add`` regions of the "
            "general factorized form "
            "``Acc[dst[e], m, c] += R_spline(x[e], l_map[m], c) * H_table[h_idx[e], c] * B[e, m]`` "
            "together with their reverse-mode AD backward sub-DAG producing "
            "``(dx, dB, dH_table)``, lowering both to register-resident CSR "
            "(or unsorted edge-parallel fallback) CUDA kernels."
        ),
        why_it_helps=(
            "Applies generically across equivariant and descriptor MLIPs "
            "(MACE, NequIP, SevenNet, Allegro, DeePMD SeA, PaiNN) without "
            "materializing ``(E, L, C)`` spline outputs or ``(E, M, C)`` messages."
        ),
        safety_and_invariants=(
            "Supports optional ``H_table`` and ``l_map`` factors and cleanly "
            "falls back to zero-HBM edge-parallel kernels when CSR ``row_ptr`` "
            "is unavailable."
        ),
        example_before="# Separate cubic_spline_1d -> mul -> mul -> runtime_indexed_scatter_add",
        example_after="# Single register-resident forward CSR kernel + fused backward kernel",
        controls=(
            "Enabled automatically under ``enable_csr_edge_fusion=True`` in the "
            "dynamic CUDA emitter."
        ),
        related=("FUS005", "FUS007"),
        scope="domain-pattern",
    ),
    OptimizationRule(
        code="FUS007",
        name="bss-inline-edge-csr-fusion",
        category="FUS",
        pass_name="bss_inline_edge_csr_fusion",
        semantics="schedule",
        default_policy="backend-default",
        backends=("cuda",),
        source="generative_compiler.tensor.cuda_dynamic_bss_inline_edge:match_bss_inline_edge_csr",
        summary="Absorb entire pure ``E``-axis forward/backward subgraphs into two zero-edge-HBM CSR kernels.",
        what_it_does=(
            "When a single ``BilinearSplineScatter`` region has pure per-edge "
            "scalar inputs ``(x[e], B[e, M])`` and reverse-AD consumer "
            "``(dx[e], dB[e, M]) -> edge_grad[e, 3]``, inlines the entire "
            "``E``-axis forward and backward DAG into ``bss_0_inline_fwd_csr`` "
            "and ``bss_0_inline_bwd_csr`` with compile-time spline-table "
            "inspection for per-degree cutoff skipping."
        ),
        why_it_helps=(
            "Eliminates ALL ``E``-axis dynamic HBM buffers (zero edge allocation, "
            "zero ``fill_generic_edges``, zero ``scatter_edge_grad``), enabling "
            "persistent whole-step CUDA Graph replay and automatic radial-only "
            "edge skipping when angular cutoff < radial cutoff."
        ),
        safety_and_invariants=(
            "Admits only verified ``_PURE_EDGE_OPS`` inside the absorbed edge "
            "DAG and verifies every spline-table cutoff/zero-channel shortcut "
            "from the exact static spline coefficients."
        ),
        example_before="# Materialize edge_vec, r, x, B, dx, dB, edge_grad in HBM",
        example_after="# Zero E-axis buffers; 2 sub-warp CSR kernels read positions directly",
        controls=(
            "Activated automatically when ``enable_csr_edge_fusion=True`` and a "
            "single pure-edge BSS region matches."
        ),
        related=("FUS005", "FUS006"),
        scope="domain-pattern",
    ),
    OptimizationRule(
        code="FUS008",
        name="fused-residual-mlp-chain",
        category="FUS",
        pass_name="fused_fp32_mlp_chain",
        semantics="schedule",
        default_policy="backend-default",
        backends=("cuda",),
        source="generative_compiler.tensor.cuda_dynamic_mlp_fusion:match_fused_fp32_mlp_chain",
        summary="Fuse multi-layer residual MLP forward + reverse-AD backward chains across SiLU/Tanh/Sigmoid/ReLU.",
        what_it_does=(
            "Detects per-node multi-layer residual MLP chains using pointwise "
            "activations (``silu``, ``tanh``, ``sigmoid``, ``relu``, ``relu_ge``; "
            "including mixed per-layer activations) followed by a scalar linear "
            "head (and optional per-row FP64 bias/sum) paired with their exact "
            "reverse-AD backward chain, emitting:\n\n"
            "- **Small-N (``N <= 1536``)**: ONE fully fused ``cp.async`` "
            "double-buffered SMEM kernel with zero intermediate HBM traffic.\n"
            "- **Large-N (``N > 1536``)**: fused-epilogue warp-tiled / Tensor "
            "Core MMA kernels across FP32, FP16, BF16, and FP8 regimes."
        ),
        why_it_helps=(
            "Eliminates launch overhead and intermediate activation/gradient "
            "HBM round-trips across every MLP layer while sustaining high "
            "compute throughput on modern GPUs."
        ),
        safety_and_invariants=(
            "Matches exact forward+backward activation (preserving exact "
            "``>`` vs ``>=`` ReLU tie policies at zero) and residual topology, "
            "pre-transposes static ``W_l^T`` at load time, and preserves FP64 "
            "per-row bias and total reduction precision."
        ),
        example_before=(
            "# Separate GEMM + bias + act(silu/tanh/sigmoid/relu) + residual + dact + backward GEMM kernels"
        ),
        example_after=(
            "# 1 fused SMEM kernel (small N) or fused-epilogue tiled/TC GEMMs (large N)"
        ),
        controls=(
            "Enabled automatically in the dynamic CUDA emitter when matching "
            "residual MLP chains are present (across ``gemm_precision='fp32'``, "
            "``'fp16'``, ``'bf16'``, or ``'fp8'``)."
        ),
        related=("FUS004", "LOW001"),
    ),
    # ------------------------------------------------------------------
    # MEM: Memory, Arena Packing, Layout & Reuse
    # ------------------------------------------------------------------
    OptimizationRule(
        code="MEM001",
        name="offline-arena-interval-packing",
        category="MEM",
        pass_name="pack_arena_intervals",
        semantics="schedule",
        default_policy="default",
        backends=("all",),
        source="generative_compiler.common.arena_pack:pack_arena_intervals",
        summary="Pack buffer live intervals using multi-strategy 2D strip packing for minimal peak arena bytes.",
        what_it_does=(
            "Given immutable buffer live intervals ``[first_phase, last_phase]`` "
            "and aligned byte sizes, evaluates chronological best-fit free-list "
            "packing plus offline 2D strip-packing orderings (largest-first, "
            "longest-lived-first, size-then-birth) and selects the deterministic "
            "offset assignment with the strictly smallest peak arena footprint."
        ),
        why_it_helps=(
            "Eliminates arena fragmentation across ProgramIR arenas, GPU/CPU/"
            "WASM/WebGPU arenas, and per-node shared-memory arenas, yielding "
            "exact ``O(1)`` peak VRAM reuse across deep AD graphs."
        ),
        safety_and_invariants=(
            "Ties always break in favor of chronological best-fit for stability. "
            "Every produced layout is verifiable via ``verify_arena_pack`` to "
            "guarantee zero overlapping byte ranges for live intervals and exact "
            "alignment."
        ),
        example_before="# Naive linear bump allocation: sum of all intermediate bytes",
        example_after=(
            "packed = pack_arena_intervals(intervals, alignment=256)\n"
            "# Peak bytes close to theoretical max live cut"
        ),
        controls=(
            "Used automatically by ``plan_cuda``, ``program_arena``, CPU JIT, "
            "and dynamic emitters; directly callable via "
            "``generative_compiler.common.arena_pack.pack_arena_intervals``."
        ),
        related=("MEM002", "AFF007", "ALG005"),
    ),
    OptimizationRule(
        code="MEM002",
        name="symbolic-arena-coloring",
        category="MEM",
        pass_name="plan_symbolic_arena",
        semantics="schedule",
        default_policy="backend-default",
        backends=("cpu", "cuda"),
        source="generative_compiler.tensor.native_arena:plan_symbolic_arena",
        summary="Assign liveness-colored symbolic arena slots with checked runtime capacity expressions.",
        what_it_does=(
            "Computes last-reader lifetimes over runtime-sized TensorIR nodes "
            "and colors non-overlapping intermediates into shared typed arena "
            "slots, emitting checked C++/CUDA capacity formulas "
            "(``std::max({checked_product({...}), ...})``)."
        ),
        why_it_helps=(
            "Minimizes allocated workspace slots when tensor shapes are symbolic "
            "at compile time while keeping public outputs and retained invariant "
            "buffers strictly disjoint."
        ),
        safety_and_invariants=(
            "Outputs stay live through return so native callers can borrow their "
            "pointers safely; checked integer arithmetic prevents capacity "
            "overflow."
        ),
        example_before="# Separate runtime allocation for each intermediate tensor",
        example_after=(
            "arena = plan_symbolic_arena(program, dimension_symbol=...)\n"
            "# arena.sizes emits std::max({checked_product(...), ...})"
        ),
        controls=(
            "Invoked automatically by native AOT emitters and directly callable "
            "via ``plan_symbolic_arena``."
        ),
        related=("MEM001", "MEM003", "AFF007"),
    ),
    OptimizationRule(
        code="MEM003",
        name="native-copy-roundtrip-elision",
        category="MEM",
        pass_name="analyze_native_copy_roundtrips",
        semantics="bit-exact",
        default_policy="backend-default",
        backends=("cpu", "cuda"),
        source="generative_compiler.tensor.native_arena:analyze_native_copy_roundtrips",
        summary="Elide consecutive native FP64 unit-copy round-trips returning to the producer's slot.",
        what_it_does=(
            "Analyzes the post-coloring symbolic arena to find triples "
            "``(producer, sole_reader_unit_copy, final_unit_copy)`` where the "
            "final copy lands back in the exact arena slot already populated by "
            "``producer``, allowing both redundant copies to be skipped."
        ),
        why_it_helps=(
            "Eliminates pointless memory-to-memory copy pairs created when "
            "singleton identity additions or views cycle through temporary slots."
        ),
        safety_and_invariants=(
            "Does not change the scientific ``Program``, arena layout, or "
            "lifetime assumptions—only skips copies proven to overwrite an "
            "identical value back into its original slot."
        ),
        example_before="slot[0] -> copy to slot[1] -> copy back to slot[0]",
        example_after="# Both unit copies elided; slot[0] already holds the exact value",
        controls=(
            "Computed via ``analyze_native_copy_roundtrips(program, dimension_symbol=...)``."
        ),
        related=("MEM002", "OPT003"),
    ),
    OptimizationRule(
        code="MEM004",
        name="cuda-inplace-donation",
        category="MEM",
        pass_name="plan_cuda:inplace_donation",
        semantics="schedule",
        default_policy="backend-default",
        backends=("cpu", "cuda"),
        source="generative_compiler.tensor.cuda_plan:plan_cuda",
        summary="Donate expired operand buffers in place to elementwise consumers in ``plan_cuda``.",
        what_it_does=(
            "Allows a same-shape, same-dtype elementwise step in ``plan_cuda`` "
            "to reuse the device arena offset of a dead internal operand buffer "
            "in place rather than allocating a second simultaneous output buffer."
        ),
        why_it_helps=(
            "Halves peak live memory for elementwise update steps operating on "
            "large tensors."
        ),
        safety_and_invariants=(
            "Only donates compiler-owned internal buffers at their final flat-"
            "indexed read; caller inputs, constants, live multi-use buffers, "
            "and non-flat view aliases (such as ``add(x, transpose(x))``) are "
            "never overwritten. Incompatible with ``layouts=True`` (``MEM006``), "
            "so raw ``BASELINE_SCHEDULE = TensorSchedule()`` leaves it off."
        ),
        example_before="schedule = TensorSchedule(views=True, fuse=True, inplace_donation=False)",
        example_after="schedule = DEFAULT_DYNAMIC_SCHEDULE  # views=True, fuse=True, direct_gemm=True, inplace_donation=True",
        controls=(
            "Enabled by default in ``DEFAULT_DYNAMIC_SCHEDULE`` (used by "
            "``compile_dynamic_program``, ``export_program``, and native JIT); "
            "explicitly toggle via ``TensorSchedule(inplace_donation=...)``."
        ),
        related=("MEM001", "AFF007"),
    ),
    OptimizationRule(
        code="MEM005",
        name="cross-root-recomputation",
        category="MEM",
        pass_name="plan_cuda:recompute",
        semantics="schedule",
        default_policy="opt-in",
        backends=("cuda",),
        source="generative_compiler.tensor.cuda_plan:plan_cuda",
        summary="Recompute shared intermediates across distinct output roots to reduce peak VRAM.",
        what_it_does=(
            "When ``TensorSchedule(recompute=True)`` is enabled, allows "
            "intermediates shared between separate output roots to be recomputed "
            "per root rather than held live across the entire multi-output schedule."
        ),
        why_it_helps=(
            "Trades modest extra compute for substantial peak device-memory "
            "reduction when a multi-output graph would otherwise exceed the "
            "``max_bytes`` VRAM budget."
        ),
        safety_and_invariants=(
            "Duplicates work only across distinct output roots, never within a "
            "single root; preserves exact arithmetic semantics."
        ),
        example_before="# Hold shared intermediate across output_A and output_B",
        example_after="schedule = TensorSchedule(views=True, fuse=True, recompute=True)",
        controls=(
            "Opt in via ``TensorSchedule(recompute=True)`` or allow "
            "``plan_schedule_search`` to evaluate it automatically."
        ),
        related=("FUS003", "MEM001"),
    ),
    OptimizationRule(
        code="MEM006",
        name="producer-consumer-layout-selection",
        category="MEM",
        pass_name="select_layouts",
        semantics="schedule",
        default_policy="opt-in",
        backends=("cuda",),
        source="generative_compiler.tensor.cuda_layout:select_layouts",
        summary="Jointly choose internal ``DenseLayout`` permutations to minimize GEMM conversion bytes.",
        what_it_does=(
            "Runs a bounded deterministic search (up to ``MAX_LAYOUT_SWEEPS=4`` "
            "sweeps and ``MAX_LAYOUT_TRIALS=256`` trials) over internal "
            "materialized tensor layouts, jointly assigning GEMM operands and "
            "results to minimize panel-conversion plus strided-access bytes."
        ),
        why_it_helps=(
            "Eliminates repeated transpose/panel-packing traffic between "
            "adjacent tensor contractions when internal tensors can stay in "
            "GEMM-friendly physical order."
        ),
        safety_and_invariants=(
            "Qualified for FP64 internal materialized values only. Inputs, "
            "constants, named outputs, and virtual expressions keep their exact "
            "external ABI layouts. Conflicting consumers never trigger hidden copies."
        ),
        example_before="schedule = TensorSchedule(layouts=False)",
        example_after="schedule = TensorSchedule(views=True, fuse=True, layouts=True)",
        controls=("Opt in via ``TensorSchedule(layouts=True)`` in ``plan_cuda``."),
        related=("LOW001", "OPT003"),
    ),
    OptimizationRule(
        code="MEM007",
        name="iteration-invariant-reuse",
        category="MEM",
        pass_name="analyze_iteration_reuse",
        semantics="bit-exact",
        default_policy="opt-in",
        backends=("cpu", "cuda"),
        source="generative_compiler.tensor.iteration_reuse:analyze_iteration_reuse",
        summary="Partition immutable preparation-epoch subgraphs and minimal frontier across iterations.",
        what_it_does=(
            "Performs effect-checked transitive dependency analysis from caller-"
            "declared ``invariant_inputs`` to separate ``invariant_nodes`` from "
            "``dynamic_nodes``. ``invariant_frontier()`` then extracts only the "
            "minimal liveness cut of invariant values read by dynamic operations "
            "or outputs."
        ),
        why_it_helps=(
            "Hoists geometry- or basis-invariant work out of SCF / geometry-"
            "optimization / iterative loops while persisting only the minimal "
            "frontier buffers instead of every preparation temporary."
        ),
        safety_and_invariants=(
            "Never infers invariance from shape, name, or pointer address; "
            "callers establish an explicit immutable epoch. Any node depending "
            "on an opaque operation stays dynamic."
        ),
        example_before="# Re-evaluate integral transforms on every SCF iteration",
        example_after=(
            "reuse = analyze_iteration_reuse(prog, invariant_inputs=('S', 'H_core'))\n"
            "persisted = invariant_frontier(prog, reuse)"
        ),
        controls=(
            "Invoked via ``analyze_iteration_reuse(program, invariant_inputs=...)`` "
            "and ``invariant_frontier(program, reuse)``."
        ),
        related=("ALG010", "AFF003"),
    ),
    # ------------------------------------------------------------------
    # LOW: Backend Lowering, Precision & Multi-Stream Scheduling
    # ------------------------------------------------------------------
    OptimizationRule(
        code="LOW001",
        name="direct-gemm-lowering",
        category="LOW",
        pass_name="match_direct_gemm",
        semantics="schedule",
        default_policy="default",
        backends=("cpu", "cuda", "webgpu"),
        source="generative_compiler.tensor.gemm_lowering:match_direct_gemm",
        summary="Lower GEMM-shaped binary contractions directly to cuBLAS / BLAS / tiled GEMM.",
        what_it_does=(
            "Matches binary ``einsum`` contractions whose batch, ``M``, ``N``, "
            "and ``K`` axes map directly (or via operand swap ``C^T = B^T A^T``) "
            "to contiguous strided matrix layouts, lowering them directly to "
            "``cublasGemmEx`` / ``cublasGemmStridedBatchedEx`` (CUDA), BLAS "
            "GEMM (CPU), or 32x32x16 tiled WGSL GEMM (WebGPU) with zero packing "
            "or transpose copies. Supports both dynamic-``M`` forward/backward "
            "GEMMs and dynamic-``K`` weight-gradient contractions (``A^T B``)."
        ),
        why_it_helps=(
            "Routes matrix contractions straight to Tensor Cores / vendor BLAS "
            "libraries instead of scalar nested loops or explicit pack/unpack "
            "kernels."
        ),
        safety_and_invariants=(
            "Verifies strict axis contiguity, ignores singleton extent-1 axes "
            "safely, and supports ``fp32``, ``tf32``, ``fp16`` (with FP32 "
            "accumulation), and ``fp64`` precision contracts."
        ),
        example_before="# Generic scalar contraction loop or explicit transpose + GEMM",
        example_after=(
            "# Direct cublasGemmEx(transA, transB, M, N, K, ...) with zero copies\n"
            "schedule = TensorSchedule(direct_gemm=True)"
        ),
        controls=(
            "Enabled by default in ``TensorSchedule(direct_gemm=True)`` and "
            "``compile_dynamic_program(..., gemm_precision='fp32'|'tf32'|'fp16')``."
        ),
        related=("OPT006", "ALG006", "MEM006", "FUS008"),
    ),
    OptimizationRule(
        code="LOW002",
        name="rational-power-strength-reduction",
        category="LOW",
        pass_name="emit_rational_power_statements",
        semantics="algebraic",
        default_policy="default",
        backends=("cpu", "cuda", "webgpu"),
        source="generative_compiler.tensor.rational_power:emit_rational_power_statements",
        summary="Replace rational ``pow(x, p/q)`` with optimal ``sqrt``/``rsqrt``/``cbrt`` + multiply chains.",
        what_it_does=(
            "Decomposes exact rational exponents ``p / q`` with "
            "``q in {1, 2, 3, 4, 6}`` (``{1, 2, 4}`` on WGSL without ``cbrt``) "
            "and ``|p| <= 12`` into ``whole + rem / q``, emitting minimal-"
            "multiply binary exponentiation combined with ``sqrt``, ``rsqrt``, "
            "and ``cbrt``."
        ),
        why_it_helps=(
            "Avoids slow transcendental ``pow()`` calls across C++, CUDA, and "
            "WGSL emitters—especially critical in DFT exchange-correlation "
            "functionals (``rho^(4/3)``, ``rho^(1/3)``) and pair potentials "
            "(``r^(-6)``, ``r^(-12)``, ``r^(-1/2)``)."
        ),
        safety_and_invariants=(
            "TensorIR ``power`` nodes enforce strictly positive real bases before "
            "evaluation. Computes the ``q``-th root (or reciprocal root) *before* "
            "raising to ``rem < q`` so intermediate values never overshoot the "
            "magnitude of the final result. Falls back to ``pow()`` for "
            "unsupported denominators or large numerators."
        ),
        example_before="y = pow(rho, 4.0 / 3.0)   # transcendental pow()",
        example_after=(
            "const double pw_1 = cbrt(rho);\n"
            "y = rho * pw_1;           # exact decomposition 1 + 1/3"
        ),
        controls=(
            "Applied automatically by C++, CUDA, and WebGPU emitters via "
            "``emit_rational_power_statements``."
        ),
        related=("OPT005",),
    ),
    OptimizationRule(
        code="LOW003",
        name="multi-stream-cuda-dag-scheduling",
        category="LOW",
        pass_name="schedule_cuda_dag_lanes",
        semantics="schedule",
        default_policy="backend-default",
        backends=("cuda",),
        source="generative_compiler.tensor.cuda_dag_schedule:schedule_cuda_dag_lanes",
        summary="Schedule independent CUDA ops across parallel streams with transitive-reduced events.",
        what_it_does=(
            "Assigns GPU kernel and cuBLAS operations across up to ``n_lanes`` "
            "CUDA streams (default 4) using exact RAW/WAR/WAW logical-resource "
            "hazard detection, vector-clock transitive reduction to eliminate "
            "redundant synchronization edges, and live-interval CUDA event slot "
            "recycling."
        ),
        why_it_helps=(
            "Allows CUDA Graph capture to execute independent branches (such as "
            "parallel radial/angular channels or separate AD gradient paths) "
            "concurrently on hardware SMs, improving GPU utilization."
        ),
        safety_and_invariants=(
            "Serializes cuBLAS ops on shared handles automatically, reserves "
            "fork/join events at graph entry and exit, and falls back to single-"
            "stream scheduling for tiny graphs (``len(ops) < min_ops``)."
        ),
        example_before="# All kernels serialized on stream 0",
        example_after=(
            "dag = schedule_cuda_dag_lanes(ops, n_lanes=4, n_events=256)\n"
            "# Independent branches overlap inside one captured CUDA Graph"
        ),
        controls=(
            "Used automatically by static (DFT) and dynamic (MLIP) CUDA emitters; "
            "directly callable via ``schedule_cuda_dag_lanes``."
        ),
        related=("FUS004", "LOW001"),
    ),
    OptimizationRule(
        code="LOW004",
        name="inline-cuda-scalar-specialization",
        category="LOW",
        pass_name="lower_inline_cuda_output",
        semantics="bit-exact",
        default_policy="opt-in",
        backends=("cuda",),
        source="generative_compiler.tensor.cuda_inline:lower_inline_cuda_output",
        summary="Demand-specialize a scalar FP64 TensorIR output and inline it into a CUDA expression.",
        what_it_does=(
            "Runs ``prepare_for_backend(program, 'cuda', requested_outputs=(output,))`` "
            "to prune all unrelated branches before checking input bindings, then "
            "lowers the specialized scalar FP64 DAG directly into an exact parenthesized "
            "CUDA C++ expression string with exact rational literals."
        ),
        why_it_helps=(
            "Embeds small scalar TensorIR formulas directly inside an enclosing "
            "hand-written or generated CUDA kernel with zero kernel-launch or "
            "global-memory overhead."
        ),
        safety_and_invariants=(
            "Resolves output demand before inspecting bindings so unrequested "
            "diagnostic branches disappear cleanly; rejects non-scalar or "
            "non-FP64 roots fail-closed."
        ),
        example_before="# Launch a separate TensorIR kernel to compute one scalar factor",
        example_after=(
            "inlined = lower_inline_cuda_output(\n"
            "    prog, output='energy_density', bindings={'rho': 'rho_val'}\n"
            ")\n"
            "# inlined.expression embeds directly into caller CUDA code"
        ),
        controls=(
            "Invoked via ``lower_inline_cuda_output(program, output=..., bindings=...)``."
        ),
        related=("OPT001",),
    ),
    OptimizationRule(
        code="LOW005",
        name="complex-to-real-split-lowering",
        category="LOW",
        pass_name="lower_complex_to_real",
        semantics="algebraic",
        default_policy="opt-in",
        backends=("all",),
        source="generative_compiler.tensor.complex_lowering:lower_complex_to_real",
        summary="Lower complex64/complex128 TensorIR into real-only TensorIR for shared optimization and codegen.",
        what_it_does=(
            "Splits every complex input ``x`` into ``x__re`` and ``x__im``, "
            "lowers complex arithmetic, conjugation, complex exponentials, "
            "Hermitian symmetries, and complex einsums into real float32/float64 "
            "TensorIR, and splits complex outputs into ``y__re`` / ``y__im`` "
            "(recombined via ``combine_complex_outputs``)."
        ),
        why_it_helps=(
            "Reuses 100% of the real TensorIR optimizer, contraction planner, "
            "arena packer, and CPU/CUDA/WebGPU backends for periodic Bloch "
            "k-point and complex wavefunctions without duplicating backends."
        ),
        safety_and_invariants=(
            "Rejects name collisions with ``__re``/``__im`` suffixes, transforms "
            "Hermitian conjugate symmetries into real symmetric / imaginary "
            "antisymmetric generators, and rejects unsupported "
            "``precision_execution`` provenance fail-closed."
        ),
        example_before="z = einsum('ij,jk->ik', A_complex, B_complex)",
        example_after=(
            "real_prog = lower_complex_to_real(prog)\n"
            "# Lowers to real einsums for z__re = A_re@B_re - A_im@B_im and z__im"
        ),
        controls=(
            "Invoked via ``lower_complex_to_real(program)`` together with "
            "``split_complex_feeds`` and ``combine_complex_outputs``."
        ),
        related=("ALG001", "LOW001"),
    ),
    OptimizationRule(
        code="LOW006",
        name="explicit-precision-lowering",
        category="LOW",
        pass_name="lower_precision",
        semantics="algebraic",
        default_policy="opt-in",
        backends=("cpu", "cuda"),
        source="generative_compiler.tensor.precision:lower_precision",
        summary="Insert explicit cast boundaries and mixed-precision accumulation contracts.",
        what_it_does=(
            "Rewrites a TensorIR program according to explicit ``PrecisionDirective`` "
            "policies (or generates conservative variants via "
            "``conservative_precision_variants``), inserting explicit ``cast`` "
            "boundaries and attaching an immutable ``PrecisionSchedule`` and "
            "``precision_execution`` provenance distinguishing storage, compute, "
            "and accumulation dtypes."
        ),
        why_it_helps=(
            "Enables auditable FP32 compute with FP64 reduction accumulation "
            "(or selective mixed precision) while preserving strict FP64 "
            "reference auditability for method controllers."
        ),
        safety_and_invariants=(
            "Never silently downgrades sensitive ops (``divide``, "
            "``scaled_bilinear``, transcendentals) or silently rewrites an "
            "equation without explicit directives. Optimizer passes respect "
            "``precision_execution`` contracts and refuse to merge or drop "
            "contracted nodes."
        ),
        example_before="# Pure FP64 program everywhere",
        example_after=(
            "lowered, schedule = lower_precision(prog, directives=...)\n"
            "# Explicit cast boundaries + auditable PrecisionSchedule identity"
        ),
        controls=(
            "Invoked via ``lower_precision(program, ...)``, "
            "``describe_precision(program)``, and ``conservative_precision_variants``."
        ),
        related=("OPT007", "LOW007"),
    ),
    OptimizationRule(
        code="LOW007",
        name="webgpu-dekker-double-single",
        category="LOW",
        pass_name="webgpu_dekker_ds",
        semantics="algebraic",
        default_policy="backend-default",
        backends=("webgpu",),
        source="generative_compiler.tensor.webgpu_emit:pack_webgpu_dynamic_bundle",
        summary="Emulate FP64 tensors and energy reductions on WebGPU 1.0 via Dekker Double-Single.",
        what_it_does=(
            "Because WebGPU 1.0 lacks native ``f64`` storage buffers, the WebGPU "
            "emitter automatically maps ``float64`` tensors (such as per-atom "
            "reference energies and total-energy reductions) to Dekker "
            "Double-Single ``vec2<f32>`` (~48-bit significand) using portable "
            "Knuth ``two_sum`` and Veltkamp ``two_prod`` with compiler-barrier "
            "guards against FMA contraction."
        ),
        why_it_helps=(
            "Prevents catastrophic FP32 summation cancellation on large total "
            "energies (~-20,000 eV) while remaining 100% compliant with baseline "
            "WebGPU 1.0 limits (zero non-core WGSL extensions)."
        ),
        safety_and_invariants=(
            "Uses ``fp_barrier`` bitcast XOR guards so browser shader compilers "
            "cannot fold away error-free transformation terms. Shares the exact "
            "same ``weights.bin`` blob as CPU/WASM and CUDA backends."
        ),
        example_before="# Naive f32 total energy sum loses ~4 digits on large systems",
        example_after=(
            "bundle = compile_dynamic_program(prog, backend='webgpu')\n"
            "# float64 nodes emit Dekker vec2<f32> two_sum / two_prod in kernels.wgsl"
        ),
        controls=(
            "Applied automatically for ``float64`` nodes in "
            "``compile_dynamic_program(..., backend='webgpu')``."
        ),
        related=("LOW006", "LOW001"),
    ),
    # ------------------------------------------------------------------
    # SAD: Special Derivative Auto-Recognition
    # ------------------------------------------------------------------
    OptimizationRule(
        code="SAD001",
        name="logsumexp-softmax-derivative",
        category="SAD",
        pass_name="recognize_special_derivatives",
        semantics="algebraic",
        default_policy="default",
        backends=("all",),
        source="generative_compiler.tensor.special_ad:recognize_special_derivatives",
        summary="Recognize LogSumExp and emit overflow-free ``exp(x - lse)`` softmax derivatives.",
        what_it_does=(
            "Detects unshifted ``log(reduce_sum(exp(x), axes))`` and max-shifted "
            "``m + log(reduce_sum(exp(x - m), axes))`` subgraphs and replaces "
            "naive chain-rule differentiation with the exact primal-reusing "
            "softmax factor ``exp(x - broadcast(lse))``."
        ),
        why_it_helps=(
            "Eliminates overflow in ``exp(x) / sum(exp(x))``, removes redundant "
            "divisions, avoids differentiating through the cancelled ``max`` "
            "shift ``m``, and composes smoothly to higher-order derivatives."
        ),
        safety_and_invariants=(
            "100% branchless (zero ``where`` nodes) and exact across all finite "
            "inputs; preserves keepdims reshapes."
        ),
        example_before="y = log(reduce_sum(exp(x), (0,)))   # naive AD computes exp(x) / sum(exp(x))",
        example_after="dy = reduce_sum(exp(x - y) * dx, (0,))   # overflow-free, division-free",
        controls=(
            "Enabled by default in ``linearize`` and ``transpose_program`` "
            "(``recognize_special_derivatives=True``)."
        ),
        related=("SAD002", "SAD006"),
    ),
    OptimizationRule(
        code="SAD002",
        name="softplus-sigmoid-derivative",
        category="SAD",
        pass_name="recognize_special_derivatives",
        semantics="algebraic",
        default_policy="default",
        backends=("all",),
        source="generative_compiler.tensor.special_ad:recognize_special_derivatives",
        summary="Recognize Softplus ``log(1 + exp(x))`` and emit overflow-free ``1 - exp(-y)`` sigmoid derivative.",
        what_it_does=(
            "Detects ``log(1 + exp(x))`` (either operand order) and replaces "
            "naive ``exp(x) / (1 + exp(x))`` differentiation with the "
            "primal-reusing, overflow-free formula ``1 - exp(-y)``."
        ),
        why_it_helps=(
            "Prevents ``inf / inf = NaN`` overflow for large positive ``x`` "
            "while remaining branchless and infinitely differentiable."
        ),
        safety_and_invariants=(
            "Because ``y = log(1 + exp(x)) >= 0``, ``-y <= 0`` so ``exp(-y)`` "
            "always lies in ``(0, 1]`` with zero overflow."
        ),
        example_before="y = log(1 + exp(x))   # naive AD overflows for large x",
        example_after="dy = (1 - exp(-y)) * dx   # exact sigmoid without overflow or divide",
        controls=(
            "Enabled by default in ``linearize`` and ``transpose_program`` "
            "(``recognize_special_derivatives=True``)."
        ),
        related=("SAD001", "SAD003"),
    ),
    OptimizationRule(
        code="SAD003",
        name="sigmoid-primal-reuse-derivative",
        category="SAD",
        pass_name="recognize_special_derivatives",
        semantics="algebraic",
        default_policy="default",
        backends=("all",),
        source="generative_compiler.tensor.special_ad:recognize_special_derivatives",
        summary="Recognize Sigmoid ``1 / (1 + exp(-x))`` and reuse primal ``y * (1 - y)``.",
        what_it_does=(
            "Detects ``1 / (1 + exp(-x))`` and emits the closed-form derivative "
            "``y * (1 - y)`` directly from the primal output ``y``."
        ),
        why_it_helps=(
            "Eliminates redundant ``exp(-x)`` and squared division in backward "
            "and prevents overflow for large negative ``x``."
        ),
        safety_and_invariants=(
            "Branchless, exact, and directly composable to arbitrary higher order."
        ),
        example_before="y = 1 / (1 + exp(-x))   # naive AD re-evaluates exp(-x) / (1 + exp(-x))^2",
        example_after="dy = y * (1 - y) * dx",
        controls=(
            "Enabled by default in ``linearize`` and ``transpose_program`` "
            "(``recognize_special_derivatives=True``)."
        ),
        related=("SAD002", "SAD004"),
    ),
    OptimizationRule(
        code="SAD004",
        name="silu-primal-reuse-derivative",
        category="SAD",
        pass_name="recognize_special_derivatives",
        semantics="algebraic",
        default_policy="default",
        backends=("all",),
        source="generative_compiler.tensor.special_ad:recognize_special_derivatives",
        summary="Recognize SiLU / Swish ``x * sigmoid(x)`` and emit ``s * (1 + x * (1 - s))``.",
        what_it_does=(
            "Detects both ``x / (1 + exp(-x))`` and ``x * sigmoid(x)`` and "
            "emits the simplified derivative ``s * (1 + x * (1 - s))`` reusing "
            "``s = sigmoid(x)``."
        ),
        why_it_helps=(
            "Avoids duplicate exponentials and squared divisions in neural "
            "network activations (such as MLIP SiLU MLPs) while staying smooth "
            "for higher-order differentiable training."
        ),
        safety_and_invariants=(
            "Branchless and exact across all finite inputs; respects external "
            "consumers of intermediate ``sigmoid(x)`` nodes without double counting."
        ),
        example_before="y = x / (1 + exp(-x))",
        example_after="dy = s * (1 + x * (1 - s)) * dx   # where s = sigmoid(x)",
        controls=(
            "Enabled by default in ``linearize`` and ``transpose_program`` "
            "(``recognize_special_derivatives=True``)."
        ),
        related=("SAD003", "FUS008"),
    ),
    OptimizationRule(
        code="SAD005",
        name="safe-euclidean-norm-derivative",
        category="SAD",
        pass_name="recognize_special_derivatives",
        semantics="algebraic",
        default_policy="opt-in",
        backends=("all",),
        source="generative_compiler.tensor.special_ad:recognize_special_derivatives",
        summary="Guard ``sqrt(sum(x^2))`` and ``sqrt(x^2)`` derivatives against ``0 / 0`` at zero.",
        what_it_does=(
            "Detects Euclidean norm subgraphs ``sqrt(reduce_sum(x * x, axes))`` "
            "and ``sqrt(x * x)`` and emits a zero-safe guarded derivative "
            "``where(norm > 0, x / safe_norm, 0)`` with a guaranteed nonzero "
            "denominator inside the division branch."
        ),
        why_it_helps=(
            "Prevents ``ZeroDivisionError`` / ``0 / 0 = NaN`` when differentiating "
            "norms or distances at zero vectors while remaining exact for all "
            "nonzero vectors."
        ),
        safety_and_invariants=(
            "Automatically enabled when ``allow_comparison_where=True`` or "
            "``allow_higher_order_where=True`` (``guard_singularities=None``); "
            "stays off under strict smooth AD (``allow_comparison_where=False``) "
            "so higher-order differentiation never unexpectedly encounters "
            "comparison-derived ``where`` nodes."
        ),
        example_before="r = sqrt(reduce_sum(x * x, (0,)))   # naive AD divides by 0 at x == 0",
        example_after=(
            "linearize(prog, ('x',), guard_singularities=True)\n"
            "# Or automatically active when allow_comparison_where=True"
        ),
        controls=(
            "Auto-enabled when ``allow_comparison_where=True`` or "
            "``allow_higher_order_where=True``; explicitly force on/off via "
            "``guard_singularities=True`` / ``False`` in ``linearize`` or "
            "``transpose_program``."
        ),
        related=("SAD007", "SAD008"),
    ),
    OptimizationRule(
        code="SAD006",
        name="logaddexp-softmax-derivative",
        category="SAD",
        pass_name="recognize_special_derivatives",
        semantics="algebraic",
        default_policy="default",
        backends=("all",),
        source="generative_compiler.tensor.special_ad:recognize_special_derivatives",
        summary="Recognize ``logaddexp(x, y)`` and emit overflow-free ``exp(x - z)`` / ``exp(y - z)``.",
        what_it_does=(
            "Detects both unshifted ``log(exp(x) + exp(y))`` and max-shifted "
            "``m + log(exp(x - m) + exp(y - m))`` (as emitted by Array API "
            "``logaddexp``) and emits exact derivatives ``exp(x - z)`` and "
            "``exp(y - z)`` reusing primal ``z``."
        ),
        why_it_helps=(
            "Avoids differentiating through the cancelled ``maximum`` shift ``m``, "
            "eliminates overflow and division, and enables smooth higher-order "
            "AD on ``xp.logaddexp`` without requiring comparison-where opt-in."
        ),
        safety_and_invariants=("100% branchless and exact for all finite inputs."),
        example_before="z = xp.logaddexp(x, y)",
        example_after="dz = exp(x - z) * dx + exp(y - z) * dy",
        controls=(
            "Enabled by default in ``linearize`` and ``transpose_program`` "
            "(``recognize_special_derivatives=True``)."
        ),
        related=("SAD001", "SAD002"),
    ),
    OptimizationRule(
        code="SAD007",
        name="sinc-removable-singularity-derivative",
        category="SAD",
        pass_name="recognize_special_derivatives",
        semantics="algebraic",
        default_policy="opt-in",
        backends=("all",),
        source="generative_compiler.tensor.special_ad:recognize_special_derivatives",
        summary="Recognize ``sin(x) / x`` and emit a smooth Taylor-guarded derivative through ``x = 0``.",
        what_it_does=(
            "Detects ``divide(sin(x), x)`` and replaces the singular ``0 / 0`` "
            "quotient derivative near ``x = 0`` with the smooth Taylor expansion "
            "``-x / 3 + x^3 / 30`` inside ``|x| < eps`` and "
            "``(x * cos(x) - sin(x)) / x^2`` elsewhere."
        ),
        why_it_helps=(
            "Yields finite, machine-accurate 1st- and 2nd-order derivatives "
            "through ``x = 0`` (``f'(0) = 0``, ``f''(0) = -1/3``) instead of NaN."
        ),
        safety_and_invariants=(
            "Auto-enabled when ``allow_comparison_where=True`` or "
            "``allow_higher_order_where=True`` (``guard_singularities=None``); "
            "uses a safe nonzero denominator in the outer branch so eager "
            "evaluation never divides by zero."
        ),
        example_before="y = divide(sin(x), x)   # naive AD fails with 0 / 0 at x == 0",
        example_after=(
            "linearize(prog, ('x',), guard_singularities=True)\n"
            "# Smooth Taylor branch near 0 -> f'(0) = 0, f''(0) = -1/3"
        ),
        controls=(
            "Auto-enabled when ``allow_comparison_where=True`` or "
            "``allow_higher_order_where=True``; explicitly force on/off via "
            "``guard_singularities=True`` / ``False`` in ``linearize`` or "
            "``transpose_program``."
        ),
        related=("SAD005", "SAD008"),
    ),
    OptimizationRule(
        code="SAD008",
        name="expm1-over-x-removable-singularity-derivative",
        category="SAD",
        pass_name="recognize_special_derivatives",
        semantics="algebraic",
        default_policy="opt-in",
        backends=("all",),
        source="generative_compiler.tensor.special_ad:recognize_special_derivatives",
        summary="Recognize ``(exp(x) - 1) / x`` and emit a smooth Taylor-guarded derivative through ``x = 0``.",
        what_it_does=(
            "Detects ``divide(exp(x) - 1, x)`` and replaces the singular quotient "
            "derivative near ``x = 0`` with ``1/2 + x/3 + x^2/8 + x^3/30`` inside "
            "``|x| < eps`` and ``((x - 1) * exp(x) + 1) / x^2`` elsewhere."
        ),
        why_it_helps=(
            "Produces finite, machine-accurate 1st- and 2nd-order derivatives "
            "through ``x = 0`` (``f'(0) = 1/2``, ``f''(0) = 1/3``) without cancellation."
        ),
        safety_and_invariants=(
            "Auto-enabled when ``allow_comparison_where=True`` or "
            "``allow_higher_order_where=True`` (``guard_singularities=None``); "
            "safe nonzero denominator prevents eager division-by-zero traps."
        ),
        example_before="y = divide(add(exp(x), -1), x)   # naive AD fails at x == 0",
        example_after=(
            "linearize(prog, ('x',), guard_singularities=True)\n"
            "# Smooth Taylor branch near 0 -> f'(0) = 1/2, f''(0) = 1/3"
        ),
        controls=(
            "Auto-enabled when ``allow_comparison_where=True`` or "
            "``allow_higher_order_where=True``; explicitly force on/off via "
            "``guard_singularities=True`` / ``False`` in ``linearize`` or "
            "``transpose_program``."
        ),
        related=("SAD005", "SAD007"),
    ),
    OptimizationRule(
        code="SAD009",
        name="entropy-xlogx-derivative",
        category="SAD",
        pass_name="recognize_special_derivatives",
        semantics="algebraic",
        default_policy="default",
        backends=("all",),
        source="generative_compiler.tensor.special_ad:recognize_special_derivatives",
        summary="Recognize ``x * log(x)`` and emit division-free ``log(x) + 1``.",
        what_it_does=(
            "Detects ``multiply(x, log(x))`` (either operand order) and reuses "
            "the primal ``log(x)`` node to emit ``log(x) + 1`` directly."
        ),
        why_it_helps=(
            "Eliminates the redundant ``x * (1 / x)`` division and extra "
            "multiply in entropy and free-energy gradients."
        ),
        safety_and_invariants=(
            "Branchless and algebraically exact on the positive domain of ``log``."
        ),
        example_before="y = multiply(x, log(x))   # naive AD computes log(x) + x / x",
        example_after="dy = (log(x) + 1) * dx",
        controls=(
            "Enabled by default in ``linearize`` and ``transpose_program`` "
            "(``recognize_special_derivatives=True``)."
        ),
        related=("SAD001", "SAD002"),
    ),
    OptimizationRule(
        code="SAD010",
        name="symmetric-quadratic-form-derivative",
        category="SAD",
        pass_name="recognize_special_derivatives",
        semantics="algebraic",
        default_policy="default",
        backends=("all",),
        source="generative_compiler.tensor.special_ad:recognize_special_derivatives",
        summary="Recognize symmetric quadratic forms ``c * x^T A x`` and emit ``2 * c * (A @ x)``.",
        what_it_does=(
            "Detects 3-operand ``einsum('i,ij,j->', x, A, x)`` and 2-step "
            "``einsum('i,i->', x, einsum('ij,j->i', A, x))`` whenever ``A`` "
            "carries declared transpose symmetry ``Symmetry((1, 0), +1)``, "
            "emitting one ``2 * c * (A @ x)`` contraction (or reusing ``A @ x``) "
            "instead of ``A @ x + A^T @ x``."
        ),
        why_it_helps=(
            "Cuts matrix-vector contractions in half for Rayleigh quotients, "
            "harmonic potentials, and quadratic energy functionals, while still "
            "handling joint differentiation with respect to ``A``."
        ),
        safety_and_invariants=(
            "Uses only explicitly declared ``TensorSpec.symmetries``—never "
            "guesses matrix symmetry from shape."
        ),
        example_before="E = einsum('i,ij,j->', x, A_sym, x)   # naive AD emits A@x + A^T@x",
        example_after="bar_x = 2 * (A_sym @ x) * bar_E",
        controls=(
            "Enabled by default in ``linearize`` and ``transpose_program`` "
            "(``recognize_special_derivatives=True``)."
        ),
        related=("ALG001", "OPT006"),
    ),
    OptimizationRule(
        code="SAD011",
        name="affine-zero-second-derivative-short-circuit",
        category="SAD",
        pass_name="analyze_polynomial_degrees",
        semantics="bit-exact",
        default_policy="default",
        backends=("all",),
        source="generative_compiler.tensor.special_ad:analyze_polynomial_degrees",
        summary="Track exact polynomial degrees to short-circuit zero higher-order derivatives of constant and affine subgraphs.",
        what_it_does=(
            "Computes an exact upper bound on every node's polynomial degree "
            "with respect to the differentiated inputs (0 = constant, 1 = affine/"
            "linear, k = polynomial of degree <= k). Outputs of degree 0 "
            "short-circuit immediately to zero; differentiating an affine "
            "program's derivative yields degree 0 and short-circuits the entire "
            "2nd-order derivative graph immediately."
        ),
        why_it_helps=(
            "Eliminates unnecessary zero-tangent DAG construction on constant "
            "branches and linear operators during higher-order AD."
        ),
        safety_and_invariants=(
            "Fail-closed: any non-polynomial primitive returns ``None`` and "
            "falls back to standard differentiation."
        ),
        example_before="deg = analyze_polynomial_degrees(linear_prog, {'x'})  # deg[y] == 1",
        example_after="# 2nd derivative of y w.r.t. x has degree 0 -> immediate zero node",
        controls=(
            "Active automatically in ``linearize`` when "
            "``recognize_special_derivatives=True``; directly callable via "
            "``analyze_polynomial_degrees``."
        ),
        related=("OPT001", "ALG009"),
    ),
    OptimizationRule(
        code="SAD012",
        name="variational-hellmann-feynman-derivative",
        category="SAD",
        pass_name="hellmann_feynman_derivative",
        semantics="algebraic",
        default_policy="opt-in",
        backends=("all",),
        source="generative_compiler.tensor.special_ad:hellmann_feynman_derivative",
        summary="Apply the Hellmann--Feynman / envelope theorem for variationally stationary states.",
        what_it_does=(
            "When an energy functional ``E(theta, c)`` is variationally "
            "stationary in state parameters ``c`` (``dE/dc == 0``, optionally "
            "verified fail-closed via ``detect_variational_stationarity``), "
            "freezes ``c`` and emits the direct partial derivative "
            "``dE/dtheta = partial E / partial theta`` without solving linear "
            "response equations for ``dc*/dtheta``."
        ),
        why_it_helps=(
            "Eliminates expensive coupled-perturbed / implicit response solves "
            "for variational first-order forces and gradients (HF/DFT forces, "
            "variational optimization envelopes)."
        ),
        safety_and_invariants=(
            "Opt-in via ``hellmann_feynman_derivative``; passing ``verify_feeds`` "
            "enforces ``max |dE/dc| <= atol`` fail-closed before emitting."
        ),
        example_before="# Full implicit AD solves (dR/dc) dc/dtheta = -dR/dtheta",
        example_after=(
            "grad_prog = hellmann_feynman_derivative(\n"
            "    prog, energy_output='E', parameter_inputs=('R',),\n"
            "    variational_inputs=('C',), verify_feeds=feeds,\n"
            ")"
        ),
        controls=(
            "Invoked via ``hellmann_feynman_derivative`` and "
            "``detect_variational_stationarity``."
        ),
        related=("SAD010", "SAD011"),
    ),
    OptimizationRule(
        code="SAD013",
        name="normalized-weights-adjoint",
        category="SAD",
        pass_name="recognize_special_derivatives",
        semantics="algebraic",
        default_policy="default",
        backends=("all",),
        source="generative_compiler.tensor.special_ad:recognize_special_derivatives",
        summary="Recognize normalized weights ``p / sum(p)`` and emit ``(bar - sum(w * bar)) / sum(p)``.",
        what_it_does=(
            "Detects partition-of-unity / normalization ratios "
            "``w = divide(p, broadcast(reduce_sum(p, axes)))`` (including "
            "Becke quadrature weights, probability normalizations, and softmax "
            "outputs) and replaces the naive quotient rule (which squares the "
            "denominator ``S^2``) with the primal-reusing forms "
            "``dw = (dp - w * sum(dp)) / S`` and ``bar_p = (bar_w - sum(w * bar_w)) / S``."
        ),
        why_it_helps=(
            "Avoids ``S^2`` overflow/underflow for extreme unnormalized sums "
            "(for example ``S = 1e200`` or ``S = 1e-200``), eliminates redundant "
            "divisions, and recovers the canonical softmax Jacobian when ``p = exp(x)``."
        ),
        safety_and_invariants=(
            "100% branchless, exact under the Euclidean inner product, and "
            "infinitely differentiable."
        ),
        example_before="w = p / sum(p)   # naive AD divides by sum(p)^2 (overflows for large S)",
        example_after="bar_p = (bar_w - sum(w * bar_w)) / sum(p)   # single divide by S, zero S^2",
        controls=(
            "Enabled by default in ``linearize`` and ``transpose_program`` "
            "(``recognize_special_derivatives=True``)."
        ),
        related=("SAD001", "SAD006"),
    ),
)


_CATEGORIES_BY_PREFIX: dict[str, RuleCategory] = {
    category.prefix: category for category in RULE_CATEGORIES
}
_RULES_BY_CODE: dict[str, OptimizationRule] = {
    rule.code: rule for rule in OPTIMIZATION_RULES
}
_RULES_BY_NAME: dict[str, OptimizationRule] = {
    rule.name: rule for rule in OPTIMIZATION_RULES
}


def get_category(prefix: str) -> RuleCategory:
    """Look up one :class:`RuleCategory` by its 3-letter prefix."""
    key = prefix.upper()
    if key not in _CATEGORIES_BY_PREFIX:
        raise KeyError(f"unknown optimization rule category: {prefix!r}")
    return _CATEGORIES_BY_PREFIX[key]


def get_rule(identifier: str) -> OptimizationRule:
    """Look up one :class:`OptimizationRule` by code (``'OPT005'``) or kebab-case name."""
    upper = identifier.upper()
    if upper in _RULES_BY_CODE:
        return _RULES_BY_CODE[upper]
    lower = identifier.lower()
    if lower in _RULES_BY_NAME:
        return _RULES_BY_NAME[lower]
    raise KeyError(f"unknown optimization rule: {identifier!r}")


def rules_by_category(prefix: str | None = None) -> tuple[OptimizationRule, ...]:
    """Return all optimization rules, optionally filtered to one category prefix."""
    if prefix is None:
        return OPTIMIZATION_RULES
    key = prefix.upper()
    if key not in _CATEGORIES_BY_PREFIX:
        raise KeyError(f"unknown optimization rule category: {prefix!r}")
    return tuple(rule for rule in OPTIMIZATION_RULES if rule.category == key)


def rules_for_pass(pass_name: str) -> tuple[OptimizationRule, ...]:
    """Return every optimization rule associated with a compiler pass name."""
    return tuple(rule for rule in OPTIMIZATION_RULES if rule.pass_name == pass_name)


def list_rules(
    *,
    category: str | None = None,
    semantics: SemanticsKind | None = None,
    backend: str | None = None,
    scope: RuleScope | None = None,
) -> tuple[OptimizationRule, ...]:
    """Filter optimization rules by category, semantics, backend, and/or scope."""
    selected = rules_by_category(category)
    if semantics is not None:
        selected = tuple(rule for rule in selected if rule.semantics == semantics)
    if backend is not None:
        selected = tuple(
            rule
            for rule in selected
            if "all" in rule.backends or backend in rule.backends
        )
    if scope is not None:
        selected = tuple(rule for rule in selected if rule.scope == scope)
    return selected


__all__ = [
    "OPTIMIZATION_RULES",
    "RULE_CATEGORIES",
    "DefaultPolicy",
    "OptimizationRule",
    "RuleCategory",
    "RuleScope",
    "SemanticsKind",
    "get_category",
    "get_rule",
    "list_rules",
    "rules_by_category",
    "rules_for_pass",
]
