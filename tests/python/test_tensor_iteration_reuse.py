"""Dependency proofs and numerical replay before CPU/CUDA lowering."""

from dataclasses import replace as replace_spec
from typing import Any, Literal, cast

import numpy as np
import pytest
from generative_compiler.common.liveness import EffectKind
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    execute,
    input_tensor,
    multiply,
    prepare_for_backend,
)
from generative_compiler.tensor.ir import Node
from generative_compiler.tensor.iteration_reuse import (
    IterationReusePlan,
    analyze_iteration_reuse,
)
from generative_compiler.tensor.scf import fock_composition_program


def graph() -> tuple[Program, Node, Node]:
    spec = TensorSpec((Index("i", IndexSpace("points", "batch", 3)),), role="input")
    g, b, p, d = (
        input_tensor(n, spec) for n in ("geometry", "basis", "parameters", "density")
    )
    ao = multiply(g, b)
    immutable = add(ao, p)
    return Program({"result": multiply(immutable, d)}), ao, immutable


def split(program: Program, plan: IterationReusePlan) -> tuple[Program, Program]:
    # Test adapter uses existing interpreter algebra, not another numerical implementation.
    names = {n: f"retained_{i}" for i, n in enumerate(plan.invariant_nodes)}
    prepare = Program({names[n]: n for n in plan.invariant_nodes})
    replace = {}
    for n in program.live_nodes:
        replace[n] = (
            input_tensor(names[n], replace_spec(n.spec, role="input"))
            if n in names
            else Node(n.op, tuple(replace[s] for s in n.inputs), n.spec, n.attributes)
        )
    return prepare, Program({k: replace[n] for k, n in program.outputs.items()})


def test_transitive_dependencies_and_dynamic_density() -> None:
    program, ao, immutable = graph()
    plan = analyze_iteration_reuse(
        program, invariant_inputs=("geometry", "basis", "parameters")
    )
    assert plan.invariant_nodes == (ao, immutable)
    assert plan.dynamic_nodes == (program.outputs["result"],)
    assert dict(plan.input_dependencies)[immutable] == (
        "basis",
        "geometry",
        "parameters",
    )
    assert plan.retained_bytes == 48
    prepare, replay = split(program, plan)
    feeds = {n: np.arange(1.0, 4.0) for n in plan.invariant_inputs}
    saved = execute(prepare, feeds).outputs
    for density in (np.array([1.0, 2.0, 3.0]), np.array([-1.0, 0.5, 4.0])):
        expected = execute(program, {**feeds, "density": density}).outputs["result"]
        actual = execute(replay, {**feeds, **saved, "density": density}).outputs[
            "result"
        ]
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("changed", ["geometry", "basis", "parameters"])
def test_changed_invariants_need_fresh_epoch(changed: str) -> None:
    program, _, _ = graph()
    plan = analyze_iteration_reuse(
        program, invariant_inputs=("geometry", "basis", "parameters")
    )
    prepare, replay = split(program, plan)
    feeds = {
        n: np.arange(1.0, 4.0) for n in ("geometry", "basis", "parameters", "density")
    }
    old = execute(prepare, feeds).outputs
    feeds[changed] = feeds[changed] + 2
    fresh = execute(prepare, feeds).outputs
    reference = execute(program, feeds).outputs["result"]
    np.testing.assert_array_equal(
        execute(replay, {**feeds, **fresh}).outputs["result"], reference
    )
    # Same-shaped data and same plan identity are NOT numeric validity proofs.
    assert not np.array_equal(
        execute(replay, {**feeds, **old}).outputs["result"], reference
    )


@pytest.mark.parametrize("effect", [EffectKind.OPAQUE, EffectKind.EFFECTFUL])
def test_effectful_ancestry_is_not_reusable(effect: EffectKind) -> None:
    program, ao, immutable = graph()
    plan = analyze_iteration_reuse(
        program,
        invariant_inputs=("geometry", "basis", "parameters"),
        effects={"multiply": effect},
    )
    assert not plan.invariant_nodes
    assert ao in plan.dynamic_nodes and immutable in plan.dynamic_nodes
    assert (
        plan.identity
        != analyze_iteration_reuse(
            program, invariant_inputs=("geometry", "basis", "parameters")
        ).identity
    )


def test_strict_input_contract_and_deterministic_identity() -> None:
    program, _, _ = graph()
    assert not analyze_iteration_reuse(program, invariant_inputs=()).invariant_nodes
    for names in (("missing",), ("basis", "basis"), ("",)):
        with pytest.raises(ValueError):
            analyze_iteration_reuse(program, invariant_inputs=names)
    with pytest.raises(TypeError):
        analyze_iteration_reuse(program, invariant_inputs="basis")
    with pytest.raises(TypeError):
        analyze_iteration_reuse(
            program, invariant_inputs=(), effects=cast("Any", {"add": "pure"})
        )
    a = analyze_iteration_reuse(program, invariant_inputs=("basis", "geometry"))
    b = analyze_iteration_reuse(program, invariant_inputs=("geometry", "basis"))
    assert a.identity == b.identity
    assert (
        a.identity
        != analyze_iteration_reuse(program, invariant_inputs=("basis",)).identity
    )


@pytest.mark.parametrize("reference", ["restricted", "unrestricted"])
def test_real_hf_ks_keeps_density_dependent_j_k_xc_dynamic(
    reference: Literal["restricted", "unrestricted"],
) -> None:
    program = fock_composition_program(
        1, 2, reference=reference, exact_exchange="1/4", include_local_potential=True
    )
    plan = analyze_iteration_reuse(program, invariant_inputs=("hcore",))
    assert len(plan.invariant_nodes) == 1
    assert plan.invariant_nodes[0].op == "broadcast"
    assert dict(plan.input_dependencies)[plan.invariant_nodes[0]] == ("hcore",)
    assert program.outputs["fock"] in plan.dynamic_nodes


def test_cpu_cuda_share_schedule_before_emission() -> None:
    program, _, _ = graph()
    plans = [
        analyze_iteration_reuse(
            prepare_for_backend(program, backend, preserve_reduction_order=True),
            invariant_inputs=("geometry", "basis", "parameters"),
        )
        for backend in ("cpu", "cuda")
    ]
    assert plans[0].identity == plans[1].identity
    assert plans[0].retained_bytes == plans[1].retained_bytes
