"""Phase 2 Systematic Coverage Suite: Codegen, Planner, Materialization, and 0%-Covered Modules.

Targets high-value compiler infrastructure previously at 0%–39% coverage:
- ``tensor/host_affine.py`` (``emit_affine_host`` with all scheduling policies and validation guards)
- ``tensor/indexed_cuda_reduction.py`` (``plan_indexed_reduction``, ``emit_indexed_reduction_cuda``)
- ``tensor/materialization.py`` (``materialization_footprint``, ``plan_materializations``)
- ``tensor/cuda_reduction.py`` & ``tensor/cuda_emit.py`` (cooperative/streamed reduction fusion & shared kernels)
- ``tensor/cuda_tune.py`` (statistical endpoint gate, screening plans, compile calibration, shortlist)
- ``tensor/cuda_compiler_identity.py`` (dependency facts, overrides, file digest)
- ``tensor/native_dynamic_common.py`` (symbolic dims, precision schedule validation, GEMM descriptors)
- ``common/evidence.py`` (provenance records, block error, finite difference, artifact attachment)
- ``tensor/ir.py`` (fail-closed validation error contracts)
"""

from __future__ import annotations

import json
import shutil
import typing
from pathlib import Path

import numpy as np
import pytest
from framework import make_generic_input
from generative_compiler.array_api import namespace as xp
from generative_compiler.common import evidence
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    broadcast,
    cast,
    compare,
    constant,
    divide,
    einsum,
    gather,
    indexed_gather,
    input_tensor,
    logical_and,
    multiply,
    power,
    reduce_sum,
    reshape,
    runtime_indexed_select,
    scatter_add,
    segment_sum,
    slice_tensor,
    transpose,
    where,
)
from generative_compiler.tensor.affine_passes import AFFINE_BASELINE_POLICY
from generative_compiler.tensor.cuda_emit import emit_cuda
from generative_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generative_compiler.tensor.cuda_reduction import (
    cooperative_reduction_eligible,
    cooperative_reduction_provider,
    cooperative_reduction_shared_bytes,
    executable_streamed_reduction_groups,
    reduction_extent,
    streamed_reduction_fusion_groups,
)
from generative_compiler.tensor.cuda_tune import (
    _compile_cost_calibration,
    _paired_seconds,
    _parity,
    _screening_plan,
    _screening_speedup,
    _timing_evidence,
    candidate_schedules,
    endpoint_gate,
)
from generative_compiler.tensor.host_affine import emit_affine_host
from generative_compiler.tensor.indexed_cuda_reduction import (
    IndexedReductionSchedule,
    emit_indexed_reduction_cuda,
    plan_indexed_reduction,
)
from generative_compiler.tensor.ir import concat
from generative_compiler.tensor.materialization import (
    materialization_footprint,
    plan_materializations,
)
from generative_compiler.tensor.native_dynamic_common import (
    dim_expr,
    emit_contraction_query,
    emit_work_query,
    flat_coords,
    flat_index,
    fraction_literal,
    label_dims,
    packed_batched_matrix_gemm,
    packed_direct_gemm,
    packed_matrix_gemm,
    prepare_production,
    runtime_bound,
    scaled_bilinear_cpp,
    size_expr,
    validate_dynamic_precision_schedule,
)


@pytest.mark.cross_backend
def test_host_affine_emit_policies_and_error_guards() -> None:
    """Exercise tensor/host_affine.py across CSE, fusion, arena reuse, inplace_add,
    ordered_binary_contractions, transpose, broadcast, reduce, and validation errors.
    """
    sp_m = IndexSpace("m", "matrix", 4)
    sp_k = IndexSpace("k", "matrix", 5)
    sp_n = IndexSpace("n", "matrix", 3)
    i_m, i_k, i_n = Index("m", sp_m), Index("k", sp_k), Index("n", sp_n)

    a = input_tensor("a", TensorSpec((i_m, i_k), dtype="float64", role="input"))
    b = input_tensor("b", TensorSpec((i_k, i_n), dtype="float64", role="input"))
    c = input_tensor("c", TensorSpec((i_m, i_n), dtype="float64", role="input"))
    v = input_tensor("v", TensorSpec((i_n,), dtype="float64", role="input"))

    prod_mn = einsum("mk,kn->mn", a, b)
    vb = broadcast(v, (i_m, i_n), (1,))
    u = add(prod_mn, c, vb, coefficients=(1, 1, -1))
    # Duplicate subexpression to exercise CSE + elementwise fusion + inplace_add
    u2 = add(multiply(u, u), u, coefficients=(1, 2))
    tr_u = transpose(u2, (1, 0))
    row_s = reduce_sum(u2, (1,))
    tot = reduce_sum(row_s, (0,))
    prog = Program({"out_t": tr_u, "row_s": row_s, "tot": tot})

    extents = {"m": "M", "k": "K", "n": "N"}
    src_base = emit_affine_host(
        {"kernel_base": prog},
        namespace="gc_host_test",
        extents=extents,
        schedule=AFFINE_BASELINE_POLICY,
    )
    assert "namespace gc_host_test" in src_base
    assert "kernel_base" in src_base

    src_opt = emit_affine_host(
        {"kernel_opt": prog},
        namespace="gc_host_opt",
        extents=extents,
        ordered_binary_contractions=True,
        cse=True,
        fuse_elementwise=True,
        reuse_intermediate_storage=True,
        cross_size_arena_reuse=True,
        inplace_add=True,
    )
    assert "namespace gc_host_opt" in src_opt
    assert "kernel_opt" in src_opt

    # Validation error contracts
    with pytest.raises(TypeError, match="ordered_binary_contractions"):
        emit_affine_host(
            {"k": prog},
            namespace="ns",
            extents=extents,
            ordered_binary_contractions=typing.cast("typing.Any", 1),
        )
    with pytest.raises(TypeError, match="AffineSchedulePolicy"):
        emit_affine_host(
            {"k": prog},
            namespace="ns",
            extents=extents,
            schedule=typing.cast("typing.Any", "bad"),
        )
    with pytest.raises(ValueError, match="nonempty identifier"):
        emit_affine_host({}, namespace="ns", extents=extents)
    with pytest.raises(ValueError, match="nonempty identifier"):
        emit_affine_host({"1bad": prog}, namespace="ns", extents=extents)


@pytest.mark.cross_backend
def test_indexed_cuda_reduction_plan_and_emit() -> None:
    """Exercise tensor/indexed_cuda_reduction.py planning, payload/identity, CUDA codegen, and guards."""
    sp_o = IndexSpace("o", "matrix", 4)
    sp_r = IndexSpace("r", "matrix", 8)
    io, ir = Index("o", sp_o), Index("r", sp_r)

    a = input_tensor("a", TensorSpec((io, ir), dtype="float64", role="input"))
    b = input_tensor("b", TensorSpec((io, ir), dtype="float64", role="input"))
    lin = add(a, b, coefficients=(2, -1))
    vec_red1 = reduce_sum(lin, (1,))
    vec_red2 = reduce_sum(b, (1,))
    vec_out = add(vec_red1, vec_red2, coefficients=(1, 1))
    sc_out = reduce_sum(lin, (0, 1))

    # Aliased output verifies deduplication of roots
    prog = Program({"vec": vec_out, "vec_alias": vec_out, "scalar": sc_out})
    sched = IndexedReductionSchedule(
        threads=128, maximum_partials=64, scalar_tile_elements=1024
    )
    plan = plan_indexed_reduction(prog, sched)
    payload = plan.to_payload()
    assert payload["schema"] == "generativeqc.indexed-cuda-reduction.v1"
    assert len(plan.identity) == 64
    assert len(plan.roots) == 2

    kernels, arena_code, digest = emit_indexed_reduction_cuda(
        plan,
        "test_ir_",
        dimension=lambda idx: f"dim_{idx.space.name}",
        parameters=("int dim_o", "int dim_r"),
        input_bindings={"a": "state->a", "b": "state->b"},
        state_type="TestState",
        output_type="TestOut",
    )
    assert "__global__" in kernels
    assert "test_ir_" in arena_code
    assert len(digest) == 64

    # Schedule & plan validation errors
    with pytest.raises(ValueError, match="CUDA warps"):
        IndexedReductionSchedule(threads=48)
    with pytest.raises(ValueError, match="positive bounded integer"):
        IndexedReductionSchedule(maximum_partials=0)
    a32 = input_tensor("a32", TensorSpec((io, ir), dtype="float32", role="input"))
    with pytest.raises(ValueError, match="FP64"):
        plan_indexed_reduction(Program({"y": reduce_sum(a32, (1,))}))
    with pytest.raises(ValueError, match="pointwise linear"):
        plan_indexed_reduction(Program({"y": reduce_sum(multiply(a, b), (1,))}))
    with pytest.raises(ValueError, match="single reduction root"):
        s1 = reduce_sum(a, (0, 1))
        s2 = reduce_sum(b, (0, 1))
        plan_indexed_reduction(Program({"s": add(s1, s2)}))


@pytest.mark.cross_backend
def test_materialization_footprint_and_plan_materializations() -> None:
    """Exercise tensor/materialization.py footprint pricing, reassociation, and rule guards."""
    sp_i = IndexSpace("i", "orbital", 4)
    sp_j = IndexSpace("j", "orbital", 4)
    sp_k = IndexSpace("k", "orbital", 4)
    sp_p = IndexSpace("p", "auxiliary", 6)
    ii, ij, ik, ip = (
        Index("i", sp_i),
        Index("j", sp_j),
        Index("k", sp_k),
        Index("p", sp_p),
    )

    b1 = input_tensor("b1", TensorSpec((ip, ii, ij), dtype="float64", role="input"))
    b2 = input_tensor("b2", TensorSpec((ip, ik, ij), dtype="float64", role="input"))
    v = input_tensor("v", TensorSpec((ii, ik), dtype="float64", role="input"))

    # Large 4-index intermediate contracted down to 2-index output -> prime materialization candidate
    eri = einsum("pij,pkj->ik", b1, b2)
    eri_sum = add(eri, v, coefficients=(1, 1))
    out = einsum("ik,pkj->pij", eri_sum, b2)
    prog = Program({"out": out})

    fp = materialization_footprint(
        prog, evaluation_extents={"orbital": 20, "auxiliary": 60}
    )
    assert fp.to_payload()["materialized_bytes"] > 0
    assert fp.to_payload()["peak_live_bytes"] > 0

    plan_no_reassoc = plan_materializations(
        prog,
        allow_reassociation=False,
        evaluation_extents={"orbital": 20, "auxiliary": 60},
    )
    assert "decisions" in plan_no_reassoc.to_payload()

    plan_reassoc = plan_materializations(
        prog,
        allow_reassociation=True,
        max_intermediate_axes={"orbital": 2},
        evaluation_extents={"orbital": 20, "auxiliary": 60},
    )
    assert (
        plan_reassoc.to_payload()["after"]["materialized_bytes"]
        <= plan_reassoc.to_payload()["before"]["materialized_bytes"]
    )

    # Validation errors
    with pytest.raises(TypeError, match="TensorIR Program"):
        plan_materializations(typing.cast("typing.Any", "not_a_prog"))
    with pytest.raises(TypeError, match="Boolean"):
        plan_materializations(prog, allow_reassociation=typing.cast("typing.Any", 1))
    with pytest.raises(ValueError, match="max_operands"):
        plan_materializations(prog, max_operands=2)
    with pytest.raises(ValueError, match="materialization rule"):
        plan_materializations(prog, available_rules=("bogus_rule",))


@pytest.mark.cross_backend
def test_cuda_reduction_fusion_and_shared_streamed_codegen() -> None:
    """Exercise tensor/cuda_reduction.py and streamed/cooperative paths in tensor/cuda_emit.py."""
    x = make_generic_input("x", (6, 64), dtype="float64", differentiable=True)
    y = make_generic_input("y", (6, 64), dtype="float64", differentiable=True)
    # Shared virtual producer feeding two independent sibling cooperative reductions
    shared = xp.tanh(x + y)
    r1 = xp.sum(shared * x, axis=1)
    r2 = xp.sum(shared * y, axis=1)
    prog = Program({"r1": r1.node, "r2": r2.node})

    sched = TensorSchedule(
        threads=128,
        fuse=True,
        stream_reductions=True,
        streamed_gemm_reduction=True,
    )
    plan = plan_cuda(prog, cuda_target_info("sm_80"), schedule=sched)
    red_steps = [i for i, st in enumerate(plan.steps) if st.node.op == "reduce"]
    assert len(red_steps) == 2
    for idx in red_steps:
        assert reduction_extent(plan.steps[idx].node) == 64
        assert cooperative_reduction_eligible(plan, idx) is True
        assert cooperative_reduction_provider(plan, idx) == "generated"
        assert cooperative_reduction_shared_bytes(plan, idx) > 0

    groups = streamed_reduction_fusion_groups(plan)
    assert len(groups) >= 1
    assert groups[0].to_payload()["reduction_extent"] == 64
    exec_groups = executable_streamed_reduction_groups(plan)
    assert isinstance(exec_groups, tuple)

    cuda_src = emit_cuda(plan)
    assert "__global__" in cuda_src and 'extern "C"' in cuda_src


@pytest.mark.cross_backend
def test_cuda_tune_statistics_screening_and_calibration() -> None:
    """Exercise pure-Python statistical gates, screening planner, and helpers in tensor/cuda_tune.py."""
    base = [1.00, 1.02, 0.99, 1.01, 1.00, 1.03]
    fast = [0.70, 0.71, 0.69, 0.72, 0.70, 0.71]
    slow = [1.05, 1.04, 1.06, 1.03, 1.05, 1.04]

    g_pass = endpoint_gate(base, fast, minimum_speedup=1.05)
    assert g_pass["passed"] is True and float(str(g_pass["median_speedup"])) > 1.3
    g_fail = endpoint_gate(base, slow, minimum_speedup=1.02)
    assert g_fail["passed"] is False

    with pytest.raises(ValueError, match="5..30"):
        endpoint_gate([1.0, 1.0], [0.8, 0.8])
    with pytest.raises(ValueError, match="positive and finite"):
        endpoint_gate([1.0, -1.0, 1.0, 1.0, 1.0], [0.8] * 5)
    with pytest.raises(ValueError, match="minimum speedup"):
        endpoint_gate(base, fast, minimum_speedup=0.5)

    scheds = candidate_schedules(maximum=8)
    assert 1 <= len(scheds) <= 8

    cal = _compile_cost_calibration(
        {"generated_source_bytes": 4096},
        {"compile_seconds": 0.8, "generated_source_bytes": 4096},
        1.0,
    )
    assert cal["compiler_seconds_per_source_kib"] == pytest.approx(0.2)

    class _Policy:
        fixture_indices = (0,)
        repeats = 5
        maximum_finalists = 2

    sp_dis = _screening_plan(None, 6, 4, 6)
    assert sp_dis["active"] is False
    sp_act = _screening_plan(_Policy(), 6, 4, 6)
    assert sp_act["active"] is True

    pairs = [{"selection": "baseline", "seconds": s} for s in base] + [
        {"selection": "candidate", "seconds": s} for s in fast
    ]
    assert _screening_speedup(pairs) > 1.3
    left, right = _paired_seconds(pairs)
    assert left.size == 6 and right.size == 6
    te = _timing_evidence([{"selection": "baseline", "seconds": float("nan")}])
    assert te[0]["seconds"] is None and "invalid_seconds" in te[0]

    err = _parity({"y": np.array([1.0, 2.0])}, {"y": np.array([1.0, 2.0 + 1e-13])})
    assert err < 1e-11
    with pytest.raises(ValueError, match="numerical gate failed"):
        _parity({"y": np.array([1.0, 2.0])}, {"y": np.array([1.0, 3.0])})


@pytest.mark.cross_backend
def test_cuda_compiler_identity_helpers_and_evidence_lifecycle(tmp_path: Path) -> None:
    """Exercise cuda_compiler_identity.py helpers and common/evidence.py full lifecycle."""
    from generative_compiler.tensor import cuda_compiler_identity as cci

    sample = tmp_path / "sample.txt"
    sample.write_text("hello-compiler", encoding="utf-8")
    digest, nbytes = cci._file_digest(sample, 1024)
    assert len(digest) == 64 and nbytes == len("hello-compiler")

    env_map, host_path, inc_roots = cci._overrides()
    assert (
        isinstance(env_map, dict)
        and isinstance(host_path, Path)
        and isinstance(inc_roots, tuple)
    )

    # Probe real nvcc if available on this host
    nvcc_bin = shutil.which("nvcc")
    if nvcc_bin is not None:
        from generative_compiler.common.cuda_adapter import CudaCompilerAdapter

        facts = cci.compiler_dependency_facts(
            CudaCompilerAdapter(Path(nvcc_bin), cuda_target_info("sm_80")),
            ("-std=c++17",),
        )
        assert "toolchain" in facts and "compiler_executables" in facts

    # common/evidence.py lifecycle
    ok_out = evidence.outcome("pass")
    assert ok_out["status"] == "pass"
    with pytest.raises(ValueError, match="reason"):
        evidence.outcome("fail")
    with pytest.raises(ValueError, match="status"):
        evidence.validate_outcome({"status": "unknown", "reason": "x"})

    be = evidence.block_error([1.0, 2.0], [1.0, 2.0 + 1e-8], atol=1e-6, rtol=1e-6)
    assert be["passed"] is True
    with pytest.raises(ValueError, match="nonempty"):
        evidence.block_error([], [], atol=1e-6, rtol=0.0)

    fd = evidence.finite_difference(
        lambda xyz, _s: float(np.sum(xyz * xyz)),
        np.array([1.0, -2.0]),
        np.array([2.0, -4.0]),
        settings={"method": "quadratic"},
    )
    assert all(row["error"]["passed"] for row in fd["samples"])

    rec = evidence.new_evidence(
        tier="cpu",
        subject="toy-kernel",
        inputs_hash=evidence.canonical_hash({"x": 1}),
    )
    rec["stages"]["numerical"] = evidence.outcome("pass")
    evidence.validate_evidence(rec)
    art_file = tmp_path / "artifact.json"
    art_file.write_text('{"schema_version": 1}', encoding="utf-8")
    evidence.attach_artifact(rec, kind="report", path=art_file)
    out_json = tmp_path / "evidence.json"
    evidence.write_evidence(out_json, rec)
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["subject"] == "toy-kernel" and len(loaded["attachments"]) == 1


@pytest.mark.cross_backend
def test_native_dynamic_common_helpers() -> None:
    """Exercise tensor/native_dynamic_common.py symbolic helpers, GEMM descriptors, and schedule checks."""
    sp_o = IndexSpace("o", "occupied", 3)
    sp_v = IndexSpace("v", "virtual", 5)
    sp_q = IndexSpace("q", "batch", 2)
    io, iv, iv2, iq = (
        Index("i", sp_o),
        Index("a", sp_v),
        Index("b", sp_v),
        Index("q", sp_q),
    )
    a = input_tensor("a", TensorSpec((io, iv), dtype="float64", role="input"))
    b = input_tensor("b", TensorSpec((iv, iv2), dtype="float64", role="input"))
    c = einsum("ia,ab->ib", a, b)
    prog = Program({"c": c})

    prep = prepare_production(prog, "cpu")
    assert prep.outputs["c"].op == "einsum"
    assert dim_expr(io) == "o" and dim_expr(iv) == "v" and dim_expr(iq) == "q"
    assert size_expr(a.spec) and fraction_literal((3, 2)) == "(3.0/2.0)"
    assert label_dims(c) == {0: "o", 1: "v", 2: "v"}
    assert flat_index((0, 1), a.spec) == "(l0*v+l1)"
    assert flat_coords(["i", "a"], a.spec) == "(i*v+a)"
    assert runtime_bound(0) == "0"
    assert "scaled_bilinear" in scaled_bilinear_cpp()

    g_desc = packed_direct_gemm(c)
    assert g_desc is not None and len(g_desc.dimensions) == 3
    assert packed_matrix_gemm(c) is not None
    assert packed_batched_matrix_gemm(c) is None

    q_src = emit_contraction_query(prep, "q_fn")
    assert "q_fn" in q_src
    w_src = emit_work_query(prep, "w_fn", dimensions=("o", "v"))
    assert "w_fn" in w_src

    prec_sched = validate_dynamic_precision_schedule(prog)
    assert prec_sched is not None


@pytest.mark.cross_backend
def test_tensor_ir_validation_error_matrix() -> None:
    """Systematically exercise fail-closed validation branches in tensor/ir.py."""
    sp4 = IndexSpace("n4", "matrix", 4)
    sp3 = IndexSpace("n3", "matrix", 3)
    i4, j4, i3 = Index("i4", sp4), Index("j4", sp4), Index("i3", sp3)

    x64 = input_tensor("x64", TensorSpec((i4,), dtype="float64", role="input"))
    x32 = input_tensor("x32", TensorSpec((i4,), dtype="float32", role="input"))
    b_in = input_tensor("b_in", TensorSpec((i4,), dtype="bool", role="input"))
    idx_in = input_tensor("idx_in", TensorSpec((i4,), dtype="int64", role="input"))
    m4 = input_tensor("m4", TensorSpec((i4, j4), dtype="float64", role="input"))
    v3 = input_tensor("v3", TensorSpec((i3,), dtype="float64", role="input"))

    # int64 rejected from floating arithmetic & casts
    with pytest.raises(ValueError, match="int64"):
        add(idx_in, idx_in)
    with pytest.raises(ValueError, match="int64"):
        cast(idx_in, "float64")
    # bool rejected from floating arithmetic & reductions
    with pytest.raises(ValueError, match="bool"):
        add(b_in, b_in)
    with pytest.raises(ValueError, match="bool"):
        reduce_sum(b_in, (0,))
    # dtype mismatch
    with pytest.raises(ValueError, match="agree"):
        add(x64, x32)
    # domain mismatch
    with pytest.raises(ValueError, match="identical index domains"):
        add(x64, v3)
    # reshape element count mismatch
    with pytest.raises(ValueError, match="preserve element count"):
        reshape(x64, (i3,))
    # slice out of bounds
    with pytest.raises(ValueError, match="outside its input axis"):
        slice_tensor(x64, ((0, 5),))
    # gather / indexed_gather / scatter_add / segment_sum out of bounds
    with pytest.raises(ValueError, match="outside its input axis"):
        gather(x64, 0, (4,))
    with pytest.raises(ValueError, match="outside its source axis"):
        indexed_gather(x64, 0, (0, 5, 1, 2), i4)
    with pytest.raises(ValueError, match="outside its target axis"):
        scatter_add(x64, 0, (0, 1, 3, 2), i3)
    with pytest.raises(ValueError, match="monotone"):
        segment_sum(x64, 0, (0, 3, 2, 4), i3)
    # where non-bool condition / mismatched branches
    with pytest.raises(ValueError, match="bool"):
        where(x64, x64, x64)
    # logical ops require bool
    with pytest.raises(ValueError, match="bool"):
        logical_and(x64, x64)
    # compare requires real floating operands
    with pytest.raises(ValueError, match="floating"):
        compare("equal", idx_in, idx_in)
    # concat requires generic arrays when joining along a non-generic axis
    with pytest.raises(ValueError, match="generic"):
        concat((x64, x64), axis=0, index=i4)
    # runtime_indexed_select requires floating source
    with pytest.raises(ValueError, match="floating"):
        runtime_indexed_select(idx_in, ((0, idx_in),), i4)
    # power / divide / transpose / constant sanity
    with pytest.raises(ValueError, match="invalid or repeated axes"):
        transpose(m4, (0, 0))
    assert divide(x64, x64).op == "divide"
    assert power(x64, 2).op == "power"
    assert constant(1, TensorSpec(dtype="float64", role="constant")).op == "constant"
