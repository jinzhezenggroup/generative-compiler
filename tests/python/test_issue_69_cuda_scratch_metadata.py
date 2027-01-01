"""Tests for structured dynamic CUDA scratch, barrier, and chunking metadata (Issue #69).

Verifies that:
- Lowering records scratch reads/writes, producer dependencies, and coalescing
  barriers explicitly on ``DagOp`` rather than inferring them from emitted C++ text.
- Formatting changes (``__half*`` vs ``__half *``), comments (``// fp16_out``),
  and symbol/prefix renames (``fp16_out_``, ``bss_``, ``cusolver_``) never
  alter scheduling, coalescing, chunk selection, or multi-stream hazards.
- FP16 and BF16 scratch reuse and simultaneous read+write scratch ops (Case 3
  dynamic batched GEMM where A reuses scratch and B casts into an upper slice)
  are tracked accurately through both identity and non-identity reorderings.
- Scratch consumers never start a chunk without their producer, producers are
  never split from downstream consumers across chunk boundaries, and unrelated
  ops still reorder freely across non-conflicting ops.
- Real GPU execution compares chunked vs unchunked dynamic CUDA binaries across
  a chunk boundary with a partial tail and CUDA Graph replay under identical
  precision policies (FP32, FP16, BF16).
"""

from __future__ import annotations

import os
import shutil
import typing

import numpy as np
import pytest
from generative_compiler.mlip.array_api_trace import ArrayApiTracer
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    einsum,
    input_tensor,
)
from generative_compiler.tensor import (
    cuda_resident_dynamic_emit as dyn_emit,
)
from generative_compiler.tensor.cuda_dag_schedule import (
    DagOp,
    _default_hazard,
    coalesce_symbolic_dag_ops,
    prepare_coalesce_targets,
    remap_reordered_dag_ops,
    schedule_cuda_dag_lanes,
    select_chunked_segments,
)
from generative_compiler.tensor.native_jit import (
    _find_nvcc,
    compile_and_load,
    compile_dynamic_program,
)


def _sp(name: str, size: int) -> IndexSpace:
    return IndexSpace(name, "matrix", size)


def _build_chunked_scratch_chain_program() -> tuple[
    Program, dict[str, dict[int, str]], tuple[str, ...], dict[str, str]
]:
    """Build a dynamic E-axis program exercising FP16/BF16 scratch reuse, non-identity coalescing, and L2 chunking."""
    tr = ArrayApiTracer()
    x = tr.register_input("x", (19, 64), dtype="float32")
    w1 = tr.register_input("w1", (64, 64), dtype="float32")
    w2 = tr.register_input("w2", (64, 64), dtype="float32")
    w3 = tr.register_input("w3", (64, 64), dtype="float32")
    dst_idx = tr.register_input("dst_idx", (19,), dtype="int64")
    # Independent static/node-axis inputs interleaved in the middle of the E-axis chain
    # so symbolic coalescing performs a genuine non-identity reorder permutation.
    n_feat = tr.register_input("n_feat", (7, 32), dtype="float32")
    w_n = tr.register_input("w_n", (32, 32), dtype="float32")

    # NodeLocal tanh -> GEMM (fused fp16_scratch producer -> consumer)
    # plus consecutive GEMM reuse of the same activation h1_act!
    h0 = tr.tanh(x * 0.5 + 0.1)
    h1 = h0 @ w1
    h1_act = tr.tanh(h1 * 0.75 - 0.05)
    # Interleaved unrelated N-axis op between E-axis steps (returned so it stays live).
    n_mid = tr.tanh(n_feat @ w_n + 0.25)
    h2a = h1_act @ w2
    h2b = h1_act @ w3
    h3 = tr.tanh(h2a + h2b)
    # Two-input NodeLocal `h3` cannot be absorbed into a single-input TileCrossGemm,
    # keeping genuine fp16/bf16 scratch producer -> consumer reuse across `h4a` / `h4b`.
    w4 = tr.register_input("w4", (64, 64), dtype="float32")
    w5 = tr.register_input("w5", (64, 64), dtype="float32")
    h4a = h3 @ w4
    h4b = h3 @ w5
    h4 = tr.tanh(h4a + h4b)
    out_n = tr.scatter_add(tr.zeros((7, 64), dtype="float32"), dst_idx, h4, axis=0)
    dw = tr.matmul(tr.matrix_transpose(h1_act), h4)
    prog = Program({"out_n": out_n.node, "dw": dw.node, "n_mid": n_mid.node})
    return (
        prog,
        {"x": {0: "E"}, "dst_idx": {0: "E"}, "n_feat": {0: "N"}},
        ("N", "E"),
        {"dst_idx": "N"},
    )


def _build_case3_mixed_scratch_program() -> tuple[
    Program, dict[str, dict[int, str]], tuple[str, ...]
]:
    """Build a Case 3 dynamic batched GEMM program where A reuses scratch and B casts into upper slice."""
    e_sp = _sp("e", 19)
    m16 = _sp("m16", 16)
    k16 = _sp("k16", 16)
    n16 = _sp("n16", 16)

    x_a = input_tensor(
        "x_a",
        TensorSpec(
            (Index("e", e_sp), Index("m", m16), Index("k", k16)),
            dtype="float32",
            role="input",
        ),
    )
    b1 = input_tensor(
        "b1",
        TensorSpec(
            (Index("e", e_sp), Index("k", k16), Index("n", n16)),
            dtype="float32",
            role="input",
        ),
    )
    b2 = input_tensor(
        "b2",
        TensorSpec(
            (Index("e", e_sp), Index("k", k16), Index("n", n16)),
            dtype="float32",
            role="input",
        ),
    )
    # Case 3 threshold requires min(M, N, K) >= 16 and M*N*K >= 4096.
    # First Case 3 batched GEMM casts x_a into fp16_scratch[0:] and b1 into upper slice,
    # leaving x_a cached in fp16_scratch[0:]. Second Case 3 batched GEMM reuses x_a
    # from fp16_scratch[0:] while casting FP32 b2 into a16 + a16_aligned!
    c1 = einsum("emk,ekn->emn", x_a, b1)
    c2 = einsum("emk,ekn->emn", x_a, b2)
    prog = Program({"c1": c1, "c2": c2})
    return prog, {"x_a": {0: "E"}, "b1": {0: "E"}, "b2": {0: "E"}}, ("E",)


def _build_chunked_gpu_parity_program() -> tuple[
    Program, dict[str, dict[int, str]], tuple[str, ...], dict[str, str]
]:
    """Build a dynamic CUDA program with L2 chunked segments, FP16/BF16 scratch reuse, and Case 3 mixed read+write."""
    tr = ArrayApiTracer()
    x = tr.register_input("x", (19, 64), dtype="float32")
    w1 = tr.register_input("w1", (64, 64), dtype="float32")
    w2 = tr.register_input("w2", (64, 64), dtype="float32")
    w3 = tr.register_input("w3", (64, 64), dtype="float32")
    a_bat = tr.register_input("a_bat", (19, 16, 16), dtype="float32")
    b1_bat = tr.register_input("b1_bat", (19, 16, 16), dtype="float32")
    b2_bat = tr.register_input("b2_bat", (19, 16, 16), dtype="float32")
    dst_idx = tr.register_input("dst_idx", (19,), dtype="int64")

    # Wide E-axis chain (> 512 B/edge local intermediates) -> triggers L2 chunking
    # under FP32, FP16, and BF16 while exercising:
    # 1) fused NodeLocal->scratch->GEMM (h0 -> h1) and consecutive scratch reuse
    #    (h1_act @ w2, h1_act @ w3), AND
    # 2) Case 3 batched GEMMs where c2 reuses a_act from fp16_scratch[0:] while
    #    casting FP32 b2_bat into a16 + a16_aligned (simultaneous read+write)!
    h0 = tr.tanh(x * 0.5 + 0.1)
    h1 = h0 @ w1
    h1_act = tr.tanh(h1 * 0.6 - 0.05)
    h2a = h1_act @ w2
    h2b = h1_act @ w3
    h2_sum = tr.tanh(h2a + h2b)
    a_act = tr.tanh(a_bat * 0.5 - 0.1)
    c1 = tr.matmul(a_act, b1_bat)
    c2 = tr.matmul(a_act, b2_bat)
    c_red = tr.sum(tr.reshape(c1 + c2, (19, 4, 64)), axis=1)
    h_out = h2_sum + c_red * 0.1
    out_n = tr.scatter_add(tr.zeros((7, 64), dtype="float32"), dst_idx, h_out, axis=0)
    dw = tr.matmul(tr.matrix_transpose(h1_act), h_out)
    prog = Program({"out_n": out_n.node, "dw": dw.node})
    return (
        prog,
        {
            "x": {0: "E"},
            "a_bat": {0: "E"},
            "b1_bat": {0: "E"},
            "b2_bat": {0: "E"},
            "dst_idx": {0: "E"},
        },
        ("N", "E"),
        {"dst_idx": "N"},
    )


def test_formatting_comments_and_symbol_renames_do_not_affect_scheduling() -> None:
    """Scheduling, coalescing, chunk selection, and hazards are completely invariant to C++ text."""
    # Construct a realistic sequence with:
    # 0: scratch producer (E)
    # 1: unrelated static op (None) -> should be hoisted out of E cluster
    # 2: pure scratch consumer (E) reading op 0
    # 3: mixed read+write scratch op (E) reading op 0 and casting B into upper slice
    # 4: E consumer of op 2 & op 3
    ops = [
        DagOp(op_id=0, writes=(10,), reads=(1,), writes_scratch=True),
        DagOp(
            op_id=1,
            writes=(("static_range", 0, 64),),
            reads=(("static_range", 128, 192),),
        ),
        DagOp(
            op_id=2,
            writes=(11,),
            reads=(10,),
            uses_cublas=True,
            reads_scratch=True,
            scratch_producer_op=0,
        ),
        DagOp(
            op_id=3,
            writes=(12,),
            reads=(10, 2),
            uses_cublas=True,
            reads_scratch=True,
            writes_scratch=True,
            scratch_producer_op=0,
        ),
        DagOp(op_id=4, writes=(13,), reads=(11, 12)),
    ]
    syms: list[str | None] = ["E", None, "E", "E", "E"]
    kinds = ["normal", "none", "normal", "normal", "normal"]

    # Represent emitted C++ statements under two wildly different spellings:
    # original vs altered pointer spacing (`__half *`), injected comments (`// fp16_out`,
    # `// cusolver`, `// ctx->csr`, `// bss_`, `// fp16_scratch_offset`), and renamed symbols.
    stmts_orig = [
        "nodelocal_r0<<<g, 256, 0, stream>>>(ctx->dynamic_arena + ctx->fp16_scratch_offset);",
        "static_helper<<<1, 64, 0, stream>>>(ctx->static_arena);",
        "const __half* a16 = reinterpret_cast<const __half*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);",
        "__half* a16 = reinterpret_cast<__half*>(ctx->dynamic_arena + ctx->fp16_scratch_offset); cast_f32_to_f16_vec<<<g,256>>>();",
        "nodelocal_r1<<<g, 256, 0, stream>>>(ctx->dynamic_arena);",
    ]
    stmts_mutated = [
        "renamed_r0<<<g, 256, 0, stream>>>(a); // cusolver bss_ ctx->csr",
        "static_helper<<<1, 64, 0, stream>>>(s); // fp16_scratch_offset fp16_out",
        "const __half * lhs_ptr = reinterpret_cast<const __half *>(buf); // fp16_out cast_f32_to_f16_vec",
        "const __nv_bfloat16 * lhs = buf; /* fp16_out */ my_renamed_cast<<<g,256>>>();",
        "nodelocal_r1<<<g, 256, 0, stream>>>(buf); // d_linalg_err mlp_scratch_offset",
    ]

    def _run_pipeline(
        stmts: list[str],
    ) -> tuple[
        list[int],
        list[DagOp],
        list[tuple[int, int, set[int], int]],
        dict[int, int],
        dict[int, tuple[int, ...]],
        list[str],
    ]:
        coal_syms, coal_kinds = prepare_coalesce_targets(ops, syms, kinds)
        perm = coalesce_symbolic_dag_ops(ops, coal_syms, coal_kinds, target_sym="E")
        re_ops = remap_reordered_dag_ops(ops, perm)
        re_syms = [syms[k] for k in perm]
        re_kinds = [kinds[k] for k in perm]
        re_stmts = [stmts[k] for k in perm]
        first: dict[int, int] = {}
        last: dict[int, int] = {}
        for idx, op in enumerate(re_ops):
            for sl in (*op.reads, *op.writes):
                if isinstance(sl, int):
                    first.setdefault(sl, idx)
                    last[sl] = idx
        dyn_specs = [(0, 256, first.get(sl, 0), last.get(sl, 0)) for sl in range(14)]
        segs = select_chunked_segments(
            re_ops,
            re_syms,
            re_kinds,
            target_sym="E",
            target_sid=0,
            dyn_slot_specs=dyn_specs,
            pinned_full_slots={1, 2, 13},
            slot_op_first=first,
            slot_op_last=last,
            min_seg_bpu=256,
        )
        sched = schedule_cuda_dag_lanes(re_ops, n_lanes=4, min_ops=2)
        return perm, re_ops, segs, sched.lane_of, sched.waits_before, re_stmts

    res_orig = _run_pipeline(stmts_orig)
    res_mut = _run_pipeline(stmts_mutated)
    assert res_orig[:5] == res_mut[:5]
    perm, re_ops, segs, _, _, _ = res_orig
    # Unrelated static op 1 was hoisted out of the E-cluster (non-identity perm).
    assert perm != list(range(len(ops)))
    assert perm == [1, 0, 2, 3, 4]
    # Metadata stayed attached through reordering and scratch_producer_op remapped 0 -> 1.
    assert re_ops[1].writes_scratch is True and re_ops[1].reads_scratch is False
    assert re_ops[2].reads_scratch is True and re_ops[2].writes_scratch is False
    assert re_ops[2].scratch_producer_op == 1
    assert re_ops[3].reads_scratch is True and re_ops[3].writes_scratch is True
    assert re_ops[3].scratch_producer_op == 1
    # All 4 E-ops form one contiguous chunked segment [1, 4].
    assert len(segs) == 1
    assert segs[0][0] == 1 and segs[0][1] == 4


@pytest.mark.parametrize("gemm_precision", ["fp16", "bf16"])
def test_end_to_end_prefix_renames_preserve_fp16_and_bf16_scheduling(
    gemm_precision: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end compilation with adversarial prefixes ('fp16_out_', 'bss_', 'cusolver_') keeps identical non-identity coalescing & chunking."""
    prog, dyn_axes, sym_order, idx_targets = _build_chunked_scratch_chain_program()
    captured_ops: dict[str, list[DagOp]] = {}
    captured_perms: dict[str, list[int]] = {}
    orig_select = dyn_emit.select_chunked_segments
    orig_coalesce = dyn_emit.coalesce_symbolic_dag_ops
    ref_manifest: dict[str, typing.Any] | None = None

    for prefix in ("gqc_", "fp16_out_", "bss_", "cusolver_"):
        seen_ops: list[DagOp] = []
        seen_perm: list[int] = []

        def _spy_coalesce(
            ops: typing.Sequence[DagOp], *args: typing.Any, **kwargs: typing.Any
        ) -> list[int]:
            perm = orig_coalesce(ops, *args, **kwargs)
            seen_perm.clear()
            seen_perm.extend(perm)
            return perm

        def _spy_select(
            ops: typing.Sequence[DagOp], *args: typing.Any, **kwargs: typing.Any
        ) -> list[tuple[int, int, set[int], int]]:
            if not seen_ops:
                seen_ops.extend(ops)
            return orig_select(ops, *args, **kwargs)

        monkeypatch.setattr(dyn_emit, "coalesce_symbolic_dag_ops", _spy_coalesce)
        monkeypatch.setattr(dyn_emit, "select_chunked_segments", _spy_select)
        bundle: typing.Any = compile_dynamic_program(
            prog,
            backend="cuda",
            dynamic_axes=dyn_axes,
            symbol_order=sym_order,
            index_target_symbols=idx_targets,
            gemm_precision=gemm_precision,
            prefix=prefix,
            target="sm_80",
        )
        captured_ops[prefix] = seen_ops
        captured_perms[prefix] = list(seen_perm)
        # Verify genuine non-identity coalescing occurred (so a broken barrier heuristic
        # triggered by 'bss_' or 'cusolver_' would immediately change the permutation!).
        assert seen_perm and seen_perm != list(range(len(seen_perm)))
        assert bundle.manifest["chunked_segments"] >= 1
        assert any(op.writes_scratch for op in seen_ops)
        assert any(
            op.reads_scratch and op.scratch_producer_op is not None for op in seen_ops
        )
        cur_manifest = {
            k: bundle.manifest[k]
            for k in (
                "chunked_segments",
                "chunked_capped_slots",
                "chunk_size",
                "dag_parallel_lanes",
            )
        }
        if ref_manifest is None:
            ref_manifest = cur_manifest
        else:
            assert cur_manifest == ref_manifest
            assert captured_perms[prefix] == captured_perms["gqc_"]
            assert captured_ops[prefix] == captured_ops["gqc_"]


@pytest.mark.parametrize("gemm_precision", ["fp16", "bf16"])
def test_case3_mixed_read_write_scratch_op_metadata_end_to_end(
    gemm_precision: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Case 3 dynamic batched GEMM reusing A from scratch while casting B records BOTH reads_scratch and writes_scratch."""
    prog, dyn_axes, sym_order = _build_case3_mixed_scratch_program()
    seen_ops: list[DagOp] = []
    orig_select = dyn_emit.select_chunked_segments

    def _spy_select(
        ops: typing.Sequence[DagOp], *args: typing.Any, **kwargs: typing.Any
    ) -> list[tuple[int, int, set[int], int]]:
        if not seen_ops:
            seen_ops.extend(ops)
        return orig_select(ops, *args, **kwargs)

    monkeypatch.setattr(dyn_emit, "select_chunked_segments", _spy_select)
    bundle: typing.Any = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        gemm_precision=gemm_precision,
        target="sm_80",
    )
    assert "a16_aligned" in bundle.cuda_source
    # First batched GEMM writes scratch (casts A and B); second batched GEMM BOTH
    # reads A from scratch AND writes B into a16 + a16_aligned!
    mixed_ops = [op for op in seen_ops if op.reads_scratch and op.writes_scratch]
    assert len(mixed_ops) >= 1
    mixed = mixed_ops[0]
    assert mixed.scratch_producer_op is not None
    assert 0 <= mixed.scratch_producer_op < mixed.op_id
    assert seen_ops[mixed.scratch_producer_op].writes_scratch is True


def test_identity_and_non_identity_reorder_preserve_scratch_metadata() -> None:
    """Both identity and non-identity DAG reorderings keep scratch and barrier metadata intact."""
    # Identity case: already contiguous E-chain with producer -> consumer -> mixed op.
    ops_id = [
        DagOp(op_id=0, writes=(10,), reads=(1,), writes_scratch=True),
        DagOp(
            op_id=1,
            writes=(11,),
            reads=(10,),
            reads_scratch=True,
            scratch_producer_op=0,
        ),
        DagOp(
            op_id=2,
            writes=(12,),
            reads=(10, 2),
            reads_scratch=True,
            writes_scratch=True,
            scratch_producer_op=0,
        ),
    ]
    syms_id: list[str | None] = ["E", "E", "E"]
    kinds_id = ["normal", "normal", "normal"]
    cs_id, ck_id = prepare_coalesce_targets(ops_id, syms_id, kinds_id)
    perm_id = coalesce_symbolic_dag_ops(ops_id, cs_id, ck_id, target_sym="E")
    assert perm_id == [0, 1, 2]
    remapped_id = remap_reordered_dag_ops(ops_id, perm_id)
    assert remapped_id == ops_id

    # Non-identity case: unrelated static ops interleaved before and between E scratch ops.
    ops_re = [
        DagOp(op_id=0, writes=(10,), reads=(1,), writes_scratch=True),
        DagOp(
            op_id=1,
            writes=(("static_range", 0, 32),),
            reads=(("static_range", 64, 96),),
        ),
        DagOp(
            op_id=2,
            writes=(11,),
            reads=(10,),
            reads_scratch=True,
            writes_scratch=True,
            scratch_producer_op=0,
        ),
        DagOp(
            op_id=3,
            writes=(("static_range", 128, 160),),
            reads=(("static_range", 0, 32),),
        ),
        DagOp(
            op_id=4,
            writes=(12,),
            reads=(11,),
            reads_scratch=True,
            scratch_producer_op=0,
        ),
    ]
    syms_re: list[str | None] = ["E", None, "E", None, "E"]
    kinds_re = ["normal", "none", "normal", "none", "normal"]
    cs_re, ck_re = prepare_coalesce_targets(ops_re, syms_re, kinds_re)
    perm_re = coalesce_symbolic_dag_ops(ops_re, cs_re, ck_re, target_sym="E")
    assert perm_re != list(range(len(ops_re)))
    # Unrelated static ops 1 and 3 move before the contiguous E-chain [0, 2, 4].
    assert perm_re == [1, 3, 0, 2, 4]
    remapped_re = remap_reordered_dag_ops(ops_re, perm_re)
    # Producer moved from index 0 -> 2; consumers at 3 and 4 must point to 2.
    assert (
        remapped_re[2].writes_scratch is True and remapped_re[2].reads_scratch is False
    )
    assert (
        remapped_re[3].reads_scratch is True and remapped_re[3].writes_scratch is True
    )
    assert remapped_re[3].scratch_producer_op == 2
    assert (
        remapped_re[4].reads_scratch is True and remapped_re[4].writes_scratch is False
    )
    assert remapped_re[4].scratch_producer_op == 2


def test_scratch_consumer_cannot_start_chunk_and_producer_cannot_split_from_consumer() -> (
    None
):
    """Chunk selection rejects producer-less consumers and trims escaping consumers to fixed point."""
    # Case A: Producer is non-chunkable (sym=None); downstream pure consumer and
    # mixed read+write consumer have sym="E". Neither may start a chunk!
    ops_a = [
        DagOp(op_id=0, writes=(10,), reads=(1,), writes_scratch=True),
        DagOp(
            op_id=1,
            writes=(11,),
            reads=(10,),
            reads_scratch=True,
            writes_scratch=True,
            scratch_producer_op=0,
        ),
        DagOp(
            op_id=2,
            writes=(12,),
            reads=(11,),
            reads_scratch=True,
            scratch_producer_op=0,
        ),
        DagOp(op_id=3, writes=(13,), reads=(12,)),
    ]
    syms_a: list[str | None] = [None, "E", "E", "E"]
    kinds_a = ["none", "normal", "normal", "normal"]
    first_a = {1: 0, 10: 0, 11: 1, 12: 2, 13: 3}
    last_a = {1: 0, 10: 1, 11: 2, 12: 3, 13: 3}
    dyn_specs_a = [(0, 512, first_a.get(sl, 0), last_a.get(sl, 0)) for sl in range(14)]
    segs_a = select_chunked_segments(
        ops_a,
        syms_a,
        kinds_a,
        target_sym="E",
        target_sid=0,
        dyn_slot_specs=dyn_specs_a,
        pinned_full_slots={1, 13},
        slot_op_first=first_a,
        slot_op_last=last_a,
        min_seg_bpu=256,
    )
    assert segs_a == []

    # Case B: Producer (op 0) and mixed op (op 1) are sym="E", op 2 is an unrelated
    # non-scratch sym=None op, and op 3 (sym="E") STILL reads op 0's scratch!
    # The fixed-point trim must NOT leave op 0 inside a chunk while op 3 is outside.
    ops_b = [
        DagOp(op_id=0, writes=(10,), reads=(1,), writes_scratch=True),
        DagOp(
            op_id=1,
            writes=(11,),
            reads=(10,),
            reads_scratch=True,
            writes_scratch=True,
            scratch_producer_op=0,
        ),
        DagOp(op_id=2, writes=(("static_range", 0, 32),), reads=()),
        DagOp(
            op_id=3,
            writes=(12,),
            reads=(10,),
            reads_scratch=True,
            scratch_producer_op=0,
        ),
    ]
    syms_b: list[str | None] = ["E", "E", None, "E"]
    kinds_b = ["normal", "normal", "none", "normal"]
    first_b = {1: 0, 10: 0, 11: 1, 12: 3}
    last_b = {1: 0, 10: 3, 11: 1, 12: 3}
    dyn_specs_b = [(0, 512, first_b.get(sl, 0), last_b.get(sl, 0)) for sl in range(13)]
    segs_b = select_chunked_segments(
        ops_b,
        syms_b,
        kinds_b,
        target_sym="E",
        target_sid=0,
        dyn_slot_specs=dyn_specs_b,
        pinned_full_slots={1, 12},
        slot_op_first=first_b,
        slot_op_last=last_b,
        min_seg_bpu=256,
    )
    assert segs_b == []

    # Case C: Prefix [0, 1] is a self-contained scratch pair, followed by op 2
    # (new scratch producer) whose consumer op 3 is non-chunkable (sym=None).
    # Trim must keep [0, 1] chunked while leaving [2, 3] unchunked together!
    ops_c = [
        DagOp(op_id=0, writes=(10,), reads=(1,), writes_scratch=True),
        DagOp(
            op_id=1,
            writes=(11,),
            reads=(10,),
            reads_scratch=True,
            scratch_producer_op=0,
        ),
        DagOp(op_id=2, writes=(12,), reads=(11,), writes_scratch=True),
        DagOp(
            op_id=3,
            writes=(("static_range", 0, 64),),
            reads=(12,),
            reads_scratch=True,
            scratch_producer_op=2,
        ),
    ]
    syms_c: list[str | None] = ["E", "E", "E", None]
    kinds_c = ["normal", "normal", "normal", "none"]
    first_c = {1: 0, 10: 0, 11: 1, 12: 2}
    last_c = {1: 0, 10: 1, 11: 2, 12: 3}
    dyn_specs_c = [(0, 512, first_c.get(sl, 0), last_c.get(sl, 0)) for sl in range(13)]
    segs_c = select_chunked_segments(
        ops_c,
        syms_c,
        kinds_c,
        target_sym="E",
        target_sid=0,
        dyn_slot_specs=dyn_specs_c,
        pinned_full_slots={1},
        slot_op_first=first_c,
        slot_op_last=last_c,
        min_seg_bpu=256,
    )
    assert len(segs_c) == 1
    assert segs_c[0][0] == 0 and segs_c[0][1] == 1


def test_coalescing_barrier_and_multistream_scratch_hazards() -> None:
    """Explicit coalescing_barrier blocks reordering while unrelated ops reorder freely; multi-stream respects scratch hazards."""
    # 1. Explicit coalescing_barrier prevents op 2 from moving before op 1.
    ops_bar = [
        DagOp(op_id=0, writes=(10,), reads=(1,)),
        DagOp(
            op_id=1,
            writes=(("static_range", 0, 32),),
            reads=(),
            coalescing_barrier=True,
        ),
        DagOp(op_id=2, writes=(11,), reads=(2,)),
    ]
    perm_bar = coalesce_symbolic_dag_ops(
        ops_bar, ["E", None, "E"], ["normal", "none", "normal"], target_sym="E"
    )
    assert perm_bar == [0, 1, 2]

    # Without coalescing_barrier, unrelated op 1 hoists before E-cluster [0, 2].
    ops_nobar = [
        DagOp(op_id=0, writes=(10,), reads=(1,)),
        DagOp(op_id=1, writes=(("static_range", 0, 32),), reads=()),
        DagOp(op_id=2, writes=(11,), reads=(2,)),
    ]
    perm_nobar = coalesce_symbolic_dag_ops(
        ops_nobar, ["E", None, "E"], ["normal", "none", "normal"], target_sym="E"
    )
    assert perm_nobar == [1, 0, 2]

    # 2. Multi-stream hazard detection on explicit scratch metadata (even without uses_cublas):
    w_op = DagOp(op_id=0, writes=(10,), reads=(1,), writes_scratch=True)
    r_op1 = DagOp(
        op_id=1, writes=(11,), reads=(2,), reads_scratch=True, scratch_producer_op=0
    )
    r_op2 = DagOp(
        op_id=2, writes=(12,), reads=(3,), reads_scratch=True, scratch_producer_op=0
    )
    rw_op = DagOp(
        op_id=3,
        writes=(13,),
        reads=(4,),
        reads_scratch=True,
        writes_scratch=True,
        scratch_producer_op=0,
    )
    w_op2 = DagOp(op_id=4, writes=(14,), reads=(5,), writes_scratch=True)
    unrel = DagOp(op_id=5, writes=(15,), reads=(6,))

    assert _default_hazard(w_op, r_op1) is True  # RAW
    assert _default_hazard(r_op1, r_op2) is False  # read-read safe
    assert _default_hazard(r_op1, rw_op) is True  # WAR
    assert _default_hazard(w_op, rw_op) is True  # RAW + WAW
    assert _default_hazard(rw_op, w_op2) is True  # WAW + WAR
    assert _default_hazard(w_op, unrel) is False
    assert _default_hazard(rw_op, unrel) is False

    # Verify multi-stream scheduler synchronizes scratch RAW/WAR/WAW while fanning out unrelated ops.
    sched = schedule_cuda_dag_lanes(
        [w_op, unrel, r_op1, r_op2, rw_op, w_op2], n_lanes=4, min_ops=2
    )
    assert sched.has_parallel_lanes is True
    # Every scratch dependency pair on distinct lanes must be ordered by event wait/clock.
    for pred_id, succ_id in ((0, 1), (0, 2), (1, 3), (2, 3), (3, 4)):
        lp, ls = sched.lane_of[pred_id], sched.lane_of[succ_id]
        if lp != ls:
            assert sched.step_clock[succ_id][lp] >= sched.ord_of[pred_id]


def test_prepare_coalesce_targets_transitive_demotion_and_oob_producer_guard() -> None:
    """prepare_coalesce_targets transitively demotes chained scratch consumers and guards invalid producer indices."""
    # Transitive chain:
    #   op 0 (sym=None, writes scratch)
    #   -> op 1 (sym="E", reads+writes scratch, producer=0): demoted to None
    #   -> op 2 (sym="E", reads scratch, producer=1): must ALSO be demoted to None!
    ops_chain = [
        DagOp(op_id=0, writes=(10,), reads=(1,), writes_scratch=True),
        DagOp(
            op_id=1,
            writes=(11,),
            reads=(10,),
            reads_scratch=True,
            writes_scratch=True,
            scratch_producer_op=0,
        ),
        DagOp(
            op_id=2,
            writes=(12,),
            reads=(11,),
            reads_scratch=True,
            scratch_producer_op=1,
        ),
    ]
    coal_syms, coal_kinds = prepare_coalesce_targets(
        ops_chain, [None, "E", "E"], ["none", "normal", "normal"]
    )
    assert coal_syms == [None, None, None]
    assert coal_kinds == ["none", "none", "none"]

    # Negative and forward/out-of-bounds scratch_producer_op indices are rejected cleanly.
    ops_oob = [
        DagOp(op_id=0, writes=(10,), reads=(1,), writes_scratch=True),
        DagOp(
            op_id=1,
            writes=(11,),
            reads=(10,),
            reads_scratch=True,
            scratch_producer_op=-1,
        ),
        DagOp(
            op_id=2,
            writes=(12,),
            reads=(11,),
            reads_scratch=True,
            scratch_producer_op=2,
        ),
        DagOp(
            op_id=3,
            writes=(13,),
            reads=(12,),
            reads_scratch=True,
            scratch_producer_op=99,
        ),
    ]
    oob_syms, oob_kinds = prepare_coalesce_targets(
        ops_oob, ["E", "E", "E", "E"], ["normal", "normal", "normal", "normal"]
    )
    assert oob_syms == ["E", None, None, None]
    assert oob_kinds == ["normal", "none", "none", "none"]


def _detect_cuda_target_and_cc() -> tuple[str, tuple[int, int]] | None:
    """Detect the active CUDA GPU architecture and (major, minor) compute capability."""
    cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cuda_vis is not None and cuda_vis.strip() in ("", "-1", "NoDevFiles"):
        return None
    has_gpu_alloc = os.environ.get("GENERATIVEQC_TENSOR_CUDA_TEST") == "1" or any(
        bool(os.environ.get(var, "").strip())
        for var in ("SLURM_JOB_GPUS", "SLURM_STEP_GPUS", "GPU_DEVICE_ORDINAL")
    )
    if not has_gpu_alloc:
        return None
    if _find_nvcc() is None or shutil.which("nvidia-smi") is None:
        return None
    import subprocess

    cmd = ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]
    if cuda_vis:
        first_dev = cuda_vis.split(",")[0].strip()
        if first_dev:
            cmd.extend(["-i", first_dev])
    try:
        out = subprocess.check_output(cmd, text=True, timeout=5).strip()
        if not out:
            return None
        parts = out.splitlines()[0].strip().split(".")
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            return None
        major, minor = int(parts[0]), int(parts[1])
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError):
        return None
    return f"sm_{major}{minor}", (major, minor)


@pytest.mark.gpu
@pytest.mark.parametrize("gemm_precision", ["fp32", "fp16", "bf16"])
def test_gpu_chunked_vs_unchunked_scratch_boundary_tail_and_cuda_graph_replay(
    gemm_precision: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: typing.Any,
) -> None:
    """Real GPU parity: chunked vs unchunked dynamic CUDA across chunk boundary, partial tail, and CUDA Graph replay."""
    detected = _detect_cuda_target_and_cc()
    if detected is None:
        pytest.skip("CUDA GPU or nvcc unavailable")
    assert detected is not None
    cuda_target, cc = detected
    if gemm_precision == "bf16" and cc < (8, 0):
        pytest.skip(f"BF16 requires compute capability >= 8.0, found {cc[0]}.{cc[1]}")
    if gemm_precision == "fp16" and cc < (7, 0):
        pytest.skip(f"FP16 Tensor Core path requires >= 7.0, found {cc[0]}.{cc[1]}")

    prog, dyn_axes, sym_order, idx_targets = _build_chunked_gpu_parity_program()
    rng = np.random.default_rng(42)
    weights = {
        "w1": (rng.normal(size=(64, 64)) * 0.12).astype(np.float32),
        "w2": (rng.normal(size=(64, 64)) * 0.12).astype(np.float32),
        "w3": (rng.normal(size=(64, 64)) * 0.12).astype(np.float32),
    }

    # 1. Compile chunked dynamic CUDA binary (normal path).
    chunked = compile_and_load(
        prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        weight_feeds=weights,
        index_target_symbols=idx_targets,
        gemm_precision=gemm_precision,
        target=cuda_target,
        prefix=f"chk_{gemm_precision}_",
        cache_dir=tmp_path / "chunked",
    )
    try:
        assert chunked.manifest["chunked_segments"] >= 1
        chunk_size = int(chunked.manifest["chunk_size"])
        assert chunk_size > 0

        # 2. Compile unchunked reference under the EXACT SAME precision policy by
        # disabling chunk selection while keeping every kernel & scratch pass identical.
        monkeypatch.setattr(dyn_emit, "select_chunked_segments", lambda *a, **k: [])
        unchunked = compile_and_load(
            prog,
            backend="cuda",
            dynamic_axes=dyn_axes,
            symbol_order=sym_order,
            weight_feeds=weights,
            index_target_symbols=idx_targets,
            gemm_precision=gemm_precision,
            target=cuda_target,
            prefix=f"unchk_{gemm_precision}_",
            cache_dir=tmp_path / "unchunked",
        )
        try:
            assert unchunked.manifest["chunked_segments"] == 0

            # Cross a chunk boundary with a non-aligned partial tail!
            n_nodes = 17
            n_edges = chunk_size + 173
            atol = 1e-3 if gemm_precision == "fp32" else 2e-2
            rtol = 1e-3 if gemm_precision == "fp32" else 2e-2

            # Execute TWICE at the same dynamic shape to exercise BOTH CUDA Graph
            # capture (iteration 0) AND CUDA Graph replay (iteration 1) on distinct inputs!
            for replay_iter in range(2):
                x_in = (
                    rng.normal(size=(n_edges, 64)) * 0.25 + 0.05 * replay_iter
                ).astype(np.float32)
                a_in = (
                    rng.normal(size=(n_edges, 16, 16)) * 0.2 + 0.03 * replay_iter
                ).astype(np.float32)
                b1_in = (rng.normal(size=(n_edges, 16, 16)) * 0.15).astype(np.float32)
                b2_in = (rng.normal(size=(n_edges, 16, 16)) * 0.15).astype(np.float32)
                dst_in = rng.integers(0, n_nodes, size=(n_edges,), dtype=np.int64)
                feeds = {
                    "x": x_in,
                    "a_bat": a_in,
                    "b1_bat": b1_in,
                    "b2_bat": b2_in,
                    "dst_idx": dst_in,
                }
                syms = {"N": n_nodes, "E": n_edges}

                out_chk = chunked.run(feeds, sym_extents=syms)
                out_unchk = unchunked.run(feeds, sym_extents=syms)

                for out_name in ("out_n", "dw"):
                    np.testing.assert_allclose(
                        out_chk[out_name],
                        out_unchk[out_name],
                        rtol=rtol,
                        atol=atol,
                        err_msg=(
                            f"{gemm_precision} chunked vs unchunked mismatch on "
                            f"{out_name} (replay_iter={replay_iter}, E={n_edges}, "
                            f"chunk_size={chunk_size})"
                        ),
                    )

                # Cross-check against NumPy FP32 reference so neither GPU path is silently wrong
                # (scale BF16/FP16 tolerance by reduction magnitude since dw sums over >chunk_size edges).
                h0_np = np.tanh(x_in * 0.5 + 0.1)
                h1_np = h0_np @ weights["w1"]
                h1_act_np = np.tanh(h1_np * 0.6 - 0.05)
                h2_sum_np = np.tanh(
                    h1_act_np @ weights["w2"] + h1_act_np @ weights["w3"]
                )
                a_act_np = np.tanh(a_in * 0.5 - 0.1)
                c_sum_np = np.matmul(a_act_np, b1_in) + np.matmul(a_act_np, b2_in)
                c_red_np = c_sum_np.reshape(n_edges, 4, 64).sum(axis=1)
                h_out_np = h2_sum_np + c_red_np * 0.1
                out_n_np = np.zeros((n_nodes, 64), dtype=np.float32)
                np.add.at(out_n_np, dst_in, h_out_np)
                dw_np = h1_act_np.T @ h_out_np

                for out_name, ref_arr in (("out_n", out_n_np), ("dw", dw_np)):
                    if gemm_precision == "fp32":
                        np.testing.assert_allclose(
                            out_chk[out_name], ref_arr, rtol=2e-3, atol=2e-3
                        )
                    else:
                        scale = max(1.0, float(np.max(np.abs(ref_arr))))
                        rel_err = float(
                            np.max(np.abs(out_chk[out_name] - ref_arr)) / scale
                        )
                        assert rel_err < (0.015 if gemm_precision == "bf16" else 0.005)
        finally:
            unchunked.close()
    finally:
        chunked.close()


def test_mixed_normal_and_accum_writes_chunk_scheduling() -> None:
    """Ops writing both normal E-axis outputs and N-axis accum_writes stay chunked with normal consumers."""
    # Op 0 writes normal E-slot 10 AND N-axis accum slot 11.
    # Op 1 reads normal E-slot 10 and writes normal E-slot 12 -> MUST stay in same E chunk!
    # Op 2 reads accum N-slot 11 -> MUST split out after the E chunk completes!
    ops = [
        DagOp(op_id=0, writes=(10, 11), reads=(1,), accum_writes=(11,)),
        DagOp(op_id=1, writes=(12,), reads=(10,)),
        DagOp(op_id=2, writes=(13,), reads=(11, 12)),
    ]
    syms: list[str | None] = ["E", "E", "E"]
    kinds = ["accum", "normal", "normal"]
    coal_syms, coal_kinds = prepare_coalesce_targets(ops, syms, kinds)
    perm = coalesce_symbolic_dag_ops(ops, coal_syms, coal_kinds, target_sym="E")
    re_ops = remap_reordered_dag_ops(ops, perm)
    assert re_ops[0].accum_writes == (11,)
    first = {1: 0, 10: 0, 11: 0, 12: 1, 13: 2}
    last = {1: 2, 10: 1, 11: 2, 12: 2, 13: 2}
    # Slot 10 is E-axis (sid=0) and segment-local to [0, 1]; slot 11 is N-axis (sid=1).
    dyn_specs = [
        (0, 64, 0, 2)
        if sl not in (10, 11)
        else ((0, 512, 0, 1) if sl == 10 else (1, 512, 0, 2))
        for sl in range(14)
    ]
    segs = select_chunked_segments(
        re_ops,
        [syms[k] for k in perm],
        [kinds[k] for k in perm],
        target_sym="E",
        target_sid=0,
        dyn_slot_specs=dyn_specs,
        pinned_full_slots={1, 13},
        slot_op_first=first,
        slot_op_last=last,
        min_seg_bpu=256,
    )
    assert len(segs) == 1
    assert segs[0][0] == 0 and segs[0][1] == 1
    assert 10 in segs[0][2]


def test_nodelocal_scatter_epilogue_and_1step_fusion_codegen() -> None:
    """Verify NodeLocal->ScatterAdd fusion absorbs both multi-step and 1-step wide scatter producers."""
    from generative_compiler.tensor.native_jit import compile_dynamic_program

    tr = ArrayApiTracer()
    x = tr.register_input("x", (19, 4, 32), dtype="float32")
    s = tr.register_input("s", (19, 4, 1), dtype="float32")
    y = tr.register_input("y", (19, 4, 32), dtype="float32")
    dst_idx = tr.register_input("dst_idx", (19,), dtype="int64")
    src_idx = tr.register_input("src_idx", (19,), dtype="int64")

    # 1. Multi-step NodeLocal chain feeding dual-index scatter_add (dst + src).
    h = tr.tanh(x * 0.5 + 0.1) * s
    out_dst = tr.scatter_add(tr.zeros((7, 4, 32), dtype="float32"), dst_idx, h, axis=0)
    out_src = tr.scatter_add(tr.zeros((7, 4, 32), dtype="float32"), src_idx, h, axis=0)
    # 2. Standalone 1-step wide (128-wide) pointwise producer feeding scatter_add.
    m1 = y * s
    out_1s = tr.scatter_add(tr.zeros((7, 4, 32), dtype="float32"), dst_idx, m1, axis=0)

    prog = Program(
        {"out_dst": out_dst.node, "out_src": out_src.node, "out_1s": out_1s.node}
    )
    res = compile_dynamic_program(
        prog,
        dynamic_axes={
            "x": {0: "E"},
            "s": {0: "E"},
            "y": {0: "E"},
            "dst_idx": {0: "E"},
            "src_idx": {0: "E"},
        },
        backend="cuda",
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N", "src_idx": "N"},
        gemm_precision="bf16",
        target="sm_120",
    )
    cu = res.cuda_source
    # Both the multi-step wide dual-map region (sm_sc_red preserved only on the
    # sorted primary map, direct atomicAdd on the unsorted secondary map) and
    # the 1-step single-map scatter sink (receiver-centric CSR) fuse without
    # standalone rscatter.
    assert "sm_sc_red[kNodesPerBlk][33]" in cu
    assert "sm_sc_single_0" in cu
    assert "sm_sc_single_1" not in cu
    assert "sm_sc_d_1" not in cu
    assert "template <bool kExactCsr, int kTileE, int kWarpsPerBlk>" in cu
    assert "_rscatter(" not in cu


def test_dag_block_minimal_active_lane_sync_codegen() -> None:
    """Verify multi-stream DAG emission only syncs active aux lanes and prunes redundant events."""
    from generative_compiler.tensor.native_jit import compile_dynamic_program

    tr = ArrayApiTracer()
    # Build a chunkable E-axis graph with 2 independent branches (lanes 0 & 1)
    # so lanes 2 & 3 remain completely unused, plus a serial join on lane 0.
    x = tr.register_input("x", (19, 64), dtype="float32")
    y = tr.register_input("y", (19, 64), dtype="float32")
    w1 = tr.asarray(np.ones((64, 64), dtype=np.float32) * 0.05)
    w2 = tr.asarray(np.ones((64, 64), dtype=np.float32) * 0.05)
    w3 = tr.asarray(np.ones((64, 64), dtype=np.float32) * 0.05)
    dst_idx = tr.register_input("dst_idx", (19,), dtype="int64")

    # Wide chain forcing L2-chunked E segment with 2 parallel sub-branches.
    a0 = tr.matmul(x, w1)
    a1 = tr.tanh(a0 * 0.5 + 0.1)
    a2 = tr.matmul(a1, w2)
    b0 = tr.tanh(y * 0.3 - 0.2)
    b1 = tr.sin(b0) + b0 * 0.5
    s_a = tr.scatter_add(tr.zeros((7, 64), dtype="float32"), dst_idx, a2, axis=0)
    s_b = tr.scatter_add(tr.zeros((7, 64), dtype="float32"), dst_idx, b1, axis=0)
    out = tr.matmul(s_a + s_b, w3)

    prog = Program({"out": out.node})
    res = compile_dynamic_program(
        prog,
        dynamic_axes={"x": {0: "E"}, "y": {0: "E"}, "dst_idx": {0: "E"}},
        backend="cuda",
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
        gemm_precision="fp32",
        target="sm_120",
    )
    cu = res.cuda_source
    # Hardcoded 4-lane sync loops must never be emitted.
    assert "for (int _s = 1; _s < 4; ++_s)" not in cu
    # If multi-stream DAG scheduling activated, unused lanes must not be synced.
    if "cudaStream_t lanes[4]" in cu:
        for unused_lane in (2, 3):
            if (
                f"lanes[{unused_lane}]>>>" not in cu
                and f"lanes[{unused_lane}]);" not in cu
            ):
                assert f"cudaStreamWaitEvent(lanes[{unused_lane}]," not in cu
                assert (
                    f"cudaEventRecord(ctx->dag_events[{unused_lane}], lanes[{unused_lane}])"
                    not in cu
                )


def test_nodelocal_full_reduce_reg_promotion_and_inplace_reg_reuse() -> None:
    """Verify full-inner reduce consumer promotion (with sibling gather) and in-place reg-array reuse."""
    from generative_compiler.tensor.native_jit import compile_dynamic_program

    tr = ArrayApiTracer()
    x = tr.register_input("x", (19, 4, 32), dtype="float32")
    node_g = tr.register_input("node_g", (7, 4, 32), dtype="float32")
    dst_idx = tr.register_input("dst_idx", (19,), dtype="int64")
    w = tr.asarray(np.ones((4, 1), dtype=np.float32))

    # Multi-row (4, 32) intermediate chain -> in-place reg-array reuse (h0 -> h2) ->
    # unrolled full-inner reduction against gathered node_g (with sibling take op).
    h0 = tr.tanh(x * 0.5 + 0.1)
    h1 = h0 * w + h0
    h2 = tr.tanh(h1) + h1 * 0.25
    g_e = tr.take(node_g, dst_idx, axis=0)
    dot_e = tr.sum(h2 * g_e, axis=(1, 2))
    prog = Program({"dot_e": dot_e.node, "h2_out": (h2 * 0.5).node})
    res = compile_dynamic_program(
        prog,
        dynamic_axes={"x": {0: "E"}, "node_g": {0: "N"}, "dst_idx": {0: "E"}},
        backend="cuda",
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
        gemm_precision="fp32",
        target="sm_120",
    )
    cu = res.cuda_source
    # h0 -> h2 share ONE 4-float register array in-place and reduce with 0 SMEM!
    assert "sm_all[" not in cu
    assert (
        "for (int _rr = 0; _rr < 4; ++_rr)" in cu
        or "for (unsigned int _rr = 0u; _rr < 4u; ++_rr)" in cu
    )
    assert cu.count("[4] = {};") == 1
