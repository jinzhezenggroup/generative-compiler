"""Phase 2 Deep CUDA Emitters, Bilinear-Scatter Fusion, Host Affine & Runtime AOT Suite.

Exercises high-value uncovered codegen paths across:
- ``tensor/cuda_dynamic_bilinear_scatter.py`` (forward + backward region match, kernel & call emission)
- ``tensor/cuda_emit.py`` (``_general_transpose_kernel``, ``_cooperative_hoisted_parts``, ``_shared_streamed_kernel``)
- ``tensor/runtime_aot_cpu.py`` & ``tensor/runtime_aot_cuda.py`` (split shards, stage splitting, all ops)
- ``tensor/host_affine.py`` (``_emit_host_reduction_nest``)
"""

from __future__ import annotations

import typing
from fractions import Fraction

import pytest
from framework import build_bilinear_spline_scatter_program
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    broadcast,
    einsum,
    grouped_einsum,
    indexed_gather,
    input_tensor,
    multiply,
    reduce_sum,
    reshape,
    runtime_segment_broadcast,
    runtime_segment_sum,
    scaled_bilinear,
    scatter_add,
    slice_tensor,
    transpose,
)
from generative_compiler.tensor.cuda_dynamic_bilinear_scatter import (
    match_bilinear_spline_scatter_regions,
)
from generative_compiler.tensor.cuda_emit import emit_cuda
from generative_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generative_compiler.tensor.dynamic_compile import (
    DEFAULT_DYNAMIC_SCHEDULE,
    compile_dynamic_program,
)
from generative_compiler.tensor.dynamic_symbolic import propagate_symbolic_shapes
from generative_compiler.tensor.host_affine import emit_affine_host
from generative_compiler.tensor.ir import concat
from generative_compiler.tensor.runtime_aot_cpu import (
    emit_runtime_aot_cpu,
    emit_runtime_aot_cpu_split,
)
from generative_compiler.tensor.runtime_aot_cuda import (
    emit_runtime_aot_cuda,
    emit_runtime_aot_cuda_split,
)
from generative_compiler.tensor.runtime_aot_plan import (
    RuntimeAotFunction,
    RuntimeAotSpecialization,
    RuntimeShapeSpec,
)

# ---------------------------------------------------------------------------
# 1. cuda_dynamic_bilinear_scatter.py (Recipe A: FP32 + dynamic H_table;
#    Recipe B: FP64 + static H_table + broadcast_m / transposed dAcc)
# ---------------------------------------------------------------------------


@pytest.mark.cross_backend
def test_cuda_dynamic_bilinear_scatter_match_and_emit_fp32_and_fp64() -> None:
    """Trigger standalone bilinear-spline-scatter matcher and CUDA kernel/call emission."""
    # Recipe A: FP32 + dynamic H_table + gather/scatter_add l_map + n_c=64 (n_warps=2)
    prog_a, dyn_a, idx_a = build_bilinear_spline_scatter_program(
        dtype="float32",
        n_atoms=5,
        n_edges=11,
        n_l=2,
        n_m=4,
        n_c=64,
        l_map=(0, 1, 1, 1),
        dynamic_h=True,
        dacc_layout="contiguous",
    )
    plan_a = plan_cuda(
        prog_a, cuda_target_info("sm_80"), schedule=DEFAULT_DYNAMIC_SCHEDULE
    )
    sym_a, _ = propagate_symbolic_shapes(
        plan_a, dynamic_axes=dyn_a, symbol_order=("N", "E"), index_target_symbols=idx_a
    )
    matches_a = match_bilinear_spline_scatter_regions(plan_a, sym_a)
    assert len(matches_a) == 1
    assert matches_a[0].h_table_is_dynamic is True
    assert matches_a[0].dh_table_step is not None
    assert matches_a[0].db_step is not None

    bundle_a: typing.Any = compile_dynamic_program(
        prog_a,
        backend="cuda",
        dynamic_axes=dyn_a,
        symbol_order=("N", "E"),
        index_target_symbols=idx_a,
        target="sm_80",
        enable_csr_edge_fusion=True,
    )
    assert "bss_0_fwd_" in bundle_a.cuda_source and "bss_0_bwd_" in bundle_a.cuda_source

    # Recipe B: FP64 + static H_table + n_l=1 broadcast + n_c=16 (n_warps=1) + transposed/broadcast_m dAcc
    for layout in ("transposed", "broadcast_m"):
        prog_b, dyn_b, idx_b = build_bilinear_spline_scatter_program(
            dtype="float64",
            n_atoms=5,
            n_edges=9,
            n_l=1,
            n_m=4,
            n_c=16,
            l_map=None,
            dynamic_h=False,
            dacc_layout=layout,
        )
        plan_b = plan_cuda(
            prog_b, cuda_target_info("sm_80"), schedule=DEFAULT_DYNAMIC_SCHEDULE
        )
        sym_b, _ = propagate_symbolic_shapes(
            plan_b,
            dynamic_axes=dyn_b,
            symbol_order=("N", "E"),
            index_target_symbols=idx_b,
        )
        matches_b = match_bilinear_spline_scatter_regions(plan_b, sym_b)
        assert len(matches_b) == 1
        assert matches_b[0].h_table_is_dynamic is False
        assert matches_b[0].dacc_layout == layout

        bundle_b: typing.Any = compile_dynamic_program(
            prog_b,
            backend="cuda",
            dynamic_axes=dyn_b,
            symbol_order=("N", "E"),
            index_target_symbols=idx_b,
            target="sm_80",
            enable_csr_edge_fusion=True,
        )
        assert (
            "bss_0_fwd_" in bundle_b.cuda_source
            and "bss_0_bwd_" in bundle_b.cuda_source
        )


# ---------------------------------------------------------------------------
# 2. cuda_emit.py deep paths: general transpose (16/32), cooperative hoisted
#    einsum/multi-kept reduce, and _shared_streamed_kernel
# ---------------------------------------------------------------------------


@pytest.mark.cross_backend
def test_cuda_emit_general_transpose_cooperative_einsum_and_shared_streamed() -> None:
    """Exercise _general_transpose_kernel, _cooperative_hoisted_parts, and _shared_streamed_kernel."""
    target = cuda_target_info("sm_80")

    # A. General transpose kernels: tile=16, tile=32, and rank-4 multi-other-axes
    sp16 = IndexSpace("s16", "matrix", 16)
    sp32 = IndexSpace("s32", "matrix", 32)
    sp4 = IndexSpace("s4", "matrix", 4)
    sp2 = IndexSpace("s2", "matrix", 2)
    sp3 = IndexSpace("s3", "matrix", 3)

    t16 = input_tensor(
        "t16",
        TensorSpec(
            (Index("a", sp16), Index("b", sp4), Index("c", sp16)),
            dtype="float64",
            role="input",
        ),
    )
    t32 = input_tensor(
        "t32",
        TensorSpec(
            (Index("a", sp32), Index("b", sp4), Index("c", sp32)),
            dtype="float64",
            role="input",
        ),
    )
    t4d = input_tensor(
        "t4d",
        TensorSpec(
            (Index("a", sp2), Index("b", sp3), Index("c", sp16), Index("d", sp16)),
            dtype="float32",
            role="input",
        ),
    )
    prog_tr = Program(
        {
            "y16": transpose(t16, (2, 1, 0)),
            "y32": transpose(t32, (2, 1, 0)),
            "y4d": transpose(t4d, (1, 3, 0, 2)),
        }
    )
    src_tr = emit_cuda(plan_cuda(prog_tr, target, schedule=TensorSchedule(views=False)))
    assert "tile_buf[16][17]" in src_tr and "tile_buf[32][33]" in src_tr
    assert src_tr.count("__global__ void") == 3

    # B. Cooperative hoisted parts: multi-kept-axis reduce + streamed virtual-producer einsum (2, 1, 0 output labels)
    sp6 = IndexSpace("s6", "matrix", 6)
    xr = input_tensor(
        "xr",
        TensorSpec(
            (Index("a", sp4), Index("b", sp6), Index("r", sp32)),
            dtype="float64",
            role="input",
        ),
    )
    a2 = input_tensor(
        "a2",
        TensorSpec((Index("i", sp4), Index("k", sp32)), dtype="float64", role="input"),
    )
    b2 = input_tensor(
        "b2",
        TensorSpec((Index("k", sp32), Index("j", sp6)), dtype="float64", role="input"),
    )
    bk = input_tensor(
        "bk", TensorSpec((Index("k", sp32),), dtype="float64", role="input")
    )
    v_a = add(a2, a2, coefficients=(1, 1))
    prog_coop = Program(
        {
            "red2": reduce_sum(xr, (2,)),
            "e2": einsum("ik,kj->ij", v_a, b2, coefficient=Fraction(1, 2)),
            "e1": einsum("ik,k->i", v_a, bk),
            "e0": einsum("ik,ik->", v_a, a2),
        }
    )
    sched_coop = TensorSchedule(
        threads=128, fuse=True, stream_reductions=True, streamed_gemm_reduction=True
    )
    src_coop = emit_cuda(plan_cuda(prog_coop, target, schedule=sched_coop))
    assert "oz_1" in src_coop and "src_base" in src_coop

    # C. _shared_streamed_kernel: 2 sibling reductions sharing a 2D virtual producer
    x = input_tensor(
        "x",
        TensorSpec((Index("o", sp4), Index("r", sp32)), dtype="float64", role="input"),
    )
    y = input_tensor(
        "y",
        TensorSpec((Index("o", sp4), Index("r", sp32)), dtype="float64", role="input"),
    )
    wa = input_tensor(
        "wa",
        TensorSpec((Index("o", sp4), Index("r", sp32)), dtype="float64", role="input"),
    )
    wb = input_tensor(
        "wb",
        TensorSpec((Index("o", sp4), Index("r", sp32)), dtype="float64", role="input"),
    )
    shared = multiply(x, y)
    r1 = reduce_sum(multiply(shared, wa), (1,))
    r2 = reduce_sum(multiply(shared, wb), (1,))
    prog_sh = Program({"r1": r1, "r2": r2})
    sched_sh = TensorSchedule(
        threads=128,
        stream_reductions=True,
        shared_streamed_reductions=True,
        reduction_unroll=2,
    )
    plan_sh = plan_cuda(prog_sh, target, schedule=sched_sh)
    assert len(plan_sh.executable_reduction_groups) >= 1
    src_sh = emit_cuda(plan_sh)
    assert "shared_kernel_" in src_sh


# ---------------------------------------------------------------------------
# 3. runtime_aot_cpu.py & runtime_aot_cuda.py (split shards, stage split, ops)
# ---------------------------------------------------------------------------


@pytest.mark.cross_backend
def test_runtime_aot_cpu_and_cuda_split_and_uncovered_ops() -> None:
    """Exercise runtime_aot_cpu/cuda ops, split emitters, stage splitting, and error guards."""
    sp_m = IndexSpace("_array_extent_4", "matrix", 4)
    sp_n = IndexSpace("_array_extent_4", "matrix", 4)
    sp_k = IndexSpace("_array_extent_4", "matrix", 4)
    sp_k2 = IndexSpace("_array_extent_8", "matrix", 8)
    sp_sub = IndexSpace("S", "matrix", 2)
    sp_e = IndexSpace("E", "matrix", 6)
    sp_g = IndexSpace("G", "matrix", 2)
    sp_off = IndexSpace("O", "matrix", 3)

    im, in_, ik = Index("m", sp_m), Index("n", sp_n), Index("k", sp_k)
    ik2 = Index("k2", sp_k2)
    isub = Index("s", sp_sub)
    ie, ig, ioff = Index("e", sp_e), Index("g", sp_g), Index("o", sp_off)

    dim_map = {
        "_array_extent_4": "m",
        "_array_extent_8": "m2",
        "S": "s",
        "E": "e",
        "G": "g",
        "O": "gp1",
    }
    shape_spec = RuntimeShapeSpec(
        dimensions=("m", "n", "k", "s", "e", "g"),
        dimension_for_index=lambda idx: dim_map[idx.space.name],
        derived=(("m2", "m + m"), ("gp1", "g + 1")),
        offset_for_slice=lambda idx, start, _stop: f"{start}",
    )

    a = input_tensor("a", TensorSpec((im, ik), dtype="float64", role="input"))
    b = input_tensor("b", TensorSpec((ik, in_), dtype="float64", role="input"))
    c = input_tensor("c", TensorSpec((in_, im), dtype="float64", role="input"))
    d = input_tensor("d", TensorSpec((im, ik), dtype="float64", role="input"))
    e_in = input_tensor("e_in", TensorSpec((im, ik), dtype="float64", role="input"))
    f_in = input_tensor("f_in", TensorSpec((im, ik), dtype="float64", role="input"))
    offs = input_tensor("offs", TensorSpec((ioff,), dtype="int64", role="input"))
    seg_x = input_tensor("seg_x", TensorSpec((ie, ik), dtype="float64", role="input"))
    seg_y = input_tensor("seg_y", TensorSpec((im, ie), dtype="float64", role="input"))
    glhs = input_tensor("glhs", TensorSpec((ie, im, ik), dtype="float64", role="input"))
    grhs = input_tensor(
        "grhs", TensorSpec((ie, ik, in_), dtype="float64", role="input")
    )
    gvec = input_tensor("gvec", TensorSpec((ie, ik), dtype="float64", role="input"))

    sb = scaled_bilinear(a, d, d, e_in, f_in, a)
    ig_slab = indexed_gather(a, 0, (1, 2), isub)
    ig_last = indexed_gather(a, 1, (0, 1), isub)
    cat_ab = concat((a, d), axis=1, index=ik2)
    e_sc_flat = einsum("mk,mk->", a, d)
    e_sc_tr = einsum("mk,km->", a, b)
    e_3in = einsum("mk,kn,nm->m", a, b, c)
    rs_inner = runtime_segment_sum(seg_x, offs, 0, ig)
    rs_last = runtime_segment_sum(seg_y, offs, 1, ig)
    rb_seg = runtime_segment_broadcast(rs_inner, offs, 0, ie)
    ge_gemm = grouped_einsum("mk,kn->mn", glhs, grhs, offs, ig)
    ge_tr = grouped_einsum("km,nk->mn", glhs, grhs, offs, ig)
    ge_non = grouped_einsum("k,k->", gvec, gvec, offs, ig)
    tr_id = transpose(a, (0, 1))
    bc_id = broadcast(a, (im, ik), (0, 1))
    bc_mid = broadcast(a, (im, in_, ik), (0, 2))

    prog_ops = Program(
        {
            "sb": sb,
            "ig_slab": ig_slab,
            "ig_last": ig_last,
            "cat_ab": cat_ab,
            "e_sc_flat": e_sc_flat,
            "e_sc_tr": e_sc_tr,
            "e_3in": e_3in,
            "rs_inner": rs_inner,
            "rs_last": rs_last,
            "rb_seg": rb_seg,
            "ge_gemm": ge_gemm,
            "ge_tr": ge_tr,
            "ge_non": ge_non,
            "tr_id": tr_id,
            "bc_id": bc_id,
            "bc_mid": bc_mid,
        }
    )
    prog_small = Program({"out": add(a, d)})

    fn_ops = RuntimeAotFunction("ops_fn", prog_ops)
    fn_spec = RuntimeAotFunction(
        "spec_fn",
        prog_small,
        specializations=(RuntimeAotSpecialization("small_m", "m <= 4", prog_small),),
    )

    cpu_src = emit_runtime_aot_cpu(
        (fn_ops,), shape_spec, namespace="aot_cpu", fuse_elementwise=False
    )
    assert "namespace aot_cpu" in cpu_src
    cuda_src = emit_runtime_aot_cuda(
        (fn_ops,), shape_spec, namespace="aot_cuda", fuse_elementwise=False
    )
    assert "namespace aot_cuda" in cuda_src

    cpu_hdr, cpu_shards = emit_runtime_aot_cpu_split(
        (fn_ops, fn_spec),
        shape_spec,
        namespace="aot_cpu_sp",
        header_include="aot_cpu_sp.hpp",
        shard_count=2,
        fuse_elementwise=False,
    )
    assert "aot_cpu_sp" in cpu_hdr and len(cpu_shards) == 2

    # >600-node CUDA function triggers Stage0/Stage1 function splitting + scaled_bilinear in both halves
    cur = scaled_bilinear(a, d, d, e_in, f_in, a)
    for _ in range(305):
        cur = add(cur, a)
    cur = multiply(cur, scaled_bilinear(a, d, d, e_in, f_in, a))
    for _ in range(305):
        cur = add(cur, d)
    prog_big = Program({"big": cur, "big_view": reshape(cur, (im, ik))})
    cu_hdr, cu_shards = emit_runtime_aot_cuda_split(
        (RuntimeAotFunction("big_fn", prog_big),),
        shape_spec,
        namespace="aot_cu_big",
        header_include="aot_cu_big.cuh",
        shard_count=2,
        fuse_elementwise=False,
    )
    assert "aot_cu_big" in cu_hdr and len(cu_shards) == 2
    assert all("_run_big_fn_stage0_cuda" in s for s in cu_shards)
    assert sum("run_big_fn_cuda" in s for s in cu_shards) == 1

    cu_hdr2, cu_shards2 = emit_runtime_aot_cuda_split(
        (fn_ops, fn_spec),
        shape_spec,
        namespace="aot_cu_sp",
        header_include="aot_cu_sp.cuh",
        shard_count=2,
        fuse_elementwise=False,
    )
    assert "aot_cu_sp" in cu_hdr2 and len(cu_shards2) == 2

    # Error guards: empty functions, invalid shard_count, non-contiguous gather/scatter, missing offset_for_slice
    with pytest.raises(ValueError, match="RuntimeAotFunction"):
        emit_runtime_aot_cpu_split(
            (), shape_spec, namespace="x", header_include="x.hpp", shard_count=1
        )
    with pytest.raises(ValueError, match="RuntimeAotFunction"):
        emit_runtime_aot_cuda_split(
            (), shape_spec, namespace="x", header_include="x.cuh", shard_count=1
        )
    with pytest.raises(ValueError, match="shard"):
        emit_runtime_aot_cuda_split(
            (fn_spec,), shape_spec, namespace="x", header_include="x.cuh", shard_count=0
        )
    no_off_spec = RuntimeShapeSpec(
        dimensions=("m", "s"),
        dimension_for_index=lambda idx: dim_map[idx.space.name],
    )
    with pytest.raises(ValueError, match="contiguous"):
        emit_runtime_aot_cpu(
            (
                RuntimeAotFunction(
                    "f", Program({"y": indexed_gather(a, 0, (0, 2), isub)})
                ),
            ),
            shape_spec,
            namespace="x",
        )
    with pytest.raises(ValueError, match="offset"):
        emit_runtime_aot_cpu(
            (
                RuntimeAotFunction(
                    "f", Program({"y": slice_tensor(a, ((1, 3), (0, 4)))})
                ),
            ),
            no_off_spec,
            namespace="x",
        )
    with pytest.raises(ValueError, match="contiguous"):
        emit_runtime_aot_cuda(
            (
                RuntimeAotFunction(
                    "f", Program({"y": scatter_add(ig_slab, 0, (0, 2), im)})
                ),
            ),
            shape_spec,
            namespace="x",
        )


# ---------------------------------------------------------------------------
# 4. host_affine.py _emit_host_reduction_nest
# ---------------------------------------------------------------------------


@pytest.mark.cross_backend
def test_host_affine_reduction_nest_interior_3op_einsum_and_trace() -> None:
    """Exercise host_affine._emit_host_reduction_nest across interior reduce, 3-op einsum, and trace."""
    sp_a = IndexSpace("A", "matrix", 3)
    sp_b = IndexSpace("B", "matrix", 4)
    sp_p = IndexSpace("P", "matrix", 5)
    sp_q = IndexSpace("Q", "matrix", 5)
    ia, ib, ip, iq = (
        Index("a", sp_a),
        Index("b", sp_b),
        Index("p", sp_p),
        Index("q", sp_q),
    )

    x3 = input_tensor("x3", TensorSpec((ia, ip, ib), dtype="float64", role="input"))
    u = input_tensor("u", TensorSpec((ia, ib), dtype="float64", role="input"))
    v = input_tensor("v", TensorSpec((ia, ip), dtype="float64", role="input"))
    w = input_tensor("w", TensorSpec((ip, iq, ib), dtype="float64", role="input"))
    tr_in = input_tensor(
        "tr_in", TensorSpec((ia, iq, Index("q2", sp_q)), dtype="float64", role="input")
    )

    interior_red = reduce_sum(x3, (1,))
    e3 = einsum("ab,ap,pqb->ab", u, v, w, coefficient=Fraction(1, 2))
    diag_trace = einsum("aqq->a", tr_in)

    prog = Program({"interior": interior_red, "e3": e3, "trace": diag_trace})
    src = emit_affine_host(
        {"nest_kernel": prog},
        namespace="gc_nest_test",
        extents={"A": "a", "B": "b", "P": "p", "Q": "q"},
    )
    assert "namespace gc_nest_test" in src and "nest_kernel" in src
    for out_name in ("interior", "e3", "trace"):
        assert out_name in src
    assert "for (std::size_t" in src and "sum += " in src
