"""Unit, codegen, and GPU parity tests for NodeLocal SMEM liveness relief,
occupancy-preserving staging, 16-way warp-batch butterfly reductions, coalesced
stores, and batched multi-row CTA scatter epilogues.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.common.cuda_target import CUDA_TARGETS

if TYPE_CHECKING:
    from pathlib import Path
from generative_compiler.mlip.array_api_trace import ArrayApiTracer
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    einsum,
    input_tensor,
)
from generative_compiler.tensor._cuda_dynamic.nodelocal_opt import (
    NodeLocalOccupancyBudget,
    emit_batched_scatter_epilogue_chunk,
    emit_butterfly_reduce_upto16,
    emit_warp_coalesced_inner32_reduce,
    schedule_nodelocal_steps,
)
from generative_compiler.tensor.dynamic_symbolic import SymDim
from generative_compiler.tensor.native_jit import (
    _find_nvcc,
    compile_and_load,
    compile_dynamic_program,
)


def _gpu_available() -> bool:
    if _find_nvcc() is None:
        return False
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return False
    try:
        import ctypes

        cudart = ctypes.CDLL("libcudart.so")
        cnt = ctypes.c_int(0)
        rc = cudart.cudaGetDeviceCount(ctypes.byref(cnt))
        return rc == 0 and cnt.value > 0
    except OSError:
        return False


def test_occupancy_budget_from_target_and_staging_cap() -> None:
    """Target-derived occupancy budget picks max warps/SM and never drops CTA tier."""
    target = CUDA_TARGETS["sm_120"]
    budget = NodeLocalOccupancyBudget.from_target(target)
    assert budget.smem_per_sm == target.shared_memory_per_sm
    assert budget.max_static_smem <= target.shared_memory_per_block

    # Small SMEM should select 8 nodes/blk with high warp occupancy.
    npb_small, warps_small = budget.best_w32_nodes_per_blk(256)
    assert npb_small == 8
    assert warps_small >= 24

    # Medium SMEM (~832 floats = 26.6 KB at 8 nodes vs 13.3 KB at 4 nodes)
    # should select the geometry maximizing resident warps/SM.
    npb_med, warps_med = budget.best_w32_nodes_per_blk(832)
    assert npb_med in (4, 8)
    assert warps_med >= 24

    # Staging limit must never drop resident CTAs/SM below pre-staging tier.
    for smf in (128, 384, 640, 1024, 1600):
        npb, _ = budget.best_w32_nodes_per_blk(smf)
        pre_ctas = budget.ctas_per_sm(smf, npb)
        lim_bytes = budget.occupancy_preserving_stage_limit(smf, npb)
        lim_floats = lim_bytes // (npb * 4)
        post_ctas = budget.ctas_per_sm(lim_floats, npb)
        assert post_ctas >= pre_ctas


def test_live_pressure_step_scheduler_kills_before_alloc() -> None:
    """Live-pressure scheduler orders dying-buffer consumers before new wide producers."""

    @dataclass
    class _Spec:
        shape: tuple[int, ...]
        dtype: str = "float32"

    @dataclass
    class _Node:
        op: str
        spec: _Spec

    @dataclass
    class _Step:
        node: _Node
        inputs: tuple[int, ...]
        virtual: bool = False

    @dataclass
    class _Plan:
        steps: list[_Step]

    # DAG:
    #   s0 (224f) -> s1 (224f)
    #   s2 (224f) -> s3 (224f, allocates SMEM)
    #   s1, s2    -> s4 (external-only output, 0 SMEM, kills s1!)
    # Original order [0, 1, 2, 3, 4] allocates s3 before s4 kills s1.
    # Optimal schedule runs s4 BEFORE s3 so s1 is freed before s3 allocates!
    steps = [
        _Step(_Node("add", _Spec((16, 7, 32))), ()),
        _Step(_Node("einsum", _Spec((16, 7, 32))), (0,)),
        _Step(_Node("add", _Spec((16, 7, 32))), ()),
        _Step(_Node("einsum", _Spec((16, 7, 32))), (2,)),
        _Step(_Node("sampled_contract", _Spec((16, 24))), (1, 2)),
    ]
    plan = _Plan(steps)
    sym_shapes = [
        (SymDim("E", 1), SymDim(None, 7), SymDim(None, 32)),
        (SymDim("E", 1), SymDim(None, 7), SymDim(None, 32)),
        (SymDim("E", 1), SymDim(None, 7), SymDim(None, 32)),
        (SymDim("E", 1), SymDim(None, 7), SymDim(None, 32)),
        (SymDim("E", 1), SymDim(None, 24)),
    ]
    smem_offs = {0: 0, 1: 224, 2: 448, 3: 672}
    order = schedule_nodelocal_steps(
        [0, 1, 2, 3, 4],
        plan=plan,
        sym_shapes=sym_shapes,
        smem_offsets=smem_offs,
        smem_inlines=frozenset(),
        smem_aliases=frozenset(),
        alias_target_map={},
        step_dep_overrides={},
        barrier_steps=frozenset(),
    )
    assert set(order) == {0, 1, 2, 3, 4}
    # Dependencies must hold.
    assert order.index(0) < order.index(1)
    assert order.index(1) < order.index(4)
    assert order.index(2) < order.index(4)
    assert order.index(2) < order.index(3)
    # s4 (kills s1 with 0 alloc) must run before s3 (allocates 224f).
    assert order.index(4) < order.index(3)


def test_butterfly_reduce_upto16_shuffle_efficiency() -> None:
    """16-way butterfly reduction uses exactly 16 __shfl_xor_sync ops (1.0/output)."""
    lines, rs_v = emit_butterfly_reduce_upto16([f"p_{i}" for i in range(16)])
    joined = "\n".join(lines)
    shfl_count = len(re.findall(r"__shfl_xor_sync", joined))
    assert shfl_count == 16
    assert rs_v.startswith("scb_")

    # 15 outputs also fits in one 16-way butterfly (<=16 shuffles, no split into 8+7).
    lines15, _ = emit_butterfly_reduce_upto16([f"p_{i}" for i in range(15)])
    assert len(re.findall(r"__shfl_xor_sync", "\n".join(lines15))) <= 16

    # JIT inline product expressions evaluate inside stage 0 without 16 live p_i vars.
    lines_jit, rs_jit = emit_butterfly_reduce_upto16(
        [f"av_{i // 4} * bv_{i % 4}" for i in range(16)]
    )
    joined_jit = "\n".join(lines_jit)
    assert len(re.findall(r"__shfl_xor_sync", joined_jit)) == 16
    assert "_p0_0" in joined_jit and "_p1_0" in joined_jit
    assert rs_jit.startswith("scb_")


def test_unified_dual_target_batched_scatter_halves_barriers() -> None:
    """Dual-target CTA scatter shares one SMEM stage and one __syncthreads() pair."""
    lines = emit_batched_scatter_epilogue_chunk(
        row_ids=[0, 1, 2, 3],
        val_vars=["sc_v_0", "sc_v_1", "sc_v_2", "sc_v_3"],
        scs_u=[(10, 1, 0, 256), (11, 2, 0, 256)],
        sc_map_idx={(1, 0): 0, (2, 0): 1},
        dyn_slot_id={10: 10, 11: 11},
        eff_use_offs_ptr=False,
        smem_tile_base=None,
        sm_sc_red_rows=4,
        is_final_chunk_of_kernel=True,
    )
    code = "\n".join(lines)
    assert "blk_single_0 || blk_single_1" in code
    # Final chunk omits tail barrier -> exactly ONE __syncthreads() for BOTH targets!
    assert code.count("__syncthreads()") == 1
    assert "if (blk_single_0) atomicAdd" in code
    assert "if (blk_single_1) atomicAdd" in code


def test_warp_coalesced_inner32_reduce_and_zero_div_slice_gather_codegen() -> None:
    """Medium-output (17..64) inner-32 reduce over sliced gather uses butterfly & zero u64 div."""
    helper_code = emit_warp_coalesced_inner32_reduce(
        inner=24,
        red_end=32,
        eval_contrib_fn=lambda j, r: ([], f"sm_node[{j} * 32u + {r}]"),
        stores_fn=lambda oj, _v: [f"sm_node[{oj}] = val_s;"],
    )
    assert "rb_" in helper_code
    assert "__shfl_xor_sync" in helper_code

    # End-to-end codegen check: runtime_indexed_select(slice(tbl, axis=1, 1:25))
    # followed by reduce_sum(axis=-1) over 24 x 32 -> (E, 24).
    tr = ArrayApiTracer()
    tbl = tr.register_input("tbl", (11, 25, 32), dtype="float32")
    idx = tr.register_input("idx", (19,), dtype="int64")
    vec = tr.register_input("vec", (19, 32), dtype="float32")
    sliced = tbl[:, 1:25, :]
    gathered = tr.take(sliced, idx, axis=0)
    vec_act = tr.tanh(vec)
    out = tr.sum(gathered * tr.reshape(vec_act, (19, 1, 32)), axis=-1)
    out2 = out + tr.sum(vec_act, axis=-1, keepdims=True)
    prog = Program({"out": out2.node})
    res = compile_dynamic_program(
        prog,
        dynamic_axes={"tbl": {0: "N"}, "idx": {0: "E"}, "vec": {0: "E"}},
        backend="cuda",
        symbol_order=("N", "E"),
        index_target_symbols={"idx": "N"},
        target="sm_120",
    )
    cu = res.cuda_source
    nl_m = re.search(r"gqc_nodelocal_r\d+\([\s\S]*?\n\}", cu)
    assert nl_m is not None
    nl_body = nl_m.group(0)
    assert "/ 768ULL" not in nl_body
    assert "% 24ULL" not in nl_body
    assert "rb_" in nl_body


def test_nt_einsum_k32_uses_batched_butterfly_codegen() -> None:
    """Dense NT bilinear einsum('eac,ebc->eab') lowers to batched butterfly instead of 5 shuffles/output."""
    e_sp = IndexSpace("edge", "ao", 19)
    m_sp = IndexSpace("m", "ao", 8)
    n_sp = IndexSpace("n", "ao", 8)
    c_sp = IndexSpace("c", "ao", 32)
    a = input_tensor(
        "a",
        TensorSpec(
            (Index("e", e_sp), Index("a", m_sp), Index("c", c_sp)),
            dtype="float32",
            role="input",
        ),
    )
    b = input_tensor(
        "b",
        TensorSpec(
            (Index("e", e_sp), Index("b", n_sp), Index("c", c_sp)),
            dtype="float32",
            role="input",
        ),
    )
    out = einsum("eac,ebc->eab", a, b)

    prog = Program({"out": out})
    res = compile_dynamic_program(
        prog,
        dynamic_axes={"a": {0: "E"}, "b": {0: "E"}},
        backend="cuda",
        symbol_order=("E",),
        target="sm_120",
    )
    cu = res.cuda_source
    assert "ntb_" in cu
    # Batched 8-way butterfly on 8x8 uses ~72 shuffles vs 320 for scalar 5-shuffle loops.
    nl_m = re.search(r"gqc_nodelocal_r\d+\([\s\S]*?\n\}", cu)
    assert nl_m is not None
    shfl_cnt = len(re.findall(r"__shfl_xor_sync", nl_m.group(0)))
    assert shfl_cnt < 120


def test_broadcast_scale_virtualization_and_gather_remat_codegen() -> None:
    """Broadcast-scale multiply over (E, 13, 32) -> (E, 26, 32) virtualizes out of sm_all."""
    rng = np.random.default_rng(7)
    tr = ArrayApiTracer()
    h1 = tr.register_input("h1", (11, 16, 32), dtype="float32")
    h2 = tr.register_input("h2", (11, 16, 32), dtype="float32")
    src = tr.register_input("src", (19,), dtype="int64")
    dst = tr.register_input("dst", (19,), dtype="int64")
    y_in = tr.register_input("y_in", (19, 13, 32), dtype="float32")
    w_scale = tr.register_input("w_scale", (2, 32), dtype="float32")
    mat_a = tr.register_input("mat_a", (19, 13, 16), dtype="float32")
    mat_b = tr.register_input("mat_b", (19, 13, 26), dtype="float32")

    # Wide gather+add (16, 32) = 512 floats consumed by einsum.
    x_g = tr.take(h1, src, axis=0) + tr.take(h2, dst, axis=0)
    a_out = tr.matmul(mat_a, x_g)
    # Broadcast-scale expansion (E, 13, 32) -> (E, 13, 2, 32) -> (E, 26, 32) = 832 floats.
    y_act = tr.tanh(y_in)
    z_exp = tr.reshape(
        tr.reshape(y_act, (19, 13, 1, 32)) * tr.reshape(w_scale, (1, 1, 2, 32)),
        (19, 26, 32),
    )
    w_out = tr.matmul(mat_b, z_exp)
    out = a_out + w_out

    prog = Program({"out": out.node})
    res = compile_dynamic_program(
        prog,
        dynamic_axes={
            "h1": {0: "N"},
            "h2": {0: "N"},
            "src": {0: "E"},
            "dst": {0: "E"},
            "y_in": {0: "E"},
            "mat_a": {0: "E"},
            "mat_b": {0: "E"},
        },
        backend="cuda",
        symbol_order=("N", "E"),
        weight_feeds={"w_scale": rng.normal(0.0, 0.5, (2, 32)).astype(np.float32)},
        index_target_symbols={"src": "N", "dst": "N"},
        target="sm_120",
    )
    cu = res.cuda_source
    assert "nl_bsc_s" in cu
    # Peak per-node SMEM should NOT hold the 832-float expansion or 512-float gather-add.
    sm_matches = [int(m) for m in re.findall(r"sm_all\[[^\]]+\]\[(\d+)\]", cu)]
    assert sm_matches, "expected NodeLocal kernel"
    assert max(sm_matches) < 1000, f"expected compact SMEM, got {sm_matches}"


@pytest.mark.skipif(not _gpu_available(), reason="CUDA GPU + nvcc required")
def test_gpu_parity_virtual_rows_nt_butterfly_and_batched_scatter(
    tmp_path: Path,
) -> None:
    """End-to-end CUDA execution parity for virtualized broadcast-scale, wide
    gather-add remat, batched NT butterfly, and multi-row CTA scatter epilogue."""
    rng = np.random.default_rng(123)
    n_t, e_t = 11, 19
    tr = ArrayApiTracer()
    h1 = tr.register_input("h1", (n_t, 16, 32), dtype="float32")
    h2 = tr.register_input("h2", (n_t, 16, 32), dtype="float32")
    src = tr.register_input("src", (e_t,), dtype="int64")
    dst = tr.register_input("dst", (e_t,), dtype="int64")
    y_in = tr.register_input("y_in", (e_t, 8, 32), dtype="float32")
    w_scale = tr.register_input("w_scale", (2, 32), dtype="float32")
    mat_b = tr.register_input("mat_b", (e_t, 8, 16), dtype="float32")
    rot_m = tr.register_input("rot_m", (e_t, 8, 16), dtype="float32")

    # 1. Wide gather-add (E, 16, 32)
    x_g = tr.take(h1, src, axis=0) + tr.take(h2, dst, axis=0)
    # 2. Path-B einsum -> (E, 8, 32)
    a_mid = tr.matmul(rot_m, x_g)
    # 3. Broadcast-scale (E, 8, 32) * (2, 32) -> (E, 16, 32)
    y_act = tr.tanh(y_in)
    z_exp = tr.reshape(
        tr.reshape(y_act, (e_t, 8, 1, 32)) * tr.reshape(w_scale, (1, 1, 2, 32)),
        (e_t, 16, 32),
    )
    # 4. Dense NT bilinear contraction (E, 8, 32) @ (E, 8, 32)^T -> (E, 8, 8)
    nt_out = tr.matmul(a_mid, tr.permute_dims(y_act, (0, 2, 1)))
    # 5. Path-B contraction on virtualized z_exp -> (E, 8, 32) + dual scatter
    w_out = tr.matmul(mat_b, z_exp)
    zero_n = tr.zeros((n_t, 8, 32), dtype="float32")
    sc_dst = tr.scatter_add(zero_n, dst, w_out, axis=0)
    sc_src = tr.scatter_add(zero_n, src, w_out, axis=0)

    w_scale_np = rng.normal(0.0, 0.5, (2, 32)).astype(np.float32)
    prog = Program(
        {"nt_out": nt_out.node, "sc_dst": sc_dst.node, "sc_src": sc_src.node}
    )
    runner = compile_and_load(
        prog,
        dynamic_axes={
            "h1": {0: "N"},
            "h2": {0: "N"},
            "src": {0: "E"},
            "dst": {0: "E"},
            "y_in": {0: "E"},
            "mat_b": {0: "E"},
            "rot_m": {0: "E"},
        },
        backend="cuda",
        symbol_order=("N", "E"),
        weight_feeds={"w_scale": w_scale_np},
        index_target_symbols={"src": "N", "dst": "N"},
        target="sm_120",
        cache_dir=tmp_path,
    )

    # Test with >1536 edges so multi-warp CTA (<32, nodes_per_blk>) path runs,
    # including BOTH sorted dst (blk_single=True) AND unsorted src (blk_single=False)
    # plus a non-multiple-of-8 tail!
    n_run, e_run = 64, 1605
    h1_np = rng.normal(0.0, 0.4, (n_run, 16, 32)).astype(np.float32)
    h2_np = rng.normal(0.0, 0.4, (n_run, 16, 32)).astype(np.float32)
    dst_np = np.sort(rng.integers(0, n_run, size=(e_run,), dtype=np.int64))
    src_np = rng.integers(0, n_run, size=(e_run,), dtype=np.int64)
    y_np = rng.normal(0.0, 0.4, (e_run, 8, 32)).astype(np.float32)
    mb_np = rng.normal(0.0, 0.3, (e_run, 8, 16)).astype(np.float32)
    rm_np = rng.normal(0.0, 0.3, (e_run, 8, 16)).astype(np.float32)

    got = runner.run(
        {
            "h1": h1_np,
            "h2": h2_np,
            "src": src_np,
            "dst": dst_np,
            "y_in": y_np,
            "mat_b": mb_np,
            "rot_m": rm_np,
        }
    )
    runner.close()

    # NumPy reference
    x_ref = h1_np[src_np] + h2_np[dst_np]
    a_ref = np.einsum("emk,ekc->emc", rm_np, x_ref)
    y_ref = np.tanh(y_np)
    z_ref = (y_ref[:, :, None, :] * w_scale_np[None, None, :, :]).reshape(e_run, 16, 32)
    nt_ref = np.einsum("eac,ebc->eab", a_ref, y_ref)
    w_ref = np.einsum("emk,ekc->emc", mb_np, z_ref)
    sc_dst_ref = np.zeros((n_run, 8, 32), dtype=np.float32)
    sc_src_ref = np.zeros((n_run, 8, 32), dtype=np.float32)
    np.add.at(sc_dst_ref, dst_np, w_ref)
    np.add.at(sc_src_ref, src_np, w_ref)

    np.testing.assert_allclose(got["nt_out"], nt_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(got["sc_dst"], sc_dst_ref, rtol=1e-4, atol=2e-4)
    np.testing.assert_allclose(got["sc_src"], sc_src_ref, rtol=1e-4, atol=2e-4)


@pytest.mark.skipif(not _gpu_available(), reason="CUDA GPU + nvcc required")
def test_gpu_parity_sliced_gather_inner32_reduce_and_transposed_gather_add(
    tmp_path: Path,
) -> None:
    """GPU parity for zero-division sliced gather + inner-32 butterfly reduce
    and transposed (R, N, 32) gather-add rematerialization."""
    rng = np.random.default_rng(456)
    n_t, e_t = 11, 19
    tr = ArrayApiTracer()
    tbl = tr.register_input("tbl", (n_t, 25, 32), dtype="float32")
    t1 = tr.register_input("t1", (16, n_t, 32), dtype="float32")
    t2 = tr.register_input("t2", (16, n_t, 32), dtype="float32")
    src = tr.register_input("src", (e_t,), dtype="int64")
    dst = tr.register_input("dst", (e_t,), dtype="int64")
    vec = tr.register_input("vec", (e_t, 32), dtype="float32")
    mat_a = tr.register_input("mat_a", (e_t, 8, 16), dtype="float32")

    # 1. Sliced gather (N, 25, 32)[:, 1:25, :] -> (E, 24, 32) reduced over 32 -> (E, 24)
    g_sl = tr.take(tbl[:, 1:25, :], dst, axis=0)
    red24 = tr.sum(g_sl * tr.reshape(vec, (e_t, 1, 32)), axis=-1)
    # 2. Transposed (16, N, 32) gather-add rematerialized into Path-B einsum -> (E, 8, 32)
    t1_n = tr.permute_dims(t1, (1, 0, 2))
    t2_n = tr.permute_dims(t2, (1, 0, 2))
    x_tr = tr.take(t1_n, src, axis=0) + tr.take(t2_n, dst, axis=0)
    mm_out = tr.matmul(mat_a, x_tr)

    prog = Program({"red24": red24.node, "mm_out": mm_out.node})
    runner = compile_and_load(
        prog,
        dynamic_axes={
            "tbl": {0: "N"},
            "t1": {1: "N"},
            "t2": {1: "N"},
            "src": {0: "E"},
            "dst": {0: "E"},
            "vec": {0: "E"},
            "mat_a": {0: "E"},
        },
        backend="cuda",
        symbol_order=("N", "E"),
        index_target_symbols={"src": "N", "dst": "N"},
        target="sm_120",
        cache_dir=tmp_path,
    )

    n_run, e_run = 48, 1603
    tbl_np = rng.normal(0.0, 0.5, (n_run, 25, 32)).astype(np.float32)
    t1_np = rng.normal(0.0, 0.4, (16, n_run, 32)).astype(np.float32)
    t2_np = rng.normal(0.0, 0.4, (16, n_run, 32)).astype(np.float32)
    dst_np = np.sort(rng.integers(0, n_run, size=(e_run,), dtype=np.int64))
    src_np = rng.integers(0, n_run, size=(e_run,), dtype=np.int64)
    vec_np = rng.normal(0.0, 0.5, (e_run, 32)).astype(np.float32)
    ma_np = rng.normal(0.0, 0.3, (e_run, 8, 16)).astype(np.float32)

    got = runner.run(
        {
            "tbl": tbl_np,
            "t1": t1_np,
            "t2": t2_np,
            "src": src_np,
            "dst": dst_np,
            "vec": vec_np,
            "mat_a": ma_np,
        }
    )
    runner.close()

    red24_ref = np.sum(tbl_np[dst_np, 1:25, :] * vec_np[:, None, :], axis=-1)
    x_tr_ref = (
        np.transpose(t1_np, (1, 0, 2))[src_np] + np.transpose(t2_np, (1, 0, 2))[dst_np]
    )
    mm_ref = np.einsum("emk,ekc->emc", ma_np, x_tr_ref)

    np.testing.assert_allclose(got["red24"], red24_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(got["mm_out"], mm_ref, rtol=1e-4, atol=1e-4)
