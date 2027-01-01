"""Unit and GPU parity tests for Macro-Tile Phase 2: post-aggregation moment contraction & receiver CSR."""

from __future__ import annotations

import shutil
import subprocess
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.mlip.array_api_trace import ArrayApiTracer
from generative_compiler.tensor import (
    Program,
    compile_and_load,
    compile_dynamic_program,
    execute,
    optimize,
    push_post_aggregation_moment_contractions,
    transpose_program,
)
from generative_compiler.tensor import ir as tensor_ir
from generative_compiler.tensor._cuda_dynamic.receiver_moment_csr import (
    ReceiverMomentBudget,
)
from generative_compiler.tensor.ir import runtime_indexed_scatter_add
from generative_compiler.tensor.native_jit import _find_nvcc
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

if TYPE_CHECKING:
    from pathlib import Path


def _detect_cuda_arch() -> str | None:
    """Return active GPU sm_XY string if nvcc and a CUDA device are available."""
    if _find_nvcc() is None:
        return None
    try:
        import ctypes

        libcudart = ctypes.CDLL("libcudart.so")
        count = ctypes.c_int(0)
        if libcudart.cudaGetDeviceCount(ctypes.byref(count)) != 0 or count.value <= 0:
            return None
        major = ctypes.c_int(0)
        minor = ctypes.c_int(0)
        if libcudart.cudaDeviceGetAttribute(ctypes.byref(major), 75, 0) != 0:
            return None
        if libcudart.cudaDeviceGetAttribute(ctypes.byref(minor), 76, 0) != 0:
            return None
        return f"sm_{major.value}{minor.value}"
    except (OSError, AttributeError, RuntimeError):
        return None


def _build_block_sparse_grouped_linear_scatter(
    *,
    with_residual: bool = True,
    wide_smem_bwd: bool = False,
    seed: int = 7,
) -> tuple[
    Program,
    dict[str, np.ndarray],
    dict[str, dict[int, str]],
    tuple[str, ...],
    dict[str, str],
]:
    """Build a general block-sparse ``R_e @ (c_u*U_e + grouped_linear(U_e)) -> scatter_add``.

    Uses a 9x7 (or 16x10 when ``wide_smem_bwd=True``) structurally sparse
    matrix ``R_e`` assembled via ``concat`` + ``gather`` from compact backing
    inputs so ``StaticSupport`` discovers exact row-to-column sparsity.
    """
    rng = np.random.default_rng(seed)
    tr = ArrayApiTracer()
    e_tr = 19
    n_tr = 7
    c_ch = 32

    def _const_col(val: int, ref_e_idx: Index) -> tensor_ir.Node:
        c_nd = tensor_ir.constant(
            Fraction(val), TensorSpec(dtype="float32", role="constant")
        )
        col_nd = tensor_ir.broadcast(
            c_nd,
            (ref_e_idx, Index("u1", IndexSpace("_array_extent_1", "matrix", 1))),
            (),
        )
        return col_nd

    if wide_smem_bwd:
        # 16 rows x 10 cols: blocks of sizes 1 (const 1), 3, 5, 7.
        # Group 0: cols 0..4 (4*32 = 128); Group 1: cols 4..10 (2 replicas x 3*32 = 96).
        m_rows, j_cols = 16, 10
        g0_slots, g1_slots = 4, 6
        g0_k, g1_k = 128, 96
        # Compact dynamic backing vector of length 1 + 9 + 25 + 49 + 1(zero) = 85.
        n_backing = 83  # 9 + 25 + 49
        r_dyn = tr.register_input(
            "r_dyn", (e_tr, n_backing), dtype="float32", differentiable=True
        )
        one_nd = _const_col(1, r_dyn.node.spec.indices[0])
        zero_nd = _const_col(0, r_dyn.node.spec.indices[0])
        # Backing concat: [0]=1.0, [1..9]=3x3, [10..34]=5x5, [35..83]=7x7, [84]=0.0
        pool_nd = tensor_ir.concat(
            (one_nd, r_dyn.node, zero_nd),
            1,
            Index("p85", IndexSpace("_array_extent_85", "matrix", 85)),
        )
        pos_16x16 = [84] * (16 * 16)
        pos_16x16[0] = 0
        for r in range(3):
            for c in range(3):
                pos_16x16[(1 + r) * 16 + (1 + c)] = 1 + r * 3 + c
        for r in range(5):
            for c in range(5):
                pos_16x16[(4 + r) * 16 + (4 + c)] = 10 + r * 5 + c
        for r in range(7):
            for c in range(7):
                pos_16x16[(9 + r) * 16 + (9 + c)] = 35 + r * 7 + c
        r_flat = tensor_ir.gather(pool_nd, 1, tuple(pos_16x16))
        r_full = tensor_ir.reshape(
            r_flat,
            (
                r_dyn.node.spec.indices[0],
                Index("r16", IndexSpace("_array_extent_16", "matrix", 16)),
                Index("c16", IndexSpace("_array_extent_16", "matrix", 16)),
            ),
        )
        # Permute selected columns: m0=(0,2,6,12), m-1=(1,5,11), m+1=(3,7,13)
        col_sel = (0, 2, 6, 12, 1, 5, 11, 3, 7, 13)
        r_mat_nd = tensor_ir.gather(r_full, 2, col_sel)
    else:
        # 9 rows x 7 cols: blocks of sizes 1 (const 1), 3, 5.
        # Group 0: cols 0..3 (3*32 = 96); Group 1: cols 3..7 (2 replicas x 2*32 = 64).
        m_rows, j_cols = 9, 7
        g0_slots, g1_slots = 3, 4
        g0_k, g1_k = 96, 64
        n_backing = 34  # 9 + 25
        r_dyn = tr.register_input(
            "r_dyn", (e_tr, n_backing), dtype="float32", differentiable=True
        )
        one_nd = _const_col(1, r_dyn.node.spec.indices[0])
        zero_nd = _const_col(0, r_dyn.node.spec.indices[0])
        pool_nd = tensor_ir.concat(
            (one_nd, r_dyn.node, zero_nd),
            1,
            Index("p36", IndexSpace("_array_extent_36", "matrix", 36)),
        )
        pos_9x9 = [35] * 81
        pos_9x9[0] = 0
        for r in range(3):
            for c in range(3):
                pos_9x9[(1 + r) * 9 + (1 + c)] = 1 + r * 3 + c
        for r in range(5):
            for c in range(5):
                pos_9x9[(4 + r) * 9 + (4 + c)] = 10 + r * 5 + c
        r_flat = tensor_ir.gather(pool_nd, 1, tuple(pos_9x9))
        r_full = tensor_ir.reshape(
            r_flat,
            (
                r_dyn.node.spec.indices[0],
                Index("r9", IndexSpace("_array_extent_9", "matrix", 9)),
                Index("c9", IndexSpace("_array_extent_9", "matrix", 9)),
            ),
        )
        col_sel = (0, 2, 6, 1, 5, 3, 7)
        r_mat_nd = tensor_ir.gather(r_full, 2, col_sel)

    u_in = tr.register_input(
        "u_in", (1, e_tr, j_cols, c_ch), dtype="float32", differentiable=True
    )
    a_e = tr.register_input("a_e", (e_tr, 1), dtype="float32", differentiable=True)
    dst_idx = tr.register_input("dst_idx", (e_tr,), dtype="int64")

    w0_arr = (rng.standard_normal((1, g0_k, g0_k)) * 0.1).astype(np.float32)
    w1_arr = (rng.standard_normal((1, g1_k, g1_k)) * 0.1).astype(np.float32)
    row_scale_arr = rng.uniform(0.5, 1.5, size=(m_rows,)).astype(np.float32)
    w0 = tr.register_input("W0", w0_arr.shape, dtype="float32", differentiable=True)
    w1 = tr.register_input("W1", w1_arr.shape, dtype="float32", differentiable=True)
    row_scale = tr.register_input("row_scale", row_scale_arr.shape, dtype="float32")

    u0 = tr.reshape(u_in[:, :, 0:g0_slots, :], (1, e_tr, g0_k))
    u1 = tr.reshape(u_in[:, :, g0_slots:j_cols, :], (1, 2 * e_tr, g1_k))
    l0 = tr.reshape(tr.matmul(u0, w0), (1, e_tr, g0_slots, c_ch))
    l1 = tr.reshape(tr.matmul(u1, w1), (1, e_tr, g1_slots, c_ch))
    l_all = tr.concat([l0, l1], axis=2)
    y_all = (u_in + l_all) if with_residual else l_all
    y_3d = tr.reshape(tr.permute_dims(y_all, (1, 2, 0, 3)), (e_tr, j_cols, c_ch))

    r_mat_aligned = tensor_ir.reshape(
        r_mat_nd,
        (
            y_3d.node.spec.indices[0],
            Index("m_out", IndexSpace(f"_array_extent_{m_rows}", "matrix", m_rows)),
            y_3d.node.spec.indices[1],
        ),
    )
    z_e_nd = tensor_ir.einsum("eij,ejc->eic", r_mat_aligned, y_3d.node)  # (E, M, 32)
    rs_b = tensor_ir.broadcast(row_scale.node, z_e_nd.spec.indices, (1,))
    z_s_nd = tensor_ir.multiply(z_e_nd, rs_b)
    ae_1d = tensor_ir.reshape(a_e.node, (a_e.node.spec.indices[0],))
    ae_b = tensor_ir.broadcast(ae_1d, z_s_nd.spec.indices, (0,))
    z_w_nd = tensor_ir.multiply(z_s_nd, ae_b)

    n_ax = Index("n_out", IndexSpace(f"_array_extent_{n_tr}", "matrix", n_tr))
    out_sc = runtime_indexed_scatter_add(
        z_w_nd,
        ((0, dst_idx.node),),
        (n_ax, z_w_nd.spec.indices[1], z_w_nd.spec.indices[2]),
    )
    # Scalar loss = sum(out_sc^2) so AD exercises exact reverse-mode VJP.
    out_sq = tensor_ir.multiply(out_sc, out_sc)
    loss = tensor_ir.reduce_sum(out_sq, (0, 1, 2))

    prog = optimize(Program({"loss": loss, "out": out_sc}))
    weights = {"W0": w0_arr, "W1": w1_arr, "row_scale": row_scale_arr}
    dyn_axes: dict[str, dict[int, str]] = {
        "r_dyn": {0: "E"},
        "u_in": {1: "E"},
        "a_e": {0: "E"},
        "dst_idx": {0: "E"},
    }
    idx_targets = {"dst_idx": "N"}
    return prog, weights, dyn_axes, ("N", "E"), idx_targets


def _build_primal_and_vjp(
    prog: Program,
    diff_inputs: tuple[str, ...],
) -> tuple[Program, dict[str, str]]:
    """Build combined forward + reverse-mode VJP program for ``loss``."""
    from generative_compiler.tensor import ad_program

    rev = transpose_program(prog, ("loss",), inputs=diff_inputs)
    rev_prog = rev.program
    rev_ins = {nd.attrs["name"]: nd for nd in rev_prog.nodes if nd.op == "input"}
    rebuilt = ad_program._rebuild(
        prog,
        {
            nd: rev_ins[nd.attrs["name"]]
            for nd in prog.nodes
            if nd.op == "input" and nd.attrs["name"] in rev_ins
        },
    )
    outs = {"loss": rebuilt.outputs["loss"], "out": rebuilt.outputs["out"]}
    grad_map: dict[str, str] = {}
    for gen_name, orig_name in rev.output_map.items():
        gkey = f"grad_{orig_name}"
        outs[gkey] = rev_prog.outputs[gen_name]
        grad_map[orig_name] = gkey
    combined = optimize(
        Program(outs, tuple(dict.fromkeys((*rebuilt.nodes, *rev_prog.nodes))))
    )
    seed_name = next(iter(rev.input_map))
    grad_map["_seed"] = seed_name
    return combined, grad_map


def test_receiver_moment_budget_from_target() -> None:
    """Budgets are strictly derived from CudaTargetInfo and stay within SM caps."""
    for arch in ("sm_80", "sm_90", "sm_120"):
        tgt = cuda_target_info(arch)
        b = ReceiverMomentBudget.from_target(tgt)
        assert 8 <= b.max_fwd_acc_regs <= 16
        assert 12 <= b.max_bwd_reg_floats <= 28
        assert 4096 <= b.max_bwd_smem_bytes <= tgt.shared_memory_per_block


@pytest.mark.parametrize("with_residual", [True, False])
def test_moment_contraction_push_cpu_fwd_and_vjp_parity(with_residual: bool) -> None:
    """Pre-AD moment push eliminates edge GEMMs and preserves exact fwd + VJP parity."""
    prog, weights, dyn_axes, sym_order, idx_targets = (
        _build_block_sparse_grouped_linear_scatter(with_residual=with_residual, seed=11)
    )
    rewritten, new_weights, stats = push_post_aggregation_moment_contractions(
        prog,
        weights,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        allow_weight_folding=True,
    )
    assert stats.rewritten_scatters == 1
    assert stats.eliminated_edge_gemms == 2
    assert stats.emitted_node_moments == 2
    assert stats.max_eliminated_k == 96

    diff_ins = ("u_in", "r_dyn", "a_e")
    ref_comb, ref_gmap = _build_primal_and_vjp(prog, diff_ins)
    opt_comb, opt_gmap = _build_primal_and_vjp(rewritten, diff_ins)

    # Check zero E-axis linear GEMMs remain (only (E, m, B)@(E, B, K) moment einsums).
    for nd in opt_comb.nodes:
        if nd.op == "einsum" and len(nd.inputs) == 2:
            sh = tuple(int(d) for d in nd.spec.shape)
            assert sh not in ((1, 19, 96), (1, 38, 64))

    rng = np.random.default_rng(123)
    base_feeds = {
        "r_dyn": rng.standard_normal((19, 34)).astype(np.float32) * 0.3,
        "u_in": rng.standard_normal((1, 19, 7, 32)).astype(np.float32) * 0.3,
        "a_e": rng.uniform(0.1, 1.0, size=(19, 1)).astype(np.float32),
        "dst_idx": np.sort(rng.integers(0, 7, size=(19,), dtype=np.int64)),
    }
    ref_live = {nd.attrs["name"] for nd in ref_comb.nodes if nd.op == "input"}
    opt_live = {nd.attrs["name"] for nd in opt_comb.nodes if nd.op == "input"}
    ref_in = {
        **base_feeds,
        **{k: v for k, v in weights.items() if k in ref_live},
        ref_gmap["_seed"]: np.array(1.0, dtype=np.float32),
    }
    opt_in = {
        **base_feeds,
        **{k: v for k, v in new_weights.items() if k in opt_live},
        opt_gmap["_seed"]: np.array(1.0, dtype=np.float32),
    }
    ref_res = execute(ref_comb, ref_in).outputs
    opt_res = execute(opt_comb, opt_in).outputs

    np.testing.assert_allclose(opt_res["out"], ref_res["out"], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(opt_res["loss"], ref_res["loss"], atol=1e-4, rtol=1e-5)
    for k in diff_ins:
        np.testing.assert_allclose(
            opt_res[f"grad_{k}"], ref_res[f"grad_{k}"], atol=1e-5, rtol=1e-5
        )


def test_moment_contraction_push_trainable_weights_preserved() -> None:
    """Excluded (trainable) weights keep exact parameter identity and exact dW gradients."""
    prog, weights, dyn_axes, sym_order, idx_targets = (
        _build_block_sparse_grouped_linear_scatter(with_residual=True, seed=29)
    )
    rewritten, new_weights, stats = push_post_aggregation_moment_contractions(
        prog,
        weights,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        exclude_names=("W0", "W1"),
        allow_weight_folding=True,
    )
    assert stats.rewritten_scatters == 1
    assert stats.eliminated_edge_gemms == 2
    assert "W0" in new_weights and "W1" in new_weights

    diff_ins = ("u_in", "r_dyn", "a_e", "W0", "W1")
    ref_comb, ref_gmap = _build_primal_and_vjp(prog, diff_ins)
    opt_comb, opt_gmap = _build_primal_and_vjp(rewritten, diff_ins)

    rng = np.random.default_rng(77)
    base_feeds = {
        "r_dyn": rng.standard_normal((19, 34)).astype(np.float32) * 0.25,
        "u_in": rng.standard_normal((1, 19, 7, 32)).astype(np.float32) * 0.25,
        "a_e": rng.uniform(0.1, 1.0, size=(19, 1)).astype(np.float32),
        "dst_idx": rng.integers(0, 7, size=(19,), dtype=np.int64),
    }
    ref_in = {
        **base_feeds,
        **weights,
        ref_gmap["_seed"]: np.array(1.0, dtype=np.float32),
    }
    opt_in = {
        **base_feeds,
        **new_weights,
        opt_gmap["_seed"]: np.array(1.0, dtype=np.float32),
    }
    ref_res = execute(ref_comb, ref_in).outputs
    opt_res = execute(opt_comb, opt_in).outputs

    np.testing.assert_allclose(opt_res["out"], ref_res["out"], atol=1e-5, rtol=1e-5)
    for k in diff_ins:
        np.testing.assert_allclose(
            opt_res[f"grad_{k}"], ref_res[f"grad_{k}"], atol=1e-5, rtol=1e-5
        )


def test_receiver_moment_csr_codegen_emits_fwd_and_bwd_groups() -> None:
    """CUDA dynamic emitter lowers both forward and backward moment groups without GPU."""
    prog, weights, dyn_axes, sym_order, idx_targets = (
        _build_block_sparse_grouped_linear_scatter(with_residual=True, seed=3)
    )
    rewritten, new_weights, _ = push_post_aggregation_moment_contractions(
        prog,
        weights,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        allow_weight_folding=True,
    )
    comb, gmap = _build_primal_and_vjp(rewritten, ("u_in", "r_dyn", "a_e"))
    live_ins = {nd.attrs["name"] for nd in comb.nodes if nd.op == "input"}
    wfeeds = {k: v for k, v in new_weights.items() if k in live_ins}
    wfeeds[gmap["_seed"]] = np.array(1.0, dtype=np.float32)

    bundle = compile_dynamic_program(
        comb,
        backend="cuda",
        target="sm_120",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        weight_feeds=wfeeds,
        prefix="rm_cg_",
    )
    assert bundle.manifest["receiver_moment_fwd_groups"] == 2
    assert bundle.manifest["receiver_moment_bwd_groups"] == 2
    assert "rm_cg_rc_moment_fwd_g0" in bundle.cuda_source
    assert "rm_cg_rc_moment_bwd_g0" in bundle.cuda_source
    assert "rm_cg_auto_csr_mark" in bundle.cuda_source


@pytest.mark.parametrize(
    ("wide_smem_bwd", "gemm_precision"),
    [(False, "fp32"), (False, "bf16"), (True, "fp32")],
)
def test_receiver_moment_csr_gpu_parity_and_zero_stack(
    tmp_path: Path,
    wide_smem_bwd: bool,
    gemm_precision: str,
) -> None:
    """Real-GPU RTX parity across sorted/unsorted dst_idx, empty rows, skewed high degree, & STACK: 0."""
    arch = _detect_cuda_arch()
    if arch is None:
        pytest.skip("CUDA device or nvcc not available")
    assert arch is not None

    prog, weights, dyn_axes, sym_order, idx_targets = (
        _build_block_sparse_grouped_linear_scatter(
            with_residual=True, wide_smem_bwd=wide_smem_bwd, seed=41
        )
    )
    rewritten, new_weights, stats = push_post_aggregation_moment_contractions(
        prog,
        weights,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        allow_weight_folding=True,
    )
    assert stats.rewritten_scatters == 1

    diff_ins = ("u_in", "r_dyn", "a_e")
    ref_comb, ref_gmap = _build_primal_and_vjp(prog, diff_ins)
    opt_comb, opt_gmap = _build_primal_and_vjp(rewritten, diff_ins)

    ref_live = {nd.attrs["name"] for nd in ref_comb.nodes if nd.op == "input"}
    opt_live = {nd.attrs["name"] for nd in opt_comb.nodes if nd.op == "input"}
    ref_w = {k: v for k, v in weights.items() if k in ref_live}
    ref_w[ref_gmap["_seed"]] = np.array(1.0, dtype=np.float32)
    opt_w = {k: v for k, v in new_weights.items() if k in opt_live}
    opt_w[opt_gmap["_seed"]] = np.array(1.0, dtype=np.float32)

    ref_runner = compile_and_load(
        ref_comb,
        backend="cuda",
        target=arch,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        weight_feeds=ref_w,
        gemm_precision="fp32",
        prefix=f"rm_ref_{int(wide_smem_bwd)}_",
        cache_dir=tmp_path / "ref",
    )
    opt_runner = compile_and_load(
        opt_comb,
        backend="cuda",
        target=arch,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        weight_feeds=opt_w,
        gemm_precision=gemm_precision,
        prefix=f"rm_opt_{int(wide_smem_bwd)}_{gemm_precision}_",
        cache_dir=tmp_path / "opt",
    )
    assert opt_runner.manifest["receiver_moment_fwd_groups"] == 2
    assert opt_runner.manifest["receiver_moment_bwd_groups"] == 2

    # Verify zero stack frame on all receiver-moment kernels when cuobjdump is available.
    cuobjdump = shutil.which("cuobjdump")
    so_candidates = list((tmp_path / "opt").glob("*.so"))
    if cuobjdump is not None and so_candidates:
        res_out = subprocess.check_output(
            [cuobjdump, "--dump-resource-usage", str(so_candidates[0])],
            text=True,
            stderr=subprocess.STDOUT,
        )
        cur_fn = ""
        for line in res_out.splitlines():
            if "Function" in line:
                cur_fn = line
            if "rc_moment_" in cur_fn and "STACK:" in line:
                stack_val = int(line.split("STACK:")[1].split()[0])
                assert stack_val == 0, f"Non-zero stack on {cur_fn}: {line}"

    rng = np.random.default_rng(2026)
    n_backing = 83 if wide_smem_bwd else 34
    j_cols = 10 if wide_smem_bwd else 7
    atol = 1e-5 if gemm_precision == "fp32" else 5e-2
    rtol = 1e-5 if gemm_precision == "fp32" else 5e-2

    # Test 4 stress patterns: sorted normal, unsorted fallback, empty rows, skewed high-degree row.
    n_nodes = 48
    cases: list[tuple[str, np.ndarray]] = [
        ("sorted", np.sort(rng.integers(0, n_nodes, size=(960,), dtype=np.int64))),
        ("unsorted", rng.integers(0, n_nodes, size=(960,), dtype=np.int64)),
        (
            "empty_rows",
            np.sort(
                rng.choice(np.array([0, 3, 7, 15, 31, 47], dtype=np.int64), size=(360,))
            ),
        ),
        (
            "skewed_high_degree",
            np.sort(
                np.concatenate(
                    [
                        np.full((180,), 5, dtype=np.int64),
                        rng.integers(0, n_nodes, size=(300,), dtype=np.int64),
                    ]
                )
            ),
        ),
    ]
    for case_name, dst in cases:
        n_edges = len(dst)
        rt_feeds = {
            "r_dyn": rng.standard_normal((n_edges, n_backing)).astype(np.float32) * 0.2,
            "u_in": rng.standard_normal((1, n_edges, j_cols, 32)).astype(np.float32)
            * 0.2,
            "a_e": rng.uniform(0.05, 0.5, size=(n_edges, 1)).astype(np.float32),
            "dst_idx": dst,
        }
        ref_out = ref_runner.run(rt_feeds, sym_extents={"N": n_nodes, "E": n_edges})
        opt_out = opt_runner.run(rt_feeds, sym_extents={"N": n_nodes, "E": n_edges})
        np.testing.assert_allclose(
            opt_out["out"],
            ref_out["out"],
            atol=atol,
            rtol=rtol,
            err_msg=f"Forward mismatch on case={case_name}",
        )
        for k in diff_ins:
            np.testing.assert_allclose(
                opt_out[f"grad_{k}"],
                ref_out[f"grad_{k}"],
                atol=atol * 4.0,
                rtol=rtol,
                err_msg=f"Grad mismatch on {k} case={case_name}",
            )


def test_receiver_moment_csr_native_bf16_u_du_and_zero_stack(tmp_path: Path) -> None:
    """Computed edge U and dU use native __nv_bfloat16 storage with STACK: 0 and GPU parity."""
    from generative_compiler.tensor import ad_program

    prog, weights, dyn_axes, sym_order, idx_targets = (
        _build_block_sparse_grouped_linear_scatter(with_residual=True, seed=53)
    )
    # Wrap u_in with a computed edge activation so neither U_base nor dU_out is
    # a raw program input/output, exercising native low-precision U/dU storage.
    u_in_nd = next(
        nd for nd in prog.nodes if nd.op == "input" and nd.attrs["name"] == "u_in"
    )
    u_act = tensor_ir.add(u_in_nd, u_in_nd)
    prog_act = optimize(ad_program._rebuild(prog, {u_in_nd: u_act}))

    rewritten, new_weights, stats = push_post_aggregation_moment_contractions(
        prog_act,
        weights,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        allow_weight_folding=True,
    )
    assert stats.rewritten_scatters == 1
    assert stats.max_eliminated_k == 96

    diff_ins = ("u_in", "r_dyn", "a_e")
    ref_comb, ref_gmap = _build_primal_and_vjp(prog_act, diff_ins)
    opt_comb, opt_gmap = _build_primal_and_vjp(rewritten, diff_ins)

    ref_live = {nd.attrs["name"] for nd in ref_comb.nodes if nd.op == "input"}
    opt_live = {nd.attrs["name"] for nd in opt_comb.nodes if nd.op == "input"}
    ref_w = {k: v for k, v in weights.items() if k in ref_live}
    ref_w[ref_gmap["_seed"]] = np.array(1.0, dtype=np.float32)
    opt_w = {k: v for k, v in new_weights.items() if k in opt_live}
    opt_w[opt_gmap["_seed"]] = np.array(1.0, dtype=np.float32)

    bundle = compile_dynamic_program(
        opt_comb,
        backend="cuda",
        target="sm_120",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        weight_feeds=opt_w,
        gemm_precision="bf16",
        prefix="rm_bf16_",
    )
    assert "const __nv_bfloat16* __restrict__ U," in bundle.cuda_source
    assert "__nv_bfloat16* __restrict__ dU_out," in bundle.cuda_source

    arch = _detect_cuda_arch()
    if arch is None:
        return

    ref_runner = compile_and_load(
        ref_comb,
        backend="cuda",
        target=arch,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        weight_feeds=ref_w,
        gemm_precision="fp32",
        prefix="rm_bf16_ref_",
        cache_dir=tmp_path / "ref",
    )
    opt_runner = compile_and_load(
        opt_comb,
        backend="cuda",
        target=arch,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        weight_feeds=opt_w,
        gemm_precision="bf16",
        prefix="rm_bf16_opt_",
        cache_dir=tmp_path / "opt",
    )
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is not None and opt_runner.so_path.exists():
        res_out = subprocess.check_output(
            [cuobjdump, "--dump-resource-usage", str(opt_runner.so_path)],
            text=True,
            stderr=subprocess.STDOUT,
        )
        cur_fn = ""
        for line in res_out.splitlines():
            if "Function" in line:
                cur_fn = line
            if "rc_moment_" in cur_fn and "STACK:" in line:
                stack_val = int(line.split("STACK:")[1].split()[0])
                assert stack_val == 0, f"Non-zero stack on {cur_fn}: {line}"

    rng = np.random.default_rng(9001)
    n_nodes = 32
    dst = np.sort(rng.integers(0, n_nodes, size=(640,), dtype=np.int64))
    rt_feeds = {
        "r_dyn": rng.standard_normal((len(dst), 34)).astype(np.float32) * 0.2,
        "u_in": rng.standard_normal((1, len(dst), 7, 32)).astype(np.float32) * 0.2,
        "a_e": rng.uniform(0.05, 0.5, size=(len(dst), 1)).astype(np.float32),
        "dst_idx": dst,
    }
    ref_out = ref_runner.run(rt_feeds, sym_extents={"N": n_nodes, "E": len(dst)})
    opt_out = opt_runner.run(rt_feeds, sym_extents={"N": n_nodes, "E": len(dst)})
    np.testing.assert_allclose(opt_out["out"], ref_out["out"], atol=5e-2, rtol=5e-2)
    for k in diff_ins:
        np.testing.assert_allclose(
            opt_out[f"grad_{k}"], ref_out[f"grad_{k}"], atol=2e-1, rtol=5e-2
        )


def test_receiver_moment_csr_mode2_sentinel_band_launch_and_coalesced_dr() -> None:
    """Verify Mode 2 negative sentinel, d_row_counts, [n_lo, n_hi) band launch, and warp transpose-reduce dR."""
    prog, weights, dyn_axes, sym_order, idx_targets = (
        _build_block_sparse_grouped_linear_scatter(with_residual=True, seed=3)
    )
    opt_prog, new_weights, _ = push_post_aggregation_moment_contractions(
        prog,
        weights,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        allow_weight_folding=True,
    )
    comb, gmap = _build_primal_and_vjp(opt_prog, ("u_in", "r_dyn", "a_e"))
    live = {nd.attrs["name"] for nd in comb.nodes if nd.op == "input"}
    w_live = {k: v for k, v in new_weights.items() if k in live}
    w_live[gmap["_seed"]] = np.array(1.0, dtype=np.float32)

    bundle = compile_dynamic_program(
        comb,
        backend="cuda",
        target="sm_120",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        weight_feeds=w_live,
        gemm_precision="fp32",
        prefix="rm_m2_",
    )
    assert bundle.manifest["receiver_moment_fwd_groups"] >= 2
    assert bundle.manifest["receiver_moment_bwd_groups"] >= 2
    src = bundle.cuda_source
    # Mode 2 negative sentinel decoding in both fwd and bwd kernels.
    assert src.count("if (eff_e_base < 0)") >= 2
    assert "const std::int32_t _bn0 = -1 - eff_e_base;" in src
    # Band-aligned d_row_counts support and [n_lo, n_hi) band launch.
    assert "const std::int32_t* __restrict__ d_row_counts" in src
    assert "const std::int64_t band_nodes = n_hi - n_lo;" in src
    # Warp transpose-reduce coalesced dR store (replaces lane == 0 scalar stores).
    assert "if (lane < " in src
    # Capped grid-stride fallback avoids O(E) no-op fallback grids.
    assert "std::max(256, ctx->sm_count * 4)" in src
