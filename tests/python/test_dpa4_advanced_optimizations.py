"""Tests for advanced DPA-4c / DPA-4 compiler optimizations.

Covers:
1. Fused Tensor Core MLP relaxation (non-multiple-of-64 hidden width H=240,
   wide inputs D_IN=288 > H, and BF16 Tensor Core MMA codegen/policy).
2. CELL_AUTO compact 3D Morton (Z-order) cell indexing codegen.
3. Cross-layer shared edge-geometry builder/pass (single sqrt/envelope across hops).
4. Edge activation rematerialization (checkpointing only (N, D) node states across
   hops while recomputing (E, C) edge activations in backward VJP).
5. Multi-step ago > 0 resident MD + MLIP WhileLoopProgram / Conditional Graph driver.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from generative_compiler.mlip import (
    SharedEdgeGeometry,
    apply_conservative_amp_policy,
    build_edge_geometry_nodes,
    build_rematerialized_multihop_program,
    build_shared_edge_geometry_program,
    compile_resident_mlip_md_graph,
    pack_csr_neighbors,
)
from generative_compiler.mlip.array_api_trace import (
    ArrayApiTracer,
    build_edge_energy_and_grad_program,
)
from generative_compiler.mlip.cuda_export import _build_mlip_cuda_bridge
from generative_compiler.mlip.spec import EdgeGraphInputs, trace_edge_mlip
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    broadcast,
    compile_dynamic_program,
    constant,
    einsum,
    execute,
    exp,
    input_tensor,
    multiply,
    optimize,
    reduce_sum,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    tanh,
    transpose_program,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import pytest
    from generative_compiler.array_api.array import SymbolicArray
    from generative_compiler.mlip.array_api_trace import TracedMlipProgram
    from generative_compiler.tensor import Node


def _trace_silu_residual_mlp(
    d_in: int,
    h_width: int,
    n_layers: int = 3,
    n_trace: int = 16,
    seed: int = 17,
    clip_bound: float | None = None,
) -> TracedMlipProgram:
    """Build a multi-layer SiLU residual MLP + scalar head for dynamic CUDA lowering."""
    rng = np.random.default_rng(seed)
    tr = ArrayApiTracer(weight_min_elements=1)
    x = tr.register_input("x", (n_trace, d_in), dtype="float32", differentiable=True)
    with tr.activate():
        h = x
        for l_idx in range(n_layers):
            k_in = d_in if l_idx == 0 else h_width
            w_np = (rng.normal(size=(k_in, h_width)) * (0.5 / np.sqrt(k_in))).astype(
                np.float32
            )
            b_np = (rng.normal(size=(h_width,)) * 0.05).astype(np.float32)
            z = tr.add(
                tr.matmul(h, tr.asarray(w_np, dtype="float32")),
                tr.asarray(b_np, dtype="float32"),
            )
            # SiLU(z) = z / (1 + exp(-z)), optionally overflow-clamped like _stable_tracer_sigmoid.
            z_sig = tr.clip(z, -clip_bound, clip_bound) if clip_bound is not None else z
            sig = tr.divide(1.0, tr.add(1.0, tr.exp(tr.multiply(z_sig, -1.0))))
            y = tr.multiply(z, sig)
            h = tr.add(h, y) if l_idx > 0 else y
        w_out = (rng.normal(size=(h_width, 1)) * (0.5 / np.sqrt(h_width))).astype(
            np.float32
        )
        b_out = np.array([0.125], dtype=np.float32)
        e_atom = tr.astype(
            tr.reshape(
                tr.add(
                    tr.matmul(h, tr.asarray(w_out, dtype="float32")),
                    tr.asarray(b_out, dtype="float32"),
                ),
                (n_trace,),
            ),
            "float64",
        )
        e_tot = tr.sum(e_atom, axis=0)
    return build_edge_energy_and_grad_program(
        e_tot,
        atom_energy_node=e_atom,
        edge_vec_name="x",
        weight_feeds=tr.weights,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
    )


def test_fused_tc_mlp_unpadded_hidden_wide_input_and_bf16_codegen() -> None:
    """Verify fused TC MLP supports H=240 (H%64!=0), D_IN=288 > H, and BF16 MMA."""
    # 1. DeePMD classic H=240 with D_IN=240 under FP16 and BF16.
    traced_240 = _trace_silu_residual_mlp(d_in=240, h_width=240, n_layers=3)
    b_fp16 = compile_dynamic_program(
        traced_240.program,
        backend="cuda",
        dynamic_axes=traced_240.dynamic_axes,
        symbol_order=traced_240.symbol_order,
        weight_feeds=traced_240.weight_feeds,
        gemm_precision="fp16",
        target="sm_120",
    )
    assert b_fp16.manifest["fused_fp32_mlp"] is True
    assert "fused_mlp_fp16_mma" in b_fp16.cuda_source
    assert "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in b_fp16.cuda_source
    # Padded columns [240..255] must be masked strictly to 0 in forward & backward.
    assert "(col0 < 240)" in b_fp16.cuda_source
    assert "#include <cuda_bf16.h>" not in b_fp16.cuda_source

    b_bf16 = compile_dynamic_program(
        traced_240.program,
        backend="cuda",
        dynamic_axes=traced_240.dynamic_axes,
        symbol_order=traced_240.symbol_order,
        weight_feeds=traced_240.weight_feeds,
        gemm_precision="bf16",
        target="sm_120",
    )
    assert b_bf16.manifest["fused_fp32_mlp"] is True
    assert b_bf16.manifest["gemm_precision"] == "bf16"
    assert "#include <cuda_bf16.h>" in b_bf16.cuda_source
    assert "fused_mlp_bf16_mma" in b_bf16.cuda_source
    assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in b_bf16.cuda_source
    assert "__float2bfloat16" in b_bf16.cuda_source
    assert "(col0 < 240)" in b_bf16.cuda_source

    # Strict FP32 path now also fuses H=240 (auto-selecting exact-FP32 3xFP16 TC on
    # sm_120 and generalized padded SIMT MLP on sm_80 or GQC_FP32_TC_MLP=0),
    # while unsupported widths > 256 still fall back cleanly to cuBLAS.
    b_fp32 = compile_dynamic_program(
        traced_240.program,
        backend="cuda",
        dynamic_axes=traced_240.dynamic_axes,
        symbol_order=traced_240.symbol_order,
        weight_feeds=traced_240.weight_feeds,
        gemm_precision="fp32",
        target="sm_120",
    )
    assert b_fp32.manifest["fused_fp32_mlp"] is True
    assert (
        "fused_mlp_fp32tc_mma" in b_fp32.cuda_source
        or "fused_mlp_fp32_large" in b_fp32.cuda_source
    )
    b_fp32_sm80 = compile_dynamic_program(
        traced_240.program,
        backend="cuda",
        dynamic_axes=traced_240.dynamic_axes,
        symbol_order=traced_240.symbol_order,
        weight_feeds=traced_240.weight_feeds,
        gemm_precision="fp32",
        target="sm_80",
    )
    assert b_fp32_sm80.manifest["fused_fp32_mlp"] is True
    assert "fused_mlp_fp32_large" in b_fp32_sm80.cuda_source
    traced_320 = _trace_silu_residual_mlp(d_in=320, h_width=320, n_layers=3)
    b_fp32_320 = compile_dynamic_program(
        traced_320.program,
        backend="cuda",
        dynamic_axes=traced_320.dynamic_axes,
        symbol_order=traced_320.symbol_order,
        weight_feeds=traced_320.weight_feeds,
        gemm_precision="fp32",
        target="sm_120",
    )
    assert b_fp32_320.manifest["fused_fp32_mlp"] is False

    # 2. Wide input D_IN=288 > H=240 (H_PAD=256, ACT_STRIDE=320, 2 backward chunks).
    traced_wide = _trace_silu_residual_mlp(d_in=288, h_width=240, n_layers=3)
    b_wide_bf16 = compile_dynamic_program(
        traced_wide.program,
        backend="cuda",
        dynamic_axes=traced_wide.dynamic_axes,
        symbol_order=traced_wide.symbol_order,
        weight_feeds=traced_wide.weight_feeds,
        gemm_precision="bf16",
        target="sm_120",
    )
    assert b_wide_bf16.manifest["fused_fp32_mlp"] is True
    assert "chunk 0/2" in b_wide_bf16.cuda_source
    assert "chunk 1/2" in b_wide_bf16.cuda_source
    assert "BM * 320" in b_wide_bf16.cuda_source

    # 3. Conservative AMP policy accepts bf16.
    amp_bf16 = apply_conservative_amp_policy(
        traced_240.program, compute_precision="bf16"
    )
    assert amp_bf16.gemm_precision == "bf16"
    assert amp_bf16.energy_dtype == "float64"


def test_cell_auto_morton_z_order_and_bf16_bridge_codegen() -> None:
    """Verify CELL_AUTO emits compact zero-bloat 3D Morton cell indexing and BF16 bridge."""
    w0 = np.ones((4, 64), dtype=np.float32) * 0.05
    w1 = np.ones((64, 64), dtype=np.float32) * 0.05
    w2 = np.ones((64, 1), dtype=np.float32) * 0.05

    def _pot(graph: EdgeGraphInputs) -> tuple[SymbolicArray, SymbolicArray]:
        xp = graph.xp
        r = xp.sqrt(
            xp.add(
                xp.sum(
                    xp.multiply(graph.edge_vec, graph.edge_vec), axis=-1, keepdims=True
                ),
                1e-6,
            )
        )
        feat = xp.concat(
            [
                r,
                xp.multiply(r, r),
                xp.exp(xp.multiply(r, -0.5)),
                xp.exp(xp.multiply(r, -1.0)),
            ],
            axis=1,
        )
        agg = xp.scatter_add(
            xp.zeros((graph.n_atoms, 4), dtype="float32"), graph.dst_idx, feat, axis=0
        )
        h0 = xp.tanh(xp.matmul(agg, xp.asarray(w0, dtype="float32")))
        h1 = xp.tanh(xp.matmul(h0, xp.asarray(w1, dtype="float32")))
        ae = xp.astype(
            xp.reshape(
                xp.matmul(h1, xp.asarray(w2, dtype="float32")), (graph.n_atoms,)
            ),
            "float64",
        )
        return xp.sum(ae), ae

    traced, spec = trace_edge_mlip(
        _pot,
        rcut=3.5,
        species=("H", "O"),
        architecture="morton-bf16",
        edge_dtype="float32",
    )
    bundle = compile_dynamic_program(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        gemm_precision="bf16",
        target="sm_120",
    )
    assert "#include <cuda_bf16.h>" in bundle.cuda_source
    assert "CUDA_R_16BF" in bundle.cuda_source

    bridge = _build_mlip_cuda_bridge(
        spec,
        bundle.manifest,
        model_id="morton_bf16",
        precision_mode="bf16",
        species=("H", "O"),
    )
    assert "cell_morton3_key" in bridge
    assert "cell_part1by2_u32" in bridge
    assert "d_cell_lin_to_morton" in bridge
    assert "cached_cell_nc" in bridge
    assert '"bf16"' in bridge


def test_shared_edge_geometry_program_reuse_and_grad_parity() -> None:
    """Verify cross-layer shared edge geometry eliminates redundant sqrt/envelope ops with exact AD."""
    rng = np.random.default_rng(7)
    n_atoms, n_edges, d_dim, n_layers = 6, 18, 4, 3
    r_cut, r_smth = 4.0, 1.5

    w_layers = [rng.normal(size=(d_dim, d_dim)) * 0.25 for _ in range(n_layers)]
    u_layers = [rng.normal(size=(3, d_dim)) * 0.2 for _ in range(n_layers)]
    w_out_np = rng.normal(size=(d_dim,)) * 0.3

    def _make_layer(l_idx: int) -> Callable[[Node, SharedEdgeGeometry, int], Node]:
        def _layer(h: Node, geom: SharedEdgeGeometry, _idx: int) -> Node:
            n_i, d_i = h.spec.indices
            f_i = Index("f", d_i.space)
            e_i = geom.r.spec.indices[0]
            xyz_i = geom.u_xyz.spec.indices[1]
            w_m = input_tensor(
                f"W_{l_idx}", TensorSpec((d_i, f_i), dtype="float64", role="input")
            )
            w_u = input_tensor(
                f"U_{l_idx}", TensorSpec((xyz_i, f_i), dtype="float64", role="input")
            )
            assert geom.edge_src is not None and geom.edge_dst is not None
            hs = runtime_indexed_select(h, ((0, geom.edge_src),), e_i)
            msg = add(
                einsum("ed,df->ef", hs, w_m),
                einsum("ea,af->ef", geom.u_xyz, w_u),
            )
            gated = multiply(
                broadcast(geom.env, (e_i, d_i), (0,)),
                tanh(multiply(msg, broadcast(geom.r, (e_i, d_i), (0,)))),
            )
            agg = runtime_indexed_scatter_add(gated, ((0, geom.edge_dst),), (n_i, d_i))
            return add(h, agg)

        return _layer

    def _readout(h: Node, _geom: SharedEdgeGeometry) -> Node:
        _, d_i = h.spec.indices
        wo = input_tensor("W_out", TensorSpec((d_i,), dtype="float64", role="input"))
        return reduce_sum(einsum("nd,d->n", h, wo), (0,))

    shared_prog = build_shared_edge_geometry_program(
        [_make_layer(i) for i in range(n_layers)],
        n_atoms=n_atoms,
        n_edges=n_edges,
        node_dim=d_dim,
        r_cut=r_cut,
        r_smth=r_smth,
        dtype="float64",
        readout_builder=_readout,
        include_geometry_outputs=True,
    )

    # Compare against naive per-layer recomputed geometry (distinct eps/ops or separate nodes).
    n_i = Index("n", IndexSpace(f"_array_extent_{n_atoms}", "matrix", n_atoms))
    e_i = Index("e", IndexSpace(f"_array_extent_{n_edges}", "matrix", n_edges))
    d_i = Index("d", IndexSpace(f"_array_extent_{d_dim}", "matrix", d_dim))
    xyz_i = Index("c", IndexSpace("_array_extent_3", "matrix", 3))
    ev = input_tensor(
        "edge_vec",
        TensorSpec(
            (e_i, xyz_i), dtype="float64", role="parameter", differentiable=True
        ),
    )
    h_n = input_tensor(
        "h0",
        TensorSpec((n_i, d_i), dtype="float64", role="parameter", differentiable=True),
    )
    es = input_tensor("edge_src", TensorSpec((e_i,), dtype="int64", role="input"))
    ed = input_tensor("edge_dst", TensorSpec((e_i,), dtype="int64", role="input"))
    for l_idx in range(n_layers):
        # Naive unoptimized per-layer geometry construction.
        g_l = build_edge_geometry_nodes(
            ev, r_cut=r_cut, r_smth=r_smth, edge_src=es, edge_dst=ed
        )
        h_n = _make_layer(l_idx)(h_n, g_l, l_idx)
    naive_prog_raw = Program({"energy": _readout(h_n, g_l), "h_final": h_n})

    # Shared program has exactly 1 sqrt node vs n_layers in naive unshared construction.
    shared_sqrts = sum(1 for nd in shared_prog.live_nodes if nd.op == "sqrt")
    naive_sqrts = sum(1 for nd in naive_prog_raw.live_nodes if nd.op == "sqrt")
    assert shared_sqrts == 1
    assert naive_sqrts == n_layers
    assert len(shared_prog.live_nodes) < len(naive_prog_raw.live_nodes)

    # Numerical forward & Reverse-AD parity + cutoff boundary verification.
    edge_vec = rng.normal(size=(n_edges, 3)) * 1.4
    edge_vec[0] = np.array([0.8, 0.0, 0.0])  # inside r_smth -> env == 1.0
    edge_vec[1] = np.array([4.5, 0.0, 0.0])  # outside r_cut -> env == 0.0
    feeds = {
        "edge_vec": edge_vec,
        "h0": rng.normal(size=(n_atoms, d_dim)),
        "edge_src": rng.integers(0, n_atoms, size=(n_edges,), dtype=np.int64),
        "edge_dst": rng.integers(0, n_atoms, size=(n_edges,), dtype=np.int64),
        "W_out": w_out_np,
        **{f"W_{i}": w_layers[i] for i in range(n_layers)},
        **{f"U_{i}": u_layers[i] for i in range(n_layers)},
    }
    out_sh = execute(shared_prog, feeds).outputs
    out_nv = execute(naive_prog_raw, feeds).outputs
    np.testing.assert_allclose(out_sh["energy"], out_nv["energy"], atol=1e-12)
    np.testing.assert_allclose(out_sh["h_final"], out_nv["h_final"], atol=1e-12)
    np.testing.assert_allclose(out_sh["env"][0], 1.0, atol=1e-12)
    np.testing.assert_allclose(out_sh["env"][1], 0.0, atol=1e-12)

    # Reverse-AD edge_vec gradient parity against finite differences.
    vjp_sh = transpose_program(
        shared_prog,
        ("energy",),
        inputs=("edge_vec",),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    seed_nm = next(iter(vjp_sh.input_map))
    grad_nm = next(g for g, o in vjp_sh.output_map.items() if o == "edge_vec")
    g_ev = execute(vjp_sh.program, {**feeds, seed_nm: np.array(1.0)}).outputs[grad_nm]

    eps_fd = 1e-6
    g_fd = np.zeros_like(edge_vec)
    for e_k in range(min(5, n_edges)):
        for c_k in range(3):
            ev_p = edge_vec.copy()
            ev_p[e_k, c_k] += eps_fd
            ev_m = edge_vec.copy()
            ev_m[e_k, c_k] -= eps_fd
            ep = float(
                execute(shared_prog, {**feeds, "edge_vec": ev_p}).outputs["energy"]
            )
            em = float(
                execute(shared_prog, {**feeds, "edge_vec": ev_m}).outputs["energy"]
            )
            g_fd[e_k, c_k] = (ep - em) / (2.0 * eps_fd)
    np.testing.assert_allclose(g_ev[:5], g_fd[:5], atol=1e-6)


def test_rematerialized_multihop_program_exact_grad_and_memory_savings(
    tmp_path: Path,
) -> None:
    """Verify node-only checkpointed multi-hop VJP matches naive unrolled AD with smaller footprint."""
    rng = np.random.default_rng(101)
    n_layers, n_atoms, n_edges, node_dim, edge_ch = 4, 8, 40, 6, 16
    r_cut, r_smth = 4.5, 1.5

    remat = build_rematerialized_multihop_program(
        n_layers=n_layers,
        n_atoms=n_atoms,
        n_edges=n_edges,
        node_dim=node_dim,
        edge_channels=edge_ch,
        r_cut=r_cut,
        r_smth=r_smth,
        dtype="float64",
    )
    h0 = rng.normal(size=(n_atoms, node_dim)) * 0.4
    edge_vec = rng.normal(size=(n_edges, 3)) * 1.2
    edge_src = rng.integers(0, n_atoms, size=(n_edges,), dtype=np.int64)
    edge_dst = rng.integers(0, n_atoms, size=(n_edges,), dtype=np.int64)
    w_msg = rng.normal(size=(n_layers, node_dim, edge_ch)) * 0.2
    w_dir = rng.normal(size=(n_layers, 3, edge_ch)) * 0.2
    w_rad = rng.normal(size=(n_layers, edge_ch)) * 0.2
    w_upd = rng.normal(size=(n_layers, edge_ch, node_dim)) * 0.2
    w_out = rng.normal(size=(node_dim,)) * 0.3

    # Naive unrolled reference via single global transpose_program.
    unrolled = remat.to_unrolled_program()
    unrolled_feeds = {
        "h0": h0,
        "edge_vec": edge_vec,
        "edge_src": edge_src,
        "edge_dst": edge_dst,
        "w_out": w_out,
        **{f"w_msg_{l}": w_msg[l] for l in range(n_layers)},
        **{f"w_dir_{l}": w_dir[l] for l in range(n_layers)},
        **{f"w_rad_{l}": w_rad[l] for l in range(n_layers)},
        **{f"w_upd_{l}": w_upd[l] for l in range(n_layers)},
    }
    diff_inputs = (
        "h0",
        "edge_vec",
        "w_out",
        *[f"w_msg_{l}" for l in range(n_layers)],
        *[f"w_dir_{l}" for l in range(n_layers)],
        *[f"w_rad_{l}" for l in range(n_layers)],
        *[f"w_upd_{l}" for l in range(n_layers)],
    )
    ref_fwd = execute(unrolled, unrolled_feeds).outputs
    ref_vjp = transpose_program(
        unrolled,
        ("energy",),
        inputs=diff_inputs,
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    seed_nm = next(iter(ref_vjp.input_map))
    ref_grads = execute(
        ref_vjp.program, {**unrolled_feeds, seed_nm: np.array(1.0)}
    ).outputs
    gmap = {orig: gname for gname, orig in ref_vjp.output_map.items()}

    # 1. Node-only checkpointing (checkpoint_every=1): saves only (N, D) per hop, 0 (E, C).
    res1 = remat.value_and_grad(
        h0=h0,
        edge_vec=edge_vec,
        edge_src=edge_src,
        edge_dst=edge_dst,
        w_msg=w_msg,
        w_dir=w_dir,
        w_rad=w_rad,
        w_upd=w_upd,
        w_out=w_out,
        checkpoint_every=1,
    )
    np.testing.assert_allclose(res1.energy, float(ref_fwd["energy"]), atol=1e-12)
    np.testing.assert_allclose(res1.h_final, ref_fwd["h_final"], atol=1e-12)
    np.testing.assert_allclose(res1.grad_h0, ref_grads[gmap["h0"]], atol=1e-11)
    np.testing.assert_allclose(
        res1.grad_edge_vec, ref_grads[gmap["edge_vec"]], atol=1e-11
    )
    np.testing.assert_allclose(res1.grad_w_out, ref_grads[gmap["w_out"]], atol=1e-11)
    for l_idx in range(n_layers):
        np.testing.assert_allclose(
            res1.grad_layer_weights["w_msg"][l_idx],
            ref_grads[gmap[f"w_msg_{l_idx}"]],
            atol=1e-11,
        )
        np.testing.assert_allclose(
            res1.grad_layer_weights["w_dir"][l_idx],
            ref_grads[gmap[f"w_dir_{l_idx}"]],
            atol=1e-11,
        )
        np.testing.assert_allclose(
            res1.grad_layer_weights["w_rad"][l_idx],
            ref_grads[gmap[f"w_rad_{l_idx}"]],
            atol=1e-11,
        )
        np.testing.assert_allclose(
            res1.grad_layer_weights["w_upd"][l_idx],
            ref_grads[gmap[f"w_upd_{l_idx}"]],
            atol=1e-11,
        )
    assert res1.checkpoints_stored == n_layers
    assert res1.saved_node_bytes < res1.naive_edge_activation_bytes
    assert res1.memory_reduction_ratio > 20.0

    # 2. O(sqrt(L)) node checkpointing (checkpoint_every=2) on native CPU backend!
    res2 = remat.value_and_grad(
        h0=h0,
        edge_vec=edge_vec,
        edge_src=edge_src,
        edge_dst=edge_dst,
        w_msg=w_msg,
        w_dir=w_dir,
        w_rad=w_rad,
        w_upd=w_upd,
        w_out=w_out,
        checkpoint_every=2,
        backend="cpu",
        cache_dir=str(tmp_path),
    )
    assert res2.checkpoints_stored == 2
    assert res2.recomputed_steps > 0
    assert res2.saved_node_bytes == res1.saved_node_bytes // 2
    np.testing.assert_allclose(res2.grad_edge_vec, res1.grad_edge_vec, atol=1e-11)
    np.testing.assert_allclose(res2.grad_h0, res1.grad_h0, atol=1e-11)


def _build_smooth_cutoff_pair_energy(max_edges: int, r_cut: float = 3.2) -> Program:
    """Smooth repulsive+attractive C^2-cutoff pair potential for NVE MD tests."""
    e_i = Index("e", IndexSpace(f"_array_extent_{max_edges}", "matrix", max_edges))
    c_i = Index("c", IndexSpace("_array_extent_3", "matrix", 3))
    dr = input_tensor(
        "dr",
        TensorSpec((e_i, c_i), dtype="float64", role="parameter", differentiable=True),
    )
    geom = build_edge_geometry_nodes(dr, r_cut=r_cut, r_smth=1.2, eps=1e-8)
    # Soft Morse-like pair energy modulated by C^2 envelope env(r):
    # E_e = env(r) * (exp(-1.2 * (r - 1.5)) - 0.6 * exp(-0.6 * (r - 1.5)))
    r0_b = broadcast(
        constant("3/2", TensorSpec(dtype="float64", role="constant")), (e_i,), ()
    )
    diff_r = add(geom.r, r0_b, coefficients=(1, -1))
    zero_e = broadcast(
        constant(0, TensorSpec(dtype="float64", role="constant")), (e_i,), ()
    )
    t1 = exp(add(zero_e, diff_r, coefficients=(0, "-6/5")))
    t2 = exp(add(zero_e, diff_r, coefficients=(0, "-3/5")))
    pair_e = multiply(geom.env, add(t1, t2, coefficients=(1, "-3/5")))
    return optimize(Program({"energy": reduce_sum(pair_e, (0,))}))


def test_resident_mlip_md_while_loop_cpu_nve_and_skin_rebuild(tmp_path: Path) -> None:
    """Verify resident multi-step ago > 0 MD + MLIP loop conserves NVE energy & rebuilds on skin."""
    rng = np.random.default_rng(2026)
    n_atoms = 8
    max_edges = 64
    cutoff = 3.2
    skin = 0.25  # Small skin forces multiple ago > 0 bursts and >=1 skin-triggered rebuild.
    box = np.array([8.0, 8.0, 8.0], dtype=np.float64)
    dt = 0.005

    # Well-separated 2x2x2 lattice inside box/2 > cutoff + skin so MIC is exact.
    grid = np.array(
        [[x, y, z] for x in (2.0, 4.5) for y in (2.0, 4.5) for z in (2.0, 4.5)],
        dtype=np.float64,
    )
    r0 = grid + rng.normal(scale=0.12, size=(n_atoms, 3))
    v0 = rng.normal(scale=1.5, size=(n_atoms, 3))
    v0 -= np.mean(v0, axis=0, keepdims=True)
    inv_mass = np.ones((n_atoms,), dtype=np.float64)

    e_prog = _build_smooth_cutoff_pair_energy(max_edges=max_edges, r_cut=cutoff)
    md = compile_resident_mlip_md_graph(
        e_prog,
        n_atoms=n_atoms,
        max_edges=max_edges,
        dt=dt,
        max_steps=16,
        dtype="float64",
        backend="cpu",
        cache_dir=str(tmp_path),
    )
    try:
        traj = md.run_trajectory(
            r0,
            v0,
            inv_mass,
            cutoff=cutoff,
            skin=skin,
            total_steps=40,
            box=box,
            max_steps_per_burst=16,
        )
        assert traj.total_steps == 40
        assert traj.n_rebuilds >= 2
        assert any(b > 1 for b in traj.burst_steps)
        # Symplectic Velocity-Verlet NVE energy conservation across rebuilds.
        np.testing.assert_allclose(
            traj.final_total_energy, traj.initial_total_energy, atol=5e-4
        )

        # Verify single burst matches exact step-by-step reference Velocity-Verlet!
        nl = pack_csr_neighbors(r0, cutoff + skin, box=box, half_list=True)
        src, dst, shift, mask = md._pack_nlist(r0, cutoff, skin, box)
        assert nl.edge_src.size <= max_edges
        _, f0 = md.evaluate_energy_forces(
            r0, src, dst, edge_shift=shift, edge_mask=mask
        )
        burst = md.run_burst(
            r=r0,
            v=v0,
            f=f0,
            r_ref=r0,
            inv_mass=inv_mass,
            half_skin_sq=(0.5 * skin) ** 2,
            edge_src=src,
            edge_dst=dst,
            edge_shift=shift,
            edge_mask=mask,
            max_steps=5,
        )
        r_ref_sim, v_ref_sim, f_ref_sim = r0.copy(), v0.copy(), f0.copy()
        for _ in range(burst.steps):
            v_half = v_ref_sim + 0.5 * dt * f_ref_sim * inv_mass[:, None]
            r_ref_sim = r_ref_sim + dt * v_half
            _, f_ref_sim = md.evaluate_energy_forces(
                r_ref_sim, src, dst, edge_shift=shift, edge_mask=mask
            )
            v_ref_sim = v_half + 0.5 * dt * f_ref_sim * inv_mass[:, None]
        np.testing.assert_allclose(burst.r, r_ref_sim, atol=1e-12)
        np.testing.assert_allclose(burst.v, v_ref_sim, atol=1e-12)
        np.testing.assert_allclose(burst.f, f_ref_sim, atol=1e-12)

        # Verify periodic 3D Morton atom reordering reproduces exact trajectory
        # and restores original atom indices cleanly.
        traj_morton = md.run_trajectory(
            r0,
            v0,
            inv_mass,
            cutoff=cutoff,
            skin=skin,
            total_steps=40,
            box=box,
            max_steps_per_burst=16,
            morton_reorder_interval=1,
        )
        assert traj_morton.total_steps == 40
        np.testing.assert_allclose(traj_morton.r, traj.r, atol=1e-10)
        np.testing.assert_allclose(traj_morton.v, traj.v, atol=1e-10)
        np.testing.assert_allclose(
            traj_morton.final_total_energy, traj.final_total_energy, atol=1e-10
        )
    finally:
        md.close()


def test_fp8_tc_mlp_codegen_and_sm80_fallback() -> None:
    """Verify FP8 (e4m3) TC MMA codegen on sm_89+/sm_120 and clean BF16 fallback on sm_80."""
    traced_288 = _trace_silu_residual_mlp(d_in=288, h_width=240, n_layers=3)
    b_fp8 = compile_dynamic_program(
        traced_288.program,
        backend="cuda",
        dynamic_axes=traced_288.dynamic_axes,
        symbol_order=traced_288.symbol_order,
        weight_feeds=traced_288.weight_feeds,
        target="sm_120",
        gemm_precision="fp8",
    )
    assert "#include <cuda_fp8.h>" in b_fp8.cuda_source
    assert "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32" in b_fp8.cuda_source
    assert "fused_mlp_fp8_mma" in b_fp8.cuda_source
    assert "fp8_compute_wscale" in b_fp8.cuda_source
    assert b_fp8.manifest["cublas_gemm_count"] == 0

    # On sm_80 (Ampere, lacks native e4m3 MMA), gemm_precision="fp8" falls back to BF16 MMA.
    b_sm80 = compile_dynamic_program(
        traced_288.program,
        backend="cuda",
        dynamic_axes=traced_288.dynamic_axes,
        symbol_order=traced_288.symbol_order,
        weight_feeds=traced_288.weight_feeds,
        target="sm_80",
        gemm_precision="fp8",
    )
    assert "fused_mlp_bf16_mma" in b_sm80.cuda_source
    assert "fused_mlp_fp8_mma" not in b_sm80.cuda_source

    amp_fp8 = apply_conservative_amp_policy(traced_288.program, compute_precision="fp8")
    assert amp_fp8.gemm_precision == "fp8"
    assert amp_fp8.energy_dtype == "float64"


def test_dpa4c_half_list_symmetry_codegen() -> None:
    """Verify DPA-4c CSR edge fusion emits chessboard half-list geometric/spline symmetry kernels."""
    import math

    from generative_compiler.mlip.array_api_trace import tabulate_1d_subprogram

    c0 = 8

    def _rad_fn(tr: ArrayApiTracer, r_1d: SymbolicArray) -> SymbolicArray:
        n = int(r_1d.shape[0])
        s = tr.maximum(tr.subtract(1.0, tr.divide(r_1d, 3.5)), 0.0)
        env = tr.multiply(tr.multiply(s, s), s)
        cols = [tr.reshape(env, (n, 1))]
        for k in range(c0):
            c = (
                tr.sin(tr.multiply(r_1d, 0.5 * (k + 1)))
                if k % 2 == 0
                else tr.cos(tr.multiply(r_1d, 0.5 * (k + 1)))
            )
            cols.append(tr.reshape(c, (n, 1)))
        return tr.concat(cols, axis=-1)

    coeffs, lower, inv_step = tabulate_1d_subprogram(
        _rad_fn, lower=0.0, upper=3.6, step=0.05, dtype="float32"
    )
    rng = np.random.default_rng(5)
    sc_tbl = rng.uniform(0.5, 1.5, size=(2, 2, c0)).astype(np.float32)
    sh_tbl = rng.normal(0.0, 0.1, size=(2, 2, c0)).astype(np.float32)
    out_w = 2 + c0 + 3 * c0 + 5 * c0
    w1 = rng.normal(0.0, 0.1, size=(out_w, 32)).astype(np.float32)
    w2 = rng.normal(0.0, 0.1, size=(32, 1)).astype(np.float32)

    def _dpa4c_fn(graph: EdgeGraphInputs) -> tuple[SymbolicArray, SymbolicArray]:
        xp = graph.xp
        ev = graph.edge_vec
        e_len = graph.n_edges
        r = xp.sqrt(xp.add(xp.sum(xp.multiply(ev, ev), axis=-1), 1.0e-12))
        u = xp.multiply(ev, xp.reshape(xp.divide(1.0, r), (e_len, 1)))
        ux, uy, uz = u[:, 0:1], u[:, 1:2], u[:, 2:3]
        spl = xp.cubic_spline_1d(
            r, xp.asarray(coeffs, dtype="float32"), lower=lower, inv_step=inv_step
        )
        env, rad = spl[:, 0:1], spl[:, 1 : 1 + c0]
        sc = xp.indexed_select(
            xp.asarray(sc_tbl, dtype="float32"),
            ((0, graph.dst_type_e), (1, graph.src_type_e)),
        )
        sh = xp.indexed_select(
            xp.asarray(sh_tbl, dtype="float32"),
            ((0, graph.dst_type_e), (1, graph.src_type_e)),
        )
        amp = xp.multiply(xp.add(xp.multiply(rad, sc), sh), env)
        env2 = xp.multiply(env, env)
        env4 = xp.multiply(env2, env2)
        s3 = math.sqrt(3.0)
        deg1 = xp.reshape(
            xp.multiply(
                xp.reshape(xp.concat([ux, uy, uz], axis=-1), (e_len, 3, 1)),
                xp.reshape(amp, (e_len, 1, c0)),
            ),
            (e_len, 3 * c0),
        )
        h2 = xp.concat(
            [
                xp.multiply(s3, xp.multiply(ux, uy)),
                xp.multiply(s3, xp.multiply(uy, uz)),
                xp.multiply(
                    0.5, xp.subtract(xp.multiply(3.0, xp.multiply(uz, uz)), 1.0)
                ),
                xp.multiply(s3, xp.multiply(ux, uz)),
                xp.multiply(
                    0.5 * s3, xp.subtract(xp.multiply(ux, ux), xp.multiply(uy, uy))
                ),
            ],
            axis=-1,
        )
        deg2 = xp.reshape(
            xp.multiply(xp.reshape(h2, (e_len, 5, 1)), xp.reshape(amp, (e_len, 1, c0))),
            (e_len, 5 * c0),
        )
        payload = xp.concat(
            [env2, env4, amp, xp.multiply(xp.concat([deg1, deg2], axis=-1), env)],
            axis=-1,
        )
        nf = xp.scatter_add(
            xp.zeros((graph.n_atoms, out_w), dtype="float32"),
            graph.dst_idx,
            payload,
            axis=0,
        )
        ae = xp.astype(
            xp.reshape(
                xp.matmul(
                    xp.tanh(xp.matmul(nf, xp.asarray(w1, dtype="float32"))),
                    xp.asarray(w2, dtype="float32"),
                ),
                (graph.n_atoms,),
            ),
            "float64",
        )
        return xp.sum(ae), ae

    traced, _ = trace_edge_mlip(
        _dpa4c_fn,
        rcut=3.5,
        species=("H", "O"),
        architecture="dpa4c-hl",
        edge_dtype="float32",
    )
    bundle = compile_dynamic_program(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target="sm_120",
        gemm_precision="fp16",
    )
    assert bundle.manifest["csr_edge_fused"] is True
    assert "csr_edge_fwd_half_kernel" in bundle.cuda_source
    assert "csr_edge_bwd_half_kernel" in bundle.cuda_source
    assert "GQC_CSR_HALF_LIST" in bundle.cuda_source
    assert "int32_t is_half_list = 0;" in bundle.cuda_source
    assert "csr_edge_fwd_half_kernel<1, true>" in bundle.cuda_source
    assert "csr_edge_bwd_half_kernel<1, false, false, true>" in bundle.cuda_source


def test_strict_fp32_generalized_simt_and_3xfp16_tc_mlp_codegen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify strict-FP32 fused MLP supports H=240, D_IN=288>H, L<=6, and arch-aware 3xFP16 TC."""
    # 1. Classic DeePMD/DPA-4c shape (288 -> 240, L=3) with GQC_FP32_TC_MLP=0 (or sm_86):
    #    must emit generalized strict-FP32 SIMT fused MLP with zero cuBLAS GEMMs.
    traced_288 = _trace_silu_residual_mlp(d_in=288, h_width=240, n_layers=3)
    monkeypatch.setenv("GQC_FP32_TC_MLP", "0")
    b_simt = compile_dynamic_program(
        traced_288.program,
        backend="cuda",
        dynamic_axes=traced_288.dynamic_axes,
        symbol_order=traced_288.symbol_order,
        weight_feeds=traced_288.weight_feeds,
        gemm_precision="fp32",
        target="sm_120",
    )
    assert b_simt.manifest["fused_fp32_mlp"] is True
    assert b_simt.manifest["cublas_gemm_count"] == 0
    assert "fused_mlp_fp32_large" in b_simt.cuda_source
    assert "mlp_pack_fp32_w" in b_simt.cuda_source
    assert "mlp_pack_fp32_wt" in b_simt.cuda_source
    assert "Bwd Layer 0 chunk 1/2" in b_simt.cuda_source
    assert "chunk_npad=32" in b_simt.cuda_source
    # Small-N scratch allocation guard must cover n_nodes > 0 (not > 1536) for L>=5.
    traced_l5 = _trace_silu_residual_mlp(d_in=288, h_width=240, n_layers=5)
    b_l5 = compile_dynamic_program(
        traced_l5.program,
        backend="cuda",
        dynamic_axes=traced_l5.dynamic_axes,
        symbol_order=traced_l5.symbol_order,
        weight_feeds=traced_l5.weight_feeds,
        gemm_precision="fp32",
        target="sm_120",
    )
    assert b_l5.manifest["fused_fp32_mlp"] is True
    assert b_l5.manifest["cublas_gemm_count"] == 0
    assert "if (next_extents[0] > 0)" in b_l5.cuda_source

    # 2. Hopper/Ada/Blackwell (sm_89 / sm_90 / sm_100 / sm_120) auto-selects exact-FP32 3xFP16 TC MMA,
    #    while sm_86 defaults to generalized SIMT FP32.
    monkeypatch.delenv("GQC_FP32_TC_MLP", raising=False)
    b_sm86 = compile_dynamic_program(
        traced_288.program,
        backend="cuda",
        dynamic_axes=traced_288.dynamic_axes,
        symbol_order=traced_288.symbol_order,
        weight_feeds=traced_288.weight_feeds,
        gemm_precision="fp32",
        target="sm_86",
    )
    assert "fused_mlp_fp32_large" in b_sm86.cuda_source
    for tc_arch in ("sm_89", "sm_90", "sm_120"):
        b_tc_auto = compile_dynamic_program(
            traced_288.program,
            backend="cuda",
            dynamic_axes=traced_288.dynamic_axes,
            symbol_order=traced_288.symbol_order,
            weight_feeds=traced_288.weight_feeds,
            gemm_precision="fp32",
            target=tc_arch,
        )
        assert b_tc_auto.manifest["fused_fp32_mlp"] is True
        assert b_tc_auto.manifest["cublas_gemm_count"] == 0
        assert "fused_mlp_fp32tc_mma" in b_tc_auto.cuda_source
        assert "fp32tc_pow2_scale" in b_tc_auto.cuda_source
        assert "mlp_fp32tc_find_w_scale" in b_tc_auto.cuda_source
        assert (
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in b_tc_auto.cuda_source
        )

    # 3. Explicit GQC_FP32_TC_MLP=1 override works on sm_86 too, and empty string
    #    falls back cleanly to "auto" on sm_90.
    monkeypatch.setenv("GQC_FP32_TC_MLP", "1")
    b_tc_override = compile_dynamic_program(
        traced_288.program,
        backend="cuda",
        dynamic_axes=traced_288.dynamic_axes,
        symbol_order=traced_288.symbol_order,
        weight_feeds=traced_288.weight_feeds,
        gemm_precision="fp32",
        target="sm_86",
    )
    assert "fused_mlp_fp32tc_mma" in b_tc_override.cuda_source
    monkeypatch.setenv("GQC_FP32_TC_MLP", "")
    b_h100_empty = compile_dynamic_program(
        traced_288.program,
        backend="cuda",
        dynamic_axes=traced_288.dynamic_axes,
        symbol_order=traced_288.symbol_order,
        weight_feeds=traced_288.weight_feeds,
        gemm_precision="fp32",
        target="sm_90",
    )
    assert "fused_mlp_fp32tc_mma" in b_h100_empty.cuda_source

    # 4. 48 KB SMEM target with H=256, L=4 must not crash in small_configs_fit.
    import dataclasses

    from generative_compiler.common.cuda_target import cuda_target_info
    from generative_compiler.tensor.cuda_plan import plan_cuda
    from generative_compiler.tensor.cuda_resident_dynamic_emit import (
        pack_cuda_resident_dynamic_bundle,
    )

    traced_256_l4 = _trace_silu_residual_mlp(d_in=256, h_width=256, n_layers=4)
    low_smem_tgt = dataclasses.replace(
        cuda_target_info("sm_75"), shared_memory_per_block_optin=49152
    )
    plan_low = plan_cuda(traced_256_l4.program, low_smem_tgt)
    b_low = pack_cuda_resident_dynamic_bundle(
        plan_low,
        dynamic_axes=traced_256_l4.dynamic_axes,
        symbol_order=traced_256_l4.symbol_order,
        weight_feeds=traced_256_l4.weight_feeds,
        gemm_precision="fp32",
    )
    assert b_low.manifest["fused_fp32_mlp"] is False


def test_cell_auto_native_half_csr_bridge_codegen() -> None:
    """Verify CELL_AUTO emits pre-filtered chessboard Half-CSR and CUDA Graph cache keying."""
    import math

    from generative_compiler.mlip.array_api_trace import tabulate_1d_subprogram

    c0 = 8

    def _rad_fn(tr: ArrayApiTracer, r_1d: SymbolicArray) -> SymbolicArray:
        n = int(r_1d.shape[0])
        s = tr.maximum(tr.subtract(1.0, tr.divide(r_1d, 3.5)), 0.0)
        env = tr.multiply(tr.multiply(s, s), s)
        cols = [tr.reshape(env, (n, 1))]
        for k in range(c0):
            c = tr.sin(tr.multiply(r_1d, 0.5 * (k + 1)))
            cols.append(tr.reshape(c, (n, 1)))
        return tr.concat(cols, axis=-1)

    coeffs, lower, inv_step = tabulate_1d_subprogram(
        _rad_fn, lower=0.0, upper=3.6, step=0.05, dtype="float32"
    )
    rng = np.random.default_rng(11)
    sc_tbl = rng.uniform(0.5, 1.5, size=(2, 2, c0)).astype(np.float32)
    sh_tbl = rng.normal(0.0, 0.1, size=(2, 2, c0)).astype(np.float32)
    out_w = 2 + c0 + 3 * c0 + 5 * c0
    w1 = rng.normal(0.0, 0.1, size=(out_w, 64)).astype(np.float32)
    w2 = rng.normal(0.0, 0.1, size=(64, 1)).astype(np.float32)

    def _dpa4c_fn(graph: EdgeGraphInputs) -> tuple[SymbolicArray, SymbolicArray]:
        xp = graph.xp
        ev = graph.edge_vec
        e_len = graph.n_edges
        r = xp.sqrt(xp.add(xp.sum(xp.multiply(ev, ev), axis=-1), 1.0e-12))
        u = xp.multiply(ev, xp.reshape(xp.divide(1.0, r), (e_len, 1)))
        ux, uy, uz = u[:, 0:1], u[:, 1:2], u[:, 2:3]
        spl = xp.cubic_spline_1d(
            r, xp.asarray(coeffs, dtype="float32"), lower=lower, inv_step=inv_step
        )
        env, rad = spl[:, 0:1], spl[:, 1 : 1 + c0]
        sc = xp.indexed_select(
            xp.asarray(sc_tbl, dtype="float32"),
            ((0, graph.dst_type_e), (1, graph.src_type_e)),
        )
        sh = xp.indexed_select(
            xp.asarray(sh_tbl, dtype="float32"),
            ((0, graph.dst_type_e), (1, graph.src_type_e)),
        )
        amp = xp.multiply(xp.add(xp.multiply(rad, sc), sh), env)
        env2 = xp.multiply(env, env)
        env4 = xp.multiply(env2, env2)
        s3 = math.sqrt(3.0)
        deg1 = xp.reshape(
            xp.multiply(
                xp.reshape(xp.concat([ux, uy, uz], axis=-1), (e_len, 3, 1)),
                xp.reshape(amp, (e_len, 1, c0)),
            ),
            (e_len, 3 * c0),
        )
        h2 = xp.concat(
            [
                xp.multiply(s3, xp.multiply(ux, uy)),
                xp.multiply(s3, xp.multiply(uy, uz)),
                xp.multiply(
                    0.5, xp.subtract(xp.multiply(3.0, xp.multiply(uz, uz)), 1.0)
                ),
                xp.multiply(s3, xp.multiply(ux, uz)),
                xp.multiply(
                    0.5 * s3, xp.subtract(xp.multiply(ux, ux), xp.multiply(uy, uy))
                ),
            ],
            axis=-1,
        )
        deg2 = xp.reshape(
            xp.multiply(xp.reshape(h2, (e_len, 5, 1)), xp.reshape(amp, (e_len, 1, c0))),
            (e_len, 5 * c0),
        )
        payload = xp.concat(
            [env2, env4, amp, xp.multiply(xp.concat([deg1, deg2], axis=-1), env)],
            axis=-1,
        )
        nf = xp.scatter_add(
            xp.zeros((graph.n_atoms, out_w), dtype="float32"),
            graph.dst_idx,
            payload,
            axis=0,
        )
        ae = xp.astype(
            xp.reshape(
                xp.matmul(
                    xp.tanh(xp.matmul(nf, xp.asarray(w1, dtype="float32"))),
                    xp.asarray(w2, dtype="float32"),
                ),
                (graph.n_atoms,),
            ),
            "float64",
        )
        return xp.sum(ae), ae

    traced, spec = trace_edge_mlip(
        _dpa4c_fn,
        rcut=3.5,
        species=("H", "O"),
        architecture="dpa4c-fp32",
        edge_dtype="float32",
    )
    bundle = compile_dynamic_program(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target="sm_120",
        gemm_precision="fp32",
    )
    bridge = _build_mlip_cuda_bridge(
        spec,
        bundle.manifest,
        model_id="dpa4c_fp32_half",
        precision_mode="fp32",
        species=("H", "O"),
        prefix="gqc_",
    )
    assert "kCsrSupportsHalfList = 1" in bridge
    assert "half_list_bridge_env_mode()" in bridge
    assert (
        "count_edges_cell_binned_warp_kernel<gqc_bridge::kIncludeSkinEdges != 0, 4, true>"
        in bridge
    )
    assert (
        "fill_edges_cell_binned_warp_kernel<gqc_bridge::kIncludeSkinEdges != 0, 4, true>"
        in bridge
    )
    assert "bind.is_half_list = h->cached_is_half_list;" in bridge
    assert "ge.is_half_list == eff_half_list" in bridge


def test_clipped_silu_fused_mlp_matching(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify overflow-clamped SiLU (clip(z, -80, 80)) fuses while tight clamps stay unfused."""
    monkeypatch.delenv("GQC_FP32_TC_MLP", raising=False)

    # 1. DPA4C-Air / GenerativeMD _stable_tracer_sigmoid pattern: clip(z, -80, 80)
    #    must match fused strict-FP32 MLP on both H=256 (multiple of 64) and H=240.
    for d_in, h_width in ((219, 256), (288, 240)):
        traced = _trace_silu_residual_mlp(
            d_in=d_in, h_width=h_width, n_layers=3, clip_bound=80.0
        )
        bundle = compile_dynamic_program(
            traced.program,
            backend="cuda",
            dynamic_axes=traced.dynamic_axes,
            symbol_order=traced.symbol_order,
            weight_feeds=traced.weight_feeds,
            target="sm_120",
            gemm_precision="fp32",
        )
        assert (
            "gqc_fused_mlp_fp32tc_mma" in bundle.cuda_source
            or "gqc_fused_mlp_fp32_large" in bundle.cuda_source
        )
        assert bundle.manifest["cublas_gemm_count"] == 0

    # 2. A tight clamp clip(z, -2, 2) materially alters sigmoid(z) and must NOT be fused
    #    as standard SiLU.
    traced_tight = _trace_silu_residual_mlp(
        d_in=219, h_width=256, n_layers=3, clip_bound=2.0
    )
    bundle_tight = compile_dynamic_program(
        traced_tight.program,
        backend="cuda",
        dynamic_axes=traced_tight.dynamic_axes,
        symbol_order=traced_tight.symbol_order,
        weight_feeds=traced_tight.weight_feeds,
        target="sm_120",
        gemm_precision="fp32",
    )
    assert "gqc_fused_mlp_fp32tc_mma" not in bundle_tight.cuda_source
    assert "gqc_fused_mlp_fp32_large" not in bundle_tight.cuda_source
    assert bundle_tight.manifest["cublas_gemm_count"] > 0


def test_dpa4c_fp32_hardware_ceiling_optimizations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify DPA-4c strict-FP32 ceiling optimizations across MLP, Edge, and NodeLocal."""
    import math
    import re

    # 1. DPA4C-Air MLP shape (219 -> 256, L=3) on sm_120:
    #    - Default "auto" emits hybrid small-N split-K + zero-spill SMEM-offloaded
    #      4-buffer single-barrier 3xFP16 Tensor Core (<32, 2, 1, false, true>) with 0 scratch!
    #    - Explicit GQC_FP32_TC_MLP=0 emits 512-thread <64, 16, 1, true, 4> SIMT large tier!
    traced_air = _trace_silu_residual_mlp(
        d_in=219, h_width=256, n_layers=3, clip_bound=80.0
    )
    monkeypatch.delenv("GQC_FP32_TC_MLP", raising=False)
    b_air_auto = compile_dynamic_program(
        traced_air.program,
        backend="cuda",
        dynamic_axes=traced_air.dynamic_axes,
        symbol_order=traced_air.symbol_order,
        weight_feeds=traced_air.weight_feeds,
        target="sm_120",
        gemm_precision="fp32",
    )
    src_tc = b_air_auto.cuda_source
    assert b_air_auto.manifest["fused_fp32_mlp"] is True
    assert b_air_auto.manifest["cublas_gemm_count"] == 0
    assert "gqc_fused_mlp_fp32tc_splitk<1, 8>" in src_tc
    assert "gqc_fused_mlp_fp32tc_splitk<4, 4>" in src_tc
    assert "gqc_fused_mlp_fp32tc_mma<32, 2, 1, false, true>" in src_tc
    assert (
        "sm_whi0" in src_tc
        and "sm_wlo0" in src_tc
        and "sm_whi1" in src_tc
        and "sm_wlo1" in src_tc
    )
    assert "sm_ds0" in src_tc
    assert "next_mlp_scratch_offset = 0ULL;" in src_tc

    monkeypatch.setenv("GQC_FP32_TC_MLP", "0")
    b_air_simt = compile_dynamic_program(
        traced_air.program,
        backend="cuda",
        dynamic_axes=traced_air.dynamic_axes,
        symbol_order=traced_air.symbol_order,
        weight_feeds=traced_air.weight_feeds,
        target="sm_120",
        gemm_precision="fp32",
    )
    assert "gqc_fused_mlp_fp32_large<64, 16, 1, true, 4>" in b_air_simt.cuda_source

    # 2. Non-virtual force_materialize dead-HBM elimination + 9-shuffle CSR edge_bwd:
    #    Trace a DPA-4c CSR program whose readout sums multiple moment sub-slices so
    #    reverse-AD creates multiple intra-region scatter_add branches summed into
    #    bar_moments, and verify:
    #    (a) intermediate scatter_add inputs into bar_moments do NOT allocate dead HBM writes,
    #    (b) csr_edge_bwd_kernel emits 9-shuffle __shfl_xor_sync pre-projected force reduction
    #        plus register-hoisted reg_bar_c0 / reg_bar_l1_0..2 and bs_row pointer.
    monkeypatch.delenv("GQC_FP32_TC_MLP", raising=False)
    m_bins, c0 = 16, 8
    lower, inv_step = 0.5, 5.0
    rng = np.random.default_rng(19)
    coeffs = rng.normal(0.0, 0.05, size=(m_bins, 1 + c0, 4)).astype(np.float32)
    sc_tbl = rng.uniform(0.5, 1.5, size=(2, 2, c0)).astype(np.float32)
    sh_tbl = rng.normal(0.0, 0.1, size=(2, 2, c0)).astype(np.float32)
    out_w = 2 + c0 + 3 * c0 + 5 * c0
    w_a = rng.normal(0.0, 0.1, size=(c0, 8)).astype(np.float32)
    w_b = rng.normal(0.0, 0.1, size=(3 * c0, 8)).astype(np.float32)
    w_out = rng.normal(0.0, 0.1, size=(10, 1)).astype(np.float32)

    def _dpa4c_sliced_fn(
        graph: EdgeGraphInputs,
    ) -> tuple[SymbolicArray, SymbolicArray]:
        xp = graph.xp
        ev = graph.edge_vec
        e_len = graph.n_edges
        r = xp.sqrt(xp.add(xp.sum(xp.multiply(ev, ev), axis=-1), 1.0e-12))
        u = xp.multiply(ev, xp.reshape(xp.divide(1.0, r), (e_len, 1)))
        ux, uy, uz = u[:, 0:1], u[:, 1:2], u[:, 2:3]
        spl = xp.cubic_spline_1d(
            r, xp.asarray(coeffs, dtype="float32"), lower=lower, inv_step=inv_step
        )
        env, rad = spl[:, 0:1], spl[:, 1 : 1 + c0]
        sc = xp.indexed_select(
            xp.asarray(sc_tbl, dtype="float32"),
            ((0, graph.dst_type_e), (1, graph.src_type_e)),
        )
        sh = xp.indexed_select(
            xp.asarray(sh_tbl, dtype="float32"),
            ((0, graph.dst_type_e), (1, graph.src_type_e)),
        )
        amp = xp.multiply(xp.add(xp.multiply(rad, sc), sh), env)
        env2 = xp.multiply(env, env)
        env4 = xp.multiply(env2, env2)
        s3 = math.sqrt(3.0)
        deg1 = xp.reshape(
            xp.multiply(
                xp.reshape(xp.concat([ux, uy, uz], axis=-1), (e_len, 3, 1)),
                xp.reshape(amp, (e_len, 1, c0)),
            ),
            (e_len, 3 * c0),
        )
        h2 = xp.concat(
            [
                xp.multiply(s3, xp.multiply(ux, uy)),
                xp.multiply(s3, xp.multiply(uy, uz)),
                xp.multiply(
                    0.5, xp.subtract(xp.multiply(3.0, xp.multiply(uz, uz)), 1.0)
                ),
                xp.multiply(s3, xp.multiply(ux, uz)),
                xp.multiply(
                    0.5 * s3, xp.subtract(xp.multiply(ux, ux), xp.multiply(uy, uy))
                ),
            ],
            axis=-1,
        )
        deg2 = xp.reshape(
            xp.multiply(xp.reshape(h2, (e_len, 5, 1)), xp.reshape(amp, (e_len, 1, c0))),
            (e_len, 5 * c0),
        )
        payload = xp.concat(
            [env2, env4, amp, xp.multiply(xp.concat([deg1, deg2], axis=-1), env)],
            axis=-1,
        )
        nf = xp.scatter_add(
            xp.zeros((graph.n_atoms, out_w), dtype="float32"),
            graph.dst_idx,
            payload,
            axis=0,
        )
        # Multiple slice branches so reverse-AD emits multiple scatter_adds summed into bar_moments:
        s_hdr = nf[:, 0:2]
        s_c0 = xp.matmul(nf[:, 2 : 2 + c0], xp.asarray(w_a, dtype="float32"))
        s_l1 = xp.matmul(nf[:, 2 + c0 : 2 + 4 * c0], xp.asarray(w_b, dtype="float32"))
        feat = xp.concat([s_hdr, xp.add(s_c0, s_l1)], axis=-1)
        ae = xp.astype(
            xp.reshape(
                xp.matmul(xp.tanh(feat), xp.asarray(w_out, dtype="float32")),
                (graph.n_atoms,),
            ),
            "float64",
        )
        return xp.sum(ae), ae

    tr_s, _ = trace_edge_mlip(
        _dpa4c_sliced_fn,
        rcut=3.5,
        species=("H", "O"),
        architecture="dpa4c-fp32-opt",
        edge_dtype="float32",
    )
    b_csr = compile_dynamic_program(
        tr_s.program,
        backend="cuda",
        dynamic_axes=tr_s.dynamic_axes,
        symbol_order=tr_s.symbol_order,
        weight_feeds=tr_s.weight_feeds,
        index_target_symbols=tr_s.index_target_symbols,
        target="sm_120",
        gemm_precision="fp32",
    )
    cu_csr = b_csr.cuda_source
    assert b_csr.manifest["csr_edge_fused"] is True
    assert "__shfl_xor_sync(sub_mask, g_x, off, kEdgeW)" in cu_csr
    assert "reg_bar_c0" in cu_csr and "reg_bar_l1_0" in cu_csr
    assert "bs_row[(k - kN1) * kEdgeW]" in cu_csr
    # Every N-axis <32, 8> NodeLocal region must respect the 4-block/SM SMEM cap (<= 760 floats),
    # and backward NodeLocal region writes only the single bar_moments [out_w] HBM tensor (not 3x dead copies).
    for sm_f_str in re.findall(
        r"__shared__ float sm_all\[kNodesPerBlk\]\[(\d+)\];", cu_csr
    ):
        assert int(sm_f_str) <= 760
    assert cu_csr.count(f"* {out_w}ULL + j] = val_s;") == 1

    # 3. 4-buffer 3xFP16 TC SMEM guard must reject 64 KB targets for H=256 (smem_32=65792 > 65536)
    #    and fall back cleanly to SIMT FP32 instead of emitting an invalid cudaFuncSetAttribute.
    import dataclasses

    from generative_compiler.common.cuda_target import cuda_target_info
    from generative_compiler.tensor.cuda_plan import plan_cuda
    from generative_compiler.tensor.cuda_resident_dynamic_emit import (
        pack_cuda_resident_dynamic_bundle,
    )

    tgt_64k = dataclasses.replace(
        cuda_target_info("sm_120"), shared_memory_per_block_optin=65536
    )
    b_64k = pack_cuda_resident_dynamic_bundle(
        plan_cuda(traced_air.program, tgt_64k),
        dynamic_axes=traced_air.dynamic_axes,
        symbol_order=traced_air.symbol_order,
        weight_feeds=traced_air.weight_feeds,
        gemm_precision="fp32",
    )
    assert "fused_mlp_fp32tc_mma" not in b_64k.cuda_source
    assert "fused_mlp_fp32_large" in b_64k.cuda_source
