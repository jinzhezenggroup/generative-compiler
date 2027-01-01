"""Unit and GPU parity tests for FusedStaticChain and allow_einsum='fused_only' remat."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    einsum,
    execute,
    input_tensor,
    reduce_sum,
)
from generative_compiler.tensor._cuda_dynamic.fused_static_chain import (
    FusedStaticChainBudget,
)
from generative_compiler.tensor.ad_program import transpose_program
from generative_compiler.tensor.cuda_plan import _occurrences
from generative_compiler.tensor.dynamic_compile import compile_dynamic_program
from generative_compiler.tensor.dynamic_remat import (
    _compute_peak_bpu,
    _infer_step_sym_shapes,
    rematerialize_long_lived_dynamic_steps,
)
from generative_compiler.tensor.dynamic_symbolic import _sym_product
from generative_compiler.tensor.graph_macro_tile import (
    plan_and_apply_macro_tile_remat,
)
from generative_compiler.tensor.ir import (
    Node,
    add,
    broadcast,
    constant,
    divide,
    exp,
    gather,
    multiply,
    reshape,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    scatter_add,
    slice_tensor,
    tanh,
)
from generative_compiler.tensor.native_jit import compile_and_load


def _has_cuda_gpu() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _in_spec(
    indices: tuple[Index, ...],
    dtype: str = "float32",
    differentiable: bool = False,
) -> TensorSpec:
    return TensorSpec(indices, dtype=dtype, role="input", differentiable=differentiable)


def _sp(name: str, extent: int) -> IndexSpace:
    return IndexSpace(name, "ao", extent)


def _eval_flat_steps(
    nodes: list[tuple[Node, tuple[int, ...]]],
    outputs: tuple[tuple[str, int], ...],
    feeds: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Reconstruct a Program from flat ``(Node, operand_indices)`` and run IR interpreter."""
    rebuilt: list[Node] = []
    for nd, ops in nodes:
        if nd.op in ("input", "constant"):
            rebuilt.append(nd)
        else:
            rebuilt.append(
                Node(nd.op, tuple(rebuilt[ch] for ch in ops), nd.spec, nd.attributes)
            )
    prog = Program(
        {name: rebuilt[idx] for name, idx in outputs}, tuple(dict.fromkeys(rebuilt))
    )
    return execute(prog, feeds).outputs


def test_fused_static_chain_budget_derived_from_target() -> None:
    """Verify FusedStaticChainBudget derives valid <=128-reg SMEM configs across targets."""
    for arch in ("sm_80", "sm_90", "sm_120"):
        tgt = cuda_target_info(arch)
        budget = FusedStaticChainBudget.from_target(tgt)
        assert budget.supported_simt
        assert budget.supported_mma
        assert budget.max_regs_per_thread <= 128

        # Single-stage wide FP32 SIMT (160 -> 160) fits within static SMEM/block.
        simt_160 = budget.select_simt_config(
            [(160, 160)], needs_pingpong=False, max_act_primary=160
        )
        assert simt_160 is not None
        bm, bn, bk, _threads, smem_b, min_ctas = simt_160
        assert bm in (16, 32, 64)
        assert bn == 64 and bk == 16
        assert smem_b <= budget.smem_per_block_bytes
        assert min_ctas >= 2

        # 2-stage wide MMA (96->96 -> slice(32) -> 32->64) fits cleanly.
        mma_2 = budget.select_mma_config(
            [(96, 96), (32, 64)],
            needs_pingpong=True,
            max_act_primary=96,
            max_act_secondary=32,
        )
        assert mma_2 is not None
        assert mma_2[4] <= budget.smem_per_block_bytes
        assert mma_2[5] >= 2


def test_codegen_simt_and_mma_multi_stage_bridges() -> None:
    """Verify inner_slice forward bridge and static_scatter_add backward bridge emit FusedStaticChain."""
    rng = np.random.default_rng(7)
    w1_np = rng.normal(0.0, 0.1, (96, 96)).astype(np.float32)
    w2_np = rng.normal(0.0, 0.1, (32, 64)).astype(np.float32)
    b2_np = rng.normal(0.0, 0.05, (64,)).astype(np.float32)

    e_sp = _sp("e", 32)
    k96 = _sp("k96", 96)
    c3 = _sp("c3", 3)
    c32 = _sp("c32", 32)
    c64 = _sp("c64", 64)
    c1 = _sp("c1", 1)

    x_in = input_tensor("x", _in_spec((Index("e", e_sp), Index("k", k96))))
    w1 = input_tensor("w1", _in_spec((Index("k", k96), Index("m", k96))))
    w2 = input_tensor("w2", _in_spec((Index("c", c32), Index("o", c64))))
    b2 = input_tensor("b2", _in_spec((Index("o", c64),)))

    # Forward: (E, 96) @ W1(96, 96) -> reshape(E, 3, 32) -> gather(pos=(2,)) -> (E, 32) @ W2(32, 64) + b2 -> tanh
    z1 = einsum("ek,km->em", x_in, w1)
    z1_3d = reshape(z1, (Index("e", e_sp), Index("g", c3), Index("c", c32)))
    g2 = gather(z1_3d, 1, (2,))
    g2_2d = reshape(g2, (Index("e", e_sp), Index("c", c32)))
    z2 = einsum("ec,co->eo", g2_2d, w2)
    b2_bc = broadcast(b2, (Index("e", e_sp), Index("o", c64)), (1,))
    y_gate = tanh(add(z2, b2_bc))

    # Symmetric backward VJP: d_y -> tanh'(z2+b2) -> @ W2^T(64, 32) -> scatter_add(pos=2) + s0 + s1 -> @ W1^T(96, 96)
    dy_in = input_tensor("dy", _in_spec((Index("e", e_sp), Index("o", c64))))
    s0_in = input_tensor("s0", _in_spec((Index("e", e_sp), Index("c", c32))))
    s1_in = input_tensor("s1", _in_spec((Index("e", e_sp), Index("c", c32))))
    one_c = broadcast(
        constant((1,), TensorSpec((), dtype="float32", role="constant")),
        (Index("e", e_sp), Index("o", c64)),
        (),
    )
    dz2 = multiply(dy_in, add(one_c, multiply(y_gate, y_gate), coefficients=(1, -1)))
    dg2 = einsum("eo,co->ec", dz2, w2)
    dg2_3d = reshape(dg2, (Index("e", e_sp), Index("u", c1), Index("c", c32)))
    s0_3d = reshape(s0_in, (Index("e", e_sp), Index("u", c1), Index("c", c32)))
    s1_3d = reshape(s1_in, (Index("e", e_sp), Index("u", c1), Index("c", c32)))
    sc0 = scatter_add(s0_3d, 1, (0,), Index("g", c3))
    sc1 = scatter_add(s1_3d, 1, (1,), Index("g", c3))
    sc2 = scatter_add(dg2_3d, 1, (2,), Index("g", c3))
    dz1_3d = add(add(sc0, sc1), sc2)
    dz1 = reshape(dz1_3d, (Index("e", e_sp), Index("m", k96)))
    dx = einsum("em,km->ek", dz1, w1)

    prog = Program({"z1": z1, "y": y_gate, "dx": dx})
    wf = {"w1": w1_np, "w2": w2_np, "b2": b2_np}
    dyn = {"x": {0: "E"}, "dy": {0: "E"}, "s0": {0: "E"}, "s1": {0: "E"}}

    for prec, tok in (("fp32", "fused_chain_simt_r"), ("bf16", "fused_chain_mma_r")):
        bundle = compile_dynamic_program(
            prog,
            backend="cuda",
            dynamic_axes=dyn,
            symbol_order=("E",),
            weight_feeds=wf,
            target="sm_120",
            gemm_precision=prec,
        )
        assert tok in bundle.cuda_source
        assert "fsc_cp_async_16" in bundle.cuda_source
        assert "cublasGemmEx(" not in bundle.cuda_source


def test_codegen_r2_strided_slice_static_chain() -> None:
    """Verify r=2 strided slice projection (2*E, 64) @ W(64, 64) emits FusedStaticChain."""
    rng = np.random.default_rng(11)
    w_np = rng.normal(0.0, 0.1, (64, 64)).astype(np.float32)

    e_sp = _sp("e", 16)
    c6 = _sp("c6", 6)
    c32 = _sp("c32", 32)
    e2_sp = _sp("e2", 32)
    c64 = _sp("c64", 64)

    x_in = input_tensor(
        "x", _in_spec((Index("e", e_sp), Index("g", c6), Index("c", c32)))
    )
    w = input_tensor("w", _in_spec((Index("k", c64), Index("n", c64))))
    sl = slice_tensor(x_in, ((0, 16), (2, 6), (0, 32)))
    sl_2e = reshape(sl, (Index("e2", e2_sp), Index("k", c64)))
    y = einsum("ek,kn->en", sl_2e, w)

    prog = Program({"y": y})
    for prec, tok in (("fp32", "fused_chain_simt_r"), ("bf16", "fused_chain_mma_r")):
        bundle = compile_dynamic_program(
            prog,
            backend="cuda",
            dynamic_axes={"x": {0: "E"}},
            symbol_order=("E",),
            weight_feeds={"w": w_np},
            target="sm_120",
            gemm_precision=prec,
        )
        assert tok in bundle.cuda_source
        assert "ctx->sym_extents[0] * 2LL" in bundle.cuda_source
        assert "cublasGemmEx(" not in bundle.cuda_source


def _build_remat_multihop_ad_graph(
    *, n_nodes: int = 8, n_edges: int = 24
) -> tuple[
    Program,
    dict[str, dict[int, str]],
    tuple[str, ...],
    dict[str, str],
    dict[str, np.ndarray],
]:
    """Build a model-agnostic 2-hop graph with an expanding forward Linear+SiLU whose VJP feeds Linear^T."""
    n_sp = _sp("n", n_nodes)
    e_sp = _sp("e", n_edges)
    c32 = _sp("c32", 32)
    c128 = _sp("c128", 128)

    h0 = input_tensor(
        "h0",
        _in_spec((Index("n", n_sp), Index("c", c32)), differentiable=True),
    )
    e0 = input_tensor(
        "e0",
        _in_spec((Index("e", e_sp), Index("c", c32)), differentiable=True),
    )
    dst_idx = input_tensor("dst_idx", _in_spec((Index("e", e_sp),), dtype="int64"))
    src_idx = input_tensor("src_idx", _in_spec((Index("e", e_sp),), dtype="int64"))
    w_up = input_tensor("w_up", _in_spec((Index("c", c32), Index("h", c128))))
    w_dn = input_tensor("w_dn", _in_spec((Index("h", c128), Index("d", c32))))
    w_h2 = input_tensor("w_h2", _in_spec((Index("c", c32), Index("d", c32))))

    one_128 = broadcast(
        constant((1,), TensorSpec((), dtype="float32", role="constant")),
        (Index("e", e_sp), Index("h", c128)),
        (),
    )

    # Hop 1: gather -> Linear(32->128) -> SiLU -> Linear(128->32) -> scatter_add
    hi1 = runtime_indexed_select(h0, ((0, dst_idx),), Index("e", e_sp))
    hj1 = runtime_indexed_select(h0, ((0, src_idx),), Index("e", e_sp))
    x1 = add(add(hi1, hj1), e0)
    z1 = einsum("ec,ch->eh", x1, w_up)
    # SiLU(z1) = z1 / (1 + exp(-z1))
    sig1 = divide(
        one_128,
        add(
            one_128,
            exp(
                add(
                    broadcast(
                        constant(
                            (0,), TensorSpec((), dtype="float32", role="constant")
                        ),
                        (Index("e", e_sp), Index("h", c128)),
                        (),
                    ),
                    z1,
                    coefficients=(1, -1),
                )
            ),
        ),
    )
    h1_act = multiply(z1, sig1)
    m1 = einsum("eh,hd->ed", h1_act, w_dn)
    h1 = runtime_indexed_scatter_add(
        m1, ((0, dst_idx),), (Index("n", n_sp), Index("d", c32))
    )

    # Hop 2: creates a synchronizing E -> N -> E barrier so hop-1 Z1 crosses phases into backward
    hi2 = runtime_indexed_select(h1, ((0, dst_idx),), Index("e", e_sp))
    hj2 = runtime_indexed_select(h1, ((0, src_idx),), Index("e", e_sp))
    m2 = tanh(einsum("ec,cd->ed", add(hi2, hj2), w_h2))
    h2 = runtime_indexed_scatter_add(
        m2, ((0, dst_idx),), (Index("n", n_sp), Index("d", c32))
    )

    loss = reduce_sum(multiply(h2, h2), (0, 1))
    fwd = Program({"loss": loss})
    ad_prog = transpose_program(fwd, ("loss",), inputs=("h0", "e0")).program

    rng = np.random.default_rng(99)
    feeds: dict[str, np.ndarray] = {
        "h0": rng.normal(0.0, 0.2, (n_nodes, 32)).astype(np.float32),
        "e0": rng.normal(0.0, 0.2, (n_edges, 32)).astype(np.float32),
        "dst_idx": np.repeat(np.arange(n_nodes, dtype=np.int64), n_edges // n_nodes),
        "src_idx": rng.integers(0, n_nodes, size=(n_edges,), dtype=np.int64),
        "w_up": rng.normal(0.0, 0.1, (32, 128)).astype(np.float32),
        "w_dn": rng.normal(0.0, 0.1, (128, 32)).astype(np.float32),
        "w_h2": rng.normal(0.0, 0.1, (32, 32)).astype(np.float32),
        "bar_loss": np.array(1.0, dtype=np.float32),
    }
    dyn_axes = {
        "h0": {0: "N"},
        "e0": {0: "E"},
        "dst_idx": {0: "E"},
        "src_idx": {0: "E"},
    }
    return ad_prog, dyn_axes, ("N", "E"), {"dst_idx": "N", "src_idx": "N"}, feeds


def test_allow_einsum_fused_only_remat_semantics_and_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify allow_einsum='fused_only' rematerializes fusable expanding Linear+SiLU with exact parity."""
    monkeypatch.setenv("GQC_FUSED_EINSUM_REMAT", "1")
    ad_prog, dyn_axes, sym_order, idx_tgts, feeds = _build_remat_multihop_ad_graph()
    tgt = cuda_target_info("sm_120")
    nodes, inputs, outputs = _occurrences(ad_prog, False)
    ref_out = _eval_flat_steps(nodes, outputs, feeds)

    # Compare allow_einsum=False vs allow_einsum="fused_only" in GraphMessageMacroTile.
    n_false, i_false, o_false, _plan_false = plan_and_apply_macro_tile_remat(
        nodes,
        inputs,
        outputs,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_tgts,
        target=tgt,
        gemm_precision="fp32",
        min_cross_bpu=256,
        enabled=True,
        allow_einsum=False,
    )
    n_fused, i_fused, o_fused, plan_fused = plan_and_apply_macro_tile_remat(
        nodes,
        inputs,
        outputs,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_tgts,
        target=tgt,
        gemm_precision="fp32",
        min_cross_bpu=256,
        enabled=True,
        allow_einsum="fused_only",
    )
    assert plan_fused.applied

    # Peak E-HBM must be <= allow_einsum=False (strictly lower when Z1 32->128 is rematerialized).
    def _peak_e(
        ns: list[tuple[Node, tuple[int, ...]]],
        ins: tuple[int, ...],
        outs: tuple[tuple[str, int], ...],
    ) -> int:
        sh = _infer_step_sym_shapes(ns, ins, dyn_axes, sym_order, idx_tgts)
        ss = [_sym_product(sh[k]).sym for k in range(len(ns))]
        sb = [
            int(_sym_product(sh[k]).factor) * int(ns[k][0].spec.itemsize)
            if ss[k] == "E"
            else 0
            for k in range(len(ns))
        ]
        return _compute_peak_bpu(ns, outs, ss, sb, "E")[0]

    peak_false = _peak_e(n_false, i_false, o_false)
    peak_fused = _peak_e(n_fused, i_fused, o_fused)
    assert peak_fused <= peak_false

    # Exact IR interpreter numerical parity after remat.
    got_fused = _eval_flat_steps(n_fused, o_fused, feeds)
    for k in ref_out:
        np.testing.assert_allclose(got_fused[k], ref_out[k], rtol=1e-5, atol=1e-5)

    # Also verify Tier-0 dynamic_remat with allow_einsum="fused_only" preserves exact parity.
    rn, _ri, ro = rematerialize_long_lived_dynamic_steps(
        nodes,
        inputs,
        outputs,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_tgts,
        tier0_trigger_bpu=256,
        gemm_precision="fp32",
        target=tgt,
    )
    got_dr = _eval_flat_steps(rn, ro, feeds)
    for k in ref_out:
        np.testing.assert_allclose(got_dr[k], ref_out[k], rtol=1e-5, atol=1e-5)

    # Verify negative guard: a forward einsum whose backward consumer is a non-chain
    # op (e.g. runtime_indexed_scatter_add) must NEVER be cloned under "fused_only".
    n_sp = _sp("n", 8)
    e_sp = _sp("e", 24)
    c32 = _sp("c32", 32)
    c64 = _sp("c64", 64)
    h_in = input_tensor(
        "h_in", _in_spec((Index("n", n_sp), Index("c", c32)), differentiable=True)
    )
    e_in = input_tensor(
        "e_in", _in_spec((Index("e", e_sp), Index("c", c32)), differentiable=True)
    )
    di = input_tensor("dst_idx", _in_spec((Index("e", e_sp),), dtype="int64"))
    wm = input_tensor("wm", _in_spec((Index("c", c32), Index("o", c64))))
    w2 = input_tensor("w2", _in_spec((Index("o", c64), Index("d", c32))))
    hi = runtime_indexed_select(h_in, ((0, di),), Index("e", e_sp))
    z_nf = einsum("ec,co->eo", add(hi, e_in), wm)
    agg_nf = runtime_indexed_scatter_add(
        multiply(z_nf, z_nf), ((0, di),), (Index("n", n_sp), Index("o", c64))
    )
    hi2_nf = runtime_indexed_select(agg_nf, ((0, di),), Index("e", e_sp))
    out_nf = runtime_indexed_scatter_add(
        einsum("eo,od->ed", hi2_nf, w2), ((0, di),), (Index("n", n_sp), Index("d", c32))
    )
    loss_nf = reduce_sum(multiply(out_nf, out_nf), (0, 1))
    ad_nf = transpose_program(
        Program({"loss": loss_nf}), ("loss",), inputs=("h_in", "e_in")
    ).program
    nf_nodes, nf_in, nf_out = _occurrences(ad_nf, False)
    nf_ein_before = sum(1 for nd, _ in nf_nodes if nd.op == "einsum")
    nf_after, _, _, _ = plan_and_apply_macro_tile_remat(
        nf_nodes,
        nf_in,
        nf_out,
        dynamic_axes={"h_in": {0: "N"}, "e_in": {0: "E"}, "dst_idx": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
        target=tgt,
        gemm_precision="fp32",
        min_cross_bpu=64,
        enabled=True,
        allow_einsum="fused_only",
    )
    nf_ein_after = sum(1 for nd, _ in nf_after if nd.op == "einsum")
    assert nf_ein_after == nf_ein_before


@pytest.mark.skipif(not _has_cuda_gpu(), reason="CUDA GPU required")
@pytest.mark.parametrize("prec", ["fp32", "bf16"])
def test_gpu_parity_and_zero_stack_fused_static_chain(prec: str) -> None:
    """Verify RTX 5090 GPU numerical parity and STACK: 0 / REG <= 128 on multi-stage chains."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    rng = np.random.default_rng(2027)
    n_e = 257  # deliberately non-multiple of BM to test tail masking
    x_np = rng.normal(0.0, 0.3, (n_e, 96)).astype(np.float32)
    dy_np = rng.normal(0.0, 0.3, (n_e, 64)).astype(np.float32)
    s0_np = rng.normal(0.0, 0.2, (n_e, 32)).astype(np.float32)
    s1_np = rng.normal(0.0, 0.2, (n_e, 32)).astype(np.float32)
    w1_np = rng.normal(0.0, 0.15, (96, 96)).astype(np.float32)
    w2_np = rng.normal(0.0, 0.15, (32, 64)).astype(np.float32)
    b2_np = rng.normal(0.0, 0.05, (64,)).astype(np.float32)

    # Exact FP64 NumPy reference
    z1_ref = (x_np.astype(np.float64) @ w1_np.astype(np.float64)).astype(np.float32)
    g2_ref = z1_ref[:, 64:96]
    z2_ref = (
        g2_ref.astype(np.float64) @ w2_np.astype(np.float64) + b2_np.astype(np.float64)
    ).astype(np.float32)
    y_ref = np.tanh(z2_ref)
    dz2_ref = dy_np * (1.0 - y_ref * y_ref)
    dg2_ref = (dz2_ref.astype(np.float64) @ w2_np.astype(np.float64).T).astype(
        np.float32
    )
    dz1_ref = np.concatenate([s0_np, s1_np, dg2_ref], axis=1)
    dx_ref = (dz1_ref.astype(np.float64) @ w1_np.astype(np.float64).T).astype(
        np.float32
    )

    e_sp = _sp("e", 32)
    k96 = _sp("k96", 96)
    c3 = _sp("c3", 3)
    c32 = _sp("c32", 32)
    c64 = _sp("c64", 64)
    c1 = _sp("c1", 1)

    x_in = input_tensor("x", _in_spec((Index("e", e_sp), Index("k", k96))))
    dy_in = input_tensor("dy", _in_spec((Index("e", e_sp), Index("o", c64))))
    s0_in = input_tensor("s0", _in_spec((Index("e", e_sp), Index("c", c32))))
    s1_in = input_tensor("s1", _in_spec((Index("e", e_sp), Index("c", c32))))
    w1 = input_tensor("w1", _in_spec((Index("k", k96), Index("m", k96))))
    w2 = input_tensor("w2", _in_spec((Index("c", c32), Index("o", c64))))
    b2 = input_tensor("b2", _in_spec((Index("o", c64),)))

    z1 = einsum("ek,km->em", x_in, w1)
    z1_3d = reshape(z1, (Index("e", e_sp), Index("g", c3), Index("c", c32)))
    g2 = gather(z1_3d, 1, (2,))
    g2_2d = reshape(g2, (Index("e", e_sp), Index("c", c32)))
    z2 = einsum("ec,co->eo", g2_2d, w2)
    b2_bc = broadcast(b2, (Index("e", e_sp), Index("o", c64)), (1,))
    y_gate = tanh(add(z2, b2_bc))

    one_c = broadcast(
        constant((1,), TensorSpec((), dtype="float32", role="constant")),
        (Index("e", e_sp), Index("o", c64)),
        (),
    )
    dz2 = multiply(dy_in, add(one_c, multiply(y_gate, y_gate), coefficients=(1, -1)))
    dg2 = einsum("eo,co->ec", dz2, w2)
    dg2_3d = reshape(dg2, (Index("e", e_sp), Index("u", c1), Index("c", c32)))
    s0_3d = reshape(s0_in, (Index("e", e_sp), Index("u", c1), Index("c", c32)))
    s1_3d = reshape(s1_in, (Index("e", e_sp), Index("u", c1), Index("c", c32)))
    sc0 = scatter_add(s0_3d, 1, (0,), Index("g", c3))
    sc1 = scatter_add(s1_3d, 1, (1,), Index("g", c3))
    sc2 = scatter_add(dg2_3d, 1, (2,), Index("g", c3))
    dz1_3d = add(add(sc0, sc1), sc2)
    dz1 = reshape(dz1_3d, (Index("e", e_sp), Index("m", k96)))
    dx = einsum("em,km->ek", dz1, w1)

    prog = Program({"z1": z1, "y": y_gate, "dx": dx})
    with tempfile.TemporaryDirectory(prefix="gc_fsc_test_") as tmpd:
        runner = compile_and_load(
            prog,
            backend="cuda",
            dynamic_axes={
                "x": {0: "E"},
                "dy": {0: "E"},
                "s0": {0: "E"},
                "s1": {0: "E"},
            },
            symbol_order=("E",),
            weight_feeds={"w1": w1_np, "w2": w2_np, "b2": b2_np},
            gemm_precision=prec,
            cache_dir=tmpd,
        )
        # Audit STACK: 0 and REG <= 128 on all emitted fused_chain_* kernels via cuobjdump.
        cuobjdump_bin = shutil.which("cuobjdump")
        if cuobjdump_bin is not None:
            so_files = list(Path(tmpd).glob("*.so"))
            assert so_files
            cuobj = subprocess.check_output(
                [cuobjdump_bin, "-res-usage", str(so_files[0])],
                text=True,
                stderr=subprocess.STDOUT,
            )
            saw_fsc = False
            for blk in cuobj.split("Function "):
                if "fused_chain_" in blk:
                    saw_fsc = True
                    m_r = re.search(r"REG:(\d+)", blk)
                    m_s = re.search(r"STACK:(\d+)", blk)
                    assert m_r is not None and int(m_r.group(1)) <= 128
                    assert m_s is not None and int(m_s.group(1)) == 0
            assert saw_fsc

        got = runner.run(
            {"x": x_np, "dy": dy_np, "s0": s0_np, "s1": s1_np},
            sym_extents={"E": n_e},
        )
        runner.close()

    atol = 1e-4 if prec == "fp32" else 6e-2
    rtol = 1e-4 if prec == "fp32" else 6e-2
    np.testing.assert_allclose(got["z1"], z1_ref, rtol=rtol, atol=atol)
    np.testing.assert_allclose(got["y"], y_ref, rtol=rtol, atol=atol)
    np.testing.assert_allclose(got["dx"], dx_ref, rtol=rtol, atol=atol)
