"""Stage 3A tests: Generic Pre-AD Differentiable Regions & Local-Recomputation VJP.

Covers:
1. Layer 1 ``RegionPolicy`` & ``region_call`` / ``region_out`` serialization,
   deterministic hashing, nested ``inline_regions()``, and ``ir.execute()`` parity.
2. Dynamic symbolic shape propagation through single- and multi-output regions.
3. 1st-order & 2nd-order AD parity (plus ``linearize`` and reference ``vjp``) on:
   - Pure gated-MLP ``checkpoint_tile`` regions,
   - Single-hop CSR message passing with segmented softmax (verifying automatic
     compact ``O(N)`` stat promotion and local ``O(E)`` recomputation inside
     ``csr_tile_vjp``),
   - Multi-hop 2-layer CSR message-passing network automatically outlined by
     ``outline_csr_regions()`` (including 2nd-order force-loss parameter gradients).
4. End-to-end dynamic CPU and CUDA (``compile_and_load``) compilation & runtime
   execution at dynamic ``(N, E)`` sizes differing from trace time.
"""

from __future__ import annotations

import shutil
import subprocess
import typing
from dataclasses import dataclass

import numpy as np
import pytest
from generative_compiler.ad import linearize, transpose_program
from generative_compiler.ad.autodiff import vjp
from generative_compiler.backends import compile_and_load
from generative_compiler.ir import (
    Index,
    IndexSpace,
    Program,
    RegionPolicy,
    SymDim,
    TensorSpec,
    add,
    broadcast,
    constant,
    divide,
    einsum,
    execute,
    exp,
    inline_regions,
    input_tensor,
    multiply,
    propagate_symbolic_shapes,
    reduce_sum,
    region_body_program,
    region_call,
    region_call_multi,
    region_policy,
    runtime_indexed_max,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    stop_gradient,
    tanh,
)
from generative_compiler.opt import outline_csr_regions

if typing.TYPE_CHECKING:
    from pathlib import Path


def _has_cuda_gpu() -> bool:
    import os

    from generative_compiler.backends.native_jit import _find_nvcc

    if _find_nvcc() is None or shutil.which("nvidia-smi") is None:
        return False
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None and cvd.strip() == "":
        return False
    proc = subprocess.run(
        ["nvidia-smi", "-L"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and "GPU " in proc.stdout


def _detect_cuda_target() -> str:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        cap = proc.stdout.strip().splitlines()[0].strip().replace(".", "")
        if cap.isdigit():
            # Clamp to supported nvcc arch if needed while preserving sm_80+ compat.
            return f"sm_{min(int(cap), 90)}"
    return "sm_80"


@dataclass(frozen=True)
class _TestStep:
    node: object
    inputs: tuple[int, ...]


@dataclass(frozen=True)
class _TestPlan:
    steps: tuple[_TestStep, ...]
    inputs: tuple[int, ...]


def _plan_from_program(prog: Program) -> tuple[_TestPlan, dict[object, int]]:
    node_to_idx: dict[object, int] = {}
    steps: list[_TestStep] = []
    inputs: list[int] = []
    for nd in prog.nodes:
        idx = len(steps)
        node_to_idx[nd] = idx
        steps.append(_TestStep(nd, tuple(node_to_idx[ch] for ch in nd.inputs)))
        if nd.op == "input":
            inputs.append(idx)
    return _TestPlan(tuple(steps), tuple(inputs)), node_to_idx


def _make_random_graph(
    rng: np.random.Generator,
    n_nodes: int,
    n_edges: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic directed graph edges ensuring every receiver has >=1 edge."""
    dst = np.empty(n_edges, dtype=np.int64)
    for i in range(min(n_nodes, n_edges)):
        dst[i] = i
    if n_edges > n_nodes:
        dst[n_nodes:] = rng.integers(0, n_nodes, size=n_edges - n_nodes, dtype=np.int64)
    src = rng.integers(0, n_nodes, size=n_edges, dtype=np.int64)
    return dst, src


# ---------------------------------------------------------------------------
# 1. Layer 1: Serialization, Hashing, Inline Equivalence & Interpreter Parity
# ---------------------------------------------------------------------------


def test_region_policy_and_node_roundtrip_serialization() -> None:
    policy = RegionPolicy(
        kind="csr_tile_fwd",
        edge_sym="E",
        node_sym="N",
        dst_idx_input=2,
        src_idx_input=3,
        save_node_stats=True,
        remat_edge_intermediates=True,
    )
    assert RegionPolicy.from_json(policy.to_json()) == policy

    sp_n = IndexSpace("N", "batch", 5)
    sp_d = IndexSpace("D", "component", 4)
    in_n, in_d = Index("n", sp_n), Index("d", sp_d)
    spec_x = TensorSpec(
        (in_n, in_d), dtype="float64", role="input", differentiable=True
    )
    spec_w = TensorSpec(
        (Index("d0", sp_d), Index("d1", sp_d)),
        dtype="float64",
        role="parameter",
        differentiable=True,
    )

    # Inner body (multi-output)
    bx = input_tensor("bx", spec_x)
    bw = input_tensor("bw", spec_w)
    lin = einsum("nd,dk->nk", bx, bw)
    act = tanh(lin)
    sq = multiply(act, act)
    body = Program({"act": act, "sq": sq})

    # Outer graph using region_call_multi + nested region_call
    x = input_tensor("x", spec_x)
    w = input_tensor("w", spec_w)
    r_act, r_sq = region_call_multi(
        body,
        (x, w),
        input_names=("bx", "bw"),
        output_names=("act", "sq"),
        policy=RegionPolicy(kind="checkpoint_tile"),
        name="mlp_block",
    )
    outer_inner = Program({"y": add(r_act, r_sq)})
    nested_y = region_call(
        outer_inner,
        (x, w),
        input_names=("x", "w"),
        output_names=("y",),
        policy=RegionPolicy(kind="checkpoint_tile"),
        name="outer_nested",
    )
    prog = Program({"y": nested_y, "act": r_act, "sq": r_sq})

    # Deterministic JSON round-trip & logical hash preservation
    dumped = prog.dumps()
    reloaded = Program.loads(dumped)
    assert reloaded.logical_hash == prog.logical_hash

    # Inlining removes all region_call / region_out nodes recursively
    inlined = inline_regions(reloaded)
    assert not any(nd.op in ("region_call", "region_out") for nd in inlined.live_nodes)

    rng = np.random.default_rng(7)
    feeds = {
        "x": rng.normal(size=(5, 4)),
        "w": rng.normal(size=(4, 4)) * 0.5,
    }
    res_reg = execute(reloaded, feeds).outputs
    res_flat = execute(inlined, feeds).outputs
    for key in ("y", "act", "sq"):
        np.testing.assert_allclose(res_reg[key], res_flat[key], rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 2. Dynamic Symbolic Shape Propagation through region_call / region_out
# ---------------------------------------------------------------------------


def test_dynamic_symbolic_shape_propagation_through_regions() -> None:
    n_nodes, n_edges, feat = 4, 10, 6
    sp_n = IndexSpace("N", "atom", n_nodes)
    sp_e = IndexSpace("E", "pair", n_edges)
    sp_c = IndexSpace("C", "component", feat)

    h_b = input_tensor(
        "h",
        TensorSpec(
            (Index("n", sp_n), Index("c", sp_c)),
            dtype="float32",
            role="input",
            differentiable=True,
        ),
    )
    e_b = input_tensor(
        "e",
        TensorSpec(
            (Index("e", sp_e), Index("c", sp_c)),
            dtype="float32",
            role="input",
            differentiable=True,
        ),
    )
    dst_b = input_tensor(
        "dst", TensorSpec((Index("e", sp_e),), dtype="int64", role="input")
    )
    src_b = input_tensor(
        "src", TensorSpec((Index("e", sp_e),), dtype="int64", role="input")
    )

    hi = runtime_indexed_select(h_b, ((0, dst_b),), Index("e", sp_e))
    hj = runtime_indexed_select(h_b, ((0, src_b),), Index("e", sp_e))
    msg = multiply(e_b, tanh(add(hi, hj)))
    agg = runtime_indexed_scatter_add(
        msg, ((0, dst_b),), (Index("n", sp_n), Index("c", sp_c))
    )
    body = Program({"agg": agg, "msg": msg})

    h = input_tensor(
        "h",
        TensorSpec(
            (Index("n", sp_n), Index("c", sp_c)),
            dtype="float32",
            role="input",
            differentiable=True,
        ),
    )
    e = input_tensor(
        "e",
        TensorSpec(
            (Index("e", sp_e), Index("c", sp_c)),
            dtype="float32",
            role="input",
            differentiable=True,
        ),
    )
    dst = input_tensor(
        "dst", TensorSpec((Index("e", sp_e),), dtype="int64", role="input")
    )
    src = input_tensor(
        "src", TensorSpec((Index("e", sp_e),), dtype="int64", role="input")
    )

    r_agg, r_msg = region_call_multi(
        body,
        (h, e, dst, src),
        input_names=("h", "e", "dst", "src"),
        output_names=("agg", "msg"),
        policy=RegionPolicy(
            kind="csr_tile_fwd",
            edge_sym="E",
            node_sym="N",
            dst_idx_input=2,
            src_idx_input=3,
        ),
        name="hop",
    )
    prog = Program({"agg": r_agg, "msg": r_msg})

    plan, idx_map = _plan_from_program(prog)
    sym_shapes, trace_extents = propagate_symbolic_shapes(
        plan,
        dynamic_axes={"h": {0: "N"}, "e": {0: "E"}, "dst": {0: "E"}, "src": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst": "N", "src": "N"},
    )
    assert trace_extents == {"N": n_nodes, "E": n_edges}
    assert sym_shapes[idx_map[r_agg]] == (SymDim("N", 1), SymDim(None, feat))
    assert sym_shapes[idx_map[r_msg]] == (SymDim("E", 1), SymDim(None, feat))


# ---------------------------------------------------------------------------
# 3A. 1st- and 2nd-Order AD Parity: Gated-MLP Checkpoint Region
# ---------------------------------------------------------------------------


def test_checkpoint_tile_first_and_second_order_ad_parity() -> None:
    sp_b = IndexSpace("B", "batch", 6)
    sp_d = IndexSpace("D", "component", 5)
    ib, id0, id1 = Index("b", sp_b), Index("d0", sp_d), Index("d1", sp_d)

    spec_x = TensorSpec((ib, id0), dtype="float64", role="input", differentiable=True)
    spec_w = TensorSpec(
        (id0, id1), dtype="float64", role="parameter", differentiable=True
    )

    bx = input_tensor("bx", spec_x)
    bw1 = input_tensor("bw1", spec_w)
    bw2 = input_tensor("bw2", spec_w)
    u = tanh(einsum("bd,dk->bk", bx, bw1))
    scale_u = broadcast(
        constant("-1/4", TensorSpec(dtype="float64", role="constant")),
        u.spec.indices,
        (),
    )
    g = exp(multiply(scale_u, multiply(u, u)))
    h = multiply(u, g)
    out_b = einsum("bk,kj->bj", h, bw2)
    body = Program({"out": out_b})

    x = input_tensor("x", spec_x)
    w1 = input_tensor("w1", spec_w)
    w2 = input_tensor("w2", spec_w)
    y = region_call(
        body,
        (x, w1, w2),
        input_names=("bx", "bw1", "bw2"),
        output_names=("out",),
        policy=RegionPolicy(kind="checkpoint_tile"),
        name="gated_mlp",
    )
    loss = reduce_sum(multiply(y, y), (0, 1))
    reg_prog = Program({"loss": loss})
    flat_prog = inline_regions(reg_prog)

    rng = np.random.default_rng(11)
    feeds = {
        "x": rng.normal(size=(6, 5)) * 0.5,
        "w1": rng.normal(size=(5, 5)) * 0.4,
        "w2": rng.normal(size=(5, 5)) * 0.4,
    }

    # Reference autodiff.vjp parity
    ref_reg = vjp(reg_prog, feeds, {"loss": np.array(1.0)}).input_cotangents
    ref_flat = vjp(flat_prog, feeds, {"loss": np.array(1.0)}).input_cotangents
    for k in ("x", "w1", "w2"):
        np.testing.assert_allclose(ref_reg[k], ref_flat[k], rtol=1e-12, atol=1e-12)

    # Forward-mode linearize() parity
    jvp_reg = linearize(reg_prog, ("x", "w1", "w2")).program
    jvp_flat = linearize(flat_prog, ("x", "w1", "w2")).program
    jvp_feeds = {
        **feeds,
        "d_x": rng.normal(size=(6, 5)) * 0.3,
        "d_w1": rng.normal(size=(5, 5)) * 0.3,
        "d_w2": rng.normal(size=(5, 5)) * 0.3,
    }
    np.testing.assert_allclose(
        execute(jvp_reg, jvp_feeds).outputs["d_loss"],
        execute(jvp_flat, jvp_feeds).outputs["d_loss"],
        rtol=1e-12,
        atol=1e-12,
    )

    # 1st-order transpose_program() parity
    vjp_reg = transpose_program(reg_prog, ("loss",), inputs=("x", "w1", "w2")).program
    vjp_flat = transpose_program(flat_prog, ("loss",), inputs=("x", "w1", "w2")).program
    assert any(nd.op == "region_call" for nd in vjp_reg.live_nodes)
    feeds_1 = {**feeds, "bar_loss": np.array(1.0)}
    out_1_reg = execute(vjp_reg, feeds_1).outputs
    out_1_flat = execute(vjp_flat, feeds_1).outputs
    for k in ("bar_x", "bar_w1", "bar_w2"):
        np.testing.assert_allclose(out_1_reg[k], out_1_flat[k], rtol=1e-12, atol=1e-12)

    # 2nd-order AD parity: differentiate L2 = sum(bar_x^2) w.r.t. (x, w1, w2)
    l2_reg = Program(
        {
            "l2": reduce_sum(
                multiply(vjp_reg.outputs["bar_x"], vjp_reg.outputs["bar_x"]), (0, 1)
            )
        }
    )
    l2_flat = Program(
        {
            "l2": reduce_sum(
                multiply(vjp_flat.outputs["bar_x"], vjp_flat.outputs["bar_x"]), (0, 1)
            )
        }
    )
    vjp2_reg = transpose_program(l2_reg, ("l2",), inputs=("x", "w1", "w2")).program
    vjp2_flat = transpose_program(l2_flat, ("l2",), inputs=("x", "w1", "w2")).program
    feeds_2 = {**feeds_1, "bar_l2": np.array(1.0)}
    out_2_reg = execute(vjp2_reg, feeds_2).outputs
    out_2_flat = execute(vjp2_flat, feeds_2).outputs
    for k in ("bar_x", "bar_w1", "bar_w2"):
        np.testing.assert_allclose(out_2_reg[k], out_2_flat[k], rtol=1e-11, atol=1e-11)


# ---------------------------------------------------------------------------
# 3B. Single-Hop CSR Message Passing + Segmented Softmax:
#     Compact O(N) Stat Promotion + Local O(E) Recomputation + 1st & 2nd AD
# ---------------------------------------------------------------------------


def _build_single_hop_softmax_csr_program(
    *,
    n_nodes: int = 5,
    n_edges: int = 16,
    feat: int = 6,
    heads: int = 2,
    dtype: str = "float64",
    use_stop_grad_max: bool = True,
    generic_spaces: bool = False,
) -> Program:
    if generic_spaces:
        sp_n = IndexSpace(f"_array_extent_{n_nodes}", "matrix", n_nodes)
        sp_e = IndexSpace(f"_array_extent_{n_edges}", "matrix", n_edges)
        sp_c = IndexSpace(f"_array_extent_{feat}", "matrix", feat)
        sp_h = IndexSpace(f"_array_extent_{heads}", "matrix", heads)
    else:
        sp_n = IndexSpace("N", "atom", n_nodes)
        sp_e = IndexSpace("E", "pair", n_edges)
        sp_c = IndexSpace("C", "component", feat)
        sp_h = IndexSpace("H", "component", heads)

    def _build_body() -> Program:
        h_in = input_tensor(
            "h",
            TensorSpec(
                (Index("n", sp_n), Index("c", sp_c)),
                dtype=dtype,
                role="input",
                differentiable=True,
            ),
        )
        e_in = input_tensor(
            "e",
            TensorSpec(
                (Index("e", sp_e), Index("c", sp_c)),
                dtype=dtype,
                role="input",
                differentiable=True,
            ),
        )
        ws_in = input_tensor(
            "ws",
            TensorSpec(
                (Index("c", sp_c), Index("h", sp_h)),
                dtype=dtype,
                role="parameter",
                differentiable=True,
            ),
        )
        wm_in = input_tensor(
            "wm",
            TensorSpec(
                (Index("c", sp_c), Index("c1", sp_c)),
                dtype=dtype,
                role="parameter",
                differentiable=True,
            ),
        )
        dst_in = input_tensor(
            "dst_idx", TensorSpec((Index("e", sp_e),), dtype="int64", role="input")
        )
        src_in = input_tensor(
            "src_idx", TensorSpec((Index("e", sp_e),), dtype="int64", role="input")
        )

        hi = runtime_indexed_select(h_in, ((0, dst_in),), Index("e", sp_e))
        hj = runtime_indexed_select(h_in, ((0, src_in),), Index("e", sp_e))
        edge_feat = tanh(add(e_in, add(hi, hj)))
        logits = einsum("ec,ch->eh", edge_feat, ws_in)

        neg_big = broadcast(
            constant("-1000000", TensorSpec(dtype=dtype, role="constant")),
            (Index("n", sp_n), Index("h", sp_h)),
            (),
        )
        m_raw = runtime_indexed_max(neg_big, logits, ((0, dst_in),))
        m_stat = stop_gradient(m_raw) if use_stop_grad_max else m_raw
        m_e = runtime_indexed_select(m_stat, ((0, dst_in),), Index("e", sp_e))
        shifted = add(logits, m_e, coefficients=(1, -1))
        w_unnorm = exp(shifted)
        l_stat = runtime_indexed_scatter_add(
            w_unnorm, ((0, dst_in),), (Index("n", sp_n), Index("h", sp_h))
        )
        l_e = runtime_indexed_select(l_stat, ((0, dst_in),), Index("e", sp_e))
        alpha = divide(w_unnorm, l_e)
        alpha_scalar = reduce_sum(alpha, (1,))
        alpha_bc = broadcast(alpha_scalar, (Index("e", sp_e), Index("c", sp_c)), (0,))
        msg = multiply(einsum("ec,ck->ek", edge_feat, wm_in), alpha_bc)
        agg = runtime_indexed_scatter_add(
            msg, ((0, dst_in),), (Index("n", sp_n), Index("c", sp_c))
        )
        return Program({"agg": agg})

    body = _build_body()
    h = input_tensor(
        "h",
        TensorSpec(
            (Index("n", sp_n), Index("c", sp_c)),
            dtype=dtype,
            role="input",
            differentiable=True,
        ),
    )
    e = input_tensor(
        "e",
        TensorSpec(
            (Index("e", sp_e), Index("c", sp_c)),
            dtype=dtype,
            role="input",
            differentiable=True,
        ),
    )
    ws = input_tensor(
        "ws",
        TensorSpec(
            (Index("c", sp_c), Index("h", sp_h)),
            dtype=dtype,
            role="parameter",
            differentiable=True,
        ),
    )
    wm = input_tensor(
        "wm",
        TensorSpec(
            (Index("c", sp_c), Index("c1", sp_c)),
            dtype=dtype,
            role="parameter",
            differentiable=True,
        ),
    )
    dst = input_tensor(
        "dst_idx", TensorSpec((Index("e", sp_e),), dtype="int64", role="input")
    )
    src = input_tensor(
        "src_idx", TensorSpec((Index("e", sp_e),), dtype="int64", role="input")
    )

    agg = region_call(
        body,
        (h, e, ws, wm, dst, src),
        input_names=("h", "e", "ws", "wm", "dst_idx", "src_idx"),
        output_names=("agg",),
        policy=RegionPolicy(
            kind="csr_tile_fwd",
            edge_sym="E",
            node_sym="N",
            dst_idx_input=4,
            src_idx_input=5,
            save_node_stats=True,
            remat_edge_intermediates=True,
        ),
        name="softmax_csr_hop",
    )
    energy = reduce_sum(multiply(agg, agg), (0, 1))
    return Program({"energy": energy})


@pytest.mark.parametrize("use_stop_grad_max", [True, False])
def test_single_hop_csr_segmented_softmax_stat_promotion_and_2nd_order_ad(
    use_stop_grad_max: bool,
) -> None:
    n_nodes, n_edges, feat, heads = 5, 16, 6, 2
    reg_prog = _build_single_hop_softmax_csr_program(
        n_nodes=n_nodes,
        n_edges=n_edges,
        feat=feat,
        heads=heads,
        dtype="float64",
        use_stop_grad_max=use_stop_grad_max,
        generic_spaces=not use_stop_grad_max,
    )
    flat_prog = inline_regions(reg_prog)

    rng = np.random.default_rng(42 if use_stop_grad_max else 43)
    dst, src = _make_random_graph(rng, n_nodes, n_edges)
    feeds = {
        "h": rng.normal(size=(n_nodes, feat)) * 0.4,
        "e": rng.normal(size=(n_edges, feat)) * 0.4,
        "ws": rng.normal(size=(feat, heads)) * 0.3,
        "wm": rng.normal(size=(feat, feat)) * 0.3,
        "dst_idx": dst,
        "src_idx": src,
    }

    ad_kwargs = (
        {"allow_comparison_where": True, "allow_higher_order_where": True}
        if not use_stop_grad_max
        else {}
    )
    vjp_reg = transpose_program(
        reg_prog, ("energy",), inputs=("h", "e", "ws", "wm"), **ad_kwargs
    ).program
    vjp_flat = transpose_program(
        flat_prog, ("energy",), inputs=("h", "e", "ws", "wm"), **ad_kwargs
    ).program

    # Structural verification of O(N) stat promotion & local O(E) recomputation!
    fwd_regions = [
        nd
        for nd in vjp_reg.live_nodes
        if nd.op == "region_call" and region_policy(nd).kind == "csr_tile_fwd"
    ]
    vjp_regions = [
        nd
        for nd in vjp_reg.live_nodes
        if nd.op == "region_call" and region_policy(nd).kind == "csr_tile_vjp"
    ]
    assert len(fwd_regions) == 1
    assert len(vjp_regions) == 1

    fwd_r = fwd_regions[0]
    vjp_r = vjp_regions[0]
    # Compact O(N) stats (m, l) promoted to auxiliary outputs of forward region!
    saved_idxs = fwd_r.attrs.get("saved_stat_indices", ())
    assert len(saved_idxs) == 2
    assert int(fwd_r.attrs["n_outputs"]) == 3  # (agg, m, l)
    for slot in saved_idxs:
        # Both promoted stats are O(N, H) — never O(E)!
        body_out_nm = fwd_r.attrs["output_names"][slot]
        stat_shape = region_body_program(fwd_r).outputs[body_out_nm].spec.shape
        assert stat_shape == (n_nodes, heads)

    # Paired csr_tile_vjp reads saved stats as inputs, NEVER recomputes
    # runtime_indexed_max, and locally recomputes O(E) intermediates (`exp`, `divide`)!
    vjp_body = region_body_program(vjp_r)
    vjp_ops = [nd.op for nd in vjp_body.live_nodes]
    assert "runtime_indexed_max" not in vjp_ops
    assert "exp" in vjp_ops
    assert "divide" in vjp_ops
    # All forward O(E) tensors stayed strictly inside the regions (none saved as fwd outputs).
    for onm in fwd_r.attrs["output_names"]:
        assert region_body_program(fwd_r).outputs[onm].spec.shape[0] == n_nodes

    # 1st-order numerical parity
    feeds_1 = {**feeds, "bar_energy": np.array(1.0)}
    out_1_reg = execute(vjp_reg, feeds_1).outputs
    out_1_flat = execute(vjp_flat, feeds_1).outputs
    for key in ("bar_h", "bar_e", "bar_ws", "bar_wm"):
        np.testing.assert_allclose(
            out_1_reg[key], out_1_flat[key], rtol=1e-11, atol=1e-11
        )

    # 2nd-order AD parity: force-loss L2 = sum(bar_h^2) + sum(bar_e^2) differentiated w.r.t. (ws, wm, h, e)
    l2_reg = Program(
        {
            "l2": add(
                reduce_sum(
                    multiply(vjp_reg.outputs["bar_h"], vjp_reg.outputs["bar_h"]), (0, 1)
                ),
                reduce_sum(
                    multiply(vjp_reg.outputs["bar_e"], vjp_reg.outputs["bar_e"]), (0, 1)
                ),
            )
        }
    )
    l2_flat = Program(
        {
            "l2": add(
                reduce_sum(
                    multiply(vjp_flat.outputs["bar_h"], vjp_flat.outputs["bar_h"]),
                    (0, 1),
                ),
                reduce_sum(
                    multiply(vjp_flat.outputs["bar_e"], vjp_flat.outputs["bar_e"]),
                    (0, 1),
                ),
            )
        }
    )
    vjp2_reg = transpose_program(
        l2_reg, ("l2",), inputs=("h", "e", "ws", "wm"), **ad_kwargs
    ).program
    vjp2_flat = transpose_program(
        l2_flat, ("l2",), inputs=("h", "e", "ws", "wm"), **ad_kwargs
    ).program
    feeds_2 = {**feeds_1, "bar_l2": np.array(1.0)}
    out_2_reg = execute(vjp2_reg, feeds_2).outputs
    out_2_flat = execute(vjp2_flat, feeds_2).outputs
    for key in ("bar_h", "bar_e", "bar_ws", "bar_wm"):
        np.testing.assert_allclose(
            out_2_reg[key], out_2_flat[key], rtol=1e-10, atol=1e-10
        )


# ---------------------------------------------------------------------------
# 3C. Multi-Hop 2-Layer CSR Message-Passing Network Outlined by outline_csr_regions()
#     + 1st-Order Energy/Force Gradients + 2nd-Order Force-Loss Parameter Gradients
#     + End-to-End Dynamic CPU & CUDA Compilation
# ---------------------------------------------------------------------------


def _build_two_hop_csr_network(
    *,
    n_nodes: int = 6,
    n_edges: int = 18,
    feat: int = 8,
    heads: int = 2,
    dtype: str = "float32",
) -> tuple[Program, dict[str, dict[int, str]], tuple[str, ...], dict[str, str]]:
    sp_n = IndexSpace("N", "atom", n_nodes)
    sp_e = IndexSpace("E", "pair", n_edges)
    sp_c = IndexSpace("C", "component", feat)
    sp_h = IndexSpace("H", "component", heads)

    h0 = input_tensor(
        "h0",
        TensorSpec(
            (Index("n", sp_n), Index("c", sp_c)),
            dtype=dtype,
            role="input",
            differentiable=True,
        ),
    )
    edge_attr = input_tensor(
        "edge_attr",
        TensorSpec(
            (Index("e", sp_e), Index("c", sp_c)),
            dtype=dtype,
            role="input",
            differentiable=True,
        ),
    )
    dst_idx = input_tensor(
        "dst_idx", TensorSpec((Index("e", sp_e),), dtype="int64", role="input")
    )
    src_idx = input_tensor(
        "src_idx", TensorSpec((Index("e", sp_e),), dtype="int64", role="input")
    )

    w_spec = TensorSpec(
        (Index("c0", sp_c), Index("c1", sp_c)),
        dtype=dtype,
        role="parameter",
        differentiable=True,
    )
    ws_spec = TensorSpec(
        (Index("c0", sp_c), Index("h", sp_h)),
        dtype=dtype,
        role="parameter",
        differentiable=True,
    )
    wr_spec = TensorSpec(
        (Index("c0", sp_c),), dtype=dtype, role="parameter", differentiable=True
    )

    wm0 = input_tensor("wm0", w_spec)
    ws0 = input_tensor("ws0", ws_spec)
    wm1 = input_tensor("wm1", w_spec)
    ws1 = input_tensor("ws1", ws_spec)
    w_readout = input_tensor("w_readout", wr_spec)

    neg_big = broadcast(
        constant("-1000000", TensorSpec(dtype=dtype, role="constant")),
        (Index("n", sp_n), Index("h", sp_h)),
        (),
    )

    h = h0
    for wm, ws in ((wm0, ws0), (wm1, ws1)):
        hi = runtime_indexed_select(h, ((0, dst_idx),), Index("e", sp_e))
        hj = runtime_indexed_select(h, ((0, src_idx),), Index("e", sp_e))
        pre = tanh(add(edge_attr, add(hi, hj)))
        logits = einsum("ec,ch->eh", pre, ws)
        mx = stop_gradient(runtime_indexed_max(neg_big, logits, ((0, dst_idx),)))
        mx_e = runtime_indexed_select(mx, ((0, dst_idx),), Index("e", sp_e))
        ex = exp(add(logits, mx_e, coefficients=(1, -1)))
        denom = runtime_indexed_scatter_add(
            ex, ((0, dst_idx),), (Index("n", sp_n), Index("h", sp_h))
        )
        denom_e = runtime_indexed_select(denom, ((0, dst_idx),), Index("e", sp_e))
        alpha = reduce_sum(divide(ex, denom_e), (1,))
        alpha_bc = broadcast(alpha, (Index("e", sp_e), Index("c", sp_c)), (0,))
        msg = multiply(einsum("ec,ck->ek", pre, wm), alpha_bc)
        agg = runtime_indexed_scatter_add(
            msg, ((0, dst_idx),), (Index("n", sp_n), Index("c", sp_c))
        )
        h = add(h, tanh(agg))

    node_e = einsum("nc,c->n", h, w_readout)
    energy = reduce_sum(node_e, (0,))
    prog = Program({"energy": energy})
    dyn_axes = {
        "h0": {0: "N"},
        "edge_attr": {0: "E"},
        "dst_idx": {0: "E"},
        "src_idx": {0: "E"},
    }
    sym_order = ("N", "E")
    idx_targets = {"dst_idx": "N", "src_idx": "N"}
    return prog, dyn_axes, sym_order, idx_targets


def _make_two_hop_feeds(
    rng: np.random.Generator,
    *,
    n_nodes: int,
    n_edges: int,
    feat: int = 8,
    heads: int = 2,
    dtype: str = "float32",
) -> dict[str, np.ndarray]:
    np_dt = np.dtype(dtype)
    dst, src = _make_random_graph(rng, n_nodes, n_edges)
    return {
        "h0": (rng.normal(size=(n_nodes, feat)) * 0.35).astype(np_dt),
        "edge_attr": (rng.normal(size=(n_edges, feat)) * 0.35).astype(np_dt),
        "dst_idx": dst,
        "src_idx": src,
        "wm0": (rng.normal(size=(feat, feat)) * 0.25).astype(np_dt),
        "ws0": (rng.normal(size=(feat, heads)) * 0.25).astype(np_dt),
        "wm1": (rng.normal(size=(feat, feat)) * 0.25).astype(np_dt),
        "ws1": (rng.normal(size=(feat, heads)) * 0.25).astype(np_dt),
        "w_readout": (rng.normal(size=(feat,)) * 0.3).astype(np_dt),
    }


def test_two_hop_csr_outline_first_and_second_order_ad_parity() -> None:
    n_nodes, n_edges, feat, heads = 6, 18, 8, 2
    raw_prog, dyn_axes, sym_order, idx_targets = _build_two_hop_csr_network(
        n_nodes=n_nodes, n_edges=n_edges, feat=feat, heads=heads, dtype="float64"
    )
    outlined = outline_csr_regions(
        raw_prog,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
    )

    fwd_regions = [nd for nd in outlined.live_nodes if nd.op == "region_call"]
    assert len(fwd_regions) == 2
    for r in fwd_regions:
        pol = region_policy(r)
        assert pol.kind == "csr_tile_fwd"
        assert pol.edge_sym == "E"
        assert pol.node_sym == "N"
        assert pol.dst_idx_input is not None
        assert pol.src_idx_input is not None

    # Inlined outlined program matches original raw program exactly.
    inlined = inline_regions(outlined)
    rng = np.random.default_rng(101)
    feeds = _make_two_hop_feeds(
        rng, n_nodes=n_nodes, n_edges=n_edges, feat=feat, heads=heads, dtype="float64"
    )
    e_raw = execute(raw_prog, feeds).outputs["energy"]
    e_out = execute(outlined, feeds).outputs["energy"]
    e_inl = execute(inlined, feeds).outputs["energy"]
    np.testing.assert_allclose(e_out, e_raw, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(e_inl, e_raw, rtol=1e-13, atol=1e-13)

    # 1st-order AD on outlined vs inlined
    wrt_1 = ("h0", "edge_attr", "wm0", "ws0", "wm1", "ws1", "w_readout")
    vjp1_reg = transpose_program(outlined, ("energy",), inputs=wrt_1).program
    vjp1_flat = transpose_program(inlined, ("energy",), inputs=wrt_1).program

    # Verify forward region deduplication (exactly 2 unified fwd + 2 paired vjp regions).
    live_fwd = [
        nd
        for nd in vjp1_reg.live_nodes
        if nd.op == "region_call" and region_policy(nd).kind == "csr_tile_fwd"
    ]
    live_vjp = [
        nd
        for nd in vjp1_reg.live_nodes
        if nd.op == "region_call" and region_policy(nd).kind == "csr_tile_vjp"
    ]
    assert len(live_fwd) == 2
    assert len(live_vjp) == 2
    for fr in live_fwd:
        assert len(fr.attrs.get("saved_stat_indices", ())) == 2

    feeds_1 = {**feeds, "bar_energy": np.array(1.0)}
    out_1_reg = execute(vjp1_reg, feeds_1).outputs
    out_1_flat = execute(vjp1_flat, feeds_1).outputs
    for name in wrt_1:
        np.testing.assert_allclose(
            out_1_reg[f"bar_{name}"], out_1_flat[f"bar_{name}"], rtol=1e-11, atol=1e-11
        )

    # 2nd-order AD: force-training loss L_force = sum((bar_edge_attr)^2) + sum((bar_h0)^2)
    # differentiated w.r.t. all model parameters!
    def _force_loss_program(vjp_p: Program) -> Program:
        lh = reduce_sum(
            multiply(vjp_p.outputs["bar_h0"], vjp_p.outputs["bar_h0"]), (0, 1)
        )
        le = reduce_sum(
            multiply(vjp_p.outputs["bar_edge_attr"], vjp_p.outputs["bar_edge_attr"]),
            (0, 1),
        )
        return Program({"force_loss": add(lh, le)})

    param_names = ("wm0", "ws0", "wm1", "ws1", "w_readout")
    fl_reg = _force_loss_program(vjp1_reg)
    fl_flat = _force_loss_program(vjp1_flat)
    vjp2_reg = transpose_program(fl_reg, ("force_loss",), inputs=param_names).program
    vjp2_flat = transpose_program(fl_flat, ("force_loss",), inputs=param_names).program

    feeds_2 = {**feeds_1, "bar_force_loss": np.array(1.0)}
    out_2_reg = execute(vjp2_reg, feeds_2).outputs
    out_2_flat = execute(vjp2_flat, feeds_2).outputs
    for p_nm in param_names:
        np.testing.assert_allclose(
            out_2_reg[f"bar_{p_nm}"],
            out_2_flat[f"bar_{p_nm}"],
            rtol=1e-10,
            atol=1e-10,
        )


# ---------------------------------------------------------------------------
# 4. End-to-End CPU & CUDA Compilation (compile_and_load) on Outlined Regions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "backend",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not _has_cuda_gpu(), reason="CUDA toolkit/GPU not available"
            ),
        ),
    ],
)
def test_outlined_csr_region_1st_and_2nd_order_compile_and_load(
    backend: typing.Literal["cpu", "cuda"], tmp_path: Path
) -> None:
    trace_n, trace_e, feat, heads = 6, 18, 8, 2
    raw_prog, dyn_axes, sym_order, idx_targets = _build_two_hop_csr_network(
        n_nodes=trace_n, n_edges=trace_e, feat=feat, heads=heads, dtype="float32"
    )
    outlined = outline_csr_regions(
        raw_prog,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
    )
    inlined = inline_regions(outlined)

    # 1st-order VJP program (with csr_tile_fwd + csr_tile_vjp regions)
    wrt_1 = ("h0", "edge_attr", "wm0", "ws0", "wm1", "ws1", "w_readout")
    vjp1_reg = transpose_program(outlined, ("energy",), inputs=wrt_1).program
    vjp1_flat = transpose_program(inlined, ("energy",), inputs=wrt_1).program

    # 2nd-order force-loss parameter-gradient program
    loss_scale = constant("1/16", TensorSpec(dtype="float32", role="constant"))
    lh = reduce_sum(
        multiply(vjp1_reg.outputs["bar_h0"], vjp1_reg.outputs["bar_h0"]), (0, 1)
    )
    le = reduce_sum(
        multiply(vjp1_reg.outputs["bar_edge_attr"], vjp1_reg.outputs["bar_edge_attr"]),
        (0, 1),
    )
    fl_reg = Program({"force_loss": multiply(loss_scale, add(lh, le))})
    param_names = ("wm0", "ws0", "wm1", "ws1", "w_readout")
    vjp2_reg = transpose_program(fl_reg, ("force_loss",), inputs=param_names).program

    lh_f = reduce_sum(
        multiply(vjp1_flat.outputs["bar_h0"], vjp1_flat.outputs["bar_h0"]), (0, 1)
    )
    le_f = reduce_sum(
        multiply(
            vjp1_flat.outputs["bar_edge_attr"], vjp1_flat.outputs["bar_edge_attr"]
        ),
        (0, 1),
    )
    vjp2_flat = transpose_program(
        Program({"force_loss": multiply(loss_scale, add(lh_f, le_f))}),
        ("force_loss",),
        inputs=param_names,
    ).program

    target = _detect_cuda_target() if backend == "cuda" else "sm_80"
    compiled_1 = compile_and_load(
        vjp1_reg,
        backend=backend,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        target=target,
        cache_dir=tmp_path / f"cache1_{backend}",
    )
    compiled_2 = compile_and_load(
        vjp2_reg,
        backend=backend,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        target=target,
        cache_dir=tmp_path / f"cache2_{backend}",
    )

    try:
        # Check exact numerical parity at trace size against reference interpreter
        rng = np.random.default_rng(2027)
        feeds_trace = _make_two_hop_feeds(
            rng,
            n_nodes=trace_n,
            n_edges=trace_e,
            feat=feat,
            heads=heads,
            dtype="float32",
        )
        feeds_1_trace = {**feeds_trace, "bar_energy": np.array(1.0, dtype=np.float32)}
        ref_1 = execute(vjp1_flat, feeds_1_trace).outputs
        got_1 = compiled_1.run(feeds_1_trace)
        for nm in wrt_1:
            max_err = float(np.max(np.abs(got_1[f"bar_{nm}"] - ref_1[f"bar_{nm}"])))
            assert max_err <= 1e-5, f"{backend} 1st-order {nm} max_abs_err={max_err}"

        feeds_2_trace = {
            **feeds_1_trace,
            "bar_force_loss": np.array(1.0, dtype=np.float32),
        }
        ref_2 = execute(vjp2_flat, feeds_2_trace).outputs
        got_2 = compiled_2.run(feeds_2_trace)
        for nm in param_names:
            max_err = float(np.max(np.abs(got_2[f"bar_{nm}"] - ref_2[f"bar_{nm}"])))
            assert max_err <= 1e-5, f"{backend} 2nd-order {nm} max_abs_err={max_err}"

        # Also verify dynamic runtime execution at DIFFERENT (N, E) sizes than trace!
        dyn_n, dyn_e = 11, 37
        feeds_dyn = _make_two_hop_feeds(
            rng, n_nodes=dyn_n, n_edges=dyn_e, feat=feat, heads=heads, dtype="float32"
        )
        feeds_1_dyn = {**feeds_dyn, "bar_energy": np.array(1.0, dtype=np.float32)}
        feeds_2_dyn = {
            **feeds_1_dyn,
            "bar_force_loss": np.array(1.0, dtype=np.float32),
        }
        # Build matching-size reference interpreter programs for (dyn_n, dyn_e)
        raw_dyn, _, _, _ = _build_two_hop_csr_network(
            n_nodes=dyn_n, n_edges=dyn_e, feat=feat, heads=heads, dtype="float32"
        )
        ref_1_dyn_prog = transpose_program(raw_dyn, ("energy",), inputs=wrt_1).program
        ref_1_dyn = execute(ref_1_dyn_prog, feeds_1_dyn).outputs
        got_1_dyn = compiled_1.run(feeds_1_dyn)
        for nm in wrt_1:
            max_err = float(
                np.max(np.abs(got_1_dyn[f"bar_{nm}"] - ref_1_dyn[f"bar_{nm}"]))
            )
            assert max_err <= 1e-5, (
                f"{backend} dynamic 1st-order {nm} max_abs_err={max_err}"
            )

        lh_d = reduce_sum(
            multiply(
                ref_1_dyn_prog.outputs["bar_h0"], ref_1_dyn_prog.outputs["bar_h0"]
            ),
            (0, 1),
        )
        le_d = reduce_sum(
            multiply(
                ref_1_dyn_prog.outputs["bar_edge_attr"],
                ref_1_dyn_prog.outputs["bar_edge_attr"],
            ),
            (0, 1),
        )
        ref_2_dyn_prog = transpose_program(
            Program({"force_loss": multiply(loss_scale, add(lh_d, le_d))}),
            ("force_loss",),
            inputs=param_names,
        ).program
        ref_2_dyn = execute(ref_2_dyn_prog, feeds_2_dyn).outputs
        got_2_dyn = compiled_2.run(feeds_2_dyn)
        for nm in param_names:
            max_err = float(
                np.max(np.abs(got_2_dyn[f"bar_{nm}"] - ref_2_dyn[f"bar_{nm}"]))
            )
            assert max_err <= 1e-5, (
                f"{backend} dynamic 2nd-order {nm} max_abs_err={max_err}"
            )
    finally:
        compiled_1.close()
        compiled_2.close()
