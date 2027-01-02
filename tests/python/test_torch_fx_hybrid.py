"""Tests for generic FX hybrid partitioning around external PyTorch custom ops."""

from __future__ import annotations

import typing

import pytest

torch = pytest.importorskip("torch")
from generative_compiler.torch_fx import (  # noqa: E402
    HybridCompiledGraph,
    compile_fx_hybrid,
    has_external_ops,
    make_torch_compile_backend,
)
from torch.fx.experimental.proxy_tensor import make_fx  # noqa: E402


@torch.library.custom_op("gc_test_hybrid::scale_pair", mutates_args=())
def _scale_pair_op(x: torch.Tensor, factor: float) -> tuple[torch.Tensor, torch.Tensor]:
    return x * factor, x * (factor + 1.0)


@_scale_pair_op.register_fake
def _scale_pair_fake(
    x: torch.Tensor, factor: float
) -> tuple[torch.Tensor, torch.Tensor]:
    del factor
    return torch.empty_like(x), torch.empty_like(x)


def _scale_pair_setup_ctx(ctx: typing.Any, inputs: tuple, output: tuple) -> None:
    del output
    ctx.factor = float(inputs[1])


def _scale_pair_bwd(
    ctx: typing.Any, g0: torch.Tensor, g1: torch.Tensor
) -> tuple[torch.Tensor, None]:
    f = float(ctx.factor)
    return g0 * f + g1 * (f + 1.0), None


_scale_pair_op.register_autograd(_scale_pair_bwd, setup_context=_scale_pair_setup_ctx)


def test_hybrid_partitioner_multi_output_custom_op_symbolic_cpu() -> None:
    """Custom multi-output op splits graph cleanly into compiled dynamic-shape GC clusters."""
    torch.manual_seed(0)
    w1 = torch.randn(8, 12, dtype=torch.float32)
    w2 = torch.randn(12, 8, dtype=torch.float32)
    w3 = torch.randn(8, 4, dtype=torch.float32)

    def fn(x: torch.Tensor) -> torch.Tensor:
        # Wave 0: pre-custom MLP + activation
        h0 = torch.nn.functional.silu(x @ w1) @ w2 + x
        # External multi-output custom op
        a, b = _scale_pair_op(h0, 1.5)
        # Wave 1: post-custom combine + MLP + reduction
        h1 = torch.tanh(a - 0.25 * b) + 0.5 * h0
        return (h1 @ w3) * 2.0 + 1.0

    x_trace = torch.randn(11, 8, dtype=torch.float32)
    gm = make_fx(fn, tracing_mode="symbolic", _allow_non_fake_inputs=True)(x_trace)
    assert has_external_ops(gm)

    hybrid = compile_fx_hybrid(
        gm,
        (x_trace,),
        execution="native_cpu",
        enable_autograd=False,
        fallback_on_error=False,
    )
    assert isinstance(hybrid, HybridCompiledGraph)
    summary = hybrid.hybrid_summary()
    assert len(summary.clusters) == 2
    assert all(c.compiled_native for c in summary.clusters)
    assert summary.n_fallback_ops == 0
    assert summary.n_gc_ops >= 8
    assert summary.gc_op_fraction > 0.6

    # Verify across multiple unseen dynamic leading extents without recompiling.
    for n_rows in (5, 17, 33):
        x_rt = torch.randn(n_rows, 8, dtype=torch.float32)
        ref = fn(x_rt)
        got = hybrid(x_rt)
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


def test_hybrid_partitioner_wave_coalescing_and_autograd_cpu() -> None:
    """Independent pre-custom branches coalesce into one wave cluster and support autograd."""
    torch.manual_seed(1)
    w_a = torch.randn(6, 6, dtype=torch.float32)
    w_b = torch.randn(6, 6, dtype=torch.float32)
    w_out = torch.randn(6, 3, dtype=torch.float32)

    def fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # Two independent wave-0 branches coalesced into a single GC cluster.
        u = torch.sin(x @ w_a) + x * 0.5
        v = torch.cos(y @ w_b) - y * 0.25
        a, b = _scale_pair_op(u + v, 2.0)
        z = torch.nn.functional.silu(a + 0.3 * b) @ w_out
        return (z * z).sum()

    x0 = torch.randn(9, 6, dtype=torch.float32)
    y0 = torch.randn(9, 6, dtype=torch.float32)
    gm = make_fx(fn, tracing_mode="symbolic", _allow_non_fake_inputs=True)(x0, y0)
    hybrid = compile_fx_hybrid(
        gm,
        (x0, y0),
        execution="native_cpu",
        enable_autograd=True,
        fallback_on_error=False,
    )
    summary = hybrid.hybrid_summary()
    assert len(summary.clusters) == 2
    assert all(c.compiled_native for c in summary.clusters)

    x_rt = torch.randn(15, 6, dtype=torch.float32, requires_grad=True)
    y_rt = torch.randn(15, 6, dtype=torch.float32, requires_grad=True)
    x_ref = x_rt.detach().clone().requires_grad_(True)
    y_ref = y_rt.detach().clone().requires_grad_(True)

    loss_got = hybrid(x_rt, y_rt)
    gx_got, gy_got = torch.autograd.grad(loss_got, (x_rt, y_rt))
    loss_ref = fn(x_ref, y_ref)
    gx_ref, gy_ref = torch.autograd.grad(loss_ref, (x_ref, y_ref))

    torch.testing.assert_close(loss_got, loss_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(gx_got, gx_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(gy_got, gy_ref, rtol=1e-4, atol=1e-4)


def test_torch_compile_backend_delegates_hybrid_graphs() -> None:
    """make_torch_compile_backend automatically compiles hybrid graphs without failing."""
    torch.manual_seed(2)
    w = torch.randn(4, 4, dtype=torch.float32)

    def fn(x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(x @ w) + x * 2.0
        a, b = _scale_pair_op(h, 0.75)
        return torch.nn.functional.silu(a - b) @ w + h

    x0 = torch.randn(10, 4, dtype=torch.float32)
    gm = make_fx(fn, tracing_mode="symbolic", _allow_non_fake_inputs=True)(x0)
    backend = make_torch_compile_backend(
        execution="native_cpu", enable_autograd=False, allow_external_ops=True
    )
    compiled = backend(gm, [x0])
    assert isinstance(compiled, HybridCompiledGraph)

    for n in (7, 19):
        x_rt = torch.randn(n, 4, dtype=torch.float32)
        torch.testing.assert_close(compiled(x_rt), fn(x_rt), rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hybrid_partitioner_cuda_and_cuda_graph_capture() -> None:
    """Hybrid native CUDA clusters + external custom op capture into one CUDAGraph."""
    torch.manual_seed(3)
    dev = torch.device("cuda")
    w1 = torch.randn(16, 32, dtype=torch.float32, device=dev)
    w2 = torch.randn(32, 16, dtype=torch.float32, device=dev)
    w3 = torch.randn(16, 8, dtype=torch.float32, device=dev)

    def fn(x: torch.Tensor) -> torch.Tensor:
        h0 = torch.nn.functional.silu(x @ w1) @ w2 + x
        a, b = _scale_pair_op(h0, 1.25)
        h1 = torch.tanh(a - 0.5 * b) + h0
        return torch.nn.functional.silu(h1) @ w3

    x_trace = torch.randn(23, 16, dtype=torch.float32, device=dev)
    gm = make_fx(fn, tracing_mode="symbolic", _allow_non_fake_inputs=True)(x_trace)
    major, minor = torch.cuda.get_device_capability()
    target = f"sm_{major}{minor}"

    hybrid = compile_fx_hybrid(
        gm,
        (x_trace,),
        execution="native_cuda",
        enable_autograd=False,
        target=target,
        fallback_on_error=False,
    )
    summary = hybrid.hybrid_summary()
    assert len(summary.clusters) == 2
    assert all(c.compiled_native for c in summary.clusters)

    # Direct dynamic execution across two unseen shapes.
    for n in (64, 256):
        x_rt = torch.randn(n, 16, dtype=torch.float32, device=dev)
        torch.testing.assert_close(hybrid(x_rt), fn(x_rt), rtol=1e-4, atol=1e-4)

    # Single whole-graph CUDA Graph capture + replay across GC clusters and external op.
    x_static = torch.randn(128, 16, dtype=torch.float32, device=dev)
    # Warmup so persistent arenas and caching allocator pools are prepared before capture.
    for _ in range(3):
        _ = hybrid(x_static)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_static = hybrid(x_static)

    for _ in range(3):
        x_new = torch.randn(128, 16, dtype=torch.float32, device=dev)
        x_static.copy_(x_new)
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(y_static, fn(x_new), rtol=1e-4, atol=1e-4)

    # Verify both clusters shared one external CUDA dynamic workspace arena.
    assert hybrid._shared_workspace is not None
    assert hybrid._shared_workspace._buf is not None
    hybrid.close()
    assert hybrid._shared_workspace._buf is None


def test_hybrid_single_owner_inplace_and_target_only_scatter_cpu() -> None:
    """Single-owner in-place ops fuse into clusters and target-only scatter symbols resolve cleanly."""
    torch.manual_seed(4)
    w = torch.randn(8, 8, dtype=torch.float32)

    def fn(
        nodes: torch.Tensor, edge_feat: torch.Tensor, dst: torch.Tensor
    ) -> torch.Tensor:
        # Wave 0: edge MLP + single-owner masked_fill_ + custom op
        h = torch.nn.functional.silu(edge_feat @ w)
        mask = h < 0.0
        h = h.masked_fill_(mask, 0.0)
        a, b = _scale_pair_op(h, 0.5)
        # Wave 1: output-only scatter into node extent (supplied by nodes.shape[0])
        msg = (a + b) * 0.5
        acc = msg.new_zeros((nodes.shape[0], 8))
        acc = acc.index_add_(0, dst, msg)
        acc = acc.add_(acc * 0.1)
        return acc

    n0 = torch.randn(7, 4, dtype=torch.float32)
    e0 = torch.randn(19, 8, dtype=torch.float32)
    d0 = torch.randint(0, 7, (19,), dtype=torch.int64)
    gm = make_fx(fn, tracing_mode="symbolic", _allow_non_fake_inputs=True)(n0, e0, d0)
    hybrid = compile_fx_hybrid(
        gm,
        (n0, e0, d0),
        execution="native_cpu",
        enable_autograd=False,
        fallback_on_error=False,
    )
    summary = hybrid.hybrid_summary()
    assert len(summary.clusters) == 2
    assert all(c.compiled_native for c in summary.clusters)
    assert summary.n_fallback_ops == 0
    assert "aten.masked_fill_.Scalar" not in summary.external_op_counts
    assert "aten.index_add_.default" not in summary.external_op_counts
    assert "aten.add_.Tensor" not in summary.external_op_counts

    for n_nodes, n_edges in ((5, 13), (11, 29)):
        nr = torch.randn(n_nodes, 4, dtype=torch.float32)
        er = torch.randn(n_edges, 8, dtype=torch.float32)
        dr = torch.randint(0, n_nodes, (n_edges,), dtype=torch.int64)
        torch.testing.assert_close(
            hybrid(nr, er, dr), fn(nr, er, dr), rtol=1e-5, atol=1e-5
        )
    hybrid.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hybrid_shared_cuda_workspace_grows_across_dynamic_shapes() -> None:
    """Shared CUDA workspace grows seamlessly across dynamic shapes and multiple clusters."""
    torch.manual_seed(5)
    dev = torch.device("cuda")
    w1 = torch.randn(16, 32, dtype=torch.float32, device=dev)
    w2 = torch.randn(32, 16, dtype=torch.float32, device=dev)
    cpu_scale = torch.tensor(
        [1.5], dtype=torch.float32
    )  # Tests CPU->CUDA const folding

    def fn(x: torch.Tensor) -> torch.Tensor:
        s = cpu_scale.to(x.device)
        h0 = torch.nn.functional.silu(x @ w1) @ w2 + x * s
        a, b = _scale_pair_op(h0, 0.75)
        h1 = torch.tanh(a + b) @ w1
        c, d = _scale_pair_op(h1, 1.25)
        return (c - d) @ w2

    x_trace = torch.randn(13, 16, dtype=torch.float32, device=dev)
    gm = make_fx(fn, tracing_mode="symbolic", _allow_non_fake_inputs=True)(x_trace)
    major, minor = torch.cuda.get_device_capability()
    target = f"sm_{major}{minor}"

    hybrid = compile_fx_hybrid(
        gm,
        (x_trace,),
        execution="native_cuda",
        enable_autograd=False,
        target=target,
        fallback_on_error=False,
    )
    summary = hybrid.hybrid_summary()
    assert len(summary.clusters) == 3
    assert all(c.compiled_native for c in summary.clusters)

    # Progressively grow dynamic extent so the shared workspace must reallocate & rebind.
    prev_cap = 0
    for n in (32, 512, 4096):
        x_rt = torch.randn(n, 16, dtype=torch.float32, device=dev)
        got = hybrid(x_rt)
        torch.testing.assert_close(got, fn(x_rt), rtol=1e-4, atol=1e-4)
        assert hybrid._shared_workspace is not None
        cap = int(hybrid._shared_workspace._buf.numel())
        assert cap >= prev_cap
        prev_cap = cap

    # Capture at the largest shape into a single CUDAGraph (verifies CPU->CUDA const folding).
    x_cap = torch.randn(4096, 16, dtype=torch.float32, device=dev)
    for _ in range(2):
        _ = hybrid(x_cap)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_cap = hybrid(x_cap)
    x_next = torch.randn(4096, 16, dtype=torch.float32, device=dev)
    x_cap.copy_(x_next)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(y_cap, fn(x_next), rtol=1e-4, atol=1e-4)
    hybrid.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_hybrid_zero_copy_int_pointwise_fusion_and_no_memory_leak() -> None:
    """Verify fused CUDA int64 pointwise ops, zero-copy IO, and zero per-call VRAM leak."""
    torch.manual_seed(6)
    dev = torch.device("cuda")
    w = torch.randn(16, 16, dtype=torch.float32, device=dev)

    def fn(x: torch.Tensor, raw_idx: torch.Tensor) -> torch.Tensor:
        # Pure int64 negative-index normalization + clamping chain (fused into 1 CUDA kernel)
        n_rows = x.shape[0]
        is_neg = raw_idx < 0
        norm_idx = torch.where(is_neg, raw_idx + n_rows, raw_idx)
        in_bounds = (norm_idx >= 0) & (norm_idx < n_rows)
        safe_idx = torch.where(in_bounds, norm_idx, torch.zeros_like(norm_idx))
        gathered = torch.index_select(x, 0, safe_idx)
        h = torch.nn.functional.silu(gathered @ w)
        a, b = _scale_pair_op(h, 0.75)
        return (a + b) @ w + gathered

    x0 = torch.randn(23, 16, dtype=torch.float32, device=dev)
    i0 = torch.randint(-5, 25, (41,), dtype=torch.int64, device=dev)
    gm = make_fx(fn, tracing_mode="symbolic", _allow_non_fake_inputs=True)(x0, i0)
    major, minor = torch.cuda.get_device_capability()
    target = f"sm_{major}{minor}"

    hybrid = compile_fx_hybrid(
        gm,
        (x0, i0),
        execution="native_cuda",
        enable_autograd=False,
        target=target,
        fallback_on_error=False,
    )
    summary = hybrid.hybrid_summary()
    assert any(c.wave == -1 for c in summary.clusters), "Expected fused int_pw cluster"
    assert summary.n_fallback_ops == 0

    for n_r, n_e in ((19, 64), (128, 1024)):
        xr = torch.randn(n_r, 16, dtype=torch.float32, device=dev)
        ir = torch.randint(-10, n_r + 5, (n_e,), dtype=torch.int64, device=dev)
        torch.testing.assert_close(hybrid(xr, ir), fn(xr, ir), rtol=1e-4, atol=1e-4)

    # Confirm zero per-call VRAM growth over repeated calls without gc.collect().
    x_rep = torch.randn(256, 16, dtype=torch.float32, device=dev)
    i_rep = torch.randint(-5, 256, (2048,), dtype=torch.int64, device=dev)
    _ = hybrid(x_rep, i_rep)
    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated()
    for _ in range(10):
        _ = hybrid(x_rep, i_rep)
    torch.cuda.synchronize()
    mem_after = torch.cuda.memory_allocated()
    assert mem_after - mem_before < 1024 * 1024, (
        f"Unexpected VRAM growth across repeated calls: {(mem_after - mem_before) / 1e6:.2f} MB"
    )
    hybrid.close()
