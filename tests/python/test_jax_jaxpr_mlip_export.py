"""Tests for direct JAX ClosedJaxpr -> dynamic (N, E) TensorIR MLIP AOT export."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from generative_compiler.mlip.array_api_trace import TracedMlipProgram

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from generative_compiler.jax_jaxpr import trace_jax_edge_mlip  # noqa: E402
from generative_compiler.tensor import compile_dynamic_program, execute  # noqa: E402


def _eval_traced_edge_program(
    traced: TracedMlipProgram,
    edge_vec: np.ndarray,
    dst_idx: np.ndarray,
    src_idx: np.ndarray,
    dst_type: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    feeds = dict(traced.weight_feeds)
    feeds.update(
        {
            "edge_vec": edge_vec.astype(np.float32),
            "dst_idx": dst_idx.astype(np.int64),
            "src_idx": src_idx.astype(np.int64),
            "dst_type": dst_type.astype(np.int64),
            "dst_type_e": dst_type[dst_idx].astype(np.int64),
            "src_type_e": dst_type[src_idx].astype(np.int64),
        }
    )
    res = execute(traced.program, feeds)
    return (
        float(np.asarray(res.outputs["energy"])),
        np.asarray(res.outputs["atom_energy"], dtype=np.float64),
        np.asarray(res.outputs["edge_grad"], dtype=np.float64),
    )


def _assert_dynamic_cuda_codegen(traced: TracedMlipProgram) -> None:
    """Verify the traced program promotes cleanly to dynamic (N, E) CUDA source."""
    bundle = compile_dynamic_program(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
    )
    assert bundle.manifest["symbol_order"] == ["N", "E"]
    assert "edge_grad" in bundle.manifest["outputs"]
    assert "energy" in bundle.manifest["outputs"]
    assert len(bundle.cuda_source) > 200
    # Regression guard: any NodeLocal kernel must launch strictly AFTER any rowdot
    # step whose output slot it consumes (never before).
    src = bundle.cuda_source
    eval_start = src.find("static int gqc_cuda_eval(")
    if eval_start != -1:
        eval_body = src[eval_start:]
        rowdot_pos = eval_body.find("_rowdot<<<")
        if rowdot_pos != -1:
            # Verify the scalar reduction reads a slot written after rowdot.
            sreduce_pos = eval_body.find("_sreduce<<<")
            assert sreduce_pos > rowdot_pos
            # Extract dyn_offsets[out] written by rowdot and verify no earlier nodelocal reads it.
            import re

            m_rd = re.search(r"_rowdot<<<[^;]+ctx->dyn_offsets\[(\d+)\]\)", eval_body)
            if m_rd is not None:
                rd_slot = int(m_rd.group(1))
                for m_nl in re.finditer(
                    r"gqc_nodelocal_r(\d+)[^;]*;", eval_body[:rowdot_pos]
                ):
                    rid = m_nl.group(1)
                    k_start = src.find(f"gqc_nodelocal_r{rid}(")
                    k_end = src.find("\n__global__", k_start + 1)
                    k_body = src[k_start:k_end]
                    assert f"dyn_off_{rd_slot}" not in k_body, (
                        f"NodeLocal kernel r{rid} launched before rowdot but read rowdot slot {rd_slot}"
                    )


def test_trace_pure_jax_edge_gnn_dynamic_ne_parity() -> None:
    """Pure JAX edge-graph MPNN compiles with dynamic (N, E) and matches jax.value_and_grad."""
    rng = np.random.default_rng(123)
    w_emb = jnp.asarray(rng.normal(scale=0.3, size=(2, 8)).astype(np.float32))
    w_msg = jnp.asarray(rng.normal(scale=0.2, size=(20, 8)).astype(np.float32))
    b_msg = jnp.asarray(rng.normal(scale=0.05, size=(8,)).astype(np.float32))
    w_out = jnp.asarray(rng.normal(scale=0.2, size=(8, 1)).astype(np.float32))
    rcut = 5.0

    def jax_gnn(ev: Any, di: Any, si: Any, dt: Any) -> tuple[Any, Any]:
        r2 = jnp.sum(ev * ev, axis=-1)
        r = jnp.sqrt(r2 + 1e-12)
        u = jnp.clip(r / rcut, 0.0, 1.0)
        fc = 0.5 * (jnp.cos(jnp.pi * u) + 1.0)
        centers = jnp.linspace(0.5, rcut, 4)
        rbf = jnp.exp(-1.5 * (r[:, None] - centers[None, :]) ** 2) * fc[:, None]
        h0 = w_emb[dt]
        msg_in = jnp.concatenate([h0[di], h0[si], rbf], axis=-1)
        msg = jax.nn.silu(msg_in @ w_msg + b_msg) * fc[:, None]
        agg = jnp.zeros((dt.shape[0], 8), dtype=ev.dtype).at[di].add(msg)
        e_atom = jnp.squeeze((h0 + agg) @ w_out, axis=-1)
        return jnp.sum(e_atom), e_atom

    traced, spec = trace_jax_edge_mlip(
        jax_gnn,
        rcut=rcut,
        species=("H", "O"),
        architecture="jax-gnn-test",
        trace_n_atoms=7,
        trace_n_edges=17,
    )
    assert spec.architecture == "jax-gnn-test"
    assert spec.type_map == ("H", "O")
    assert spec.rcut == rcut
    assert traced.symbol_order == ("N", "E")

    ev_np = rng.uniform(-1.5, 1.5, size=(17, 3)).astype(np.float32)
    di_np = rng.integers(0, 7, size=(17,), dtype=np.int64)
    si_np = rng.integers(0, 7, size=(17,), dtype=np.int64)
    dt_np = rng.integers(0, 2, size=(7,), dtype=np.int64)

    ref_e, ref_eg = jax.value_and_grad(
        lambda e_in: jax_gnn(
            e_in,
            jnp.asarray(di_np, dtype=jnp.int32),
            jnp.asarray(si_np, dtype=jnp.int32),
            jnp.asarray(dt_np, dtype=jnp.int32),
        )[0]
    )(jnp.asarray(ev_np))
    _, ref_ea = jax_gnn(
        jnp.asarray(ev_np),
        jnp.asarray(di_np, dtype=jnp.int32),
        jnp.asarray(si_np, dtype=jnp.int32),
        jnp.asarray(dt_np, dtype=jnp.int32),
    )
    got_e, got_ea, got_eg = _eval_traced_edge_program(
        traced, ev_np, di_np, si_np, dt_np
    )

    np.testing.assert_allclose(got_e, float(ref_e), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_ea, np.asarray(ref_ea), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_eg, np.asarray(ref_eg), rtol=1e-4, atol=1e-4)
    _assert_dynamic_cuda_codegen(traced)


def test_trace_flax_linen_mpnn_with_one_hot_layernorm_and_segment_sum() -> None:
    """Real Flax Linen module (Dense, LayerNorm, one_hot, silu, segment_sum) compiles cleanly."""
    nn = pytest.importorskip("flax.linen")

    class FlaxEdgeMLIP(nn.Module):
        n_species: int = 2
        hidden: int = 12
        rcut: float = 5.0

        @nn.compact
        def __call__(self, ev: Any, di: Any, si: Any, dt: Any) -> tuple[Any, Any]:
            r2 = jnp.sum(ev * ev, axis=-1)
            r = jnp.sqrt(r2 + 1e-12)
            u = jnp.clip(r / self.rcut, 0.0, 1.0)
            fc = 0.5 * (jnp.cos(jnp.pi * u) + 1.0) * (r < self.rcut)
            centers = jnp.linspace(0.5, self.rcut, 6)
            rbf = jnp.exp(-2.0 * (r[:, None] - centers[None, :]) ** 2) * fc[:, None]
            oh = jax.nn.one_hot(dt, self.n_species, dtype=ev.dtype)
            h = nn.Dense(self.hidden)(oh)
            msg_in = jnp.concatenate([h[di], h[si], rbf], axis=-1)
            msg = nn.silu(nn.Dense(self.hidden)(msg_in)) * fc[:, None]
            agg = jax.ops.segment_sum(msg, di, num_segments=dt.shape[0])
            h2 = nn.LayerNorm()(h + agg)
            q = nn.Dense(self.hidden)(h2)
            k = nn.Dense(self.hidden)(h2)
            gate = jax.nn.sigmoid(jnp.einsum("nc,nc->n", q, k))
            e_atom = jnp.squeeze(nn.Dense(1)(nn.silu(h2)), axis=-1) * gate
            return jnp.sum(e_atom), e_atom

    mod = FlaxEdgeMLIP()
    rng = np.random.default_rng(7)
    init_ev = jnp.asarray(rng.uniform(-1.0, 1.0, size=(17, 3)).astype(np.float32))
    init_di = jnp.asarray(np.arange(17, dtype=np.int32) % 7)
    init_si = jnp.asarray((np.arange(17, dtype=np.int32) + 1) % 7)
    init_dt = jnp.asarray(np.arange(7, dtype=np.int32) % 2)
    variables = mod.init(jax.random.PRNGKey(0), init_ev, init_di, init_si, init_dt)

    fn = lambda ev, di, si, dt: mod.apply(variables, ev, di, si, dt)  # noqa: E731
    traced, spec = trace_jax_edge_mlip(
        fn,
        rcut=5.0,
        species=("H", "O"),
        architecture="flax-mpnn-test",
        trace_n_atoms=7,
        trace_n_edges=17,
    )
    assert spec.architecture == "flax-mpnn-test"

    ev_np = rng.uniform(-1.5, 1.5, size=(17, 3)).astype(np.float32)
    di_np = rng.integers(0, 7, size=(17,), dtype=np.int64)
    si_np = rng.integers(0, 7, size=(17,), dtype=np.int64)
    dt_np = rng.integers(0, 2, size=(7,), dtype=np.int64)

    ref_e, ref_eg = jax.value_and_grad(
        lambda e_in: fn(
            e_in,
            jnp.asarray(di_np, dtype=jnp.int32),
            jnp.asarray(si_np, dtype=jnp.int32),
            jnp.asarray(dt_np, dtype=jnp.int32),
        )[0]
    )(jnp.asarray(ev_np))
    _, ref_ea = fn(
        jnp.asarray(ev_np),
        jnp.asarray(di_np, dtype=jnp.int32),
        jnp.asarray(si_np, dtype=jnp.int32),
        jnp.asarray(dt_np, dtype=jnp.int32),
    )
    got_e, got_ea, got_eg = _eval_traced_edge_program(
        traced, ev_np, di_np, si_np, dt_np
    )

    np.testing.assert_allclose(got_e, float(ref_e), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_ea, np.asarray(ref_ea), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_eg, np.asarray(ref_eg), rtol=1e-4, atol=1e-4)
    _assert_dynamic_cuda_codegen(traced)


def test_trace_jax_scan_multilayer_and_six_arg_signature() -> None:
    """jax.lax.scan unrolling and 6-argument (ev, di, si, dt, dte, ste) signatures lower cleanly."""
    rng = np.random.default_rng(99)
    w_pair = jnp.asarray(rng.normal(scale=0.25, size=(2, 2, 6)).astype(np.float32))
    layer_ws = jnp.asarray(rng.normal(scale=0.2, size=(2, 6, 6)).astype(np.float32))
    w_head = jnp.asarray(rng.normal(scale=0.3, size=(6,)).astype(np.float32))

    def scanned_mlip(
        ev: Any, di: Any, si: Any, dt: Any, dte: Any, ste: Any
    ) -> tuple[Any, Any]:
        r = jnp.sqrt(jnp.sum(ev * ev, axis=-1) + 1e-10)
        fc = jnp.exp(-0.4 * r)
        # Use 6-arg edge species directly (tests both static+dynamic and 2D pair gather).
        pair_w = w_pair[dte, ste] + w_pair[dte, 0]
        h0 = jax.ops.segment_sum(pair_w * fc[:, None], di, num_segments=dt.shape[0])

        def step(h: Any, w_layer: Any) -> tuple[Any, None]:
            msg = jnp.tanh(h[si] @ w_layer) * fc[:, None]
            upd = jax.ops.segment_sum(msg, di, num_segments=dt.shape[0])
            return h + 0.25 * upd, None

        h_final, _ = jax.lax.scan(step, h0, layer_ws)
        e_atom = jnp.sum(h_final * w_head[None, :], axis=-1)
        return jnp.sum(e_atom), e_atom

    traced, _ = trace_jax_edge_mlip(
        scanned_mlip,
        rcut=5.0,
        species=("H", "O"),
        architecture="jax-scan-test",
        trace_n_atoms=7,
        trace_n_edges=17,
    )
    ev_np = rng.uniform(-1.5, 1.5, size=(17, 3)).astype(np.float32)
    di_np = rng.integers(0, 7, size=(17,), dtype=np.int64)
    si_np = rng.integers(0, 7, size=(17,), dtype=np.int64)
    dt_np = rng.integers(0, 2, size=(7,), dtype=np.int64)
    dte_np = dt_np[di_np]
    ste_np = dt_np[si_np]

    ref_e, ref_eg = jax.value_and_grad(
        lambda e_in: scanned_mlip(
            e_in,
            jnp.asarray(di_np, dtype=jnp.int32),
            jnp.asarray(si_np, dtype=jnp.int32),
            jnp.asarray(dt_np, dtype=jnp.int32),
            jnp.asarray(dte_np, dtype=jnp.int32),
            jnp.asarray(ste_np, dtype=jnp.int32),
        )[0]
    )(jnp.asarray(ev_np))
    _, ref_ea = scanned_mlip(
        jnp.asarray(ev_np),
        jnp.asarray(di_np, dtype=jnp.int32),
        jnp.asarray(si_np, dtype=jnp.int32),
        jnp.asarray(dt_np, dtype=jnp.int32),
        jnp.asarray(dte_np, dtype=jnp.int32),
        jnp.asarray(ste_np, dtype=jnp.int32),
    )
    got_e, got_ea, got_eg = _eval_traced_edge_program(
        traced, ev_np, di_np, si_np, dt_np
    )

    np.testing.assert_allclose(got_e, float(ref_e), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_ea, np.asarray(ref_ea), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_eg, np.asarray(ref_eg), rtol=1e-4, atol=1e-4)
    _assert_dynamic_cuda_codegen(traced)


def test_jax_scan_captured_const_multi_carry_reverse_and_ft_layout() -> None:
    """Verify scan lowering for captured constants, multiple carry leaves, reverse traversal,
    and both legacy (num_consts/num_carry) and JAX 0.12+ (ft_in/ft_out) layouts (Issue #30)."""
    from generative_compiler.jax_jaxpr.lower import (
        _split_scan_args,
        lower_jaxpr_to_tensor_ir,
    )
    from generative_compiler.tensor import Program, execute, optimize

    scale = jnp.asarray([1.5, -0.5], dtype=jnp.float32)

    def scan_fn(x: Any) -> tuple[Any, Any, Any]:
        def body(carry: tuple[Any, Any], t: Any) -> tuple[tuple[Any, Any], Any]:
            c0, c1 = carry
            n0 = c0 + t * scale
            n1 = c1 + n0 * 0.5
            return (n0, n1), n0 - c1

        init = (jnp.zeros(2, dtype=jnp.float32), jnp.ones(2, dtype=jnp.float32))
        (f0, f1), ys = jax.lax.scan(body, init, x, reverse=True)
        return f0, f1, ys

    x_np = np.array([[1.0, 2.0], [3.0, -1.0], [0.5, 4.0]], dtype=np.float32)
    ref_f0, ref_f1, ref_ys = scan_fn(jnp.asarray(x_np))
    tr, outs = lower_jaxpr_to_tensor_ir(scan_fn, (jnp.asarray(x_np),))
    prog = optimize(
        Program({"f0": outs[0].node, "f1": outs[1].node, "ys": outs[2].node})
    )
    res = execute(prog, {**tr.weights, "arg_0": x_np})
    np.testing.assert_allclose(
        res.outputs["f0"], np.asarray(ref_f0), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        res.outputs["f1"], np.asarray(ref_f1), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        res.outputs["ys"], np.asarray(ref_ys), rtol=1e-5, atol=1e-5
    )

    # Explicitly exercise JAX 0.12+ FlatTree (ft_in / ft_out) parameter layout & error path.
    class _MockFlatTree:
        def __init__(self, groups: Iterable[Iterable[Any]]) -> None:
            self._groups = tuple(tuple(g) for g in groups)

        def update(self, flat: Sequence[Any]) -> _MockFlatTree:
            out = []
            pos = 0
            for g in self._groups:
                n = len(g)
                out.append(tuple(flat[pos : pos + n]))
                pos += n
            return _MockFlatTree(out)

        def unpack(self) -> tuple[tuple[Any, ...], ...]:
            return self._groups

    ft_in = _MockFlatTree([(None,), (None, None), (None,)])
    ft_out = _MockFlatTree([(None, None), (None,)])
    consts, carry, xs, n_carry = _split_scan_args(
        {"ft_in": ft_in, "ft_out": ft_out}, ["c0", "h0", "h1", "x0"]
    )
    assert consts == ["c0"]
    assert carry == ["h0", "h1"]
    assert xs == ["x0"]
    assert n_carry == 2

    with pytest.raises(ValueError, match="Unrecognized JAX scan parameter layout"):
        _split_scan_args({"length": 3}, ["x0"])


def test_compile_jax_function_at_scatter_add_and_gather() -> None:
    """Issue #52 (2): compile_jax_function handles JAX negative-index wrap guards in .at[idx].add and u[idx]."""
    from generative_compiler.jax_jaxpr import compile_jax_function

    prev_x64 = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    try:

        def scatter_forces(u: jnp.ndarray, sites: jnp.ndarray) -> jnp.ndarray:
            out = jnp.zeros((6, 3), dtype=jnp.float64)
            return out.at[sites].add(u)

        u_ex = jnp.arange(36, dtype=jnp.float64).reshape(12, 3)
        sites_i32 = jnp.array([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5], dtype=jnp.int32)
        sites_i64 = jnp.array([5, 4, 3, 2, 1, 0, 2, 2, 1, 1, 0, 0], dtype=jnp.int64)

        fn_scatter = compile_jax_function(
            scatter_forces,
            (u_ex, sites_i32),
            backend="cpu",
            default_float_dtype="float64",
        )
        np.testing.assert_allclose(
            fn_scatter(u_ex, sites_i32),
            np.asarray(scatter_forces(u_ex, sites_i32)),
            rtol=1e-14,
            atol=1e-14,
        )
        np.testing.assert_allclose(
            fn_scatter(u_ex * 2.0, sites_i64),
            np.asarray(scatter_forces(u_ex * 2.0, sites_i64)),
            rtol=1e-14,
            atol=1e-14,
        )

        def gather_and_scatter(
            pos: jnp.ndarray,
            edge_index: jnp.ndarray,
            node_types: jnp.ndarray,
            embed: jnp.ndarray,
        ) -> jnp.ndarray:
            src = edge_index[0]
            dst = edge_index[1]
            src_type = node_types[src]
            w = embed[src_type]
            rij = pos[dst] - pos[src]
            msg = w * rij
            return jnp.zeros_like(pos).at[dst].add(msg)

        rng = np.random.default_rng(7)
        pos_ex = jnp.asarray(rng.normal(size=(6, 3)), dtype=jnp.float64)
        ei_ex = jnp.asarray([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0]], dtype=jnp.int32)
        nt_ex = jnp.asarray([0, 1, 0, 1, 0, 1], dtype=jnp.int32)
        emb_ex = jnp.asarray(rng.normal(size=(2, 3)), dtype=jnp.float64)

        fn_gnn = compile_jax_function(
            gather_and_scatter,
            (pos_ex, ei_ex, nt_ex, emb_ex),
            backend="cpu",
            default_float_dtype="float64",
        )
        np.testing.assert_allclose(
            fn_gnn(pos_ex, ei_ex, nt_ex, emb_ex),
            np.asarray(gather_and_scatter(pos_ex, ei_ex, nt_ex, emb_ex)),
            rtol=1e-13,
            atol=1e-13,
        )

        # Runtime integer arithmetic outside JAX's negative-index guard raises a clear error.
        for bad_fn in (lambda u, sites: u[sites + 1], lambda u, sites: sites + 1):
            with pytest.raises(NotImplementedError, match="int64 index tensors"):
                compile_jax_function(
                    bad_fn,
                    (u_ex, sites_i32),
                    backend="cpu",
                    default_float_dtype="float64",
                )
    finally:
        jax.config.update("jax_enable_x64", prev_x64)
