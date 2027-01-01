"""Phase 2 Deep Frontend & MLIP Exporter Systematic Test Suite.

Exercises uncovered lowering, type-promotion, deferred-int/bool tracing,
``torch.compile`` fallback/dispatch, and MLIP CUDA/universal exporter paths across:
- ``generative_compiler.torch_fx.backend``
- ``generative_compiler.mlip.array_api_trace``
- ``generative_compiler.mlip.cuda_export``
- ``generative_compiler.mlip.universal_export``
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import typing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from generative_compiler.mlip.array_api_trace import (
    ArrayApiTracer,
    _DeferredIntSlice,
)
from generative_compiler.mlip.spec import (
    trace_dense_nlist_mlip,
    trace_edge_mlip,
)
from generative_compiler.tensor import Program, execute, optimize

_HAS_TORCH = importlib.util.find_spec("torch") is not None


# ---------------------------------------------------------------------------
# 1. torch_fx/backend.py deep coverage (ops, casts, promotion, compile options)
# ---------------------------------------------------------------------------


@pytest.mark.differential
@pytest.mark.frontend
@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch is not installed")
def test_torch_fx_casts_promotions_factories_and_math() -> None:
    """Exercise _cast_sym, _promote_bin, tensor factories, and arithmetic ops in torch_fx."""
    import torch
    import torch.nn.functional as F
    from generative_compiler.torch_fx import lower_fx_to_tensor_ir

    def fn(
        x32: typing.Any,
        x64: typing.Any,
        y32: typing.Any,
        z64: typing.Any,
        idx1d: typing.Any,
    ) -> tuple[typing.Any, ...]:
        # _cast_sym: const int -> float32/float64/bool/int64; sym no-op, bool->float, f32->f64
        ar = torch.arange(4)
        ar_f32 = ar.to(torch.float32)
        ar_f64 = ar.to(torch.float64)
        ar_bool = (ar.to(torch.bool)).to(torch.float32)
        ar_i64 = ar.clone().to(torch.int64)
        noop = x32.detach().to(torch.float32).to(memory_format=torch.contiguous_format)
        b_f32 = (x32 > 0.0).to(torch.float32)
        b_f64 = (x32 > 0.0).to(torch.float64)
        f32_to_64 = x32.to(torch.float64)

        # _promote_bin: mixed f64+f32, complex+float, bool/int + float, scalar+scalar
        mix_f = x64 + x32
        mix_c = z64 + x32
        mix_b = (x32 > 0.0) + x32
        mix_s = torch.atan2(torch.scalar_tensor(0.5), torch.scalar_tensor(1.0))

        # Factories: empty, full(bool/int), full_like, scalar_tensor, arange variants
        fl_b = torch.full((4,), True).to(torch.float32)
        fl_i = torch.full((4,), 2).to(torch.float32)
        fl_like = torch.full_like(ar_i64, 1).to(torch.float32)
        sc_i = torch.scalar_tensor(2, dtype=torch.int64).to(torch.float32)
        sc_b = torch.scalar_tensor(True, dtype=torch.bool).to(torch.float32)
        sc_f = torch.scalar_tensor(1.5, dtype=torch.float32)
        ar1 = torch.arange(1, 5).to(torch.float32)
        ar2 = torch.arange(0, 8, 2).to(torch.float32)
        ar3 = torch.arange(0, 4, dtype=torch.float32)

        # Arithmetic: alpha add/sub, bool*bool, reciprocal, pow variants, softplus beta, expm1, cumsum
        a_alpha = torch.add(x32, y32, alpha=2.0) + torch.sub(x32, y32, alpha=1.5)
        b_mul = ((x32 > 0.0) * (y32 > 0.0)).to(torch.float32)
        b_or = ((x32 > 0.0) | (y32 > 0.0)).to(torch.float32)
        rec = torch.reciprocal(x32)
        pows = (
            (x32**3.0)
            + (x32**-1.0)
            + torch.pow(x32, torch.scalar_tensor(2.0))
            + torch.pow(x32, torch.scalar_tensor(0.5))
            + torch.pow(x32, y32 * 0.25 + 1.0)
        )
        sp = (
            F.softplus(y32, beta=1.0)
            + F.softplus(y32, beta=2.0)
            + torch.expm1(y32 * 0.25)
        )
        cs = torch.cumsum(ar, dim=0, dtype=torch.float32)
        vn = torch.linalg.vector_norm(x32, ord=2, dim=-1, keepdim=True)

        # copy_ same-shape + broadcast
        cp = torch.empty((4,), dtype=torch.float32)
        cp.copy_(noop)

        out0 = (
            ar_f32
            + ar_bool
            + b_f32
            + mix_b
            + fl_b
            + fl_i
            + fl_like
            + sc_i
            + sc_b
            + sc_f
            + ar1
            + ar2
            + ar3
            + a_alpha
            + b_mul
            + b_or
            + rec
            + pows
            + sp
            + cs
            + vn
            + cp
            + mix_s
            + (ar == 2).to(torch.float32)
        )
        out1 = ar_f64 + b_f64 + f32_to_64 + mix_f
        out2 = mix_c.real + mix_c.imag + mix_c.conj().real
        out3 = torch.where(x32 > 1.0, x32, y32)
        return out0, out1, out2, out3

    rng = np.random.default_rng(101)
    x32_t = torch.as_tensor(rng.uniform(0.5, 2.0, size=(4,)).astype(np.float32))
    x64_t = torch.as_tensor(rng.uniform(0.5, 2.0, size=(4,)).astype(np.float64))
    y32_t = torch.as_tensor(rng.uniform(-0.8, 0.8, size=(4,)).astype(np.float32))
    z64_t = torch.complex(x64_t, x64_t * 0.5)
    idx_t = torch.tensor([0, 2, 1, 3], dtype=torch.int64)

    ref = fn(x32_t, x64_t, y32_t, z64_t, idx_t)
    prog, tr = lower_fx_to_tensor_ir(
        fn,
        (x32_t, x64_t, y32_t, z64_t, idx_t),
        input_names=("x32", "x64", "y32", "z64", "idx1d"),
        default_float_dtype="float32",
    )
    feeds = {
        **tr.weights,
        "x32": x32_t.numpy(),
        "x64": x64_t.numpy(),
        "y32": y32_t.numpy(),
        "z64": z64_t.numpy(),
        "idx1d": idx_t.numpy(),
    }
    live = {nd.attrs["name"] for nd in prog.live_nodes if nd.op == "input"}
    got = execute(prog, {k: v for k, v in feeds.items() if k in live}).outputs
    for i, r in enumerate(ref):
        tol = 1e-4 if r.dtype in (torch.float32, torch.complex64) else 1e-10
        np.testing.assert_allclose(got[f"out_{i}"], r.numpy(), rtol=tol, atol=tol)


@pytest.mark.differential
@pytest.mark.frontend
@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch is not installed")
def test_torch_fx_shapes_indexing_fft_linalg_and_error_guards() -> None:
    """Exercise shape/indexing/scatter/FFT/linalg ops and fail-closed NotImplementedError guards."""
    import torch
    import torch.nn.functional as F
    from generative_compiler.torch_fx import lower_fx_to_tensor_ir

    def fn(
        x2d: typing.Any,
        x3d: typing.Any,
        idx1d: typing.Any,
        idx2d: typing.Any,
        spd: typing.Any,
        rhs: typing.Any,
    ) -> tuple[typing.Any, ...]:
        # Int shape/view/expand/stack/cat/select ops
        ar_2x3 = torch.arange(6).reshape(2, 3).to(torch.float64)
        ar_unsq = torch.arange(4).unsqueeze(0).squeeze(0).to(torch.float64)
        i_sq = idx1d.unsqueeze(0).squeeze(0)
        i_exp = idx1d.unsqueeze(-1).expand(-1, 3)
        st_idx = torch.stack([idx1d, idx1d], dim=0)[0]
        cat_f = torch.cat([x2d[:2, 0], x2d[:2, 1]], dim=0)
        mask_2d = (torch.arange(4).reshape(2, 2) == 0).to(torch.float64)

        # Slicing variants + dummy tail + split + slice_scatter
        sl_neg = x2d[:, -2:] + x2d[:, :999][:, :2] + x2d[:, :-2] + x2d[:, :][:, :2]
        tail_cat = torch.cat([x3d, x3d[:, -1:, :]], dim=1)
        sp0, sp1 = torch.split(x2d, 2, dim=-1)
        sc_dst = torch.slice_scatter(x2d, sp0, dim=1, start=1, end=3)

        # Indexing: const 2D index, gather 3D/2D, index_add(alpha), scatter_add, index_put
        idx_const = x2d[torch.tensor([0, 1]), torch.tensor([1, 2])]
        g3 = torch.gather(x3d, 1, idx1d.view(1, 4, 1).expand(1, 4, 3))
        g2 = torch.gather(x2d[:1, :], 1, idx1d.unsqueeze(0))
        ia = torch.zeros_like(x2d).index_add(0, st_idx, x2d, alpha=2.0)
        sa = torch.zeros((4, 3), dtype=x2d.dtype).scatter_add(0, i_exp, x3d[0])
        ip_c = x2d.clone().index_put((torch.arange(1, 3),), x2d[:2] * 2.0)
        ip_nc = x2d.clone().index_put((torch.tensor([0, 3]),), x2d[:2] * 3.0)
        ip_acc = torch.zeros_like(x2d).index_put((i_sq,), x2d, accumulate=True)
        rep = x2d[0].repeat(2, 1)
        sel = x2d.t().transpose(0, 1).select(1, -1)

        # FFT (r2c + c2c ortho/forward) & Linalg (cholesky upper, solve left=False, solve_triangular, inv)
        fft_r = torch.fft.fft(x2d[0])
        fft_o = torch.fft.fft(fft_r, norm="ortho")
        ifft_f = torch.fft.ifft(fft_o, norm="forward")
        chol_u = torch.linalg.cholesky(spd, upper=True)
        sol_r = torch.linalg.solve(spd, rhs, left=False)
        tri_r = torch.linalg.solve_triangular(chol_u.t(), rhs, upper=False, left=False)
        inv_a = torch.linalg.inv(spd)

        return (
            ar_2x3.sum() + ar_unsq.sum() + mask_2d.sum() + cat_f.sum(),
            sl_neg + sp0 + sp1 + sc_dst[:, :2],
            tail_cat,
            idx_const,
            g3,
            g2,
            ia + ip_c + ip_nc + ip_acc,
            sa,
            rep,
            sel,
            ifft_f.real,
            chol_u + sol_r + tri_r + inv_a,
        )

    rng = np.random.default_rng(102)
    x2d_t = torch.as_tensor(rng.normal(size=(4, 4)).astype(np.float64))
    x3d_t = torch.as_tensor(rng.normal(size=(1, 4, 3)).astype(np.float64))
    idx1d_t = torch.tensor([0, 2, 1, 3], dtype=torch.int64)
    idx2d_t = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    m = rng.normal(size=(3, 3))
    spd_t = torch.as_tensor((m @ m.T + 2.0 * np.eye(3)).astype(np.float64))
    rhs_t = torch.as_tensor(rng.normal(size=(3, 3)).astype(np.float64))

    ref = fn(x2d_t, x3d_t, idx1d_t, idx2d_t, spd_t, rhs_t)
    prog, tr = lower_fx_to_tensor_ir(
        fn,
        (x2d_t, x3d_t, idx1d_t, idx2d_t, spd_t, rhs_t),
        input_names=("x2d", "x3d", "idx1d", "idx2d", "spd", "rhs"),
        default_float_dtype="float64",
    )
    feeds = {
        **tr.weights,
        "x2d": x2d_t.numpy(),
        "x3d": x3d_t.numpy(),
        "idx1d": idx1d_t.numpy(),
        "idx2d": idx2d_t.numpy(),
        "spd": spd_t.numpy(),
        "rhs": rhs_t.numpy(),
    }
    live = {nd.attrs["name"] for nd in prog.live_nodes if nd.op == "input"}
    got = execute(prog, {k: v for k, v in feeds.items() if k in live}).outputs
    for i, r in enumerate(ref):
        if i == 2:
            # torch_fx strips the dummy tail sentinel on (1, N, C) cat([x, x[:, -1:, :]], dim=1)
            np.testing.assert_allclose(
                got["out_2"], x3d_t.numpy(), rtol=1e-9, atol=1e-9
            )
        else:
            np.testing.assert_allclose(got[f"out_{i}"], r.numpy(), rtol=1e-9, atol=1e-9)

    # Unsupported ATen op error guards (invoke linalg_vector_norm directly on CoreAtenFxLowerer
    # so the guard is independent of PyTorch core_aten_decompositions version differences).
    from generative_compiler.torch_fx.backend import CoreAtenFxLowerer

    tr_err = ArrayApiTracer()
    sx_err = tr_err.register_input("x", (4, 4), dtype="float64")
    gm_err = torch.fx.symbolic_trace(lambda x: x)
    with pytest.raises(NotImplementedError, match="Only L2 norm"):
        CoreAtenFxLowerer(gm_err, tr_err)._handle_call_function(
            torch.ops.aten.linalg_vector_norm.default, (sx_err, 1, [-1]), {}
        )
    with pytest.raises(NotImplementedError):
        lower_fx_to_tensor_ir(
            lambda x, y: torch.slice_scatter(x, y, dim=1, start=0, end=4, step=2),
            (x2d_t, x2d_t[:, :2]),
            input_names=("x", "y"),
        )
    with pytest.raises(NotImplementedError):
        lower_fx_to_tensor_ir(
            lambda x, i: x[i, i], (x2d_t, idx1d_t), input_names=("x", "i")
        )
    with pytest.raises(NotImplementedError):
        lower_fx_to_tensor_ir(
            lambda x, i: x.clone().index_put((i,), x, accumulate=False),
            (x2d_t, idx1d_t),
            input_names=("x", "i"),
        )
    with pytest.raises(NotImplementedError):
        lower_fx_to_tensor_ir(
            lambda x, w: F.conv2d(x, w, groups=2),
            (torch.randn(1, 2, 4, 4), torch.randn(2, 1, 3, 3)),
            input_names=("x", "w"),
        )
    with pytest.raises(NotImplementedError):
        lower_fx_to_tensor_ir(
            lambda x: torch.sort(x).values, (x2d_t,), input_names=("x",)
        )


@pytest.mark.differential
@pytest.mark.frontend
@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch is not installed")
def test_torch_compile_backend_options_fallback_and_dynamic_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise make_torch_compile_backend validation, interpreter fallback, and dynamic re-lowering."""
    import torch
    from generative_compiler.tensor import native_jit
    from generative_compiler.torch_fx import (
        make_torch_compile_backend,
        torch_compile_backend,
    )

    with pytest.raises(ValueError, match="execution"):
        make_torch_compile_backend(execution="bogus")

    gm = torch.fx.symbolic_trace(lambda x: x + 1.0)
    with pytest.raises(ValueError, match="mode"):
        torch_compile_backend(gm, [torch.ones(2)], mode="max-autotune")
    with pytest.raises(ValueError, match="Unsupported"):
        torch_compile_backend(gm, [torch.ones(2)], options={"unknown_key": 1})
    with pytest.raises(ValueError, match="default_float_dtype"):
        torch_compile_backend(
            gm, [torch.ones(2)], options={"default_float_dtype": "float16"}
        )

    # Auto fallback to interpreter when native compilation fails
    boom_calls = 0

    def _boom(*_args: typing.Any, **_kwargs: typing.Any) -> typing.Any:
        nonlocal boom_calls
        boom_calls += 1
        raise RuntimeError("synthetic native compile failure")

    monkeypatch.setattr(native_jit, "compile_and_load", _boom)

    def simple(x: typing.Any) -> typing.Any:
        return torch.tanh(x * 2.0) + x

    rng_t = np.random.default_rng(104)
    try:
        torch._dynamo.reset()
        compiled_auto = torch.compile(
            simple,
            backend=make_torch_compile_backend(
                execution="auto", default_float_dtype="float64"
            ),
        )
        x_vals = np.array([0.2, -0.5, 0.9], dtype=np.float64)
        x = torch.as_tensor(x_vals.copy()).requires_grad_(True)
        x_ref = torch.as_tensor(x_vals.copy()).requires_grad_(True)
        y = compiled_auto(x)
        y_ref = simple(x_ref)
        assert boom_calls > 0
        np.testing.assert_allclose(
            y.detach().numpy(), y_ref.detach().numpy(), rtol=1e-11, atol=1e-11
        )
        y.sum().backward()
        y_ref.sum().backward()
        assert x.grad is not None and x_ref.grad is not None
        np.testing.assert_allclose(
            x.grad.numpy(), x_ref.grad.numpy(), rtol=1e-11, atol=1e-11
        )

        # Interpreter dynamic re-lowering across distinct shapes + bfloat16 cast
        torch._dynamo.reset()
        compiled_interp = torch.compile(
            lambda u: torch.sin(u) + 1.0,
            dynamic=True,
            backend=make_torch_compile_backend(
                execution="interpreter", default_float_dtype="float32"
            ),
        )
        for shape in ((3, 4), (5, 2)):
            u = torch.as_tensor(rng_t.normal(size=shape).astype(np.float32))
            np.testing.assert_allclose(
                compiled_interp(u).numpy(),
                (torch.sin(u) + 1.0).numpy(),
                rtol=1e-5,
                atol=1e-5,
            )
        u_bf16 = torch.as_tensor(rng_t.normal(size=(3, 4)).astype(np.float32)).to(
            torch.bfloat16
        )
        got_bf = compiled_interp(u_bf16)
        np.testing.assert_allclose(
            got_bf.float().numpy(),
            (torch.sin(u_bf16.float()) + 1.0).numpy(),
            rtol=2e-2,
            atol=2e-2,
        )
    finally:
        torch._dynamo.reset()


# ---------------------------------------------------------------------------
# 2. mlip/array_api_trace.py deep coverage
# ---------------------------------------------------------------------------


@pytest.mark.differential
def test_array_api_tracer_asarray_astype_isdtype_where_and_take() -> None:
    """Systematically exercise ArrayApiTracer asarray/astype/isdtype/where/slice/take branches."""
    tr = ArrayApiTracer()
    f32 = tr.register_input("f32", (4, 3), dtype="float32")
    f1d = tr.register_input("f1d", (4,), dtype="float32")
    i1d = tr.register_input("i1d", (4,), dtype="int64")
    i2d = tr.register_input("i2d", (2, 4), dtype="int64")
    i3d = tr.register_input("i3d", (2, 2, 4), dtype="int64")
    b = tr.register_input("b", (4,), dtype="bool")

    # isdtype (all 6 branches)
    assert tr.isdtype("float32", ("integral", "real floating")) is True
    assert tr.isdtype("float32", "real floating") is True
    assert tr.isdtype("int64", "integral") is True
    assert tr.isdtype("bool", "bool") is True
    assert tr.isdtype("float64", "numeric") is True
    assert tr.isdtype("float32", np.float32) is True
    assert tr.isdtype("float32", "float64") is False

    with tr.activate():
        # asarray branches
        db = tr.astype(b, "int64")
        assert tr.asarray(db) is db
        db_f = tr.asarray(db, dtype="float32")
        assert tr.asarray(f32) is f32
        f64_cast = tr.asarray(f32, dtype="float64")
        b_sc = tr.asarray(True, dtype="float32")
        c_sc1 = tr.asarray(1.0 + 2.0j)
        c_sc2 = tr.asarray(np.complex64(1.0 + 2.0j), dtype="complex64")
        b_arr = tr.asarray(np.array([True, False, True, False]))
        c64_arr = tr.asarray(np.array([1.0 + 2.0j, 3.0 + 4.0j], dtype=np.complex64))
        c128_arr = tr.asarray(np.array([1.0 + 2.0j, 3.0 + 4.0j], dtype=np.complex128))
        f64_arr = tr.asarray(np.array([1.0, 2.0], dtype=np.float64))
        zero_d = tr.asarray(np.array(3.5, dtype=np.float32))

        # astype branches: _DeferredBoolAsInt, _DeferredIntSlice/Tile/Masked/Gather, complex->float, f->bool
        assert tr.astype(db, "int64") is db
        _ = tr.astype(db, "float32")
        c_zeros = tr.asarray(np.array([0, 0, 0, 0], dtype=np.int64))
        c_pos = tr.asarray(np.array([1, 2, 3, 4], dtype=np.int64))
        c_mix = tr.asarray(np.array([0, 1, 0, 2], dtype=np.int64))
        g_z = tr.take(c_zeros, i1d, axis=0)
        g_p = tr.take(c_pos, i1d, axis=0)
        g_m = tr.take(c_mix, i1d, axis=0)
        assert tr.astype(g_m, "int64") is g_m
        gb_z = tr.astype(g_z, "bool")
        gb_p = tr.astype(g_p, "bool")
        gb_m = tr.astype(g_m, "bool")
        gf_m = tr.astype(g_m, "float32")
        with pytest.raises(TypeError):
            tr.astype(tr.take(i1d, i1d, axis=0), "float32")

        sl = tr._int_getitem(i2d, 0)
        assert tr.astype(sl, "int64") is sl
        sl_b = tr.astype(tr._int_getitem(tr.reshape(g_m, (2, 2)), 0), "bool")
        with pytest.raises(TypeError):
            tr.astype(sl, "float32")
        tl = tr.tile(i1d, (2,))
        tl_b = tr.astype(tr.tile(g_m, (2,)), "bool")
        mk = tr.where(b, i1d, -1)
        mk_b = tr.astype(tr.where(b, g_m, -1), "bool")

        assert tr.astype(f32, "float32") is f32
        c64_f32 = tr.astype(c64_arr, "float32")
        c64_f64 = tr.astype(c64_arr, "float64")
        f32_b = tr.astype(f32, "bool")
        ci_f32 = tr.astype(tr.asarray(np.array([0, 1, 2], dtype=np.int64)), "float32")
        assert ci_f32.dtype == "float32"

        # where branches
        _ = tr.where(b, -1, i1d)
        _ = tr.where(b, -1, tr.where(b, i1d, -1))
        _ = tr.where(b, 0, i1d)
        w1 = tr.where(b, f1d, tr.asarray(0, dtype="int64"))
        w2 = tr.where(b, tr.asarray(np.array([1, 2, 3, 4], dtype=np.int64)), f1d)
        w3 = tr.where(b, 0.0, f1d)
        w4 = tr.where(tr.less(f1d, 1.0), 1.0, 0.0)

        # _materialize_int64_slice branches
        assert (
            tr._materialize_int64_slice(
                typing.cast(
                    "_DeferredIntSlice", tr._int_getitem(tr._int_getitem(i3d, 0), 0)
                )
            )
            is not None
        )
        assert (
            tr._materialize_int64_slice(
                _DeferredIntSlice(base=tr.reshape(i2d, (4, 2)), key=0, shape=(2,))
            )
            is not None
        )
        assert (
            tr._materialize_int64_slice(
                typing.cast("_DeferredIntSlice", tr._int_getitem(i2d, (Ellipsis, 0)))
            )
            is not None
        )
        assert (
            tr._materialize_int64_slice(
                _DeferredIntSlice(base=i1d, key=(None, slice(None)), shape=(1, 4))
            )
            is not None
        )
        assert (
            tr._materialize_int64_slice(
                typing.cast("_DeferredIntSlice", tr._int_getitem(i2d, -1))
            )
            is not None
        )
        assert (
            tr._materialize_int64_slice(
                _DeferredIntSlice(base=tr.take(i1d, i1d, axis=0), key=0, shape=())
            )
            is None
        )
        assert (
            tr._materialize_int64_slice(
                _DeferredIntSlice(base=i2d, key=(Ellipsis, Ellipsis), shape=())
            )
            is None
        )
        assert (
            tr._materialize_int64_slice(
                _DeferredIntSlice(base=i1d, key=(0, 0), shape=())
            )
            is None
        )
        assert (
            tr._materialize_int64_slice(_DeferredIntSlice(base=i2d, key=99, shape=(4,)))
            is None
        )
        assert (
            tr._materialize_int64_slice(
                typing.cast(
                    "_DeferredIntSlice",
                    tr._int_getitem(i2d, (slice(None), slice(None, None, 2))),
                )
            )
            is None
        )
        assert (
            tr._materialize_int64_slice(
                _DeferredIntSlice(base=i1d, key="bad", shape=())
            )
            is None
        )

        # take branches: masked, step-slice, tile, static-take, bool, aliases, pair-index, chained gathers, const lists
        tk_mk: typing.Any = tr.take(f32, mk, axis=0)
        tk_step: typing.Any = tr.take(
            f32, tr._int_getitem(i2d, (slice(None), slice(None, None, 2))), axis=0
        )
        _ = tr.take(i1d, tl, axis=0)
        tk_tl: typing.Any = tr.take(f32, tl, axis=0)
        st = tr.take(i2d, [0, 2], axis=1)
        _ = tr.take(i1d, st, axis=0)
        tk_st: typing.Any = tr.take(f32, st, axis=0)
        tk_b: typing.Any = tr.take(b, i1d, axis=0)
        tr.register_gather_alias(i1d, i1d, i1d)
        _ = tr.take(i1d, i1d, axis=0)
        _ = tr.take(tr.reshape(i1d, (1, 4)), i1d, axis=1)
        g_1n = tr.take(i1d, tr.reshape(i1d, (1, 4)), axis=0)
        _ = tr.take(g_1n, i1d, axis=1)

        # Pair index branches
        tbl16 = tr.asarray(
            np.arange(16, dtype=np.float32).reshape(16, 1), dtype="float32"
        )
        p1 = i1d * 4 + i1d
        with pytest.raises(NotImplementedError):
            tr.take(tbl16, p1, axis=1)
        with pytest.raises(ValueError):
            tr.take(f32, p1, axis=0)
        p_fold = g_m * 4 + g_m
        tk_pf: typing.Any = tr.take(tbl16, p_fold, axis=0)
        p_2d = i2d * 4 + i2d
        tk_p2d: typing.Any = tr.take(tbl16, p_2d, axis=0)

        # Chained const int64 remapping + const 1D/2D lists
        _ = tr.take(c_pos, g_m, axis=0)
        _ = tr.take(c_pos, tr.reshape(g_m, (2, 2)), axis=0)
        tk_l1: typing.Any = tr.take(f32, [0, 2], axis=0)
        tk_l2: typing.Any = tr.take(f32, [[0, 1], [2, 3]], axis=0)

    # Execute a representative subset end-to-end to verify numerical correctness
    prog = optimize(
        Program(
            {
                "db_f": db_f.node,
                "gf_m": gf_m.node,
                "gb_z": gb_z.node,
                "gb_p": gb_p.node,
                "gb_m": gb_m.node,
                "w1": w1.node,
                "w2": w2.node,
                "w3": w3.node,
                "w4": w4.node,
                "tk_mk": tk_mk.node,
                "tk_step": tk_step.node,
                "tk_tl": tk_tl.node,
                "tk_st": tk_st.node,
                "tk_b": tk_b.node,
                "tk_pf": tk_pf.node,
                "tk_p2d": tk_p2d.node,
                "tk_l1": tk_l1.node,
                "tk_l2": tk_l2.node,
                "c64_f32": c64_f32.node,
                "c64_f64": c64_f64.node,
                "f64_cast": f64_cast.node,
                "b_sc": b_sc.node,
                "c_sc1": c_sc1.node,
                "c_sc2": c_sc2.node,
                "b_arr": b_arr.node,
                "c128_arr": c128_arr.node,
                "f64_arr": f64_arr.node,
                "zero_d": zero_d.node,
                "sl_b": sl_b.node,
                "tl_b": tl_b.node,
                "mk_b": mk_b.node,
                "f32_b": f32_b.node,
            }
        )
    )
    rng = np.random.default_rng(103)
    feeds = {
        **tr.weights,
        "f32": rng.normal(size=(4, 3)).astype(np.float32),
        "f1d": np.array([0.5, 1.5, -0.5, 2.0], dtype=np.float32),
        "i1d": np.array([0, 1, 2, 3], dtype=np.int64),
        "i2d": np.array([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=np.int64),
        "b": np.array([True, False, True, False], dtype=np.bool_),
    }
    live = {nd.attrs["name"] for nd in prog.live_nodes if nd.op == "input"}
    res = execute(prog, {k: v for k, v in feeds.items() if k in live}).outputs
    f32_v, f1d_v, i1d_v, i2d_v, b_v = (
        feeds["f32"],
        feeds["f1d"],
        feeds["i1d"],
        feeds["i2d"],
        feeds["b"],
    )
    c_mix_v = np.array([0, 1, 0, 2], dtype=np.int64)
    g_m_v = c_mix_v[i1d_v]
    tbl16_v = np.arange(16, dtype=np.float32).reshape(16, 1)

    np.testing.assert_allclose(res["db_f"], b_v.astype(np.float32))
    np.testing.assert_allclose(res["gf_m"], g_m_v.astype(np.float32))
    np.testing.assert_array_equal(res["gb_z"], np.zeros((4,), dtype=np.bool_))
    np.testing.assert_array_equal(res["gb_p"], np.ones((4,), dtype=np.bool_))
    np.testing.assert_array_equal(res["gb_m"], g_m_v != 0)
    np.testing.assert_allclose(res["w1"], np.where(b_v, f1d_v, 0.0))
    np.testing.assert_allclose(
        res["w2"], np.where(b_v, np.array([1, 2, 3, 4], np.float32), f1d_v)
    )
    np.testing.assert_allclose(res["w3"], np.where(b_v, 0.0, f1d_v))
    np.testing.assert_allclose(res["w4"], np.where(f1d_v < 1.0, 1.0, 0.0))
    np.testing.assert_allclose(res["tk_mk"], f32_v[i1d_v])
    np.testing.assert_allclose(res["tk_step"], f32_v[i2d_v[:, ::2]])
    np.testing.assert_allclose(res["tk_tl"], f32_v[np.tile(i1d_v, 2)])
    np.testing.assert_allclose(res["tk_st"], f32_v[i2d_v[:, [0, 2]]])
    np.testing.assert_array_equal(res["tk_b"], b_v[i1d_v])
    np.testing.assert_allclose(res["tk_pf"], tbl16_v[g_m_v * 4 + g_m_v])
    np.testing.assert_allclose(res["tk_p2d"], tbl16_v[i2d_v * 4 + i2d_v])
    np.testing.assert_allclose(res["tk_l1"], f32_v[[0, 2]])
    np.testing.assert_allclose(res["tk_l2"], f32_v[[[0, 1], [2, 3]]])
    np.testing.assert_allclose(res["c64_f32"], np.array([1.0, 3.0], dtype=np.float32))
    np.testing.assert_allclose(res["c64_f64"], np.array([1.0, 3.0], dtype=np.float64))
    assert res["f64_cast"].dtype == np.float64
    np.testing.assert_allclose(res["f64_cast"], f32_v.astype(np.float64))
    np.testing.assert_allclose(res["b_sc"], np.float32(1.0))
    np.testing.assert_allclose(res["c_sc1"], np.complex128(1.0 + 2.0j))
    np.testing.assert_allclose(res["c_sc2"], np.complex64(1.0 + 2.0j))
    np.testing.assert_array_equal(res["b_arr"], np.array([True, False, True, False]))
    np.testing.assert_allclose(
        res["c128_arr"], np.array([1.0 + 2.0j, 3.0 + 4.0j], np.complex128)
    )
    np.testing.assert_allclose(res["f64_arr"], np.array([1.0, 2.0], np.float64))
    np.testing.assert_allclose(res["zero_d"], np.float32(3.5))
    np.testing.assert_array_equal(res["sl_b"], (g_m_v.reshape(2, 2)[0]) != 0)
    np.testing.assert_array_equal(res["tl_b"], np.tile(g_m_v, 2) != 0)
    np.testing.assert_array_equal(res["mk_b"], b_v & (g_m_v != 0))
    np.testing.assert_array_equal(res["f32_b"], f32_v != 0.0)


@pytest.mark.differential
def test_array_api_tracer_pow_symbolic_exponent_edge_cases_and_ad() -> None:
    """Verify ArrayApiTracer.pow on 0-D const int/float/bool, mixed dtypes, named spaces, and AD."""
    from generative_compiler.array_api import SymbolicArray
    from generative_compiler.tensor import (
        Index,
        IndexSpace,
        TensorSpec,
        input_tensor,
        transpose_program,
    )
    from generative_compiler.tensor.autodiff import dot_test

    tr = ArrayApiTracer()
    x_neg = tr.register_input("x_neg", (3,), dtype="float64", differentiable=True)
    x_pos32 = tr.register_input("x_pos32", (3,), dtype="float32", differentiable=True)
    e_rt64 = tr.register_input("e_rt64", (3,), dtype="float64", differentiable=True)
    z64 = tr.register_input("z64", (2,), dtype="complex128")
    i_rt = tr.register_input("i_rt", (3,), dtype="int64")

    # Named IndexSpace inputs (MLIP-style) to test mixed-dtype runtime promotion
    sp_e = IndexSpace("E_pow", "matrix", 3)
    ie = Index("e", sp_e)
    xe_32 = SymbolicArray(
        input_tensor("xe_32", TensorSpec((ie,), dtype="float32", role="input"))
    )
    ye_64 = SymbolicArray(
        input_tensor("ye_64", TensorSpec((ie,), dtype="float64", role="input"))
    )

    with tr.activate():
        # 0-D bool exponent rejected cleanly
        with pytest.raises(TypeError, match="bool"):
            tr.pow(x_pos32, tr.asarray(True))
        # Non-constant int64 exponent rejected cleanly
        with pytest.raises(TypeError, match="int64"):
            tr.pow(x_pos32, i_rt)
        # 0-D constant float integer (2.0 and -2.0) + 0-D constant int64 (3) preserve neg/zero/complex bases
        p_sq_neg = tr.pow(x_neg, tr.asarray(2.0, dtype="float64"))
        p_inv2 = tr.pow(x_pos32, tr.asarray(-2.0, dtype="float32"))
        p_int3 = tr.pow(x_neg, tr.asarray(3))
        p_cplx2 = tr.pow(z64, tr.asarray(2.0, dtype="float64"))
        # Constant 0-D float64 exponent promotes float32 base to float64
        p_const_prom = tr.pow(x_pos32, tr.asarray(0.5, dtype="float64"))
        # Runtime float64 exponent promotes float32 base BEFORE log() (full float64 precision)
        p_rt_prom = tr.pow(x_pos32, e_rt64)
        # Named IndexSpace mixed-dtype runtime exponent + negative int constant + real^complex
        p_named = tr.pow(xe_32, ye_64)
        p_named_inv2 = tr.pow(xe_32, tr.asarray(-2.0, dtype="float32"))
        p_real_cplx = tr.pow(x_pos32, tr.asarray(1.0 + 2.0j, dtype="complex128"))

    prog = optimize(
        Program(
            {
                "p_sq_neg": p_sq_neg.node,
                "p_inv2": p_inv2.node,
                "p_int3": p_int3.node,
                "p_cplx2": p_cplx2.node,
                "p_const_prom": p_const_prom.node,
                "p_rt_prom": p_rt_prom.node,
                "p_named": p_named.node,
                "p_named_inv2": p_named_inv2.node,
                "p_real_cplx": p_real_cplx.node,
            }
        )
    )
    x_neg_v = np.array([-2.0, 0.0, 3.0], dtype=np.float64)
    x_pos32_v = np.array([1.2345678, 2.3456789, 3.4567891], dtype=np.float32)
    e_rt64_v = np.array([10.0, 2.5, 1.5], dtype=np.float64)
    z64_v = np.array([1.0 + 2.0j, -0.5 + 1.5j], dtype=np.complex128)
    feeds = {
        **tr.weights,
        "x_neg": x_neg_v,
        "x_pos32": x_pos32_v,
        "e_rt64": e_rt64_v,
        "z64": z64_v,
        "xe_32": x_pos32_v,
        "ye_64": e_rt64_v,
    }
    live = {nd.attrs["name"] for nd in prog.live_nodes if nd.op == "input"}
    out = execute(prog, {k: v for k, v in feeds.items() if k in live}).outputs

    np.testing.assert_allclose(out["p_sq_neg"], x_neg_v**2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        out["p_inv2"], x_pos32_v ** np.float32(-2.0), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(out["p_int3"], x_neg_v**3, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out["p_cplx2"], z64_v**2, rtol=1e-12, atol=1e-12)
    assert out["p_const_prom"].dtype == np.float64
    np.testing.assert_allclose(
        out["p_const_prom"],
        np.sqrt(x_pos32_v.astype(np.float64)),
        rtol=1e-12,
        atol=1e-12,
    )
    assert out["p_rt_prom"].dtype == np.float64
    np.testing.assert_allclose(
        out["p_rt_prom"],
        x_pos32_v.astype(np.float64) ** e_rt64_v,
        rtol=1e-12,
        atol=1e-12,
    )
    assert out["p_named"].dtype == np.float64
    np.testing.assert_allclose(
        out["p_named"], x_pos32_v.astype(np.float64) ** e_rt64_v, rtol=1e-12, atol=1e-12
    )
    assert out["p_named_inv2"].dtype == np.float32
    np.testing.assert_allclose(
        out["p_named_inv2"], x_pos32_v ** np.float32(-2.0), rtol=1e-5, atol=1e-5
    )
    assert out["p_real_cplx"].dtype == np.complex128
    np.testing.assert_allclose(
        out["p_real_cplx"],
        x_pos32_v.astype(np.float64) ** np.complex128(1.0 + 2.0j),
        rtol=1e-12,
        atol=1e-12,
    )

    # Verify AD (dot_test + symbolic VJP) on runtime tensor exponent
    tr_ad = ArrayApiTracer()
    a_ad = tr_ad.register_input("a", (3,), dtype="float64", differentiable=True)
    b_ad = tr_ad.register_input("b", (3,), dtype="float64", differentiable=True)
    with tr_ad.activate():
        y_ad = tr_ad.pow(a_ad, b_ad)
    prog_ad = Program({"y": y_ad.node})
    f_ad = {"a": np.array([1.2, 2.5, 3.1]), "b": np.array([0.7, 1.5, -0.4])}
    t_ad = {"a": np.array([0.3, -0.2, 0.5]), "b": np.array([-0.1, 0.4, 0.2])}
    c_ad = {"y": np.array([1.0, -0.5, 0.8])}
    assert dot_test(prog_ad, f_ad, t_ad, c_ad).passed
    vjp_ad = transpose_program(prog_ad, ("y",), inputs=("a", "b"))
    g_ad = execute(vjp_ad.program, {**f_ad, "bar_y": c_ad["y"]}).outputs
    np.testing.assert_allclose(
        g_ad["bar_a"],
        c_ad["y"] * f_ad["b"] * (f_ad["a"] ** (f_ad["b"] - 1.0)),
        rtol=1e-11,
    )
    np.testing.assert_allclose(
        g_ad["bar_b"],
        c_ad["y"] * (f_ad["a"] ** f_ad["b"]) * np.log(f_ad["a"]),
        rtol=1e-11,
    )


# ---------------------------------------------------------------------------
# 3. mlip/cuda_export.py & mlip/universal_export.py deep codegen/manifest tests
# ---------------------------------------------------------------------------


def _make_toy_edge_mlip() -> tuple[typing.Any, typing.Any]:
    w = np.array([[1.2, -0.5, 0.8]], dtype=np.float32)

    def energy_fn(g: typing.Any) -> tuple[typing.Any, typing.Any]:
        xp = g.xp
        w_sym = xp.asarray(w, dtype="float32")
        e_edge = xp.sum(g.edge_vec * g.edge_vec * w_sym, axis=-1)
        e_atom = xp.scatter_add(
            xp.zeros((g.n_atoms,), dtype="float32"), g.dst_idx, e_edge, axis=0
        )
        return xp.sum(e_atom), e_atom

    return trace_edge_mlip(
        energy_fn, rcut=4.0, species=("H",), trace_n_atoms=3, trace_n_edges=5
    )


def _make_toy_dense_mlip() -> tuple[typing.Any, typing.Any]:
    w = np.array([[0.5, 0.3, 0.2]], dtype=np.float32)

    def energy_fn(g: typing.Any) -> tuple[typing.Any, typing.Any]:
        tr = g.tracer
        w_sym = tr.asarray(w, dtype="float32")
        ext_c = tr.reshape(g.extended_coord, (g.n_all, 3))
        r_i = ext_c[: g.n_atoms, :]
        r_j = tr.take(ext_c, tr.reshape(g.nlist, (g.n_atoms * 4,)), axis=0)
        r_j = tr.reshape(r_j, (g.n_atoms, 4, 3))
        dv = r_j - r_i[:, None, :]
        e_atom = tr.sum(dv * dv * w_sym, axis=(1, 2))
        return tr.sum(e_atom), e_atom

    return trace_dense_nlist_mlip(
        energy_fn, rcut=4.0, species=("H",), sel=(4,), trace_n_atoms=3, trace_n_all=5
    )


@pytest.mark.cross_backend
def test_mlip_cuda_and_universal_export_codegen_manifests_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise mlip/cuda_export.py and mlip/universal_export.py codegen, manifests, and CLIs."""
    from generative_compiler.common.cuda_adapter import CudaCompilerAdapter
    from generative_compiler.mlip import cuda_export, universal_export
    from generative_compiler.tensor import native_jit

    traced_edge, spec_edge = _make_toy_edge_mlip()
    traced_dense, spec_dense = _make_toy_dense_mlip()

    # Pure-Python helpers in universal_export
    dummy_payload = tmp_path / "payload.so"
    dummy_payload.write_bytes(b"\x7fELF")
    asm = universal_export._build_payload_incbin_asm(dummy_payload)
    assert ".incbin" in asm
    vscript = universal_export._build_universal_version_script()
    assert "gqc_mlip_cuda_create" in vscript
    assert cuda_export._resolve_mlip_cuda_include_dir().is_dir()

    # Stub only the external nvcc / g++ binary compilation steps; all planning/codegen/bridges run live.
    def _fake_compile_shared(
        _self: typing.Any,
        _source: Path,
        output: Path,
        **_kwargs: typing.Any,
    ) -> typing.Any:
        output.write_bytes(b"\x7fELFFAKE_CUDA")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def _fake_subproc_run(cmd: list[str], **_kwargs: typing.Any) -> typing.Any:
        if "-o" in cmd:
            out_path = Path(cmd[cmd.index("-o") + 1])
            out_path.write_bytes(b"\x7fELFFAKE_UNIV")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(CudaCompilerAdapter, "compile_shared", _fake_compile_shared)
    monkeypatch.setattr(native_jit, "_probe_nvcc_version", lambda _nvcc: (12, 8))
    monkeypatch.setattr(subprocess, "run", _fake_subproc_run)

    # 1. compile_mlip_cuda_bundle: edge (fp32, include_ptx=True) + dense (fp64, keep_cu=False)
    art_cu = cuda_export.compile_mlip_cuda_bundle(
        traced_edge,
        spec_edge,
        tmp_path / "cu_edge",
        model_id="toy_edge",
        include_ptx=True,
        keep_cu=True,
    )
    assert (
        art_cu.so_path.is_file()
        and art_cu.weights_path.is_file()
        and art_cu.cu_path.is_file()
    )
    assert "gqc_mlip_cuda_create" in art_cu.cu_path.read_text(encoding="utf-8")
    assert (
        json.loads(art_cu.manifest_path.read_text(encoding="utf-8"))["model_id"]
        == "toy_edge"
    )

    art_cu_dense = cuda_export.compile_mlip_cuda_bundle(
        traced_dense,
        spec_dense,
        tmp_path / "cu_dense",
        model_id="toy_dense",
        precision_mode="fp64",
        keep_cu=False,
    )
    assert art_cu_dense.so_path.is_file() and not art_cu_dense.cu_path.exists()

    # 2. compile_mlip_universal_bundle: edge (fp32) + dense (fp64, keep_sources=False)
    fake_nvcc = tmp_path / "fake_nvcc"
    fake_nvcc.write_text("#!/bin/sh\n", encoding="utf-8")

    art_u = universal_export.compile_mlip_universal_bundle(
        traced_edge,
        spec_edge,
        tmp_path / "u_edge",
        model_id="toy_univ",
        nvcc=str(fake_nvcc),
        include_ptx=True,
        keep_sources=True,
    )
    assert (
        art_u.so_path.is_file() and art_u.cpp_path.is_file() and art_u.cu_path.is_file()
    )
    assert "gqc_mlip_cuda_create" in art_u.cpp_path.read_text(encoding="utf-8")
    u_man = json.loads(art_u.manifest_path.read_text(encoding="utf-8"))
    assert u_man["model_id"] == "toy_univ"

    art_u_dense = universal_export.compile_mlip_universal_bundle(
        traced_dense,
        spec_dense,
        tmp_path / "u_dense",
        model_id="toy_univ_dense",
        precision_mode="fp64",
        nvcc=str(fake_nvcc),
        keep_sources=False,
    )
    assert art_u_dense.so_path.is_file() and not art_u_dense.cpp_path.exists()

    # 3. Error branches: bad precision_mode, missing nvcc, nvcc failure, cxx failure
    with pytest.raises(ValueError, match="precision_mode"):
        universal_export.compile_mlip_universal_bundle(
            traced_edge,
            spec_edge,
            tmp_path / "u_bad",
            model_id="x",
            precision_mode="bogus",
            nvcc=str(fake_nvcc),
        )
    with pytest.raises(FileNotFoundError):
        universal_export.compile_mlip_universal_bundle(
            traced_edge,
            spec_edge,
            tmp_path / "u_nonvcc",
            model_id="x",
            nvcc=str(tmp_path / "does_not_exist"),
        )
    with monkeypatch.context() as mp:
        mp.setattr(
            CudaCompilerAdapter,
            "compile_shared",
            lambda *_a, **_kw: SimpleNamespace(
                returncode=1, stdout="", stderr="nvcc boom"
            ),
        )
        with pytest.raises(RuntimeError, match="nvcc"):
            cuda_export.compile_mlip_cuda_bundle(
                traced_edge, spec_edge, tmp_path / "cu_fail", model_id="cu_fail"
            )
    with monkeypatch.context() as mp:
        mp.setattr(
            subprocess,
            "run",
            lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 1, "", "cxx boom"),
        )
        with pytest.raises(RuntimeError):
            universal_export.compile_mlip_universal_bundle(
                traced_edge,
                spec_edge,
                tmp_path / "u_cxxfail",
                model_id="u_cxxfail",
                nvcc=str(fake_nvcc),
            )

    # 4. export_mlip_cuda / export_mlip_universal / CLI main() entrypoints
    monkeypatch.setattr(
        cuda_export, "load_and_trace_mlip", lambda *_a, **_kw: (traced_edge, spec_edge)
    )
    monkeypatch.setattr(
        universal_export,
        "load_and_trace_mlip",
        lambda *_a, **_kw: (traced_edge, spec_edge),
    )
    art_e_cu = cuda_export.export_mlip_cuda(
        tmp_path / "dummy.pt", tmp_path / "exp_cu", model_id="exp_cu"
    )
    assert art_e_cu.manifest["model_id"] == "exp_cu"
    art_e_u = universal_export.export_mlip_universal(
        tmp_path / "dummy.pt",
        tmp_path / "exp_u",
        model_id="exp_u",
        nvcc=str(fake_nvcc),
    )
    assert art_e_u.manifest["model_id"] == "exp_u"

    assert (
        cuda_export.main(
            [
                "--source",
                str(tmp_path / "dummy.pt"),
                "--out-dir",
                str(tmp_path / "cli_cu"),
                "--model-id",
                "cli_cu",
            ]
        )
        == 0
    )
    assert (
        universal_export.main(
            [
                "--source",
                str(tmp_path / "dummy.pt"),
                "--out-dir",
                str(tmp_path / "cli_u"),
                "--model-id",
                "cli_u",
                "--nvcc",
                str(fake_nvcc),
            ]
        )
        == 0
    )
