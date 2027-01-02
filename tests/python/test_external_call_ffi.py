"""Tests for the generic, model-agnostic ``external_call`` FFI primitive.

Covers:
1. IR validation, JSON round-trip serialization, and optimizer / CSE / DCE safety.
2. Python reference interpreter (global registry + ``external_fns`` kwarg) and
   reverse-mode AD (``transpose_program`` and runtime ``vjp``), including
   multi-input VJP and surrounding TensorIR ops.
3. Symbolic shape propagation (explicit ``output_sym_shape``, implicit domain /
   axis inference, and ``static_support._program_sym_shapes``).
4. Native compiled dynamic-shape CPU ``.so`` execution (``compile_and_load``)
   calling real compiled C shared-library callbacks via ``register_external_fn``
   across unseen dynamic shapes, for both forward and reverse-mode AD graphs,
   plus error-code checks (unregistered ``-41``, unknown symbol ``-42``, and
   callback error propagation).
5. Dynamic CUDA source-generation & C ABI checks (direct arena pointers,
   ``jit_register_external_fn``, ``model_register_external_fn``, graph
   invalidation, NodeLocal/remat/chunk barrier safety), plus an RTX 5090
   ``@pytest.mark.gpu`` end-to-end test.
"""

from __future__ import annotations

import ctypes
import shutil
import struct
import subprocess
import typing
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.ad import transpose_program
from generative_compiler.ad.autodiff import vjp
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.ir import (
    Index,
    IndexSpace,
    Node,
    Program,
    SymDim,
    TensorSpec,
    add,
    broadcast,
    constant,
    divide,
    einsum,
    execute,
    exp,
    external_call,
    input_tensor,
    multiply,
    reduce_sum,
    register_external_call_interpreter,
    unregister_external_call_interpreter,
)
from generative_compiler.opt import fold_static_weight_subgraphs, optimize
from generative_compiler.tensor._export_c_abi import emit_cuda_model_abi_shim
from generative_compiler.tensor.cuda_plan import DEFAULT_DYNAMIC_SCHEDULE, plan_cuda
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    emit_cuda_resident_dynamic_source,
)
from generative_compiler.tensor.dynamic_compile import compile_dynamic_program
from generative_compiler.tensor.native_jit import compile_and_load
from generative_compiler.tensor.static_support import _program_sym_shapes

if TYPE_CHECKING:
    from pathlib import Path


def _silu(x: Node) -> Node:
    """Express ``x / (1 + exp(-x))`` in pure TensorIR primitives."""
    one = constant(1, TensorSpec(dtype=x.spec.dtype, role="constant"))
    neg_x = add(x, coefficients=(-1,))
    one_b = broadcast(one, x.spec.indices, ())
    return divide(x, add(one_b, exp(neg_x)))


def _make_2d_input(
    name: str,
    n_rows: int,
    n_cols: int,
    *,
    row_space: IndexSpace | None = None,
    col_space: IndexSpace | None = None,
    dtype: str = "float32",
    differentiable: bool = False,
) -> Node:
    rs = row_space or IndexSpace(f"row_{name}", "batch", n_rows)
    cs = col_space or IndexSpace(f"col_{name}", "component", n_cols)
    return input_tensor(
        name,
        TensorSpec(
            (Index("n", rs), Index("c", cs)),
            dtype=dtype,
            role="input",
            differentiable=differentiable,
        ),
    )


def _compile_c_plugin(tmp_path: Path, name: str, c_source: str) -> ctypes.CDLL:
    """Compile a small C shared library exporting test ``gqc_ext_cpu_fn`` symbols."""
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("No C compiler (cc/gcc/clang) found in PATH")
    assert cc is not None
    c_path = tmp_path / f"{name}.c"
    so_path = tmp_path / f"lib{name}.so"
    c_path.write_text(c_source, encoding="utf-8")
    subprocess.run(
        [cc, "-O2", "-shared", "-fPIC", str(c_path), "-o", str(so_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return ctypes.CDLL(str(so_path))


def _symbol_addr(lib: ctypes.CDLL, sym_name: str) -> int:
    """Return the raw integer function address of ``sym_name`` inside ``lib``."""
    fn = getattr(lib, sym_name)
    return int(ctypes.cast(fn, ctypes.c_void_p).value or 0)


# ---------------------------------------------------------------------------
# 1. IR validation, JSON round-trip, and optimizer safety
# ---------------------------------------------------------------------------


def test_external_call_ir_roundtrip_and_validation() -> None:
    x = _make_2d_input("x", 4, 6, differentiable=True)
    payload = struct.pack("<ff", 1.75, -0.25)
    y = external_call(
        "custom_affine",
        (x,),
        output_shape=(4, 6),
        output_dtype="float32",
        output_sym_shape=("N", 6),
        opaque=payload,
        vjp_symbol="custom_affine_vjp",
        vjp_input_indices=(0,),
        name="affine_stage",
    )
    assert y.op == "external_call"
    assert y.spec.shape == (4, 6)
    assert y.spec.dtype == "float32"
    assert y.spec.differentiable is True
    assert y.attrs["symbol"] == "custom_affine"
    assert bytes.fromhex(y.attrs["opaque_hex"]) == payload
    assert y.attrs["output_sym_shape"] == (("N", 1), (None, 6))
    assert y.attrs["vjp_symbol"] == "custom_affine_vjp"
    assert y.attrs["vjp_input_indices"] == (0,)
    assert y.attrs["name"] == "affine_stage"

    prog = Program({"y": y})
    restored = Program.loads(prog.dumps())
    assert restored.logical_hash == prog.logical_hash
    assert restored.outputs["y"].attrs == y.attrs

    with pytest.raises(ValueError, match="symbol"):
        external_call("", (x,), output_shape=(4, 6))
    with pytest.raises(ValueError, match="vjp_input_indices"):
        external_call(
            "bad_idx",
            (x,),
            output_shape=(4, 6),
            vjp_symbol="bad_vjp",
            vjp_input_indices=(2,),
        )
    with pytest.raises(TypeError, match="opaque"):
        external_call(
            "bad_opaque",
            (x,),
            output_shape=(4, 6),
            opaque=typing.cast("bytes", "not-bytes"),
        )


def test_external_call_optimizer_preserves_opaque_effect_and_skips_folding() -> None:
    x = _make_2d_input("x", 4, 4, differentiable=False)
    a = external_call("opaque_step", (x,), output_shape=(4, 4))
    b = external_call("opaque_step", (x,), output_shape=(4, 4))
    dead = external_call("dead_step", (x,), output_shape=(4, 4))
    out = add(a, b)
    prog = Program({"out": out}, definitions=(x, a, b, dead, out))

    opt = optimize(prog)
    ext_nodes = [nd for nd in opt.live_nodes if nd.op == "external_call"]
    # Opaque external calls must not be CSE-merged, while unreachable ones are DCE'd.
    assert len(ext_nodes) == 2
    assert all(nd.attrs["symbol"] == "opaque_step" for nd in ext_nodes)

    # Static weight folding must never fold across external_call.
    w = np.ones((4, 4), dtype=np.float32)
    folded, _ = fold_static_weight_subgraphs(opt, {"x": w})
    assert sum(1 for nd in folded.live_nodes if nd.op == "external_call") == 2


# ---------------------------------------------------------------------------
# 2. Interpreter & reverse-mode AD (transpose_program + runtime vjp)
# ---------------------------------------------------------------------------


def test_external_call_interpreter_and_reverse_ad() -> None:
    sym_fwd = "test_ext_cubic_fwd"
    sym_bwd = "test_ext_cubic_bwd"

    def fwd_fn(inputs: tuple[np.ndarray, ...], opaque: bytes) -> np.ndarray:
        (x_arr,) = inputs
        alpha, beta = struct.unpack("<ff", opaque)
        return (alpha * (x_arr**3) + beta * x_arr).astype(np.float32)

    def bwd_fn(inputs: tuple[np.ndarray, ...], opaque: bytes) -> np.ndarray:
        x_arr, bar_arr = inputs
        alpha, beta = struct.unpack("<ff", opaque)
        return (bar_arr * (3.0 * alpha * (x_arr**2) + beta)).astype(np.float32)

    rs = IndexSpace("N", "batch", 5)
    ci = IndexSpace("Cin", "component", 4)
    co = IndexSpace("Cout", "component", 4)
    x = input_tensor(
        "x",
        TensorSpec(
            (Index("n", rs), Index("i", ci)),
            dtype="float32",
            role="input",
            differentiable=True,
        ),
    )
    w = input_tensor(
        "w",
        TensorSpec(
            (Index("i", ci), Index("o", co)),
            dtype="float32",
            role="input",
            differentiable=True,
        ),
    )
    h = _silu(einsum("ni,io->no", x, w))
    opaque = struct.pack("<ff", 0.5, 1.25)
    z = external_call(
        sym_fwd,
        (h,),
        output_indices=h.spec.indices,
        output_dtype="float32",
        opaque=opaque,
        vjp_symbol=sym_bwd,
        vjp_input_indices=(0,),
    )
    loss = reduce_sum(multiply(z, z), (0, 1))
    prog = Program({"loss": loss})

    rng = np.random.default_rng(7)
    x_val = rng.standard_normal((5, 4)).astype(np.float32)
    w_val = (rng.standard_normal((4, 4)) * 0.3).astype(np.float32)
    feeds = {"x": x_val, "w": w_val}

    # Unregistered symbol raises KeyError.
    with pytest.raises(KeyError, match=sym_fwd):
        execute(prog, feeds)

    # Explicit external_fns override works without global registration.
    res_override = execute(prog, feeds, external_fns={sym_fwd: fwd_fn})

    # Global registry + transpose_program + runtime vjp.
    register_external_call_interpreter(sym_fwd, fwd_fn)
    register_external_call_interpreter(sym_bwd, bwd_fn)
    try:
        res_reg = execute(prog, feeds)
        np.testing.assert_allclose(
            res_reg.outputs["loss"], res_override.outputs["loss"], rtol=0, atol=0
        )

        bwd_vjp = transpose_program(prog, ("loss",))
        bwd_res = execute(
            bwd_vjp.program,
            {**feeds, "bar_loss": np.array(1.0, dtype=np.float32)},
        )
        grad_x = bwd_res.outputs["bar_x"]
        grad_w = bwd_res.outputs["bar_w"]

        # Runtime autodiff.vjp agrees with transpose_program.
        rt_vjp = vjp(prog, feeds, {"loss": np.array(1.0, dtype=np.float32)})
        np.testing.assert_allclose(
            grad_x, rt_vjp.input_cotangents["x"], rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            grad_w, rt_vjp.input_cotangents["w"], rtol=1e-5, atol=1e-5
        )

        # Finite-difference check on x and w.
        eps = 1e-3
        fd_x = np.zeros_like(x_val)
        for idx in np.ndindex(x_val.shape):
            xp = x_val.copy()
            xm = x_val.copy()
            xp[idx] += eps
            xm[idx] -= eps
            lp = float(execute(prog, {"x": xp, "w": w_val}).outputs["loss"])
            lm = float(execute(prog, {"x": xm, "w": w_val}).outputs["loss"])
            fd_x[idx] = (lp - lm) / (2.0 * eps)
        np.testing.assert_allclose(grad_x, fd_x, rtol=2e-3, atol=2e-3)
    finally:
        unregister_external_call_interpreter(sym_fwd)
        unregister_external_call_interpreter(sym_bwd)


def test_external_call_multi_input_vjp_and_missing_vjp_error() -> None:
    rs = IndexSpace("N", "batch", 3)
    cs = IndexSpace("C", "component", 4)
    a = _make_2d_input("a", 3, 4, row_space=rs, col_space=cs, differentiable=True)
    b = _make_2d_input("b", 3, 4, row_space=rs, col_space=cs, differentiable=True)
    idx_aux = input_tensor(
        "aux",
        TensorSpec(
            (Index("n", rs),), dtype="int64", role="input", differentiable=False
        ),
    )

    # Differentiating without vjp_symbol fails closed.
    no_vjp = external_call("no_vjp_op", (a, b), output_shape=(3, 4))
    with pytest.raises(ValueError, match="without vjp_symbol"):
        transpose_program(Program({"out": reduce_sum(no_vjp, (0, 1))}), ("out",))

    # Multi-input VJP with auxiliary non-differentiable int64 input.
    y = external_call(
        "pair_fwd",
        (a, b, idx_aux),
        output_indices=a.spec.indices,
        output_dtype="float32",
        vjp_symbol="pair_bwd",
        vjp_input_indices=(0, 1),
    )
    prog = Program({"s": reduce_sum(y, (0, 1))})
    bwd_vjp = transpose_program(prog, ("s",))
    bwd = bwd_vjp.program
    bwd_syms = {nd.attrs["symbol"] for nd in bwd.live_nodes if nd.op == "external_call"}
    assert bwd_syms == {"pair_bwd_arg0", "pair_bwd_arg1"}

    fns = {
        "pair_fwd": lambda xs, _op: xs[0] * xs[1] + xs[2][:, None].astype(np.float32),
        "pair_bwd_arg0": lambda xs, _op: xs[3] * xs[1],
        "pair_bwd_arg1": lambda xs, _op: xs[3] * xs[0],
    }
    a_v = np.arange(12, dtype=np.float32).reshape(3, 4) * 0.25
    b_v = np.arange(12, dtype=np.float32).reshape(3, 4) * -0.5 + 1.0
    aux_v = np.array([1, 2, 3], dtype=np.int64)
    res = execute(
        bwd,
        {
            "a": a_v,
            "b": b_v,
            "aux": aux_v,
            "bar_s": np.array(1.0, np.float32),
        },
        external_fns=fns,
    )
    np.testing.assert_allclose(res.outputs["bar_a"], b_v, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(res.outputs["bar_b"], a_v, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. Symbolic shape propagation
# ---------------------------------------------------------------------------


def test_external_call_symbolic_shape_propagation() -> None:
    rs = IndexSpace("N", "batch", 4)
    ci = IndexSpace("Cin", "component", 3)
    x = _make_2d_input("x", 4, 3, row_space=rs, col_space=ci, differentiable=True)
    # Implicit inference: axis 0 matches input x's dynamic axis N; axis 1 is static 7.
    y_implicit = external_call(
        "proj_ext",
        (x,),
        output_shape=(4, 7),
        output_dtype="float32",
        vjp_symbol="proj_ext_vjp",
        vjp_input_indices=(0,),
    )
    # Explicit output_sym_shape with multiplier.
    y_explicit = external_call(
        "expand_ext",
        (y_implicit,),
        output_shape=(8, 5),
        output_dtype="float32",
        output_sym_shape=(SymDim("N", 2), SymDim(None, 5)),
    )
    prog = Program({"y": y_explicit})
    syms = _program_sym_shapes(prog, {"x": {0: "N"}})
    by_op = {nd.attrs.get("symbol"): syms[i] for i, nd in enumerate(prog.nodes)}
    assert by_op["proj_ext"] == (SymDim("N", 1), SymDim(None, 7))
    assert by_op["expand_ext"] == (SymDim("N", 2), SymDim(None, 5))

    # Reverse-mode VJP preserves exact input symbolic shape (N, 3).
    bwd = transpose_program(
        Program({"s": reduce_sum(y_implicit, (0, 1))}), ("s",)
    ).program
    bwd_syms = _program_sym_shapes(bwd, {"x": {0: "N"}})
    vjp_sh = [
        bwd_syms[i]
        for i, nd in enumerate(bwd.nodes)
        if nd.op == "external_call" and nd.attrs["symbol"] == "proj_ext_vjp"
    ]
    assert vjp_sh == [(SymDim("N", 1), SymDim(None, 3))]


# ---------------------------------------------------------------------------
# 4. Native compiled dynamic-shape CPU .so end-to-end execution
# ---------------------------------------------------------------------------


_CPU_PLUGIN_C = r"""
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    float scale;
    float bias;
} AffineParams;

/* Forward: y[r, c] = scale * x[r, c] + bias + 0.01f * (float)N */
int ext_row_scale_fwd(
    int n_in,
    const void* const* in_ptrs,
    const size_t* in_nbytes,
    int n_out,
    void* const* out_ptrs,
    const size_t* out_nbytes,
    int n_syms,
    const int64_t* sym_extents,
    const uint8_t* opaque,
    size_t opaque_len) {
    if (n_in != 1 || n_out != 1 || n_syms != 1 || opaque_len != sizeof(AffineParams)) {
        return -70;
    }
    if (in_nbytes[0] != out_nbytes[0]) return -71;
    AffineParams p;
    memcpy(&p, opaque, sizeof(p));
    const float* x = (const float*)in_ptrs[0];
    float* y = (float*)out_ptrs[0];
    const size_t n_elems = in_nbytes[0] / sizeof(float);
    const float n_shift = 0.01f * (float)sym_extents[0];
    for (size_t i = 0; i < n_elems; ++i) {
        y[i] = p.scale * x[i] + p.bias + n_shift;
    }
    return 0;
}

/* VJP: grad_x[i] = scale * bar[i] (in_ptrs = {primal_x, bar_y}) */
int ext_row_scale_vjp(
    int n_in,
    const void* const* in_ptrs,
    const size_t* in_nbytes,
    int n_out,
    void* const* out_ptrs,
    const size_t* out_nbytes,
    int n_syms,
    const int64_t* sym_extents,
    const uint8_t* opaque,
    size_t opaque_len) {
    if (n_in != 2 || n_out != 1 || n_syms != 1 || opaque_len != sizeof(AffineParams)) {
        return -72;
    }
    (void)sym_extents;
    if (in_nbytes[1] != out_nbytes[0]) return -73;
    AffineParams p;
    memcpy(&p, opaque, sizeof(p));
    const float* bar = (const float*)in_ptrs[1];
    float* gx = (float*)out_ptrs[0];
    const size_t n_elems = out_nbytes[0] / sizeof(float);
    for (size_t i = 0; i < n_elems; ++i) {
        gx[i] = p.scale * bar[i];
    }
    return 0;
}

int ext_failing_cb(
    int n_in, const void* const* in_ptrs, const size_t* in_nbytes,
    int n_out, void* const* out_ptrs, const size_t* out_nbytes,
    int n_syms, const int64_t* sym_extents, const uint8_t* opaque, size_t opaque_len) {
    (void)n_in; (void)in_ptrs; (void)in_nbytes;
    (void)n_out; (void)out_ptrs; (void)out_nbytes;
    (void)n_syms; (void)sym_extents; (void)opaque; (void)opaque_len;
    return -91;
}
"""


def _build_matmul_ext_matmul_program(
    n_trace: int = 4, d_in: int = 6, d_hid: int = 8, d_out: int = 5
) -> tuple[Program, bytes]:
    rs = IndexSpace("N", "batch", n_trace)
    ci = IndexSpace("Din", "component", d_in)
    ch = IndexSpace("Dhid", "component", d_hid)
    co = IndexSpace("Dout", "component", d_out)

    x = input_tensor(
        "x",
        TensorSpec(
            (Index("n", rs), Index("i", ci)),
            dtype="float32",
            role="input",
            differentiable=True,
        ),
    )
    w1 = input_tensor(
        "W1",
        TensorSpec((Index("i", ci), Index("h", ch)), dtype="float32", role="input"),
    )
    w2 = input_tensor(
        "W2",
        TensorSpec((Index("h", ch), Index("o", co)), dtype="float32", role="input"),
    )
    h1 = _silu(einsum("ni,ih->nh", x, w1))
    opaque = struct.pack("<ff", 2.5, -0.75)
    z = external_call(
        "custom_row_scale",
        (h1,),
        output_indices=h1.spec.indices,
        output_dtype="float32",
        opaque=opaque,
        vjp_symbol="custom_row_scale_vjp",
        vjp_input_indices=(0,),
    )
    # Surrounding ops AFTER external_call: residual add + second matmul.
    z_res = add(z, h1)
    y = einsum("nh,ho->no", z_res, w2)
    return Program({"y": y}), opaque


def test_external_call_native_cpu_dynamic_so_end_to_end(tmp_path: Path) -> None:
    plugin = _compile_c_plugin(tmp_path, "ext_cpu_plugin", _CPU_PLUGIN_C)
    fwd_ptr = _symbol_addr(plugin, "ext_row_scale_fwd")
    fail_ptr = _symbol_addr(plugin, "ext_failing_cb")
    assert fwd_ptr != 0 and fail_ptr != 0

    prog, opaque = _build_matmul_ext_matmul_program()
    scale, bias = struct.unpack("<ff", opaque)
    rng = np.random.default_rng(42)
    w1 = (rng.standard_normal((6, 8)) * 0.4).astype(np.float32)
    w2 = (rng.standard_normal((8, 5)) * 0.4).astype(np.float32)

    runner = compile_and_load(
        prog,
        backend="cpu",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        weight_feeds={"W1": w1, "W2": w2},
        cache_dir=tmp_path / "jit_cache",
    )
    try:
        assert runner.external_call_symbols == ("custom_row_scale",)

        # Running before registration fails with -41.
        x0 = rng.standard_normal((3, 6)).astype(np.float32)
        with pytest.raises(RuntimeError, match="-41"):
            runner.run({"x": x0})

        # Unknown symbol raises ValueError (-42).
        with pytest.raises(ValueError, match="unknown external_call symbol"):
            runner.register_external_fn("nonexistent_sym", fwd_ptr)

        # Registering callback returning -91 propagates -91.
        runner.register_external_fn("custom_row_scale", fail_ptr)
        with pytest.raises(RuntimeError, match="-91"):
            runner.run({"x": x0})

        # Register real C callback and verify across unseen dynamic shapes.
        runner.register_external_fn("custom_row_scale", fwd_ptr)
        for n_atoms in (1, 3, 7, 19, 64):
            x_val = rng.standard_normal((n_atoms, 6)).astype(np.float32)
            out = runner.run({"x": x_val})["y"]

            h_lin = x_val @ w1
            h_act = h_lin / (1.0 + np.exp(-h_lin))
            z_ref = scale * h_act + bias + 0.01 * np.float32(n_atoms)
            y_ref = (z_ref + h_act) @ w2
            np.testing.assert_allclose(out, y_ref, rtol=1e-5, atol=1e-5)
    finally:
        runner.close()


def test_external_call_native_cpu_dynamic_so_backward_ad(tmp_path: Path) -> None:
    plugin = _compile_c_plugin(tmp_path, "ext_cpu_bwd_plugin", _CPU_PLUGIN_C)
    fwd_ptr = _symbol_addr(plugin, "ext_row_scale_fwd")
    vjp_ptr = _symbol_addr(plugin, "ext_row_scale_vjp")

    prog, opaque = _build_matmul_ext_matmul_program()
    scale, _bias = struct.unpack("<ff", opaque)
    loss_prog = Program({"loss": reduce_sum(prog.outputs["y"], (0, 1))})
    bwd_vjp = transpose_program(loss_prog, ("loss",))
    bwd = bwd_vjp.program

    rng = np.random.default_rng(123)
    w1 = (rng.standard_normal((6, 8)) * 0.4).astype(np.float32)
    w2 = (rng.standard_normal((8, 5)) * 0.4).astype(np.float32)

    runner = compile_and_load(
        bwd,
        backend="cpu",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        weight_feeds={"W1": w1, "W2": w2},
        cache_dir=tmp_path / "jit_bwd_cache",
    )
    try:
        assert "custom_row_scale_vjp" in runner.external_call_symbols
        if "custom_row_scale" in runner.external_call_symbols:
            runner.register_external_fn("custom_row_scale", fwd_ptr)
        runner.register_external_fn("custom_row_scale_vjp", vjp_ptr)

        for n_rows in (2, 5, 13):
            x_val = rng.standard_normal((n_rows, 6)).astype(np.float32)
            grad_x = runner.run(
                {
                    "x": x_val,
                    "bar_loss": np.array(1.0, dtype=np.float32),
                }
            )["bar_x"]

            # Analytic reference for d(sum((scale*silu(xW1)+bias+0.01*N + silu(xW1)) @ W2))/dx:
            # dy/dz_res = ones(N, 5) @ W2^T; dz_res/dh1 = (scale + 1)
            h_lin = x_val @ w1
            sig = 1.0 / (1.0 + np.exp(-h_lin))
            dsilu = sig * (1.0 + h_lin * (1.0 - sig))
            bar_zres = np.broadcast_to(w2.sum(axis=1), (n_rows, 8))
            bar_h1 = bar_zres * (scale + 1.0)
            grad_x_ref = (bar_h1 * dsilu) @ w1.T
            np.testing.assert_allclose(grad_x, grad_x_ref, rtol=1e-5, atol=1e-5)
    finally:
        runner.close()


# ---------------------------------------------------------------------------
# 5. Dynamic CUDA codegen verification (CPU-only) + @pytest.mark.gpu test
# ---------------------------------------------------------------------------


def test_external_call_cuda_dynamic_codegen_and_abi() -> None:
    prog, _ = _build_matmul_ext_matmul_program()
    rng = np.random.default_rng(99)
    w1 = (rng.standard_normal((6, 8)) * 0.4).astype(np.float32)
    w2 = (rng.standard_normal((8, 5)) * 0.4).astype(np.float32)

    shim = emit_cuda_model_abi_shim("gcjit_", include_jit_aliases=True)
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        weight_feeds={"W1": w1, "W2": w2},
        prefix="gcjit_",
        extra_source=shim,
    )
    src = bundle.cuda_source
    manifest = bundle.manifest

    assert manifest["external_call_symbols"] == ["custom_row_scale"]
    assert "typedef int (*gqc_ext_cuda_fn)(" in src
    assert "gcjit_cuda_register_external_fn(" in src
    assert "gcjit_model_register_external_fn(" in src
    assert "gcjit_jit_register_external_fn(" in src
    assert "h->invalidate_graphs();" in src
    assert "if (!ext_raw) return -41;" in src
    assert "ctx->dynamic_arena + ctx->dyn_offsets[" in src
    assert "static_cast<void*>(stream)" in src
    assert "ctx->sym_extents" in src

    # Also verify direct emit_cuda_resident_dynamic_source with dynamic_remat enabled.
    plan = plan_cuda(
        prog,
        cuda_target_info("sm_80"),
        schedule=DEFAULT_DYNAMIC_SCHEDULE,
        dynamic_remat_spec=({"x": {0: "N"}}, ("N",), None),
    )
    raw_src, raw_man = emit_cuda_resident_dynamic_source(
        plan,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        static_input_names=("W1", "W2"),
        prefix="gcext_",
    )
    assert raw_man["external_call_symbols"] == ["custom_row_scale"]
    assert "gcext_cuda_register_external_fn(" in raw_src
    assert "gcext_kExtFnSymbols" in raw_src


_CUDA_PLUGIN_CU = r"""
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    float scale;
    float bias;
} AffineParams;

__global__ void ext_affine_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    size_t n_elems,
    float scale,
    float bias,
    float n_shift) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elems) {
        y[idx] = scale * x[idx] + bias + n_shift;
    }
}

extern "C" int ext_row_scale_cuda(
    int n_in,
    const void* const* in_ptrs,
    const size_t* in_nbytes,
    int n_out,
    void* const* out_ptrs,
    const size_t* out_nbytes,
    int n_syms,
    const int64_t* sym_extents,
    const uint8_t* opaque,
    size_t opaque_len,
    void* cuda_stream) {
    if (n_in != 1 || n_out != 1 || n_syms != 1 || opaque_len != sizeof(AffineParams)) {
        return -70;
    }
    if (in_nbytes[0] != out_nbytes[0]) return -71;
    AffineParams p;
    memcpy(&p, opaque, sizeof(p));
    const size_t n_elems = in_nbytes[0] / sizeof(float);
    if (n_elems == 0) return 0;
    const int threads = 256;
    const int blocks = (int)((n_elems + (size_t)threads - 1u) / (size_t)threads);
    ext_affine_kernel<<<blocks, threads, 0, (cudaStream_t)cuda_stream>>>(
        (const float*)in_ptrs[0],
        (float*)out_ptrs[0],
        n_elems,
        p.scale,
        p.bias,
        0.01f * (float)sym_extents[0]);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -75;
}
"""


@pytest.mark.gpu
def test_external_call_cuda_end_to_end_gpu(tmp_path: Path) -> None:
    """Compile and execute a real CUDA external_call kernel inside a single .so on GPU."""
    from generative_compiler.tensor.native_jit import _find_nvcc

    nvcc = _find_nvcc()
    if nvcc is None:
        pytest.skip("nvcc not available")
    assert nvcc is not None

    cu_path = tmp_path / "ext_cuda_plugin.cu"
    so_path = tmp_path / "libext_cuda_plugin.so"
    cu_path.write_text(_CUDA_PLUGIN_CU, encoding="utf-8")
    subprocess.run(
        [
            nvcc,
            "-O2",
            "--compiler-options",
            "-fPIC",
            "-shared",
            str(cu_path),
            "-o",
            str(so_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    plugin = ctypes.CDLL(str(so_path))
    cuda_fn_ptr = _symbol_addr(plugin, "ext_row_scale_cuda")
    assert cuda_fn_ptr != 0

    prog, opaque = _build_matmul_ext_matmul_program()
    scale, bias = struct.unpack("<ff", opaque)
    rng = np.random.default_rng(77)
    w1 = (rng.standard_normal((6, 8)) * 0.4).astype(np.float32)
    w2 = (rng.standard_normal((8, 5)) * 0.4).astype(np.float32)

    runner = compile_and_load(
        prog,
        backend="cuda",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        weight_feeds={"W1": w1, "W2": w2},
        cache_dir=tmp_path / "jit_cuda_cache",
    )
    try:
        assert runner.external_call_symbols == ("custom_row_scale",)
        runner.register_external_fn("custom_row_scale", cuda_fn_ptr)
        for n_rows in (2, 11, 37):
            x_val = rng.standard_normal((n_rows, 6)).astype(np.float32)
            out = runner.run({"x": x_val})["y"]
            h_lin = x_val @ w1
            h_act = h_lin / (1.0 + np.exp(-h_lin))
            z_ref = scale * h_act + bias + 0.01 * np.float32(n_rows)
            y_ref = (z_ref + h_act) @ w2
            np.testing.assert_allclose(out, y_ref, rtol=1e-4, atol=1e-4)
    finally:
        runner.close()
