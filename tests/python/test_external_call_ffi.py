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
from generative_compiler.array_api.array import SymbolicArray
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.ir import (
    ExternalCallOutputSpec,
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
    external_call_multi,
    external_call_out,
    input_tensor,
    multiply,
    reduce_sum,
    register_external_call_interpreter,
    register_external_call_vjp,
    unregister_external_call_interpreter,
    unregister_external_call_vjp,
)
from generative_compiler.mlip.array_api_trace import ArrayApiTracer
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


# ---------------------------------------------------------------------------
# 6. Multi-output external_call_multi, custom vjp_rule, arena non-aliasing,
#    and ArrayApiTracer helpers
# ---------------------------------------------------------------------------


_CPU_MULTI_PLUGIN_C = r"""
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* 3-output multi-symbol kernel:
 * in_ptrs[0]: x (N, 4) float32
 * in_ptrs[1]: e (E, 3) float32
 * out_ptrs[0]: (N, 4) = 2 * x + 0.01 * E
 * out_ptrs[1]: (E, 3) = -e + 0.05 * N
 * out_ptrs[2]: (4,)   = column sums of x (may be NULL when pruned by DCE)
 */
int ext_multi3_cpu(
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
    (void)opaque;
    (void)opaque_len;
    if (n_in != 2 || n_out != 3 || n_syms != 2) return -80;
    const int64_t n = sym_extents[0];
    const int64_t e = sym_extents[1];
    if (in_nbytes[0] != (size_t)(n * 4) * sizeof(float)) return -81;
    if (in_nbytes[1] != (size_t)(e * 3) * sizeof(float)) return -82;
    const float* x = (const float*)in_ptrs[0];
    const float* ev = (const float*)in_ptrs[1];
    if (out_ptrs[0] != NULL) {
        if (out_nbytes[0] != (size_t)(n * 4) * sizeof(float)) return -83;
        float* o0 = (float*)out_ptrs[0];
        for (int64_t i = 0; i < n * 4; ++i) {
            o0[i] = 2.0f * x[i] + 0.01f * (float)e;
        }
    }
    if (out_ptrs[1] != NULL) {
        if (out_nbytes[1] != (size_t)(e * 3) * sizeof(float)) return -84;
        float* o1 = (float*)out_ptrs[1];
        for (int64_t i = 0; i < e * 3; ++i) {
            o1[i] = -ev[i] + 0.05f * (float)n;
        }
    }
    if (out_ptrs[2] != NULL) {
        if (out_nbytes[2] != 4u * sizeof(float)) return -85;
        float* o2 = (float*)out_ptrs[2];
        for (int c = 0; c < 4; ++c) o2[c] = 0.0f;
        for (int64_t r = 0; r < n; ++r) {
            for (int c = 0; c < 4; ++c) o2[c] += x[r * 4 + c];
        }
    } else if (out_nbytes[2] != 0u) {
        return -86;
    }
    return 0;
}

/* Variant that enforces output #2 is pruned (NULL and 0 bytes). */
int ext_multi3_pruned2_cpu(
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
    if (n_out != 3) return -87;
    if (out_ptrs[2] != NULL || out_nbytes[2] != 0u) return -88;
    return ext_multi3_cpu(
        n_in, in_ptrs, in_nbytes, n_out, out_ptrs, out_nbytes,
        n_syms, sym_extents, opaque, opaque_len);
}

/* Forward with saved auxiliary output:
 * in: x (N, 4), w (4,), scale ()
 * out0 (y):   (N, 4) = scale * (x * w + 0.5 * x^2)
 * out1 (aux): (N, 4) = x * w + 0.5 * x^2
 */
int ext_pair_aux_fwd_cpu(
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
    (void)opaque;
    (void)opaque_len;
    if (n_in != 3 || n_out != 2 || n_syms != 1) return -90;
    const int64_t n = sym_extents[0];
    if (in_nbytes[0] != (size_t)(n * 4) * sizeof(float)) return -91;
    if (in_nbytes[1] != 4u * sizeof(float)) return -92;
    if (in_nbytes[2] != sizeof(float)) return -93;
    if (out_ptrs[0] == in_ptrs[0] || out_ptrs[1] == in_ptrs[0] || out_ptrs[0] == out_ptrs[1]) {
        return -94;
    }
    const float* x = (const float*)in_ptrs[0];
    const float* w = (const float*)in_ptrs[1];
    const float scale = *(const float*)in_ptrs[2];
    float* y = (float*)out_ptrs[0];
    float* aux = (float*)out_ptrs[1];
    for (int64_t r = 0; r < n; ++r) {
        for (int c = 0; c < 4; ++c) {
            const float xv = x[r * 4 + c];
            const float a = xv * w[c] + 0.5f * xv * xv;
            if (y) y[r * 4 + c] = scale * a;
            if (aux) aux[r * 4 + c] = a;
        }
    }
    (void)out_nbytes;
    return 0;
}

/* Multi-output backward for (gx, gw):
 * in: x (N, 4), w (4,), scale (), bar_y (N, 4)
 * out0 (gx): (N, 4) = bar_y * scale * (w + x)
 * out1 (gw): (4,)   = sum_r bar_y[r, c] * scale * x[r, c]
 */
int ext_pair_aux_bwd_cpu(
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
    (void)opaque;
    (void)opaque_len;
    (void)in_nbytes;
    (void)out_nbytes;
    if (n_in != 4 || n_out != 2 || n_syms != 1) return -95;
    const int64_t n = sym_extents[0];
    const float* x = (const float*)in_ptrs[0];
    const float* w = (const float*)in_ptrs[1];
    const float scale = *(const float*)in_ptrs[2];
    const float* bar_y = (const float*)in_ptrs[3];
    float* gx = (float*)out_ptrs[0];
    float* gw = (float*)out_ptrs[1];
    if (gw) {
        for (int c = 0; c < 4; ++c) gw[c] = 0.0f;
    }
    for (int64_t r = 0; r < n; ++r) {
        for (int c = 0; c < 4; ++c) {
            const float xv = x[r * 4 + c];
            const float by = bar_y[r * 4 + c];
            if (gx) gx[r * 4 + c] = by * scale * (w[c] + xv);
            if (gw) gw[c] += by * scale * xv;
        }
    }
    return 0;
}

/* Alias-check 2-output kernel: verifies out0 != out1 != in0 and writes distinct data. */
int ext_alias_check_cpu(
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
    (void)n_syms;
    (void)sym_extents;
    (void)opaque;
    (void)opaque_len;
    if (n_in != 1 || n_out != 2) return -96;
    if (out_ptrs[0] == NULL || out_ptrs[1] == NULL) return -97;
    if (out_ptrs[0] == in_ptrs[0] || out_ptrs[1] == in_ptrs[0] || out_ptrs[0] == out_ptrs[1]) {
        return -98;
    }
    const size_t n_el = in_nbytes[0] / sizeof(float);
    if (out_nbytes[0] != in_nbytes[0] || out_nbytes[1] != in_nbytes[0]) return -99;
    const float* x = (const float*)in_ptrs[0];
    float* o0 = (float*)out_ptrs[0];
    float* o1 = (float*)out_ptrs[1];
    for (size_t i = 0; i < n_el; ++i) {
        o0[i] = x[i] + 1.0f;
        o1[i] = 3.0f * x[i] - 2.0f;
    }
    return 0;
}
"""


def test_external_call_multi_three_outputs_and_pruned_slot(tmp_path: Path) -> None:
    ns = IndexSpace("N", "batch", 4)
    es = IndexSpace("E", "pair", 6)
    c4 = IndexSpace("C4", "component", 4)
    c3 = IndexSpace("C3", "component", 3)

    x = input_tensor(
        "x", TensorSpec((Index("n", ns), Index("c", c4)), dtype="float32", role="input")
    )
    ev = input_tensor(
        "e", TensorSpec((Index("e", es), Index("k", c3)), dtype="float32", role="input")
    )

    specs = (
        ExternalCallOutputSpec(
            shape=(4, 4), dtype="float32", indices=x.spec.indices, sym_shape=("N", 4)
        ),
        ExternalCallOutputSpec(
            shape=(6, 3), dtype="float32", indices=ev.spec.indices, sym_shape=("E", 3)
        ),
        ExternalCallOutputSpec(shape=(4,), dtype="float32", sym_shape=(4,)),
    )
    o0, o1, o2 = external_call_multi("multi3_op", (x, ev), output_specs=specs)
    assert o0.op == "external_call" and o0.attrs["n_outputs"] == 3
    assert o1.op == "external_call_out" and o1.attrs["output_index"] == 1
    assert o2.op == "external_call_out" and o2.attrs["output_index"] == 2

    # Validation checks.
    with pytest.raises(ValueError, match="output_index"):
        external_call_out(o0, 3, output_shape=(4,))
    with pytest.raises(ValueError, match="output_index"):
        external_call_out(o0, 0, output_shape=(4,))
    with pytest.raises(ValueError, match="at least one output_spec"):
        external_call_multi("empty_op", (x,), output_specs=())

    # JSON serialization round-trip.
    prog_all = Program({"o0": o0, "o1": o1, "o2": o2})
    restored = Program.loads(prog_all.dumps())
    assert restored.logical_hash == prog_all.logical_hash

    # Interpreter verification.
    rng = np.random.default_rng(11)
    x_tr = rng.standard_normal((4, 4)).astype(np.float32)
    e_tr = rng.standard_normal((6, 3)).astype(np.float32)

    def _interp_multi3(
        xs: tuple[np.ndarray, ...], _op: bytes
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xa, ea = xs
        return (
            (2.0 * xa + 0.01 * np.float32(ea.shape[0])).astype(np.float32),
            (-ea + 0.05 * np.float32(xa.shape[0])).astype(np.float32),
            xa.sum(axis=0).astype(np.float32),
        )

    res_i = execute(
        prog_all, {"x": x_tr, "e": e_tr}, external_fns={"multi3_op": _interp_multi3}
    )
    np.testing.assert_allclose(res_i.outputs["o0"], 2.0 * x_tr + 0.06, atol=1e-6)
    np.testing.assert_allclose(res_i.outputs["o1"], -e_tr + 0.20, atol=1e-6)
    np.testing.assert_allclose(res_i.outputs["o2"], x_tr.sum(axis=0), atol=1e-6)

    # Native CPU dynamic .so with ALL 3 outputs live across unseen (N, E) shapes.
    plugin = _compile_c_plugin(tmp_path, "ext_multi_cpu", _CPU_MULTI_PLUGIN_C)
    fn_all = _symbol_addr(plugin, "ext_multi3_cpu")
    fn_pruned = _symbol_addr(plugin, "ext_multi3_pruned2_cpu")

    dyn_axes = {"x": {0: "N"}, "e": {0: "E"}}
    runner_all = compile_and_load(
        prog_all,
        backend="cpu",
        dynamic_axes=dyn_axes,
        symbol_order=("N", "E"),
        cache_dir=tmp_path / "cache_all",
    )
    try:
        runner_all.register_external_fn("multi3_op", fn_all)
        for n_val, e_val in ((2, 5), (7, 11), (13, 3)):
            xv = rng.standard_normal((n_val, 4)).astype(np.float32)
            ev_v = rng.standard_normal((e_val, 3)).astype(np.float32)
            out = runner_all.run({"x": xv, "e": ev_v})
            np.testing.assert_allclose(
                out["o0"], 2.0 * xv + 0.01 * np.float32(e_val), rtol=1e-5, atol=1e-5
            )
            np.testing.assert_allclose(
                out["o1"], -ev_v + 0.05 * np.float32(n_val), rtol=1e-5, atol=1e-5
            )
            np.testing.assert_allclose(out["o2"], xv.sum(axis=0), rtol=1e-5, atol=1e-5)
    finally:
        runner_all.close()

    # Pruned output #2 (o2 dead -> DCE prunes it -> C receives out_ptrs[2] == NULL, 0 bytes).
    prog_pruned = optimize(Program({"o0": o0, "o1": o1}))
    assert sum(1 for nd in prog_pruned.live_nodes if nd.op == "external_call_out") == 1
    runner_pruned = compile_and_load(
        prog_pruned,
        backend="cpu",
        dynamic_axes=dyn_axes,
        symbol_order=("N", "E"),
        cache_dir=tmp_path / "cache_pruned",
    )
    try:
        runner_pruned.register_external_fn("multi3_op", fn_pruned)
        xv = rng.standard_normal((5, 4)).astype(np.float32)
        ev_v = rng.standard_normal((9, 3)).astype(np.float32)
        out_p = runner_pruned.run({"x": xv, "e": ev_v})
        np.testing.assert_allclose(out_p["o0"], 2.0 * xv + 0.09, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(out_p["o1"], -ev_v + 0.25, rtol=1e-5, atol=1e-5)
    finally:
        runner_pruned.close()

    # CUDA codegen verification for pruned slot #2 (single ext_fn(..., 3, ...) call).
    cuda_bundle = compile_dynamic_program(
        prog_pruned,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=("N", "E"),
        prefix="gcmu_",
        extra_source=emit_cuda_model_abi_shim("gcmu_", include_jit_aliases=True),
    )
    assert "void* ext_out_ptrs[3] = {" in cuda_bundle.cuda_source
    assert "nullptr" in cuda_bundle.cuda_source
    assert "0ULL" in cuda_bundle.cuda_source
    assert cuda_bundle.manifest["external_call_symbols"] == ["multi3_op"]


def test_external_call_custom_vjp_rule_multi_output_and_saved_aux(
    tmp_path: Path,
) -> None:
    sym_fwd = "test_pair_aux_fwd"
    sym_bwd = "test_pair_aux_bwd"

    def _fwd_interp(
        xs: tuple[np.ndarray, ...], _op: bytes
    ) -> tuple[np.ndarray, np.ndarray]:
        xa, wa, sa = xs
        aux_v = xa * wa[None, :] + 0.5 * (xa**2)
        return (sa * aux_v).astype(np.float32), aux_v.astype(np.float32)

    def _bwd_interp(
        xs: tuple[np.ndarray, ...], _op: bytes
    ) -> tuple[np.ndarray, np.ndarray]:
        xa, wa, sa, bar_y = xs
        gx = bar_y * sa * (wa[None, :] + xa)
        gw = np.sum(bar_y * sa * xa, axis=0)
        return gx.astype(np.float32), gw.astype(np.float32)

    def _vjp_rule(
        primals: tuple[Node, ...],
        outputs: tuple[Node | None, ...],
        cotangents: tuple[Node | None, ...],
        opaque: bytes,
    ) -> list[Node | None]:
        x_nd, w_nd, s_nd = primals
        aux_nd = outputs[1]
        bar_y = cotangents[0]
        assert aux_nd is not None and bar_y is not None
        gx, gw = external_call_multi(
            sym_bwd,
            (x_nd, w_nd, s_nd, bar_y),
            output_specs=(
                ExternalCallOutputSpec(
                    indices=x_nd.spec.indices, dtype=x_nd.spec.dtype
                ),
                ExternalCallOutputSpec(
                    indices=w_nd.spec.indices, dtype=w_nd.spec.dtype
                ),
            ),
            opaque=opaque,
        )
        # Standard TensorIR op reading saved auxiliary forward output aux_nd!
        g_scale = reduce_sum(multiply(bar_y, aux_nd), (0, 1))
        return [gx, gw, g_scale]

    ns = IndexSpace("N", "batch", 4)
    c4 = IndexSpace("C4", "component", 4)
    x = input_tensor(
        "x",
        TensorSpec(
            (Index("n", ns), Index("c", c4)),
            dtype="float32",
            role="input",
            differentiable=True,
        ),
    )
    w = input_tensor(
        "w",
        TensorSpec(
            (Index("c", c4),), dtype="float32", role="input", differentiable=True
        ),
    )
    scale = input_tensor(
        "scale",
        TensorSpec((), dtype="float32", role="input", differentiable=True),
    )
    y, aux = external_call_multi(
        sym_fwd,
        (x, w, scale),
        output_specs=(
            ExternalCallOutputSpec(indices=x.spec.indices, dtype="float32"),
            ExternalCallOutputSpec(indices=x.spec.indices, dtype="float32"),
        ),
    )
    loss = reduce_sum(multiply(y, y), (0, 1))
    # Keep `aux` in definitions so vjp_rule receives the live forward `aux` node.
    fwd_prog = Program({"loss": loss}, definitions=(x, w, scale, y, aux, loss))

    register_external_call_interpreter(sym_fwd, _fwd_interp)
    register_external_call_interpreter(sym_bwd, _bwd_interp)
    register_external_call_vjp(sym_fwd, _vjp_rule)
    try:
        bwd_vjp = transpose_program(fwd_prog, ("loss",))
        bwd_prog = bwd_vjp.program

        rng = np.random.default_rng(31)
        x_v = rng.standard_normal((4, 4)).astype(np.float32)
        w_v = rng.standard_normal((4,)).astype(np.float32)
        s_v = np.array(1.7, dtype=np.float32)
        feeds = {"x": x_v, "w": w_v, "scale": s_v}

        # Verify transpose_program interpreter output matches autodiff.vjp and analytics.
        bwd_res = execute(
            bwd_prog, {**feeds, "bar_loss": np.array(1.0, dtype=np.float32)}
        )
        rt_res = vjp(fwd_prog, feeds, {"loss": np.array(1.0, dtype=np.float32)})
        for k in ("x", "w", "scale"):
            np.testing.assert_allclose(
                bwd_res.outputs[f"bar_{k}"],
                rt_res.input_cotangents[k],
                rtol=1e-5,
                atol=1e-5,
            )

        # Analytic check.
        aux_ref = x_v * w_v[None, :] + 0.5 * (x_v**2)
        y_ref = s_v * aux_ref
        bar_y_ref = 2.0 * y_ref
        np.testing.assert_allclose(
            bwd_res.outputs["bar_x"],
            bar_y_ref * s_v * (w_v[None, :] + x_v),
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            bwd_res.outputs["bar_w"],
            np.sum(bar_y_ref * s_v * x_v, axis=0),
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            bwd_res.outputs["bar_scale"],
            np.sum(bar_y_ref * aux_ref),
            rtol=1e-5,
            atol=1e-5,
        )

        # Compile full backward program to a single dynamic CPU .so and test unseen N!
        plugin = _compile_c_plugin(tmp_path, "ext_vjp_cpu", _CPU_MULTI_PLUGIN_C)
        runner = compile_and_load(
            bwd_prog,
            backend="cpu",
            dynamic_axes={"x": {0: "N"}},
            symbol_order=("N",),
            cache_dir=tmp_path / "cache_vjp_cpu",
        )
        try:
            assert set(runner.external_call_symbols) == {sym_fwd, sym_bwd}
            runner.register_external_fn(
                sym_fwd, _symbol_addr(plugin, "ext_pair_aux_fwd_cpu")
            )
            runner.register_external_fn(
                sym_bwd, _symbol_addr(plugin, "ext_pair_aux_bwd_cpu")
            )
            for n_rows in (2, 7, 19):
                xn = rng.standard_normal((n_rows, 4)).astype(np.float32)
                wn = rng.standard_normal((4,)).astype(np.float32)
                sn = np.array(0.85, dtype=np.float32)
                out = runner.run(
                    {
                        "x": xn,
                        "w": wn,
                        "scale": sn,
                        "bar_loss": np.array(1.0, dtype=np.float32),
                    }
                )
                a_r = xn * wn[None, :] + 0.5 * (xn**2)
                by_r = 2.0 * sn * a_r
                np.testing.assert_allclose(
                    out["bar_x"], by_r * sn * (wn[None, :] + xn), rtol=1e-5, atol=1e-5
                )
                np.testing.assert_allclose(
                    out["bar_w"], np.sum(by_r * sn * xn, axis=0), rtol=1e-5, atol=1e-5
                )
                np.testing.assert_allclose(
                    out["bar_scale"], np.sum(by_r * a_r), rtol=1e-5, atol=1e-5
                )
        finally:
            runner.close()

        # Verify CUDA codegen emits both multi-output forward and multi-output VJP cleanly.
        cuda_bwd = compile_dynamic_program(
            bwd_prog,
            backend="cuda",
            dynamic_axes={"x": {0: "N"}},
            symbol_order=("N",),
            prefix="gcvjp_",
            extra_source=emit_cuda_model_abi_shim("gcvjp_", include_jit_aliases=True),
        )
        assert set(cuda_bwd.manifest["external_call_symbols"]) == {sym_fwd, sym_bwd}
        assert "void* ext_out_ptrs[2] = {" in cuda_bwd.cuda_source
    finally:
        unregister_external_call_interpreter(sym_fwd)
        unregister_external_call_interpreter(sym_bwd)
        unregister_external_call_vjp(sym_fwd)


def test_external_call_multi_arena_non_aliasing(tmp_path: Path) -> None:
    """Verify secondary outputs never alias inputs or intermediates before consumption."""
    ns = IndexSpace("N", "batch", 4)
    c4 = IndexSpace("C4", "component", 4)
    x = input_tensor(
        "x", TensorSpec((Index("n", ns), Index("c", c4)), dtype="float32", role="input")
    )
    # Create intermediate t0 whose last use is the external_call itself.
    t0 = _silu(x)
    o0, o1 = external_call_multi(
        "alias_check_op",
        (t0,),
        output_specs=(
            ExternalCallOutputSpec(indices=x.spec.indices, dtype="float32"),
            ExternalCallOutputSpec(indices=x.spec.indices, dtype="float32"),
        ),
    )
    # Emit multiple same-shape dynamic intermediates between o0 and the consumer of o1
    # so any broken lifetime start on external_call_out would overwrite o1's buffer.
    tmp1 = _silu(o0)
    tmp2 = multiply(tmp1, o0)
    tmp3 = add(tmp2, tmp1)
    final_out = add(tmp3, o1)
    prog = Program({"out": final_out})

    plugin = _compile_c_plugin(tmp_path, "ext_alias_cpu", _CPU_MULTI_PLUGIN_C)
    runner = compile_and_load(
        prog,
        backend="cpu",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        cache_dir=tmp_path / "cache_alias",
    )
    try:
        runner.register_external_fn(
            "alias_check_op", _symbol_addr(plugin, "ext_alias_check_cpu")
        )
        rng = np.random.default_rng(55)
        for n_rows in (1, 5, 23):
            xv = rng.standard_normal((n_rows, 4)).astype(np.float32)
            out = runner.run({"x": xv})["out"]
            t0_r = xv / (1.0 + np.exp(-xv))
            o0_r = t0_r + 1.0
            o1_r = 3.0 * t0_r - 2.0
            tmp1_r = o0_r / (1.0 + np.exp(-o0_r))
            ref = tmp1_r * o0_r + tmp1_r + o1_r
            np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)
    finally:
        runner.close()

    # Verify CUDA workspace_layout slots for o0 and o1 have overlapping start at the
    # external_call op so cuda_prepare guarantees strictly disjoint device offsets.
    cuda_bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        prefix="gcal_",
    )
    slots = cuda_bundle.manifest["workspace_layout"]["dyn_slots"]
    # Both primary and secondary dynamic outputs must start at the same op index.
    non_input_starts = [s["first_step"] for s in slots if s["first_step"] > 0]
    assert len(non_input_starts) >= 2
    assert non_input_starts.count(min(non_input_starts)) >= 2


def test_array_api_tracer_external_call_helpers() -> None:
    from generative_compiler.array_api import namespace as _arr_ns

    x_sym = SymbolicArray(
        input_tensor(
            "x",
            TensorSpec(
                _arr_ns._generic_indices((3, 4)),
                dtype="float32",
                role="input",
                differentiable=True,
            ),
        )
    )
    tracer = ArrayApiTracer()
    bias_np = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)

    with tracer.activate():
        single = tracer.external_call(
            "tracer_single",
            (x_sym, bias_np),
            output_shape=(3, 4),
            output_dtype=np.float32,
            output_sym_shape=("N", 4),
        )
        m0, m1 = tracer.external_call_multi(
            "tracer_multi",
            (single,),
            output_specs=(
                ExternalCallOutputSpec(
                    shape=(3, 4), dtype="float32", sym_shape=("N", 4)
                ),
                ExternalCallOutputSpec(shape=(4,), dtype="float32", sym_shape=(4,)),
            ),
        )
        combined = m0 + m1

    prog = Program({"y": combined.node})
    x_val = np.arange(12, dtype=np.float32).reshape(3, 4) * 0.5
    res = execute(
        prog,
        {**tracer.weights, "x": x_val},
        external_fns={
            "tracer_single": lambda xs, _op: xs[0] + xs[1][None, :],
            "tracer_multi": lambda xs, _op: (2.0 * xs[0], xs[0].mean(axis=0)),
        },
    )
    s_ref = x_val + bias_np[None, :]
    np.testing.assert_allclose(
        res.outputs["y"], 2.0 * s_ref + s_ref.mean(axis=0)[None, :], atol=1e-6
    )


_CUDA_MULTI_PLUGIN_CU = r"""
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

__global__ void pair_aux_fwd_k(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ scale_ptr,
    float* __restrict__ y,
    float* __restrict__ aux,
    int64_t n) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * 4) {
        const int c = (int)(idx % 4);
        const float xv = x[idx];
        const float a = xv * w[c] + 0.5f * xv * xv;
        if (y) y[idx] = (*scale_ptr) * a;
        if (aux) aux[idx] = a;
    }
}

__global__ void pair_aux_bwd_k(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ scale_ptr,
    const float* __restrict__ bar_y,
    float* __restrict__ gx,
    float* __restrict__ gw,
    int64_t n) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * 4) {
        const int c = (int)(idx % 4);
        const float xv = x[idx];
        const float s = *scale_ptr;
        const float by = bar_y[idx];
        if (gx) gx[idx] = by * s * (w[c] + xv);
        if (gw) atomicAdd(gw + c, by * s * xv);
    }
}

extern "C" int ext_pair_aux_fwd_cuda(
    int n_in, const void* const* in_ptrs, const size_t* in_nbytes,
    int n_out, void* const* out_ptrs, const size_t* out_nbytes,
    int n_syms, const int64_t* sym_extents,
    const uint8_t* opaque, size_t opaque_len, void* cuda_stream) {
    (void)in_nbytes; (void)out_nbytes; (void)opaque; (void)opaque_len;
    if (n_in != 3 || n_out != 2 || n_syms != 1) return -90;
    const int64_t n = sym_extents[0];
    if (n == 0) return 0;
    const int threads = 128;
    const int blocks = (int)((n * 4 + threads - 1) / threads);
    pair_aux_fwd_k<<<blocks, threads, 0, (cudaStream_t)cuda_stream>>>(
        (const float*)in_ptrs[0], (const float*)in_ptrs[1], (const float*)in_ptrs[2],
        (float*)out_ptrs[0], (float*)out_ptrs[1], n);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -91;
}

extern "C" int ext_pair_aux_bwd_cuda(
    int n_in, const void* const* in_ptrs, const size_t* in_nbytes,
    int n_out, void* const* out_ptrs, const size_t* out_nbytes,
    int n_syms, const int64_t* sym_extents,
    const uint8_t* opaque, size_t opaque_len, void* cuda_stream) {
    (void)in_nbytes; (void)out_nbytes; (void)opaque; (void)opaque_len;
    if (n_in != 4 || n_out != 2 || n_syms != 1) return -95;
    const int64_t n = sym_extents[0];
    cudaStream_t st = (cudaStream_t)cuda_stream;
    if (out_ptrs[1]) {
        if (cudaMemsetAsync(out_ptrs[1], 0, 4u * sizeof(float), st) != cudaSuccess) {
            return -96;
        }
    }
    if (n == 0) return 0;
    const int threads = 128;
    const int blocks = (int)((n * 4 + threads - 1) / threads);
    pair_aux_bwd_k<<<blocks, threads, 0, st>>>(
        (const float*)in_ptrs[0], (const float*)in_ptrs[1], (const float*)in_ptrs[2],
        (const float*)in_ptrs[3], (float*)out_ptrs[0], (float*)out_ptrs[1], n);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -97;
}
"""


@pytest.mark.gpu
def test_external_call_multi_vjp_cuda_end_to_end_gpu(tmp_path: Path) -> None:
    """Verify multi-output external_call_multi + custom vjp_rule on a real CUDA GPU."""
    from generative_compiler.tensor.native_jit import _find_nvcc

    nvcc = _find_nvcc()
    if nvcc is None:
        pytest.skip("nvcc not available")
    assert nvcc is not None

    cu_path = tmp_path / "ext_multi_cuda_plugin.cu"
    so_path = tmp_path / "libext_multi_cuda_plugin.so"
    cu_path.write_text(_CUDA_MULTI_PLUGIN_CU, encoding="utf-8")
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
    fwd_ptr = _symbol_addr(plugin, "ext_pair_aux_fwd_cuda")
    bwd_ptr = _symbol_addr(plugin, "ext_pair_aux_bwd_cuda")

    sym_fwd = "gpu_pair_aux_fwd"
    sym_bwd = "gpu_pair_aux_bwd"

    def _vjp_rule(
        primals: tuple[Node, ...],
        outputs: tuple[Node | None, ...],
        cotangents: tuple[Node | None, ...],
        opaque: bytes,
    ) -> list[Node | None]:
        x_nd, w_nd, s_nd = primals
        aux_nd = outputs[1]
        bar_y = cotangents[0]
        assert aux_nd is not None and bar_y is not None
        gx, gw = external_call_multi(
            sym_bwd,
            (x_nd, w_nd, s_nd, bar_y),
            output_specs=(
                ExternalCallOutputSpec(
                    indices=x_nd.spec.indices, dtype=x_nd.spec.dtype
                ),
                ExternalCallOutputSpec(
                    indices=w_nd.spec.indices, dtype=w_nd.spec.dtype
                ),
            ),
            opaque=opaque,
        )
        g_scale = reduce_sum(multiply(bar_y, aux_nd), (0, 1))
        return [gx, gw, g_scale]

    ns = IndexSpace("N", "batch", 4)
    c4 = IndexSpace("C4", "component", 4)
    x = input_tensor(
        "x",
        TensorSpec(
            (Index("n", ns), Index("c", c4)),
            dtype="float32",
            role="input",
            differentiable=True,
        ),
    )
    w = input_tensor(
        "w",
        TensorSpec(
            (Index("c", c4),), dtype="float32", role="input", differentiable=True
        ),
    )
    scale = input_tensor(
        "scale",
        TensorSpec((), dtype="float32", role="input", differentiable=True),
    )
    y, aux = external_call_multi(
        sym_fwd,
        (x, w, scale),
        output_specs=(
            ExternalCallOutputSpec(indices=x.spec.indices, dtype="float32"),
            ExternalCallOutputSpec(indices=x.spec.indices, dtype="float32"),
        ),
    )
    loss = reduce_sum(multiply(y, y), (0, 1))
    fwd_prog = Program({"loss": loss}, definitions=(x, w, scale, y, aux, loss))

    register_external_call_vjp(sym_fwd, _vjp_rule)
    try:
        bwd_prog = transpose_program(fwd_prog, ("loss",)).program
        runner = compile_and_load(
            bwd_prog,
            backend="cuda",
            dynamic_axes={"x": {0: "N"}},
            symbol_order=("N",),
            cache_dir=tmp_path / "cache_vjp_gpu",
        )
        try:
            runner.register_external_fn(sym_fwd, fwd_ptr)
            runner.register_external_fn(sym_bwd, bwd_ptr)
            rng = np.random.default_rng(101)
            for n_rows in (3, 17, 45):
                xn = rng.standard_normal((n_rows, 4)).astype(np.float32)
                wn = rng.standard_normal((4,)).astype(np.float32)
                sn = np.array(1.3, dtype=np.float32)
                out = runner.run(
                    {
                        "x": xn,
                        "w": wn,
                        "scale": sn,
                        "bar_loss": np.array(1.0, dtype=np.float32),
                    }
                )
                a_r = xn * wn[None, :] + 0.5 * (xn**2)
                by_r = 2.0 * sn * a_r
                np.testing.assert_allclose(
                    out["bar_x"], by_r * sn * (wn[None, :] + xn), rtol=1e-4, atol=1e-4
                )
                np.testing.assert_allclose(
                    out["bar_w"], np.sum(by_r * sn * xn, axis=0), rtol=1e-4, atol=1e-4
                )
                np.testing.assert_allclose(
                    out["bar_scale"], np.sum(by_r * a_r), rtol=1e-4, atol=1e-4
                )
        finally:
            runner.close()
    finally:
        unregister_external_call_vjp(sym_fwd)
