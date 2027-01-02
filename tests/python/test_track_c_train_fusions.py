"""Generic tests for vectorized low_ir, TileCrossGemm, dynK prologue/sum2, and remat.

Covers:
1. 128-bit ``float4`` ``VectorLoadUnpack`` / ``VectorStore`` in ``low_ir`` (verification,
   optimization, scalarization legalization, multi-backend emission, and CUDA NodeLocal
   vec4 emission).
2. ``TileCrossGemm`` upgrades:
   - Escaping intermediate ``Phi`` save (e.g. biased pre-activation ``Z_b = Z + b``).
   - Dual-save (``save_z and save_h``) with ``len(dyn_ext_ins) <= 2`` for backward MLPs.
   - BF16 ``fp16_weights_arena`` registration for mutable trainable weights.
3. ``dynk_prologue`` upgrades:
   - Reads of trainable ``mutable_static_steps`` (e.g. bias ``b``).
   - Tiled ``128x128`` (``gx, gy <= 2``) dynamic-K operand prologues (BF16 & FP32).
   - Dual-Sum (``sum2``) operand prologues (shared-A and distinct-A, BF16 & FP32).
   - Consumer-rematerialization of ``H = phi(Z_saved)`` inside ``dynk``, dropping
     ``save_h`` on the producer ``TileCrossGemm``.
4. Multi-symbol ``index_target_symbols`` (atom-axis ``N``) 2-GEMM fusion in FP32 SIMT
   and wide BF16 ``nk_tiled``, plus bandwidth-aware intra-phase remat.
5. Real-GPU numerical & 2nd-order autodiff training gradient parity tests.
"""

from __future__ import annotations

import ctypes
import subprocess
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.ad import substitute_program, transpose_program
from generative_compiler.low_ir import (
    BinaryOp,
    BufferParam,
    Const,
    ForLoop,
    KernelFunc,
    Let,
    LowIrModule,
    ScalarParam,
    Var,
    VectorLoadUnpack,
    VectorStore,
    compile_low_ir_for_target,
    optimize_kernel,
    scalarize_vector_loads,
    verify_kernel,
)
from generative_compiler.mlip.array_api_trace import ArrayApiTracer
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    broadcast,
    einsum,
    input_tensor,
    multiply,
    tanh,
)
from generative_compiler.tensor.dynamic_compile import compile_dynamic_program
from generative_compiler.tensor.native_jit import _find_nvcc, compile_and_load

if TYPE_CHECKING:
    from pathlib import Path


def _sp(name: str, size: int) -> IndexSpace:
    return IndexSpace(name, "matrix", size)


def _detect_cuda_gpu_target() -> str | None:
    if _find_nvcc() is None:
        return None
    for libname in (
        "libcudart.so",
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so.11.0",
    ):
        try:
            cudart = ctypes.CDLL(libname)
            cnt = ctypes.c_int(0)
            if cudart.cudaGetDeviceCount(ctypes.byref(cnt)) != 0 or cnt.value < 1:
                return None
            break
        except OSError:
            continue
    else:
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        if out:
            cc = out.splitlines()[0].strip().replace(".", "")
            if cc.isdigit():
                return f"sm_{cc}"
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError):
        pass
    return "sm_80"


# ---------------------------------------------------------------------------
# 1. Priority 0: low_ir VectorLoadUnpack / VectorStore & CUDA vec4 NodeLocal
# ---------------------------------------------------------------------------


def test_low_ir_vec4_statements_verify_optimize_legalize_and_emit() -> None:
    """VectorLoadUnpack and VectorStore pass verification, CSE/FMA/DCE, and all targets."""
    idx4 = Var("idx4", "i64")
    base = Var("base", "i64")
    kernel = KernelFunc(
        name="vec4_fma_test",
        params=(
            ScalarParam("n4", "i64"),
            BufferParam("a", "f32", readonly=True),
            BufferParam("b", "f32", readonly=True),
            BufferParam("out", "f32", readonly=False),
        ),
        body=(
            ForLoop(
                "idx4",
                Const(0, "i64"),
                Var("n4", "i64"),
                body=(
                    Let("base", "i64", BinaryOp("*", idx4, Const(4, "i64"), "i64")),
                    VectorLoadUnpack(
                        "a", base, ("a0", "a1", "a2", "a3"), "f32", readonly_cache=True
                    ),
                    VectorLoadUnpack(
                        "b", base, ("b0", "b1", "b2", "b3"), "f32", readonly_cache=True
                    ),
                    Let(
                        "c0",
                        "f32",
                        BinaryOp(
                            "+",
                            BinaryOp("*", Var("a0", "f32"), Var("b0", "f32"), "f32"),
                            Const(1.0, "f32"),
                            "f32",
                        ),
                    ),
                    Let(
                        "c1",
                        "f32",
                        BinaryOp(
                            "+",
                            BinaryOp("*", Var("a1", "f32"), Var("b1", "f32"), "f32"),
                            Const(1.0, "f32"),
                            "f32",
                        ),
                    ),
                    Let(
                        "c2",
                        "f32",
                        BinaryOp(
                            "+",
                            BinaryOp("*", Var("a2", "f32"), Var("b2", "f32"), "f32"),
                            Const(1.0, "f32"),
                            "f32",
                        ),
                    ),
                    Let(
                        "c3",
                        "f32",
                        BinaryOp(
                            "+",
                            BinaryOp("*", Var("a3", "f32"), Var("b3", "f32"), "f32"),
                            Const(1.0, "f32"),
                            "f32",
                        ),
                    ),
                    VectorStore(
                        "out",
                        base,
                        (
                            Var("c0", "f32"),
                            Var("c1", "f32"),
                            Var("c2", "f32"),
                            Var("c3", "f32"),
                        ),
                        "f32",
                    ),
                ),
                var_dtype="i64",
                parallel="grid_stride",
            ),
        ),
    )
    stats = verify_kernel(kernel)
    assert stats.num_loads == 2
    assert stats.num_stores == 1

    opt, report = optimize_kernel(kernel)
    assert report.fmas_contracted == 4
    verify_kernel(opt)

    # Scalarization legalization cleanly expands to scalar loads/stores when max_vec_width=1.
    scal, n_scal = scalarize_vector_loads(opt, max_vec_width=1)
    assert n_scal == 3
    verify_kernel(scal)

    for tgt in ("cuda", "hip", "cpp", "metal", "wgsl"):
        art = compile_low_ir_for_target(LowIrModule(kernels=(opt,)), tgt)
        assert art.source
        if tgt in ("cuda", "hip"):
            assert "reinterpret_cast<const float4*>" in art.source
            assert "make_float4(" in art.source
            assert "fmaf(" in art.source


def test_production_nodelocal_vec4_low_ir_codegen() -> None:
    """Multi-op pure-FP32 NodeLocal (width=32) emits 128-bit float4 via low_ir."""
    n_sp = _sp("N", 8)
    w_sp = _sp("W32", 32)
    i_n = Index("n", n_sp)
    j = Index("j", w_sp)
    a = input_tensor("a", TensorSpec((i_n, j), "float32", role="input"))
    b = input_tensor("b", TensorSpec((i_n, j), "float32", role="input"))
    bias = input_tensor("bias", TensorSpec((j,), "float32", role="input"))
    y = tanh(add(multiply(a, b), broadcast(bias, (i_n, j), (1,))))

    bundle = compile_dynamic_program(
        Program({"y": y}),
        backend="cuda",
        dynamic_axes={"a": {0: "N"}, "b": {0: "N"}},
        symbol_order=("N",),
        prefix="v4_",
        target="sm_120",
    )
    assert any(
        k.startswith("v4_nodelocal_r") for k in bundle.manifest["low_ir_kernels"]
    )
    assert "reinterpret_cast<const float4*>" in bundle.cuda_source
    assert "make_float4(" in bundle.cuda_source
    assert "fmaf(" in bundle.cuda_source


# ---------------------------------------------------------------------------
# 2. Priority 1A: TileCrossGemm Escaping Phi, Backward Dual-Save & BF16 Weights
# ---------------------------------------------------------------------------


def test_tile_cross_gemm_escaping_phi_and_mutable_bf16_weights_codegen() -> None:
    """Biased MLP with escaping Z_b = Z + b and H fuses with BF16 weights arena."""
    tr = ArrayApiTracer()
    x = tr.register_input("x", (32, 64), dtype="float32")
    w1 = tr.register_input("w1", (64, 64), dtype="float32", differentiable=True)
    b1 = tr.register_input("b1", (64,), dtype="float32", differentiable=True)
    w2 = tr.register_input("w2", (64, 64), dtype="float32", differentiable=True)
    z = tr.matmul(x, w1)
    zb = tr.add(z, b1)
    h = tr.multiply(zb, tr.tanh(zb))
    y = tr.matmul(h, w2)
    # Both Z_b (escaping Phi intermediate) and H (Phi output) have external consumers!
    prog = Program({"y": y.node, "zb": zb.node, "h": h.node})

    for prec, expected_tok in (
        ("bf16", "tile_gemm2_r0<"),
        ("fp32", "tile_gemm2_simt_r0<"),
    ):
        bundle = compile_dynamic_program(
            prog,
            backend="cuda",
            dynamic_axes={"x": {0: "E"}},
            symbol_order=("E",),
            target="sm_120",
            gemm_precision=prec,
        )
        assert expected_tok in bundle.cuda_source
        assert "cublasGemmEx(" not in bundle.cuda_source
        assert "cublasSgemm(" not in bundle.cuda_source
        if prec == "bf16":
            assert "fp16_weights_arena" in bundle.cuda_source


def test_tile_cross_gemm_backward_dual_save_with_dyn_ext_in_codegen() -> None:
    """Backward 2-layer MLP (`dH = dY@W2^T -> dZ = dH*phi'(Z) -> dX = dZ@W1^T`) fuses."""
    tr = ArrayApiTracer()
    dy = tr.register_input("dy", (32, 64), dtype="float32")
    z_saved = tr.register_input("z_saved", (32, 64), dtype="float32")
    w2 = tr.register_input("w2", (64, 64), dtype="float32")
    w1 = tr.register_input("w1", (64, 64), dtype="float32")
    dh = tr.matmul(dy, w2)
    tz = tr.tanh(z_saved)
    dz = tr.multiply(dh, tr.add(1.0, tr.multiply(-1.0, tr.multiply(tz, tz))))
    dx = tr.matmul(dz, w1)
    # External consumers of BOTH dH (g1) and dZ (h) with dynamic external input z_saved!
    prog = Program({"dx": dx.node, "dh": dh.node, "dz": dz.node})

    for prec, expected_tok in (
        ("bf16", "tile_gemm2_r0<"),
        ("fp32", "tile_gemm2_simt_r0<"),
    ):
        bundle = compile_dynamic_program(
            prog,
            backend="cuda",
            dynamic_axes={"dy": {0: "E"}, "z_saved": {0: "E"}},
            symbol_order=("E",),
            target="sm_120",
            gemm_precision=prec,
        )
        assert expected_tok in bundle.cuda_source
        assert "cublasGemmEx(" not in bundle.cuda_source
        assert "cublasSgemm(" not in bundle.cuda_source


# ---------------------------------------------------------------------------
# 3. Priority 1B: dynk_prologue (Mutable Static, 128x128 Tiled, Dual-Sum, H-Remat)
# ---------------------------------------------------------------------------


def test_dynk_prologue_mutable_bias_and_tiled_128_codegen() -> None:
    """dynK prologue fuses trainable bias reads and tiled 64x128 (gx=2) GEMMs."""
    e_sp = _sp("e", 32)
    m_sp = _sp("m", 64)
    n_sp = _sp("n", 128)
    ie, im, in_ = Index("e", e_sp), Index("m", m_sp), Index("n", n_sp)

    a = input_tensor("a", TensorSpec((ie, im), "float32", role="input"))
    b_raw = input_tensor("b_raw", TensorSpec((ie, in_), "float32", role="input"))
    bias = input_tensor("bias", TensorSpec((in_,), "float32", role="input"))
    b_act = tanh(add(b_raw, broadcast(bias, (ie, in_), (1,))))
    dw = einsum("em,en->mn", a, b_act)

    for prec in ("bf16", "fp32"):
        bundle = compile_dynamic_program(
            Program({"dw": dw}),
            backend="cuda",
            dynamic_axes={"a": {0: "E"}, "b_raw": {0: "E"}},
            symbol_order=("E",),
            target="sm_120",
            gemm_precision=prec,
        )
        assert "dynk_gemm_tn_pro_" in bundle.cuda_source
        assert "dim3 grid_dk(2u, 1u," in bundle.cuda_source


def test_dynk_dual_sum_prologue_and_tile_h_consumer_remat_codegen() -> None:
    """Dual-Sum dynK fuses operand prologues AND consumer-remats H=phi(Z_saved)."""
    tr = ArrayApiTracer()
    x = tr.register_input("x", (32, 64), dtype="float32")
    x2 = tr.register_input("x2", (32, 64), dtype="float32")
    dy0 = tr.register_input("dy0", (32, 64), dtype="float32")
    dy1 = tr.register_input("dy1", (32, 64), dtype="float32")
    w1 = tr.register_input("w1", (64, 64), dtype="float32", differentiable=True)
    b1 = tr.register_input("b1", (64,), dtype="float32", differentiable=True)
    w2 = tr.register_input("w2", (64, 64), dtype="float32", differentiable=True)

    # TileCrossGemm: Z = X @ W1; Z_b = Z + b1 (saved); H = tanh(Z_b); Y = H @ W2
    z = tr.matmul(x, w1)
    zb = tr.add(z, b1)
    h = tr.tanh(zb)
    y = tr.matmul(h, w2)
    # Dual-Sum weight gradient with distinct A0=H (consumer-remat from Z_b!) and
    # A1=tanh(x2) (NodeLocal prologue!) as direct TN dynamic-K contractions.
    h2 = tr.tanh(x2)
    dw2_0 = einsum("em,en->mn", h.node, dy0.node)
    dw2_1 = einsum("em,en->mn", h2.node, dy1.node)
    dw2 = add(dw2_0, dw2_1)
    # Z_b escapes as an output so H = tanh(Z_b) can be consumer-rematerialized in sum2!
    prog = Program({"y": y.node, "zb": zb.node, "dw2": dw2})

    for prec in ("bf16", "fp32"):
        bundle = compile_dynamic_program(
            prog,
            backend="cuda",
            dynamic_axes={
                "x": {0: "E"},
                "x2": {0: "E"},
                "dy0": {0: "E"},
                "dy1": {0: "E"},
            },
            symbol_order=("E",),
            target="sm_120",
            gemm_precision=prec,
        )
        assert "dynk_gemm_tn_sum2_pro_" in bundle.cuda_source
        assert "cublasGemmEx(" not in bundle.cuda_source
        assert "cublasSgemm(" not in bundle.cuda_source


# ---------------------------------------------------------------------------
# 4. Priority 2: N-Axis TileCrossGemm Fusion in Multi-Symbol Graphs
# ---------------------------------------------------------------------------


def test_multi_symbol_index_target_n_axis_tile_cross_gemm_codegen() -> None:
    """Atom-axis (`N`, index target) 2-layer MLP fuses in FP32 SIMT & compact BF16."""
    for prec, hidden, expected_tok in (
        ("bf16", 64, "tile_gemm2_r0<"),
        ("fp32", 128, "tile_gemm2_simt_r0<"),
    ):
        tr = ArrayApiTracer()
        e_feat = tr.register_input("e_feat", (32, hidden), dtype="float32")
        dst = tr.register_input("dst", (32,), dtype="int64")
        w1 = tr.register_input("w1", (hidden, hidden), dtype="float32")
        w2 = tr.register_input("w2", (hidden, 64), dtype="float32")
        # Scatter edge features into N-axis atom representation, then apply 2-layer MLP on N.
        n_in = tr.scatter_add(
            tr.zeros((16, hidden), dtype="float32"), dst, e_feat, axis=0
        )
        z = tr.matmul(n_in, w1)
        h = tr.multiply(z, tr.tanh(z))
        y = tr.matmul(h, w2)
        prog = Program({"y": y.node})
        bundle = compile_dynamic_program(
            prog,
            backend="cuda",
            dynamic_axes={"e_feat": {0: "E"}, "dst": {0: "E"}},
            symbol_order=("N", "E"),
            index_target_symbols={"dst": "N"},
            target="sm_120",
            gemm_precision=prec,
        )
        assert expected_tok in bundle.cuda_source
        assert "cublasGemmEx(" not in bundle.cuda_source
        assert "cublasSgemm(" not in bundle.cuda_source


# ---------------------------------------------------------------------------
# 5. Real-GPU Execution & 2nd-Order Autodiff Gradient Parity Tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("prec", ["fp32", "bf16"])
def test_gpu_tiled_128_and_sum2_h_remat_parity(tmp_path: Path, prec: str) -> None:
    """Verify exact GPU parity for tiled 64x128 prologue, escaping Phi, and sum2 H-remat."""
    target = _detect_cuda_gpu_target()
    if target is None:
        pytest.skip("No CUDA GPU or nvcc available")
    assert target is not None

    rng = np.random.default_rng(777)
    tr = ArrayApiTracer()
    x = tr.register_input("x", (32, 64), dtype="float32")
    x2 = tr.register_input("x2", (32, 64), dtype="float32")
    dy0 = tr.register_input("dy0", (32, 128), dtype="float32")
    dy1 = tr.register_input("dy1", (32, 128), dtype="float32")
    w1 = tr.register_input("w1", (64, 64), dtype="float32", differentiable=True)
    b1 = tr.register_input("b1", (64,), dtype="float32", differentiable=True)
    w2 = tr.register_input("w2", (64, 128), dtype="float32", differentiable=True)

    z = tr.matmul(x, w1)
    zb = tr.add(z, b1)
    h = tr.tanh(zb)
    y = tr.matmul(h, w2)
    h2 = tr.tanh(x2)
    dw2 = add(
        einsum("em,en->mn", h.node, dy0.node),
        einsum("em,en->mn", h2.node, dy1.node),
    )
    prog = Program({"y": y.node, "zb": zb.node, "dw2": dw2})

    runner = compile_and_load(
        prog,
        backend="cuda",
        target=target,
        dynamic_axes={
            "x": {0: "E"},
            "x2": {0: "E"},
            "dy0": {0: "E"},
            "dy1": {0: "E"},
        },
        symbol_order=("E",),
        gemm_precision=prec,
        cache_dir=str(tmp_path / f"gpu_sum2_h_remat_{prec}"),
    )
    w1_v = (rng.standard_normal((64, 64)) * 0.15).astype(np.float32)
    b1_v = (rng.standard_normal((64,)) * 0.1).astype(np.float32)
    w2_v = (rng.standard_normal((64, 128)) * 0.15).astype(np.float32)

    for e_rt in (17, 257):
        x_v = (rng.standard_normal((e_rt, 64)) * 0.4).astype(np.float32)
        x2_v = (rng.standard_normal((e_rt, 64)) * 0.4).astype(np.float32)
        dy0_v = (rng.standard_normal((e_rt, 128)) * 0.3).astype(np.float32)
        dy1_v = (rng.standard_normal((e_rt, 128)) * 0.3).astype(np.float32)
        got = runner.run(
            {
                "x": x_v,
                "x2": x2_v,
                "dy0": dy0_v,
                "dy1": dy1_v,
                "w1": w1_v,
                "b1": b1_v,
                "w2": w2_v,
            }
        )
        zb_ref = x_v @ w1_v + b1_v[None, :]
        h_ref = np.tanh(zb_ref)
        y_ref = h_ref @ w2_v
        dw2_ref = h_ref.T @ dy0_v + np.tanh(x2_v).T @ dy1_v

        rtol = 1e-4 if prec == "fp32" else 3e-2
        atol = 1e-4 if prec == "fp32" else 4e-2
        np.testing.assert_allclose(got["zb"], zb_ref, rtol=rtol, atol=atol)
        np.testing.assert_allclose(got["y"], y_ref, rtol=rtol, atol=atol)
        np.testing.assert_allclose(got["dw2"], dw2_ref, rtol=rtol, atol=atol)


@pytest.mark.gpu
@pytest.mark.parametrize("prec", ["fp32", "bf16"])
def test_gpu_2nd_order_autodiff_mlp_gradient_parity(tmp_path: Path, prec: str) -> None:
    """Verify 2nd-order autodiff loss+parameter gradient parity on GPU (FP32 & BF16)."""
    target = _detect_cuda_gpu_target()
    if target is None:
        pytest.skip("No CUDA GPU or nvcc available")
    assert target is not None

    rng = np.random.default_rng(1234)
    tr = ArrayApiTracer()
    x = tr.register_input("x", (16, 32), dtype="float32", differentiable=True)
    w1 = tr.register_input("w1", (32, 64), dtype="float32", differentiable=True)
    b1 = tr.register_input("b1", (64,), dtype="float32", differentiable=True)
    w2 = tr.register_input("w2", (64, 32), dtype="float32", differentiable=True)
    w3 = tr.register_input("w3", (32, 1), dtype="float32", differentiable=True)

    # 2-layer biased MLP -> scalar energy E(x).
    z1 = tr.add(tr.matmul(x, w1), b1)
    h1 = tr.multiply(z1, tr.tanh(z1))
    z2 = tr.matmul(h1, w2)
    h2 = tr.tanh(z2)
    e_tot = tr.sum(tr.matmul(h2, w3))

    # First-order autodiff: force-like F = dE/dx (bind cotangent seed = 1.0).
    from generative_compiler.tensor import constant, reduce_sum

    p_fwd = Program({"e": e_tot.node})
    vjp1 = transpose_program(p_fwd, ("e",), inputs=("x",))
    seed1_name = next(iter(vjp1.input_map))
    seed1_nd = next(
        nd
        for nd in vjp1.program.nodes
        if nd.op == "input" and nd.attrs["name"] == seed1_name
    )
    one_c = constant((1,), TensorSpec((), dtype="float32", role="constant"))
    vjp1_seeded = substitute_program(vjp1.program, {seed1_nd: one_c})
    fx_name = next(gen for gen, orig in vjp1.output_map.items() if orig == "x")
    f_node = vjp1_seeded.outputs[fx_name]
    vjp1_inputs = {nd.attrs["name"]: nd for nd in vjp1_seeded.nodes if nd.op == "input"}
    e_rebuilt = substitute_program(
        p_fwd,
        {
            nd: vjp1_inputs[nd.attrs["name"]]
            for nd in p_fwd.nodes
            if nd.op == "input" and nd.attrs["name"] in vjp1_inputs
        },
        share_nodes=vjp1_seeded.nodes,
    ).outputs["e"]

    # Second-order loss: L = E^2 + 0.5 * sum(F^2), differentiate wrt (w1, b1, w2, w3).
    half_c = constant(("1/2",), TensorSpec((), dtype="float32", role="constant"))
    loss_node = add(
        multiply(e_rebuilt, e_rebuilt),
        multiply(reduce_sum(multiply(f_node, f_node), (0, 1)), half_c),
    )
    p_loss = Program({"loss": loss_node})
    vjp2 = transpose_program(p_loss, ("loss",), inputs=("w1", "b1", "w2", "w3"))
    seed2_name = next(iter(vjp2.input_map))
    seed2_nd = next(
        nd
        for nd in vjp2.program.nodes
        if nd.op == "input" and nd.attrs["name"] == seed2_name
    )
    vjp2_seeded = substitute_program(vjp2.program, {seed2_nd: one_c})
    vjp2_inputs = {nd.attrs["name"]: nd for nd in vjp2_seeded.nodes if nd.op == "input"}
    loss_rebuilt = substitute_program(
        p_loss,
        {
            nd: vjp2_inputs[nd.attrs["name"]]
            for nd in p_loss.nodes
            if nd.op == "input" and nd.attrs["name"] in vjp2_inputs
        },
        share_nodes=vjp2_seeded.nodes,
    ).outputs["loss"]
    out_by_in = {orig: gen for gen, orig in vjp2.output_map.items()}
    grad_outs = {"loss": loss_rebuilt}
    for pname in ("w1", "b1", "w2", "w3"):
        grad_outs[f"dloss_d{pname}"] = vjp2_seeded.outputs[out_by_in[pname]]
    p_grad = Program(grad_outs)

    runner = compile_and_load(
        p_grad,
        backend="cuda",
        target=target,
        dynamic_axes={"x": {0: "E"}},
        symbol_order=("E",),
        gemm_precision=prec,
        cache_dir=str(tmp_path / f"gpu_2nd_order_{prec}"),
    )
    x_v = (rng.standard_normal((43, 32)) * 0.25).astype(np.float32)
    w1_v = (rng.standard_normal((32, 64)) * 0.12).astype(np.float32)
    b1_v = (rng.standard_normal((64,)) * 0.08).astype(np.float32)
    w2_v = (rng.standard_normal((64, 32)) * 0.12).astype(np.float32)
    w3_v = (rng.standard_normal((32, 1)) * 0.12).astype(np.float32)

    got = runner.run({"x": x_v, "w1": w1_v, "b1": b1_v, "w2": w2_v, "w3": w3_v})

    # Analytical NumPy FP64 reference for E, F = dE/dx, and finite-diff check on L!
    def _eval_loss_fp64(
        x64: np.ndarray,
        w1_64: np.ndarray,
        b1_64: np.ndarray,
        w2_64: np.ndarray,
        w3_64: np.ndarray,
    ) -> float:
        z1_ = x64 @ w1_64 + b1_64[None, :]
        t1 = np.tanh(z1_)
        h1_ = z1_ * t1
        z2_ = h1_ @ w2_64
        t2 = np.tanh(z2_)
        e_ = float(np.sum(t2 @ w3_64))
        dh2 = np.broadcast_to(w3_64.T, t2.shape)
        dz2 = dh2 * (1.0 - t2 * t2)
        dh1 = dz2 @ w2_64.T
        dz1 = dh1 * (t1 + z1_ * (1.0 - t1 * t1))
        dx_ = dz1 @ w1_64.T
        return e_ * e_ + 0.5 * float(np.sum(dx_ * dx_))

    x64, w1_64, b1_64, w2_64, w3_64 = (
        x_v.astype(np.float64),
        w1_v.astype(np.float64),
        b1_v.astype(np.float64),
        w2_v.astype(np.float64),
        w3_v.astype(np.float64),
    )
    loss_ref = _eval_loss_fp64(x64, w1_64, b1_64, w2_64, w3_64)
    loss_got = float(np.asarray(got["loss"]).item())
    loss_rel = abs(loss_got - loss_ref) / max(1.0, abs(loss_ref))
    assert loss_rel < (1e-4 if prec == "fp32" else 3e-2), (loss_got, loss_ref)

    # Check directional derivative against central finite difference for every trainable param!
    eps = 1e-5
    for pname, arr, gkey in (
        ("w1", w1_64, "dloss_dw1"),
        ("b1", b1_64, "dloss_db1"),
        ("w2", w2_64, "dloss_dw2"),
        ("w3", w3_64, "dloss_dw3"),
    ):
        d = rng.standard_normal(arr.shape)
        d /= np.linalg.norm(d)
        args_p = [x64, w1_64.copy(), b1_64.copy(), w2_64.copy(), w3_64.copy()]
        args_m = [x64, w1_64.copy(), b1_64.copy(), w2_64.copy(), w3_64.copy()]
        idx_p = {"w1": 1, "b1": 2, "w2": 3, "w3": 4}[pname]
        args_p[idx_p] += eps * d
        args_m[idx_p] -= eps * d
        fd_dir = (_eval_loss_fp64(*args_p) - _eval_loss_fp64(*args_m)) / (2.0 * eps)
        got_dir = float(np.sum(np.asarray(got[gkey], dtype=np.float64) * d))
        rel = abs(got_dir - fd_dir) / max(1e-5, abs(fd_dir))
        assert rel < (1e-4 if prec == "fp32" else 5e-2), (pname, got_dir, fd_dir, rel)
