"""CPU codegen and real-GPU parity tests for production CUDA dynamic low_ir migration.

Verifies that real production calls to ``compile_dynamic_program(..., backend="cuda")``,
``emit_cuda_resident_dynamic_source``, and ``compile_and_load(..., backend="cuda")``
automatically emit verified, optimized ``generative_compiler.low_ir`` kernels for:

1. Auto-CSR utility kernels (``auto_csr_zero_init``, ``auto_csr_mark``,
   ``auto_csr_apply_pfx``, ``auto_csr_zero_if_invalid_f32/_f64``);
2. Batched static-arena zeroing (``zero_static_batch``);
3. Pure uniform elementwise NodeLocal fused DAG kernels (FP32 and FP64);
4. Standalone generic pointwise kernels (unary/binary math, cast, where, safe div);
5. Standalone contiguous inner-axis (``sum``/``max``/``min``) and dynamic
   outer-prefix (``sum``) reduction kernels.
"""

from __future__ import annotations

import ctypes
import subprocess
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.backends.cuda._cuda_dynamic.low_ir_emitters import (
    emit_auto_csr_apply_pfx_via_low_ir,
    emit_auto_csr_mark_via_low_ir,
    emit_auto_csr_zero_if_invalid_via_low_ir,
    emit_auto_csr_zero_init_via_low_ir,
    emit_zero_static_batch_via_low_ir,
)
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.ir import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    add,
    broadcast,
    cast,
    compare,
    cos,
    divide,
    erf,
    erfc,
    exp,
    expm1,
    input_tensor,
    log1p,
    multiply,
    power,
    reduce_sum,
    sin,
    sqrt,
    tanh,
    where,
)
from generative_compiler.mlip.array_api_trace import ArrayApiTracer
from generative_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    emit_cuda_resident_dynamic_source,
)
from generative_compiler.tensor.dynamic_compile import compile_dynamic_program
from generative_compiler.tensor.native_jit import _find_nvcc, compile_and_load

if TYPE_CHECKING:
    from pathlib import Path

TARGET_SM120 = cuda_target_info("sm_120")
SCHED = TensorSchedule(views=True, fuse=True, direct_gemm=True)


def _generic_idx(name: str, size: int) -> Index:
    return Index(name, IndexSpace(f"_array_extent_{size}", "matrix", size))


def _cuda_device_count() -> int:
    """Return active CUDA device count via ``libcudart``, or ``0`` if unavailable."""
    for libname in (
        "libcudart.so",
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so.11.0",
    ):
        try:
            cudart = ctypes.CDLL(libname)
            cnt = ctypes.c_int(0)
            rc = cudart.cudaGetDeviceCount(ctypes.byref(cnt))
            if rc == 0 and cnt.value > 0:
                return int(cnt.value)
            return 0
        except OSError:
            continue
    return 0


def _detect_cuda_gpu_target() -> str | None:
    """Return active GPU arch (e.g. ``sm_120``) only when nvcc and a CUDA GPU exist."""
    if _find_nvcc() is None:
        return None
    if _cuda_device_count() < 1:
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=compute_cap",
                "--format=csv,noheader",
            ],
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
# CPU Codegen, Verification, Optimization & Manifest Audit Tests
# ---------------------------------------------------------------------------


def test_direct_low_ir_utility_emitters() -> None:
    """Direct low_ir utility emitters produce verified CUDA kernels with exact ABI."""
    z_src, z_name = emit_auto_csr_zero_init_via_low_ir("t_")
    assert z_name == "t_auto_csr_zero_init"
    assert "__launch_bounds__(256, 1) void t_auto_csr_zero_init(" in z_src
    assert "int32_t* __restrict__ row_ptr" in z_src
    assert "int32_t* __restrict__ d_valid" in z_src

    m_src, m_name = emit_auto_csr_mark_via_low_ir("t_")
    assert m_name == "t_auto_csr_mark"
    assert "__launch_bounds__(256, 1) void t_auto_csr_mark(" in m_src
    assert "const int64_t* __restrict__ dst_idx" in m_src
    assert "__ldg(&dst_idx[" in m_src

    p_src, p_name = emit_auto_csr_apply_pfx_via_low_ir("t_")
    assert p_name == "t_auto_csr_apply_pfx"
    assert "__launch_bounds__(256, 1) void t_auto_csr_apply_pfx(" in p_src
    assert "#pragma unroll" in p_src

    zf32_src, zf32_name = emit_auto_csr_zero_if_invalid_via_low_ir("t_", "float32")
    assert zf32_name == "t_auto_csr_zero_if_invalid_f32"
    assert "float* __restrict__ dst" in zf32_src
    assert "gridDim.x" in zf32_src

    zf64_src, zf64_name = emit_auto_csr_zero_if_invalid_via_low_ir("t_", "float64")
    assert zf64_name == "t_auto_csr_zero_if_invalid_f64"
    assert "double* __restrict__ dst" in zf64_src

    zb = emit_zero_static_batch_via_low_ir("t_", [(16, 64), (128, 32)])
    assert zb is not None
    zb_src, zb_name = zb
    assert zb_name == "t_zero_static_batch"
    assert "uint32_t* __restrict__ static_arena_u32" in zb_src
    # Unaligned range cleanly falls back to None.
    assert emit_zero_static_batch_via_low_ir("t_", [(16, 64), (128, 3)]) is None


def test_production_auto_csr_utilities_in_manifest() -> None:
    """Production dynamic scatter-add bundles emit auto-CSR utilities via low_ir."""
    tr = ArrayApiTracer()
    vals = tr.register_input("vals", (16, 32), dtype="float32")
    dst_idx = tr.register_input("dst_idx", (16,), dtype="int64")
    out = tr.scatter_add(tr.zeros((8, 32), dtype="float32"), dst_idx, vals, axis=0)
    prog = Program({"out": out.node})

    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={"vals": {0: "E"}, "dst_idx": {0: "E"}},
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
        prefix="ac_",
        target="sm_120",
    )
    low_ir_k = bundle.manifest["low_ir_kernels"]
    assert bundle.manifest["low_ir_kernel_count"] == len(low_ir_k)
    expected = {
        "ac_auto_csr_zero_init",
        "ac_auto_csr_mark",
        "ac_auto_csr_apply_pfx",
        "ac_auto_csr_zero_if_invalid_f32",
        "ac_auto_csr_zero_if_invalid_f64",
    }
    assert expected.issubset(set(low_ir_k))
    for kname in expected:
        assert f"void {kname}(" in bundle.cuda_source


def test_production_nodelocal_ew_low_ir_fma_cse_and_zero_smem() -> None:
    """Pure uniform elementwise NodeLocal regions (FP32 & FP64) emit via low_ir with FMA."""
    n_sp = IndexSpace("N", "matrix", 8)
    w32_sp = IndexSpace("W32", "matrix", 32)
    w13_sp = IndexSpace("W13", "matrix", 13)
    i_n = Index("n", n_sp)
    j32 = Index("j32", w32_sp)
    j13 = Index("j13", w13_sp)

    a32 = input_tensor("a32", TensorSpec((i_n, j32), "float32", role="input"))
    b32 = input_tensor("b32", TensorSpec((i_n, j32), "float32", role="input"))
    c32 = input_tensor("c32", TensorSpec((j32,), "float32", role="input"))
    # Multi-op FP32 chain with FMA-contractible `a*b + c` and broadcast bias.
    c32_bc = broadcast(c32, (i_n, j32), (1,))
    fused_f32 = tanh(add(multiply(a32, b32), c32_bc))

    a64 = input_tensor("a64", TensorSpec((i_n, j13), "float64", role="input"))
    b64 = input_tensor("b64", TensorSpec((i_n, j13), "float64", role="input"))
    # Multi-op FP64 chain on odd width 13 with FMA-contractible `sin(a)*b + cos(a)`.
    fused_f64 = add(multiply(sin(a64), b64), cos(a64))

    prog = Program({"y32": fused_f32, "y64": fused_f64})
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={
            "a32": {0: "N"},
            "b32": {0: "N"},
            "a64": {0: "N"},
            "b64": {0: "N"},
        },
        symbol_order=("N",),
        prefix="nl_",
        target="sm_120",
    )
    low_ir_k = bundle.manifest["low_ir_kernels"]
    assert bundle.manifest["low_ir_kernel_count"] == len(low_ir_k)
    nl_kernels = [k for k in low_ir_k if k.startswith("nl_nodelocal_r")]
    assert len(nl_kernels) >= 1, low_ir_k
    assert any(k.endswith("_gen") or k.startswith("nl_nodelocal_r") for k in low_ir_k)
    assert len(low_ir_k) >= 2, low_ir_k
    # Confirm FMA contraction from optimize_kernel (fmaf for FP32, fma for FP64).
    assert "fmaf(" in bundle.cuda_source
    assert "fma(" in bundle.cuda_source
    # Confirm zero shared memory & zero __syncthreads in the emitted NodeLocal kernels.
    for kn in nl_kernels:
        start = bundle.cuda_source.index(f"void {kn}(")
        end = bundle.cuda_source.index("\n}\n", start)
        kbody = bundle.cuda_source[start:end]
        assert "__shared__" not in kbody
        assert "__syncthreads" not in kbody


def test_production_standalone_pointwise_and_reductions_in_manifest() -> None:
    """Standalone pointwise, inner-axis sum/max/min, and outer-prefix sum emit via low_ir."""
    i_n = _generic_idx("n", 8)
    j12 = _generic_idx("j12", 12)
    j64 = _generic_idx("j64", 64)
    j512 = _generic_idx("j512", 512)
    j32 = _generic_idx("j32", 32)

    x12 = input_tensor("x12", TensorSpec((i_n, j12), "float32", role="input"))
    x64 = input_tensor("x64", TensorSpec((i_n, j64), "float32", role="input"))
    x512 = input_tensor("x512", TensorSpec((i_n, j512), "float32", role="input"))
    x32 = input_tensor("x32", TensorSpec((i_n, j32), "float32", role="input"))
    x_f64 = input_tensor("x_f64", TensorSpec((i_n, j12), "float64", role="input"))

    pw_cast = cast(x_f64, "float32")
    pw_where = where(compare("greater", x12, pw_cast), exp(x12), erfc(x12))
    r_sum12 = reduce_sum(x12, (1,))
    r_sum64 = reduce_sum(x64, (1,))
    r_sum512 = reduce_sum(x512, (1,))
    r_outer = reduce_sum(x32, (0,))

    prog = Program(
        {
            "pw": pw_where,
            "r_sum12": r_sum12,
            "r_sum64": r_sum64,
            "r_sum512": r_sum512,
            "r_outer": r_outer,
        }
    )
    plan = plan_cuda(prog, TARGET_SM120, schedule=SCHED)
    src, manifest = emit_cuda_resident_dynamic_source(
        plan,
        dynamic_axes={
            "x12": {0: "N"},
            "x64": {0: "N"},
            "x512": {0: "N"},
            "x32": {0: "N"},
            "x_f64": {0: "N"},
        },
        symbol_order=("N",),
        prefix="pr_",
        enable_node_local_fusion=False,
    )
    low_ir_k = manifest["low_ir_kernels"]
    assert manifest["low_ir_kernel_count"] == len(low_ir_k)
    assert any(k.endswith("_gen") for k in low_ir_k), low_ir_k
    assert any(k.endswith("_row_red") for k in low_ir_k), low_ir_k
    assert sum(1 for k in low_ir_k if k.endswith("_coop_red")) >= 3, low_ir_k
    # Warp butterfly shuffle for K=64 / K=512 and shared block sync for K=512 / outer.
    assert "__shfl_down_sync(0xffffffffu" in src
    assert "__syncthreads();" in src
    assert "atomicAdd(" in src


# ---------------------------------------------------------------------------
# Real RTX 5090 GPU Execution Parity Tests (CI-safe skip guard!)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_gpu_low_ir_nodelocal_fused_ew_fp32_and_fp64_parity(tmp_path: Path) -> None:
    """Compile and execute low_ir-emitted NodeLocal fused EW kernels (FP32 & FP64) on GPU."""
    target = _detect_cuda_gpu_target()
    if target is None:
        pytest.skip("No CUDA GPU or nvcc available")

    rng = np.random.default_rng(2027)
    i_n = _generic_idx("n", 8)
    j32 = _generic_idx("j32", 32)
    j13 = _generic_idx("j13", 13)

    a32 = input_tensor("a32", TensorSpec((i_n, j32), "float32", role="input"))
    b32 = input_tensor("b32", TensorSpec((i_n, j32), "float32", role="input"))
    s32 = input_tensor("s32", TensorSpec((i_n,), "float32", role="input"))
    bias32 = input_tensor("bias32", TensorSpec((j32,), "float32", role="input"))

    s32_bc = broadcast(s32, (i_n, j32), (0,))
    bias32_bc = broadcast(bias32, (i_n, j32), (1,))
    fma32 = add(multiply(a32, b32), bias32_bc)
    # Include safe division (with exact zero entries in s32) + where + tanh + exp.
    y32 = where(
        compare("greater", fma32, b32),
        multiply(tanh(fma32), s32_bc),
        divide(exp(multiply(a32, b32)), s32_bc),
    )

    a64 = input_tensor("a64", TensorSpec((i_n, j13), "float64", role="input"))
    b64 = input_tensor("b64", TensorSpec((i_n, j13), "float64", role="input"))
    y64 = add(
        multiply(sin(a64), b64),
        add(
            cos(b64),
            multiply(erf(a64), sqrt(add(multiply(a64, a64), multiply(b64, b64)))),
        ),
    )

    prog = Program({"y32": y32, "y64": y64})
    bias32_val = (rng.standard_normal(32) * 0.25).astype(np.float32)

    # First audit manifest to ensure both NodeLocal regions emitted through low_ir.
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={
            "a32": {0: "N"},
            "b32": {0: "N"},
            "s32": {0: "N"},
            "a64": {0: "N"},
            "b64": {0: "N"},
        },
        symbol_order=("N",),
        weight_feeds={"bias32": bias32_val},
        target=target,
    )
    nl_low_ir = [k for k in bundle.manifest["low_ir_kernels"] if "nodelocal_r" in k]
    assert len(nl_low_ir) >= 1, bundle.manifest["low_ir_kernels"]
    assert len(bundle.manifest["low_ir_kernels"]) >= 2, bundle.manifest[
        "low_ir_kernels"
    ]

    runner = compile_and_load(
        prog,
        backend="cuda",
        target=target,
        dynamic_axes={
            "a32": {0: "N"},
            "b32": {0: "N"},
            "s32": {0: "N"},
            "a64": {0: "N"},
            "b64": {0: "N"},
        },
        symbol_order=("N",),
        weight_feeds={"bias32": bias32_val},
        cache_dir=str(tmp_path / "low_ir_nl_gpu"),
    )

    for n_rt in (5, 37, 257):
        a32_v = (rng.standard_normal((n_rt, 32)) * 0.5).astype(np.float32)
        b32_v = (rng.standard_normal((n_rt, 32)) * 0.5).astype(np.float32)
        s32_v = (rng.standard_normal(n_rt) * 0.7).astype(np.float32)
        s32_v[0] = np.float32(0.0)  # Exercise safe division by exact zero!
        a64_v = (rng.standard_normal((n_rt, 13)) * 0.6).astype(np.float64)
        b64_v = (rng.standard_normal((n_rt, 13)) * 0.6).astype(np.float64)

        got = runner.run(
            {
                "a32": a32_v,
                "b32": b32_v,
                "s32": s32_v,
                "a64": a64_v,
                "b64": b64_v,
            }
        )
        fma_ref = a32_v * b32_v + bias32_val[None, :]
        s_col = s32_v[:, None]
        safe_div_ref = np.where(
            s_col == 0.0,
            np.float32(0.0),
            np.exp(a32_v * b32_v) / np.where(s_col == 0.0, np.float32(1.0), s_col),
        )
        y32_ref = np.where(fma_ref > b32_v, np.tanh(fma_ref) * s_col, safe_div_ref)
        # Match erf via math.erf vectorization for zero SciPy dependency.
        erf_a64 = np.vectorize(lambda v: float(__import__("math").erf(v)))(a64_v)
        y64_ref = (
            np.sin(a64_v) * b64_v
            + np.cos(b64_v)
            + erf_a64 * np.sqrt(a64_v * a64_v + b64_v * b64_v)
        )

        np.testing.assert_allclose(got["y32"], y32_ref, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got["y64"], y64_ref, rtol=1e-12, atol=1e-12)


@pytest.mark.gpu
def test_gpu_low_ir_standalone_pointwise_and_row_reductions_parity(
    tmp_path: Path,
) -> None:
    """Compile and execute low_ir standalone pointwise + inner/outer reduction kernels on GPU."""
    target = _detect_cuda_gpu_target()
    if target is None:
        pytest.skip("No CUDA GPU or nvcc available")

    rng = np.random.default_rng(303)
    i_n = _generic_idx("n", 8)
    j12 = _generic_idx("j12", 12)
    j64 = _generic_idx("j64", 64)
    j512 = _generic_idx("j512", 512)
    j32 = _generic_idx("j32", 32)

    x12 = input_tensor("x12", TensorSpec((i_n, j12), "float64", role="input"))
    x64 = input_tensor("x64", TensorSpec((i_n, j64), "float64", role="input"))
    x512 = input_tensor("x512", TensorSpec((i_n, j512), "float64", role="input"))
    x32 = input_tensor("x32", TensorSpec((i_n, j32), "float32", role="input"))
    x12_f32 = input_tensor("x12_f32", TensorSpec((i_n, j12), "float32", role="input"))

    pw_val = add(
        expm1(log1p(power(x12, 2))),
        cast(x12_f32, "float64"),
    )
    r_sum12 = reduce_sum(x12, (1,))
    r_sum64 = reduce_sum(x64, (1,))
    r_sum512 = reduce_sum(x512, (1,))
    r_outer32 = reduce_sum(x32, (0,))

    prog = Program(
        {
            "pw": pw_val,
            "r_sum12": r_sum12,
            "r_sum64": r_sum64,
            "r_sum512": r_sum512,
            "r_outer32": r_outer32,
        }
    )
    dyn_axes = {
        "x12": {0: "N"},
        "x64": {0: "N"},
        "x512": {0: "N"},
        "x32": {0: "N"},
        "x12_f32": {0: "N"},
    }
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=("N",),
        target=target,
    )
    low_ir_k = bundle.manifest["low_ir_kernels"]
    assert any(k.endswith("_gen") for k in low_ir_k), low_ir_k
    assert any(k.endswith("_row_red") for k in low_ir_k), low_ir_k
    assert sum(1 for k in low_ir_k if k.endswith("_coop_red")) >= 3, low_ir_k

    runner = compile_and_load(
        prog,
        backend="cuda",
        target=target,
        dynamic_axes=dyn_axes,
        symbol_order=("N",),
        cache_dir=str(tmp_path / "low_ir_red_gpu"),
    )

    for n_rt in (5, 37, 257):
        x12_v = (rng.standard_normal((n_rt, 12)) * 0.5).astype(np.float64)
        x64_v = (rng.standard_normal((n_rt, 64)) * 0.5).astype(np.float64)
        x512_v = (rng.standard_normal((n_rt, 512)) * 0.25).astype(np.float64)
        x32_v = (rng.standard_normal((n_rt, 32)) * 0.5).astype(np.float32)
        x12_f32_v = (rng.standard_normal((n_rt, 12)) * 0.5).astype(np.float32)

        got = runner.run(
            {
                "x12": x12_v,
                "x64": x64_v,
                "x512": x512_v,
                "x32": x32_v,
                "x12_f32": x12_f32_v,
            }
        )
        np.testing.assert_allclose(
            got["pw"],
            np.expm1(np.log1p(x12_v * x12_v)) + x12_f32_v.astype(np.float64),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            got["r_sum12"], x12_v.sum(axis=1), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            got["r_sum64"], x64_v.sum(axis=1), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            got["r_sum512"], x512_v.sum(axis=1), rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            got["r_outer32"], x32_v.sum(axis=0), rtol=1e-4, atol=1e-4
        )


@pytest.mark.gpu
def test_gpu_low_ir_auto_csr_scatter_add_parity(tmp_path: Path) -> None:
    """Compile and execute low_ir auto-CSR utility kernels on sorted & unsorted graphs on GPU."""
    target = _detect_cuda_gpu_target()
    if target is None:
        pytest.skip("No CUDA GPU or nvcc available")

    rng = np.random.default_rng(707)
    tr = ArrayApiTracer()
    vals_f32 = tr.register_input("vals_f32", (16, 16), dtype="float32")
    vals_f64 = tr.register_input("vals_f64", (16, 8), dtype="float64")
    dst_idx = tr.register_input("dst_idx", (16,), dtype="int64")
    out_f32 = tr.scatter_add(
        tr.zeros((8, 16), dtype="float32"), dst_idx, vals_f32, axis=0
    )
    out_f64 = tr.scatter_add(
        tr.zeros((8, 8), dtype="float64"), dst_idx, vals_f64, axis=0
    )
    prog = Program({"out_f32": out_f32.node, "out_f64": out_f64.node})
    dyn_axes = {
        "vals_f32": {0: "E"},
        "vals_f64": {0: "E"},
        "dst_idx": {0: "E"},
    }

    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
        target=target,
    )
    low_ir_k = set(bundle.manifest["low_ir_kernels"])
    assert {
        "gqc_auto_csr_zero_init",
        "gqc_auto_csr_mark",
        "gqc_auto_csr_apply_pfx",
        "gqc_auto_csr_zero_if_invalid_f32",
        "gqc_auto_csr_zero_if_invalid_f64",
    }.issubset(low_ir_k)

    runner = compile_and_load(
        prog,
        backend="cuda",
        target=target,
        dynamic_axes=dyn_axes,
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N"},
        cache_dir=str(tmp_path / "low_ir_auto_csr_gpu"),
    )

    # Test:
    # 1) Small sorted graph (single CSR scan block)
    # 2) Large sorted graph with N=1500 > 1024 (exercises multi-block auto_csr_apply_pfx!)
    # 3) Unsorted graph (exercises auto_csr_zero_if_invalid_f32 & _f64 fallback!)
    cases = [
        (37, 140, True),
        (1500, 4200, True),
        (64, 300, False),
    ]
    for n_rt, e_rt, is_sorted in cases:
        vf32 = (rng.standard_normal((e_rt, 16)) * 0.5).astype(np.float32)
        vf64 = (rng.standard_normal((e_rt, 8)) * 0.5).astype(np.float64)
        dst = rng.integers(0, n_rt, size=(e_rt,), dtype=np.int64)
        if is_sorted:
            dst.sort()
        else:
            # Guarantee strictly unsorted order so auto_csr_mark sets *d_valid = 0.
            dst[0] = n_rt - 1
            dst[1] = 0

        got = runner.run(
            {
                "vals_f32": vf32,
                "vals_f64": vf64,
                "dst_idx": dst,
            },
            sym_extents={"N": n_rt, "E": e_rt},
        )
        ref32 = np.zeros((n_rt, 16), dtype=np.float32)
        np.add.at(ref32, dst, vf32)
        ref64 = np.zeros((n_rt, 8), dtype=np.float64)
        np.add.at(ref64, dst, vf64)

        np.testing.assert_allclose(got["out_f32"], ref32, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(got["out_f64"], ref64, rtol=1e-12, atol=1e-12)
