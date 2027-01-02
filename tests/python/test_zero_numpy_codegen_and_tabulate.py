"""Tests for zero-NumPy weight packing, FFT codegen/CPU run, and self-hosted DP-compress tabulation."""

from __future__ import annotations

import math
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from generative_compiler.backends.cpu import (
    HostTensor,
    fit_certified_hermite_1d_table_selfhosted,
    fit_certified_rational_1d_selfhosted,
    fit_hermite_cubic_table_selfhosted,
    fit_hermite_quintic_table_selfhosted,
    tabulate_radial_mlp_program_selfhosted,
)
from generative_compiler.backends.fft_codegen import compile_native_fft
from generative_compiler.common.weight_packing import pack_weight_tensor_bytes
from generative_compiler.ir import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    einsum,
    exp,
    input_tensor,
    tanh,
)
from generative_compiler.mlip.optimizations import (
    fit_certified_hermite_1d_table,
    tabulate_radial_mlp_program,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"


def test_pack_weight_tensor_bytes_matches_numpy_and_validates_errors() -> None:
    """Verify pure-stdlib weight packing matches NumPy bytes across dtypes and error cases."""
    arr_f32 = np.array([[1.25, -2.5], [0.5, 4.0]], dtype=np.float32)
    raw_np = pack_weight_tensor_bytes(
        arr_f32,
        name="w_f32",
        dtype="float32",
        expected_shape=(2, 2),
        storage_dtype="float32",
        expected_nbytes=16,
    )
    assert raw_np == arr_f32.tobytes()

    # Non-contiguous transposed numpy view
    raw_t = pack_weight_tensor_bytes(
        arr_f32.T,
        name="w_t",
        dtype="float32",
        expected_shape=(2, 2),
        storage_dtype="float32",
        expected_nbytes=16,
    )
    assert raw_t == np.ascontiguousarray(arr_f32.T).tobytes()

    # HostTensor -> float16 storage matches np.float16 bit-for-bit
    ht = HostTensor.from_list([[1.25, -2.5], [0.5, 4.0]], dtype="float32")
    raw_f16 = pack_weight_tensor_bytes(
        ht,
        name="w_f16",
        dtype="float32",
        expected_shape=(2, 2),
        storage_dtype="float16",
        expected_nbytes=8,
    )
    assert raw_f16 == arr_f32.astype(np.float16).tobytes()

    # Plain nested Python list -> float64
    raw_f64 = pack_weight_tensor_bytes(
        [[1.0, 2.0]],
        name="w_list",
        dtype="float64",
        expected_shape=(1, 2),
        storage_dtype="float64",
        expected_nbytes=16,
    )
    assert raw_f64 == struct.pack("<2d", 1.0, 2.0)

    # Strict int64 validation
    raw_i64 = pack_weight_tensor_bytes(
        [1, 2, 3],
        name="idx",
        dtype="int64",
        expected_shape=(3,),
        storage_dtype="int64",
        expected_nbytes=24,
    )
    assert raw_i64 == struct.pack("<3q", 1, 2, 3)

    with pytest.raises(ValueError, match="must be an int64 array"):
        pack_weight_tensor_bytes(
            np.array([1, 2], dtype=np.int32),
            name="bad_i",
            dtype="int64",
            expected_shape=(2,),
            storage_dtype="int64",
            expected_nbytes=16,
        )

    with pytest.raises(ValueError, match="overflows float16"):
        pack_weight_tensor_bytes(
            [1e5, 1.0],
            name="big",
            dtype="float32",
            expected_shape=(2,),
            storage_dtype="float16",
            expected_nbytes=4,
        )

    with pytest.raises(ValueError, match="non-finite"):
        pack_weight_tensor_bytes(
            [float("nan"), 1.0],
            name="nan_w",
            dtype="float32",
            expected_shape=(2,),
            storage_dtype="float32",
            expected_nbytes=8,
        )


def test_selfhosted_hermite_cubic_quintic_and_rational_parity() -> None:
    """Verify exactness of cubic/quintic Hermite tables and parity with NumPy implementations."""
    # Exactness on degree-3 polynomial P(x) = x^3 - 2x^2 + 3x - 1
    xs = [0.0, 0.5, 1.0]
    y3 = [[x**3 - 2.0 * x**2 + 3.0 * x - 1.0] for x in xs]
    d3 = [[3.0 * x**2 - 4.0 * x + 3.0] for x in xs]
    c3 = fit_hermite_cubic_table_selfhosted(y3, d3, step=0.5, dtype="float64")
    assert c3.shape == (2, 1, 4)
    c3_l = c3.to_list()
    for m in range(2):
        a0, a1, a2, a3 = c3_l[m][0]
        for dt in (0.0, 0.25, 0.5, 0.75, 1.0):
            x = xs[m] + 0.5 * dt
            pred = a0 + dt * (a1 + dt * (a2 + dt * a3))
            exact = x**3 - 2.0 * x**2 + 3.0 * x - 1.0
            assert abs(pred - exact) < 1e-13

    # Exactness on degree-5 polynomial P(x) = x^5 - 3x^3 + x + 2 (DP-compress quintic Hermite)
    y5 = [[x**5 - 3.0 * x**3 + x + 2.0] for x in xs]
    d5 = [[5.0 * x**4 - 9.0 * x**2 + 1.0] for x in xs]
    s5 = [[20.0 * x**3 - 18.0 * x] for x in xs]
    c5 = fit_hermite_quintic_table_selfhosted(y5, d5, s5, step=0.5, dtype="float64")
    assert c5.shape == (2, 1, 6)
    c5_l = c5.to_list()
    for m in range(2):
        a0, a1, a2, a3, a4, a5 = c5_l[m][0]
        for dt in (0.0, 0.2, 0.5, 0.8, 1.0):
            x = xs[m] + 0.5 * dt
            pred = a0 + dt * (a1 + dt * (a2 + dt * (a3 + dt * (a4 + dt * a5))))
            exact = x**5 - 3.0 * x**3 + x + 2.0
            assert abs(pred - exact) < 1e-12

    # Parity with mlip.optimizations.fit_certified_hermite_1d_table
    sh_tbl = fit_certified_hermite_1d_table_selfhosted(
        lambda pts: [math.exp(-x) for x in pts],
        lambda pts: [-math.exp(-x) for x in pts],
        x_min=0.0,
        x_max=2.0,
        n_intervals=64,
        dtype="float64",
        max_value_tol=1e-7,
        max_deriv_tol=1e-5,
    )
    np_tbl = fit_certified_hermite_1d_table(
        lambda pts: np.exp(-pts),
        lambda pts: -np.exp(-pts),
        x_min=0.0,
        x_max=2.0,
        n_intervals=64,
        dtype="float64",
    )
    np.testing.assert_allclose(np.asarray(sh_tbl.coeffs), np_tbl.coeffs, atol=1e-14)
    assert abs(sh_tbl.max_abs_value_error - np_tbl.max_abs_value_error) < 1e-14

    # Pole-free rational fit on exp(-x)
    rat = fit_certified_rational_1d_selfhosted(
        lambda pts: [math.exp(-x) for x in pts],
        x_min=0.0,
        x_max=3.0,
        deg_p=4,
        deg_q=4,
        n_samples=128,
        dtype="float64",
        max_error_tol=1e-5,
    )
    assert len(rat.p_coeffs) == 5
    assert len(rat.q_coeffs) == 4
    assert rat.max_abs_error < 1e-5


def test_selfhosted_tabulate_radial_mlp_matches_numpy_reference() -> None:
    """Verify self-hosted radial MLP tabulation matches mlip.optimizations.tabulate_radial_mlp_program."""
    e_idx = Index("e", IndexSpace("edges", "batch", 8))
    w_idx = Index("w", IndexSpace("channels", "matrix", 3))
    r_in = input_tensor("r", TensorSpec((e_idx,), "float64", role="input"))
    wt = input_tensor("w", TensorSpec((w_idx,), "float64", role="input"))
    feat = tanh(exp(einsum("e,w->ew", r_in, wt)))
    prog = Program({"y": feat})
    w_list = [0.4, -0.6, 0.25]

    sh_res = tabulate_radial_mlp_program_selfhosted(
        prog,
        radial_input="r",
        target_output="y",
        x_min=0.0,
        x_max=2.0,
        n_intervals=32,
        weight_feeds={"w": w_list},
        max_value_tol=1e-6,
        max_deriv_tol=1e-4,
    )
    np_res = tabulate_radial_mlp_program(
        prog,
        radial_input="r",
        target_output="y",
        x_min=0.0,
        x_max=2.0,
        n_intervals=32,
        weight_feeds={"w": np.asarray(w_list, dtype=np.float64)},
    )
    np.testing.assert_allclose(np.asarray(sh_res.coeffs), np_res.coeffs, atol=1e-12)


def test_native_cpu_fft_host_tensor_matches_numpy() -> None:
    """Verify CompiledNativeFFT.run_host_tensor matches NumPy FFT exactly."""
    plan = compile_native_fft((4, 3), backend="cpu", dtype="complex128")
    x_np = np.arange(12, dtype=np.complex128).reshape(4, 3) + 1j * np.arange(
        12, dtype=np.float64
    ).reshape(4, 3)
    out_ht = plan.run_host_tensor(HostTensor.from_buffer(x_np))
    np.testing.assert_allclose(np.asarray(out_ht), np.fft.fftn(x_np), atol=1e-11)


def test_full_codegen_weight_packing_fft_and_dp_compress_zero_numpy_subprocess() -> (
    None
):
    """Run AOT codegen, weights.bin packing, native CPU FFT, and DP-compress tabulation with numpy blocked."""
    code = r"""
import math
import sys

# Strictly block numpy before importing anything from generative_compiler.
sys.modules["numpy"] = None

from generative_compiler.backends import DynamicProgram, compile_dynamic_program
from generative_compiler.backends.cpu import (
    HostTensor,
    eval_program_selfhosted,
    fit_certified_hermite_1d_table_selfhosted,
    fit_certified_rational_1d_selfhosted,
    fit_hermite_quintic_table_selfhosted,
    tabulate_radial_mlp_program_selfhosted,
)
from generative_compiler.backends.fft_codegen import (
    CPU_FFT_SOURCE_HEADER,
    CUDA_CUFFT_SOURCE,
    compile_native_fft,
)
from generative_compiler.ir import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    einsum,
    exp,
    input_tensor,
    tanh,
)

# 1. Codegen + weights.bin packing on CPU and CUDA without NumPy
e_idx = Index("e", IndexSpace("E", "batch", 8))
w_idx = Index("w", IndexSpace("W", "matrix", 3))
r_in = input_tensor("r", TensorSpec((e_idx,), "float64", role="input"))
wt = input_tensor("w", TensorSpec((w_idx,), "float64", role="input"))
feat = tanh(exp(einsum("e,w->ew", r_in, wt)))
prog = Program({"y": feat})
dp = DynamicProgram(prog, dynamic_axes={"r": {0: "E"}}, symbol_order=("E",))
w_ht = HostTensor.from_list([0.4, -0.6, 0.25], dtype="float64")

cpu_bundle = compile_dynamic_program(dp, backend="cpu", weight_feeds={"w": w_ht})
cuda_bundle = compile_dynamic_program(dp, backend="cuda", weight_feeds={"w": w_ht})
assert len(cpu_bundle.cpp_source) > 200 and len(cpu_bundle.weights_blob) >= 24
assert len(cuda_bundle.cuda_source) > 200 and len(cuda_bundle.weights_blob) >= 24

# 2. FFT codegen + native CPU FFT execution without NumPy
assert len(CPU_FFT_SOURCE_HEADER) > 100 and "scale_complex_kernel_f64" in CUDA_CUFFT_SOURCE
fft = compile_native_fft((4,), backend="cpu", dtype="complex128")
fft_res = fft.run_host_tensor(HostTensor.from_list([1 + 0j, 0j, 0j, 0j], dtype="complex128"))
assert all(abs(v - (1 + 0j)) < 1e-12 for v in fft_res.flat())

# 3. Self-hosted DP-compress radial MLP tabulation + execution of tabulated program without NumPy
tab = tabulate_radial_mlp_program_selfhosted(
    prog,
    radial_input="r",
    target_output="y",
    x_min=0.0,
    x_max=2.0,
    n_intervals=32,
    weight_feeds={"w": w_ht},
    max_value_tol=1e-5,
    max_deriv_tol=1e-3,
)
assert tab.coeffs.shape == (32, 3, 4)
r_probe = [0.1, 0.35, 0.7, 1.1, 1.4, 1.65, 1.85, 1.95]
tab_eval = eval_program_selfhosted(
    tab.program, {"r": r_probe, tab.coeffs_input_name: tab.coeffs}
)["y"].to_list()
for row_i, rv in enumerate(r_probe):
    for ch_i, wv in enumerate([0.4, -0.6, 0.25]):
        exact = math.tanh(math.exp(rv * wv))
        assert abs(tab_eval[row_i][ch_i] - exact) < 1e-5

# 4. Quintic Hermite + certified rational fit without NumPy
q_tbl = fit_hermite_quintic_table_selfhosted([[0.0], [1.0]], [[0.0], [5.0]], [[0.0], [20.0]], 1.0)
assert q_tbl.shape == (1, 1, 6)
c_tbl = fit_certified_hermite_1d_table_selfhosted(
    lambda xs: [math.sin(x) for x in xs],
    lambda xs: [math.cos(x) for x in xs],
    x_min=0.0,
    x_max=1.5,
    n_intervals=32,
    dtype="float64",
    max_value_tol=1e-6,
)
assert c_tbl.coeffs.shape == (32, 4)
rat = fit_certified_rational_1d_selfhosted(
    lambda xs: [math.exp(-x) for x in xs],
    x_min=0.0,
    x_max=2.0,
    deg_p=4,
    deg_q=4,
    n_samples=96,
    dtype="float64",
    max_error_tol=1e-5,
)
assert rat.max_abs_error < 1e-5

assert sys.modules.get("numpy") is None
"""
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{PYTHON_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(PYTHON_ROOT)
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"Zero-NumPy codegen/tabulation subprocess failed:\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
