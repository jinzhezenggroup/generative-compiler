"""Tests for Tier 1 native accelerators: tiered LAPACK/cuSOLVER linalg, native O(N log N) FFT, and GEMM conv."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    cholesky,
    compile_and_load,
    compile_native_fft,
    conv_nd,
    conv_nd_transpose,
    eigh_values,
    eigh_vectors,
    input_tensor,
    solve,
    triangular_solve,
)
from generative_compiler.tensor.conv_codegen import (
    conv_nd_numpy,
    conv_nd_transpose_numpy,
)
from generative_compiler.tensor.native_jit import _resolve_nvcc_arch_flags

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal


def test_tier1_cpu_large_n_linalg_lapack_and_openmp(tmp_path: Path) -> None:
    """Verify N > 32 batched linalg dispatches through LAPACK/OpenMP with exact parity."""
    rng = np.random.default_rng(123)
    b = Index("b", IndexSpace("B", "batch", 2))
    n1 = Index("n1", IndexSpace("N", "matrix", 40))
    n2 = Index("n2", IndexSpace("N", "matrix", 40))
    k = Index("k", IndexSpace("K", "matrix", 4))
    a = input_tensor("a", TensorSpec((b, n1, n2), "float64", role="input"))
    rhs = input_tensor("rhs", TensorSpec((b, n1, k), "float64", role="input"))
    L = cholesky(a)
    prog = Program(
        {
            "L": L,
            "tr": triangular_solve(L, rhs),
            "sol": solve(a, rhs),
            "w": eigh_values(a),
            "v": eigh_vectors(a),
        }
    )
    m = rng.normal(size=(3, 40, 40))
    a_np = np.einsum("bij,bkj->bik", m, m) + 4.0 * np.eye(40)
    rhs_np = rng.normal(size=(3, 40, 4))
    exe = compile_and_load(
        prog,
        backend="cpu",
        symbol_order=("B",),
        dynamic_axes={"a": {0: "B"}, "rhs": {0: "B"}},
        cache_dir=str(tmp_path),
    )
    try:
        out = exe.run({"a": a_np, "rhs": rhs_np})
        for idx in range(3):
            l_ref = np.linalg.cholesky(a_np[idx])
            np.testing.assert_allclose(out["L"][idx], l_ref, rtol=1e-10, atol=1e-10)
            np.testing.assert_allclose(
                out["tr"][idx],
                np.linalg.solve(l_ref, rhs_np[idx]),
                rtol=1e-10,
                atol=1e-10,
            )
            np.testing.assert_allclose(
                out["sol"][idx],
                np.linalg.solve(a_np[idx], rhs_np[idx]),
                rtol=1e-10,
                atol=1e-10,
            )
            np.testing.assert_allclose(
                out["w"][idx], np.linalg.eigvalsh(a_np[idx]), rtol=1e-10, atol=1e-10
            )
            v = out["v"][idx]
            np.testing.assert_allclose(
                v @ np.diag(out["w"][idx]) @ v.T, a_np[idx], rtol=1e-10, atol=1e-10
            )
    finally:
        exe.close()


@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
@pytest.mark.parametrize(
    "shape,axes",
    [((2, 16, 16, 8), (-3, -2, -1)), ((3, 13, 11), (1, 2)), ((4, 15, 7), (1,))],
)
def test_tier1_native_cpu_fft_radix2_and_bluestein(
    tmp_path: Path,
    norm: Literal["backward", "ortho", "forward"],
    shape: tuple[int, ...],
    axes: tuple[int, ...],
) -> None:
    """Verify native O(N log N) Cooley-Tukey & Bluestein CPU FFT across all norms and axes."""
    rng = np.random.default_rng(7)
    x = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    fwd = compile_native_fft(
        shape,
        axes,
        inverse=False,
        norm=norm,
        dtype="complex128",
        backend="cpu",
        cache_dir=str(tmp_path),
    )
    bwd = compile_native_fft(
        shape,
        axes,
        inverse=True,
        norm=norm,
        dtype="complex128",
        backend="cpu",
        cache_dir=str(tmp_path),
    )
    try:
        y = fwd.run(x)
        np.testing.assert_allclose(
            y, np.fft.fftn(x, axes=axes, norm=norm), rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(bwd.run(y), x, rtol=1e-11, atol=1e-11)
    finally:
        fwd.close()
        bwd.close()


def test_tier1_cpu_openmp_conv_and_cuda_codegen_flags(tmp_path: Path) -> None:
    """Verify OpenMP CPU conv parity and CUDA codegen manifest flags for large linalg / GEMM conv."""
    from generative_compiler.tensor.dynamic_compile import compile_dynamic_program

    rng = np.random.default_rng(55)
    b = Index("b", IndexSpace("B", "batch", 2))
    ci = Index("ci", IndexSpace("Ci", "matrix", 8))
    co = Index("co", IndexSpace("Co", "matrix", 12))
    h = Index("h", IndexSpace("H", "matrix", 8))
    w_ax = Index("w", IndexSpace("W", "matrix", 8))
    kh = Index("kh", IndexSpace("KH", "matrix", 3))
    kw = Index("kw", IndexSpace("KW", "matrix", 3))
    x = input_tensor("x", TensorSpec((b, ci, h, w_ax), "float32", role="input"))
    w = input_tensor("w", TensorSpec((co, ci, kh, kw), "float32", role="input"))
    y = conv_nd(x, w, strides=(1, 1), padding=((1, 1), (1, 1)))
    xt = conv_nd_transpose(
        y, w, strides=(1, 1), padding=((1, 1), (1, 1)), output_spatial=(8, 8)
    )
    prog = Program({"y": y, "xt": xt})

    exe = compile_and_load(prog, backend="cpu", cache_dir=str(tmp_path))
    try:
        x_np = rng.normal(size=(2, 8, 8, 8)).astype(np.float32)
        w_np = rng.normal(size=(12, 8, 3, 3)).astype(np.float32)
        out = exe.run({"x": x_np, "w": w_np})
        y_ref = conv_nd_numpy(
            x_np, w_np, strides=(1, 1), padding=((1, 1), (1, 1)), dilations=(1, 1)
        )
        xt_ref = conv_nd_transpose_numpy(
            y_ref,
            w_np,
            strides=(1, 1),
            padding=((1, 1), (1, 1)),
            dilations=(1, 1),
            output_spatial=(8, 8),
        )
        np.testing.assert_allclose(out["y"], y_ref, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(out["xt"], xt_ref, rtol=1e-4, atol=1e-4)
    finally:
        exe.close()

    # Check CUDA codegen flags without needing a GPU device
    cuda_b = compile_dynamic_program(prog, backend="cuda", target="sm_120")
    assert cuda_b.manifest["uses_conv_gemm"] is True
    assert "gc_cuda_conv_nd_gemm" in cuda_b.cuda_source

    n1 = Index("n1", IndexSpace("N", "matrix", 48))
    n2 = Index("n2", IndexSpace("N", "matrix", 48))
    a_lg = input_tensor("a", TensorSpec((n1, n2), "float64", role="input"))
    cuda_cs = compile_dynamic_program(
        Program({"w": eigh_values(a_lg)}), backend="cuda", target="sm_120"
    )
    assert cuda_cs.manifest["uses_cusolver"] is True
    assert "#include <cusolverDn.h>" in cuda_cs.cuda_source
    assert isinstance(_resolve_nvcc_arch_flags("nonexistent_nvcc", "sm_120"), list)
