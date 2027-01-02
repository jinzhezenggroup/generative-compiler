"""Tests for the self-hosted zero-NumPy native CPU execution runtime."""

from __future__ import annotations

import array
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from generative_compiler.backends import DynamicProgram
from generative_compiler.backends.cpu import (
    HostTensor,
    compile_selfhosted_cpu,
    compile_selfhosted_low_ir,
    eval_program_selfhosted,
)
from generative_compiler.ir import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    einsum,
    input_tensor,
)
from generative_compiler.low_ir import (
    BinaryOp,
    BufferParam,
    Const,
    ForLoop,
    KernelFunc,
    Load,
    LowIrModule,
    ScalarParam,
    Store,
    Var,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"


def _run_zero_numpy_subprocess(script: str, cache_dir: Path) -> None:
    """Execute ``script`` in a fresh Python process with ``sys.modules['numpy'] = None``."""
    preamble = textwrap.dedent(
        """\
        import sys
        sys.modules["numpy"] = None
        """
    )
    full_script = preamble + "\n" + textwrap.dedent(script)
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{PYTHON_ROOT}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(PYTHON_ROOT)
    )
    env["GENERATIVE_COMPILER_SELFHOSTED_CACHE_DIR"] = str(cache_dir)
    proc = subprocess.run(
        [sys.executable, "-c", full_script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"Zero-NumPy subprocess failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


# ---------------------------------------------------------------------------
# True Zero-NumPy Subprocess End-to-End Tests
# ---------------------------------------------------------------------------


def test_zero_numpy_subprocess_end_to_end(tmp_path: Path) -> None:
    """Prove full TensorIR + AD + dynamic shapes + dense linalg + low_ir run with ZERO NumPy."""
    cache_dir = tmp_path / "selfhosted_cache"
    _run_zero_numpy_subprocess(
        """
        import math
        import sys

        assert sys.modules.get("numpy") is None

        from generative_compiler.ad import transpose_program
        from generative_compiler.backends import DynamicProgram
        from generative_compiler.backends._linalg_lowir import (
            build_batched_cholesky_kernel,
            build_scale_complex_kernel,
        )
        from generative_compiler.backends.cpu import (
            HostTensor,
            compile_selfhosted_cpu,
            compile_selfhosted_low_ir,
            eval_program_selfhosted,
        )
        from generative_compiler.ir import (
            Index,
            IndexSpace,
            Program,
            TensorSpec,
            add,
            broadcast,
            cholesky,
            einsum,
            exp,
            input_tensor,
            multiply,
            reduce_sum,
            triangular_solve,
        )
        from generative_compiler.low_ir import LowIrModule
        from generative_compiler.opt import optimize

        # ------------------------------------------------------------------
        # 1. Static Program: y = exp(x * x) + reduce_sum(x) and einsum(A, B)
        # ------------------------------------------------------------------
        i4 = Index("i", IndexSpace("I", "batch", 4))
        j3 = Index("j", IndexSpace("J", "component", 3))
        k2 = Index("k", IndexSpace("K", "component", 2))

        x = input_tensor("x", TensorSpec((i4,), "float64", role="input"))
        a_in = input_tensor("A", TensorSpec((i4, j3), "float64", role="input"))
        b_in = input_tensor("B", TensorSpec((j3, k2), "float64", role="input"))

        s_x = reduce_sum(x, (0,))
        y_expr = add(exp(multiply(x, x)), broadcast(s_x, (i4,), ()))
        mm_expr = einsum("ij,jk->ik", a_in, b_in)
        static_prog = Program(outputs={"y": y_expr, "mm": mm_expr})

        x_vals = [0.25, -0.5, 0.75, 1.0]
        a_vals = [
            [1.0, 2.0, -1.0],
            [0.5, -1.5, 2.0],
            [3.0, 0.25, -0.75],
            [-2.0, 1.0, 0.5],
        ]
        b_vals = [
            [2.0, -1.0],
            [0.5, 3.0],
            [-1.5, 0.25],
        ]

        out1 = eval_program_selfhosted(
            static_prog,
            {
                "x": HostTensor.from_list(x_vals, dtype="float64"),
                "A": HostTensor.from_list(a_vals, dtype="float64"),
                "B": HostTensor.from_list(b_vals, dtype="float64"),
            },
        )
        sum_x = sum(x_vals)
        ref_y = [math.exp(v * v) + sum_x for v in x_vals]
        got_y = out1["y"].to_list()
        for g, r in zip(got_y, ref_y, strict=True):
            assert abs(g - r) < 1e-12, f"static y mismatch: {g} vs {r}"

        ref_mm = [
            [
                sum(a_vals[r][p] * b_vals[p][c] for p in range(3))
                for c in range(2)
            ]
            for r in range(4)
        ]
        got_mm = out1["mm"].to_list()
        for r in range(4):
            for c in range(2):
                assert abs(got_mm[r][c] - ref_mm[r][c]) < 1e-12

        assert sys.modules.get("numpy") is None

        # ------------------------------------------------------------------
        # 2. Reverse-mode AD (transpose_program): value + analytical grad
        # ------------------------------------------------------------------
        x_ad = input_tensor(
            "x",
            TensorSpec((i4,), "float64", role="input", differentiable=True),
        )
        # f(x) = sum(exp(x * x))
        loss_node = reduce_sum(exp(multiply(x_ad, x_ad)), (0,))
        fwd_prog = optimize(Program(outputs={"loss": loss_node}))
        vjp = transpose_program(fwd_prog, ("loss",))
        bwd_prog = vjp.program
        # Locate cotangent input name and gradient output name.
        cot_names = [
            nd.attrs["name"]
            for nd in bwd_prog.live_nodes
            if nd.op == "input" and nd.attrs["name"] != "x"
        ]
        assert len(cot_names) == 1
        cot_name = cot_names[0]
        grad_out_name = next(
            k for k in bwd_prog.outputs if k != "loss"
        )

        x_pt = [0.3, -0.4, 0.7, -0.9]
        with (
            compile_selfhosted_cpu(fwd_prog) as fwd_mod,
            compile_selfhosted_cpu(bwd_prog) as bwd_mod,
        ):
            fwd_res = fwd_mod.run({"x": x_pt})
            bwd_res = bwd_mod.run({"x": x_pt, cot_name: 1.0})
            got_loss = fwd_res["loss"].item()
            ref_loss = sum(math.exp(v * v) for v in x_pt)
            assert abs(got_loss - ref_loss) < 1e-12

            got_grad = bwd_res[grad_out_name].to_list()
            eps = 1e-6
            for idx in range(len(x_pt)):
                xp = list(x_pt)
                xm = list(x_pt)
                xp[idx] += eps
                xm[idx] -= eps
                fp = fwd_mod.run({"x": xp})["loss"].item()
                fm = fwd_mod.run({"x": xm})["loss"].item()
                fd = (fp - fm) / (2.0 * eps)
                exact = 2.0 * x_pt[idx] * math.exp(x_pt[idx] * x_pt[idx])
                assert abs(got_grad[idx] - fd) < 1e-6, (
                    f"AD grad[{idx}] mismatch vs FD: {got_grad[idx]} vs {fd}"
                )
                assert abs(got_grad[idx] - exact) < 1e-12

        assert sys.modules.get("numpy") is None

        # ------------------------------------------------------------------
        # 3. Dynamic-shape DynamicProgram: single .so at N=4, N=13, N=32
        # ------------------------------------------------------------------
        n_idx = Index("n", IndexSpace("N", "batch", 4))
        c_idx = Index("c", IndexSpace("C", "component", 3))
        dx = input_tensor("x", TensorSpec((n_idx, c_idx), "float64", role="input"))
        dy = exp(multiply(dx, dx))
        drow = reduce_sum(dy, (1,))
        dyn_dp = DynamicProgram(
            Program(outputs={"y": dy, "row_sum": drow}),
            dynamic_axes={"x": {0: "N"}},
            symbol_order=("N",),
        )
        with compile_selfhosted_cpu(dyn_dp) as dyn_mod:
            so_path = dyn_mod.so_path
            for n_val in (4, 13, 32):
                x_mat = [
                    [0.05 * (r - 5) + 0.1 * c for c in range(3)]
                    for r in range(n_val)
                ]
                res = dyn_mod.run({"x": HostTensor.from_list(x_mat, dtype="float64")})
                assert dyn_mod.so_path == so_path
                assert res["y"].shape == (n_val, 3)
                assert res["row_sum"].shape == (n_val,)
                assert dyn_mod.dynamic_arena_bytes > 0
                got_rows = res["row_sum"].to_list()
                for r in range(n_val):
                    ref_r = sum(math.exp(v * v) for v in x_mat[r])
                    assert abs(got_rows[r] - ref_r) < 1e-11

        assert sys.modules.get("numpy") is None

        # ------------------------------------------------------------------
        # 4. Dense linalg: cholesky + triangular_solve natively with ZERO NumPy
        # ------------------------------------------------------------------
        m3 = Index("m", IndexSpace("M", "component", 3))
        m3b = Index("n", IndexSpace("M", "component", 3))
        r2 = Index("r", IndexSpace("R", "component", 2))
        a_spd = input_tensor("A", TensorSpec((m3, m3b), "float64", role="input"))
        b_rhs = input_tensor("B", TensorSpec((m3, r2), "float64", role="input"))
        l_chol = cholesky(a_spd)
        x_sol = triangular_solve(l_chol, b_rhs, lower=True)
        linalg_prog = Program(outputs={"L": l_chol, "X": x_sol})

        # Construct SPD matrix A = M @ M^T + 2 I
        m_mat = [
            [1.2, -0.4, 0.3],
            [0.5, 1.1, -0.2],
            [-0.3, 0.6, 1.4],
        ]
        a_mat = [
            [
                sum(m_mat[r][p] * m_mat[c][p] for p in range(3))
                + (2.0 if r == c else 0.0)
                for c in range(3)
            ]
            for r in range(3)
        ]
        b_mat = [
            [1.5, -2.0],
            [0.75, 3.25],
            [-1.25, 0.5],
        ]
        lin_out = eval_program_selfhosted(
            linalg_prog,
            {
                "A": HostTensor.from_list(a_mat, dtype="float64"),
                "B": HostTensor.from_list(b_mat, dtype="float64"),
            },
        )
        l_got = lin_out["L"].to_list()
        x_got = lin_out["X"].to_list()
        # Verify upper triangle of L is zero and L @ L^T == A
        for r in range(3):
            for c in range(3):
                if c > r:
                    assert abs(l_got[r][c]) < 1e-13
                recon = sum(l_got[r][p] * l_got[c][p] for p in range(3))
                assert abs(recon - a_mat[r][c]) < 1e-11
        # Verify L @ X == B
        for r in range(3):
            for c in range(2):
                lx = sum(l_got[r][p] * x_got[p][c] for p in range(3))
                assert abs(lx - b_mat[r][c]) < 1e-11

        assert sys.modules.get("numpy") is None

        # ------------------------------------------------------------------
        # 5. Direct low_ir execution: batched Cholesky + scale_complex
        # ------------------------------------------------------------------
        low_mod = LowIrModule(
            kernels=(
                build_batched_cholesky_kernel("f64"),
                build_scale_complex_kernel("f64"),
            )
        )
        compiled_low = compile_selfhosted_low_ir(low_mod)
        assert "gc_cuda_batched_cholesky_kernel_f64" in compiled_low
        assert "scale_complex_kernel_f64" in compiled_low

        # Batched Cholesky (batch=2, n=3) with nullable d_err=None
        a_batch = HostTensor.from_list([a_mat, [[4.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.0, 0.5, 2.0]]], dtype="float64")
        l_batch = HostTensor.zeros((2, 3, 3), dtype="float64")
        compiled_low.call(
            "gc_cuda_batched_cholesky_kernel_f64",
            a_batch,
            l_batch,
            2,
            3,
            None,
        )
        l_batch_list = l_batch.to_list()
        a_batch_list = a_batch.to_list()
        for bi in range(2):
            for r in range(3):
                for c in range(3):
                    recon = sum(
                        l_batch_list[bi][r][p] * l_batch_list[bi][c][p]
                        for p in range(3)
                    )
                    assert abs(recon - a_batch_list[bi][r][c]) < 1e-11

        # Also test non-null d_err detecting non-SPD matrix
        bad_a = HostTensor.from_list([[[1.0, 2.0], [2.0, 1.0]]], dtype="float64")
        bad_l = HostTensor.zeros((1, 2, 2), dtype="float64")
        err_ht = HostTensor.zeros((1,), dtype="int32")
        compiled_low.call(
            "gc_cuda_batched_cholesky_kernel_f64",
            bad_a,
            bad_l,
            1,
            2,
            err_ht,
        )
        assert err_ht.item() == 1

        # Complex buffer in-place scaling via scale_complex_kernel_f64
        z_vals = [complex(1.0, -2.0), complex(3.5, 4.0), complex(-0.5, 0.25)]
        z_ht = HostTensor.from_list(z_vals, dtype="complex128")
        compiled_low.call("scale_complex_kernel_f64", z_ht, 2 * len(z_vals), 0.25)
        for got_z, orig_z in zip(z_ht.flat(), z_vals, strict=True):
            assert abs(got_z - orig_z * 0.25) < 1e-14

        # ------------------------------------------------------------------
        # 6. Final strict invariant: NumPy was NEVER imported
        # ------------------------------------------------------------------
        assert sys.modules.get("numpy") is None
        """,
        cache_dir=cache_dir,
    )


# ---------------------------------------------------------------------------
# In-Process HostTensor Unit Tests & Zero-Copy NumPy Interop
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dtype", "alias", "sample_vals", "np_dtype"),
    [
        ("float32", "f32", [1.5, -2.25, 0.0, 3.5], np.float32),
        ("float64", "f64", [1.5, -2.25, 0.125, 3.5], np.float64),
        ("int32", "i32", [-10, 0, 42, 1024], np.int32),
        ("int64", "i64", [-(10**12), 0, 42, 10**12], np.int64),
        ("uint8", "u8", [0, 1, 127, 255], np.uint8),
        ("bool", "bool_", [True, False, True, False], np.bool_),
        (
            "complex64",
            "c64",
            [1.0 - 2.0j, 0.5 + 0.25j, -3.0 + 0.0j, 0.0 + 4.0j],
            np.complex64,
        ),
        (
            "complex128",
            "c128",
            [1.25 - 2.5j, 0.125 + 0.75j, -3.5 + 0.0j, 0.0 + 4.25j],
            np.complex128,
        ),
    ],
)
def test_host_tensor_all_dtypes_and_zero_copy_numpy_interop(
    dtype: str,
    alias: str,
    sample_vals: list[object],
    np_dtype: type,
) -> None:
    """Verify all supported dtypes, aliases, constructors, and zero-copy NumPy round-trips."""
    ht = HostTensor.from_flat(sample_vals, (2, 2), dtype=alias)
    assert ht.dtype == dtype
    assert ht.shape == (2, 2)
    assert ht.ndim == 2
    assert ht.size == 4
    assert ht.itemsize == np.dtype(np_dtype).itemsize
    assert ht.nbytes == 4 * np.dtype(np_dtype).itemsize
    assert ht.data_ptr != 0
    assert len(ht.raw_bytes) == ht.nbytes

    # Zero-copy NumPy view via __array_interface__
    np_view = np.asarray(ht)
    assert np_view.shape == (2, 2)
    assert np_view.dtype == np.dtype(np_dtype)
    assert np_view.__array_interface__["data"][0] == ht.data_ptr
    np.testing.assert_array_equal(
        np_view, np.asarray(sample_vals, dtype=np_dtype).reshape(2, 2)
    )

    # In-place mutation through NumPy view is immediately reflected in HostTensor
    new_val = sample_vals[1]
    np_view[0, 0] = new_val
    assert ht.to_list()[0][0] == np.asarray(new_val, dtype=np_dtype).item()

    # Round-trip back via HostTensor.from_buffer(np_arr)
    ht2 = HostTensor.from_buffer(np_view)
    assert ht2.dtype == dtype
    assert ht2.shape == (2, 2)
    assert ht2.raw_bytes == ht.raw_bytes
    assert ht2.data_ptr != ht.data_ptr  # owned copy

    # Non-contiguous (transposed) NumPy array via from_buffer
    np_t = np_view.T
    ht_t = HostTensor.from_buffer(np_t)
    assert ht_t.shape == (2, 2)
    np.testing.assert_array_equal(np.asarray(ht_t), np_t)


def test_host_tensor_constructors_empty_and_scalar() -> None:
    """Verify zeros/ones/full/from_list/from_buffer for empty, scalar, and 3-D shapes."""
    # Scalar (0-D)
    s = HostTensor.from_list(3.25, dtype="float64")
    assert s.shape == ()
    assert s.ndim == 0
    assert s.size == 1
    assert s.nbytes == 8
    assert s.data_ptr != 0
    assert s.item() == 3.25
    assert s.to_list() == 3.25
    assert np.asarray(s).shape == ()
    assert float(np.asarray(s)) == 3.25

    # Empty tensors
    e1 = HostTensor.zeros((0,), dtype="float32")
    assert e1.shape == (0,)
    assert e1.size == 0
    assert e1.nbytes == 0
    assert e1.data_ptr == 0
    assert e1.flat() == []
    assert e1.to_list() == []
    assert np.asarray(e1).shape == (0,)

    e3 = HostTensor.ones((2, 0, 3), dtype="int64")
    assert e3.shape == (2, 0, 3)
    assert e3.nbytes == 0
    assert e3.data_ptr == 0
    assert e3.to_list() == [[], []]

    # zeros / ones / full / copy
    z = HostTensor.zeros((2, 3), dtype="float32")
    assert z.to_list() == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]

    o = HostTensor.ones((2, 2), dtype="bool")
    assert o.to_list() == [[True, True], [True, True]]

    f = HostTensor.full((2, 2), complex(2.0, -1.0), dtype="complex128")
    assert f.to_list() == [
        [complex(2.0, -1.0), complex(2.0, -1.0)],
        [complex(2.0, -1.0), complex(2.0, -1.0)],
    ]
    fc = f.copy()
    assert fc.data_ptr != f.data_ptr
    assert fc.raw_bytes == f.raw_bytes

    # PEP 3118 array.array & raw bytes/memoryview
    py_arr = array.array("d", [1.0, 2.0, 3.0, 4.0])
    ht_arr = HostTensor.from_buffer(py_arr, shape=(2, 2))
    assert ht_arr.dtype == "float64"
    assert ht_arr.to_list() == [[1.0, 2.0], [3.0, 4.0]]

    ht_cast = HostTensor.from_buffer(py_arr, shape=(2, 2), dtype="float32")
    assert ht_cast.dtype == "float32"
    assert ht_cast.to_list() == [[1.0, 2.0], [3.0, 4.0]]

    ht_raw = HostTensor.from_buffer(ht_arr.raw_bytes, shape=(2, 2), dtype="float64")
    assert ht_raw.to_list() == [[1.0, 2.0], [3.0, 4.0]]

    # Error validation
    with pytest.raises(ValueError, match="Ragged"):
        HostTensor.from_list([[1.0, 2.0], [3.0]], dtype="float64")
    with pytest.raises(ValueError, match="1-element"):
        z.item()
    with pytest.raises(ValueError, match="Unsupported HostTensor dtype"):
        HostTensor.zeros((2,), dtype="float128")


# ---------------------------------------------------------------------------
# Multi-Symbol Dynamic Program, Weight Binding, Cache Reuse & Error Handling
# ---------------------------------------------------------------------------


def test_selfhosted_cpu_multi_symbol_weights_cache_and_lifecycle(
    tmp_path: Path,
) -> None:
    """Verify multi-symbol inference, bound weights, cache hits, and close() errors."""
    cache_dir = tmp_path / "cache"
    n_idx = Index("n", IndexSpace("N", "batch", 3))
    m_idx = Index("m", IndexSpace("M", "batch", 2))
    k_idx = Index("k", IndexSpace("K", "component", 4))

    a_in = input_tensor("A", TensorSpec((n_idx, k_idx), "float64", role="input"))
    b_in = input_tensor("B", TensorSpec((m_idx, k_idx), "float64", role="input"))
    w_in = input_tensor("w", TensorSpec((k_idx,), "float64", role="input"))

    # Two independent dynamic symbols (N and M) sharing persistent weight w
    aw = einsum("nk,k->nk", a_in, w_in)
    bw = einsum("mk,k->m", b_in, w_in)
    dp = DynamicProgram(
        Program(outputs={"AW": aw, "BW": bw}),
        dynamic_axes={"A": {0: "N"}, "B": {0: "M"}},
        symbol_order=("N", "M"),
        weight_feeds={"w": HostTensor.from_list([1.0, 2.0, 3.0, 4.0], dtype="float64")},
    )

    mod1 = compile_selfhosted_cpu(dp, cache_dir=cache_dir)
    mod2 = compile_selfhosted_cpu(dp, cache_dir=cache_dir)
    try:
        # Content-hashed disk cache hit produces the identical shared library
        assert mod1.so_path == mod2.so_path
        assert mod1.so_path.is_file()

        # Run at (N=5, M=3) using NumPy array feeds (PEP 3118 buffer interop)
        a_np = np.arange(20, dtype=np.float64).reshape(5, 4) * 0.1
        b_np = np.arange(12, dtype=np.float64).reshape(3, 4) * 0.2
        w_np = np.array([1.0, 2.0, 3.0, 4.0])
        res = mod1.run({"A": a_np, "B": b_np})
        assert res["AW"].shape == (5, 4)
        assert res["BW"].shape == (3,)
        np.testing.assert_allclose(np.asarray(res["AW"]), a_np * w_np, rtol=1e-12)
        np.testing.assert_allclose(np.asarray(res["BW"]), b_np @ w_np, rtol=1e-12)

        # One-call eval_program_selfhosted matches at a different (N=2, M=6)
        a2 = np.arange(8, dtype=np.float64).reshape(2, 4)
        b2 = np.arange(24, dtype=np.float64).reshape(6, 4)
        res2 = eval_program_selfhosted(dp, {"A": a2, "B": b2}, cache_dir=cache_dir)
        np.testing.assert_allclose(np.asarray(res2["AW"]), a2 * w_np, rtol=1e-12)
        np.testing.assert_allclose(np.asarray(res2["BW"]), b2 @ w_np, rtol=1e-12)

        # Validation errors on bad shape / missing feed
        with pytest.raises(KeyError, match="Missing required input"):
            mod1.run({"A": a_np})
        with pytest.raises(ValueError, match="static axis"):
            mod1.run({"A": np.zeros((5, 5), dtype=np.float64), "B": b_np})
    finally:
        mod1.close()
        mod2.close()

    assert mod1.closed
    with pytest.raises(RuntimeError, match="closed"):
        mod1.run({"A": np.zeros((3, 4)), "B": np.zeros((2, 4))})


def test_selfhosted_low_ir_custom_kernel_and_validation(tmp_path: Path) -> None:
    """Verify compile_selfhosted_low_ir with custom host-loop kernel and arg checks."""
    n = Var("n", "i64")
    idx = Var("i", "i64")
    alpha = Var("alpha", "f32")
    kernel = KernelFunc(
        name="axpy_f32",
        params=(
            BufferParam("x", "f32", readonly=True),
            BufferParam("y", "f32", readonly=False),
            ScalarParam("alpha", "f32"),
            ScalarParam("n", "i64"),
        ),
        body=(
            ForLoop(
                var="i",
                start=Const(0, "i64"),
                stop=n,
                step=Const(1, "i64"),
                var_dtype="i64",
                body=(
                    Store(
                        "y",
                        idx,
                        BinaryOp(
                            "+",
                            BinaryOp("*", alpha, Load("x", idx, "f32"), "f32"),
                            Load("y", idx, "f32"),
                            "f32",
                        ),
                    ),
                ),
            ),
        ),
    )
    with compile_selfhosted_low_ir(
        LowIrModule(kernels=(kernel,)), cache_dir=tmp_path / "low_ir_cache"
    ) as mod:
        assert mod.kernel_names == ("axpy_f32",)
        x = HostTensor.from_list([1.0, 2.0, 3.0, 4.0], dtype="float32")
        y = HostTensor.from_list([10.0, 20.0, 30.0, 40.0], dtype="float32")
        mod.call("axpy_f32", x, y, 2.5, 4)
        np.testing.assert_allclose(np.asarray(y), [12.5, 25.0, 37.5, 50.0])

        with pytest.raises(KeyError, match="Unknown low_ir kernel"):
            mod.call("does_not_exist")
        with pytest.raises(TypeError, match="expects 4 argument"):
            mod.call("axpy_f32", x, y)
        with pytest.raises(TypeError, match="compatible HostTensor dtypes"):
            mod.call("axpy_f32", HostTensor.zeros((4,), dtype="int32"), y, 1.0, 4)
        with pytest.raises(TypeError, match="expects an int"):
            mod.call("axpy_f32", x, y, 1.0, 4.5)
