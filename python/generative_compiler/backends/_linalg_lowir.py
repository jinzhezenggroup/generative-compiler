"""Verified ``low_ir`` builders for batched dense linear-algebra and FFT helper kernels.

Replaces hand-written CUDA C++ ``__global__`` strings in
:mod:`generative_compiler.backends.linalg_codegen` and
:mod:`generative_compiler.backends.fft_codegen` with immutable, type-verified
:class:`~generative_compiler.low_ir.KernelFunc` ASTs that target CUDA, HIP,
Apple Metal, WebGPU WGSL, and CPU C++17 SPMD from a single source of truth.

Strictly stdlib-only (no NumPy, PyTorch, JAX, or GPU runtime imports).
"""

from __future__ import annotations

import typing

from ..low_ir import (
    Assign,
    AtomicOp,
    BinaryOp,
    BufferParam,
    CastOp,
    Const,
    DeclVar,
    Expr,
    ForLoop,
    IfStmt,
    IntrinsicIdx,
    IsNull,
    KernelFunc,
    Let,
    Load,
    MathCall,
    ReturnStmt,
    ScalarParam,
    SelectOp,
    Stmt,
    Store,
    UnaryOp,
    Var,
    emit_cuda_kernel,
    verify_kernel,
)

FloatDtype = typing.Literal["f32", "f64"]


def _to_f64(expr: Expr, dtype: FloatDtype) -> Expr:
    """Promote ``expr`` to ``f64`` when ``dtype`` is ``f32``."""
    return expr if dtype == "f64" else CastOp(expr, "f64")


def _from_f64(expr: Expr, dtype: FloatDtype) -> Expr:
    """Narrow ``f64`` ``expr`` back to ``dtype`` when ``dtype`` is ``f32``."""
    return expr if dtype == "f64" else CastOp(expr, dtype)


def _global_linear_idx_i64() -> Expr:
    """Return ``int64_t(blockIdx.x) * blockDim.x + threadIdx.x``."""
    return BinaryOp(
        "+",
        BinaryOp(
            "*",
            IntrinsicIdx("block_id", 0, "i64"),
            IntrinsicIdx("block_dim", 0, "i64"),
            "i64",
        ),
        IntrinsicIdx("thread_id", 0, "i64"),
        "i64",
    )


def _atomic_record_err(err_code: int) -> tuple[Stmt, ...]:
    """Record ``err_code`` into optional ``d_err[0]`` via CAS(0 -> err_code) and return."""
    return (
        IfStmt(
            UnaryOp("not", IsNull("d_err"), "bool"),
            (
                AtomicOp(
                    "cas",
                    "d_err",
                    Const(0, "i32"),
                    Const(err_code, "i32"),
                    dtype="i32",
                    compare=Const(0, "i32"),
                ),
            ),
        ),
        ReturnStmt(),
    )


def build_batched_cholesky_kernel(dtype: FloatDtype) -> KernelFunc:
    """Build the verified ``low_ir`` batched symmetrized lower-triangular Cholesky kernel."""
    c0_32 = Const(0, "i32")
    c1_32 = Const(1, "i32")
    c0_64 = Const(0, "i64")
    c1_64 = Const(1, "i64")
    c0_f64 = Const(0.0, "f64")
    c0_dt = Const(0.0, dtype)

    b = Var("b", "i64")
    batch = Var("batch", "i64")
    n = Var("n", "i32")
    n64 = Var("n64", "i64")
    nn = Var("nn", "i64")
    base = Var("base", "i64")
    i = Var("i", "i32")
    j = Var("j", "i32")
    k = Var("k", "i32")
    i64 = Var("i64", "i64")
    j64 = Var("j64", "i64")
    k64 = Var("k64", "i64")
    row_i = Var("row_i", "i64")
    row_j = Var("row_j", "i64")
    sum_v = Var("sum", "f64")
    diag_t = Var("diag_t", dtype)
    off_t = Var("off_t", dtype)

    diag_branch: tuple[Stmt, ...] = (
        IfStmt(
            BinaryOp(
                "||",
                UnaryOp("not", BinaryOp(">", sum_v, c0_f64, "bool"), "bool"),
                UnaryOp("not", MathCall("isfinite", (sum_v,), "bool"), "bool"),
                "bool",
            ),
            _atomic_record_err(1),
        ),
        Let("diag_t", dtype, _from_f64(MathCall("sqrt", (sum_v,), "f64"), dtype)),
        IfStmt(
            BinaryOp(
                "||",
                UnaryOp("not", BinaryOp(">", diag_t, c0_dt, "bool"), "bool"),
                UnaryOp(
                    "not",
                    MathCall("isfinite", (_to_f64(diag_t, dtype),), "bool"),
                    "bool",
                ),
                "bool",
            ),
            _atomic_record_err(1),
        ),
        Store("l_out", BinaryOp("+", row_i, j64, "i64"), diag_t),
    )

    off_diag_branch: tuple[Stmt, ...] = (
        Let(
            "off_t",
            dtype,
            _from_f64(
                BinaryOp(
                    "/",
                    sum_v,
                    _to_f64(
                        Load("l_out", BinaryOp("+", row_j, j64, "i64"), dtype),
                        dtype,
                    ),
                    "f64",
                ),
                dtype,
            ),
        ),
        IfStmt(
            UnaryOp(
                "not",
                MathCall("isfinite", (_to_f64(off_t, dtype),), "bool"),
                "bool",
            ),
            _atomic_record_err(1),
        ),
        Store("l_out", BinaryOp("+", row_i, j64, "i64"), off_t),
    )

    k_loop = ForLoop(
        var="k",
        start=c0_32,
        stop=j,
        step=c1_32,
        var_dtype="i32",
        body=(
            Let("k64", "i64", CastOp(k, "i64")),
            Assign(
                "sum",
                BinaryOp(
                    "-",
                    sum_v,
                    BinaryOp(
                        "*",
                        _to_f64(
                            Load("l_out", BinaryOp("+", row_i, k64, "i64"), dtype),
                            dtype,
                        ),
                        _to_f64(
                            Load("l_out", BinaryOp("+", row_j, k64, "i64"), dtype),
                            dtype,
                        ),
                        "f64",
                    ),
                    "f64",
                ),
            ),
        ),
    )

    j_loop = ForLoop(
        var="j",
        start=c0_32,
        stop=BinaryOp("+", i, c1_32, "i32"),
        step=c1_32,
        var_dtype="i32",
        body=(
            Let("j64", "i64", CastOp(j, "i64")),
            Let(
                "row_j",
                "i64",
                BinaryOp("+", base, BinaryOp("*", j64, n64, "i64"), "i64"),
            ),
            DeclVar(
                "sum",
                "f64",
                BinaryOp(
                    "*",
                    Const(0.5, "f64"),
                    BinaryOp(
                        "+",
                        _to_f64(
                            Load("a_in", BinaryOp("+", row_i, j64, "i64"), dtype),
                            dtype,
                        ),
                        _to_f64(
                            Load("a_in", BinaryOp("+", row_j, i64, "i64"), dtype),
                            dtype,
                        ),
                        "f64",
                    ),
                    "f64",
                ),
            ),
            k_loop,
            IfStmt(
                BinaryOp("==", i, j, "bool"),
                diag_branch,
                off_diag_branch,
            ),
        ),
    )

    i_loop = ForLoop(
        var="i",
        start=c0_32,
        stop=n,
        step=c1_32,
        var_dtype="i32",
        body=(
            Let("i64", "i64", CastOp(i, "i64")),
            Let(
                "row_i",
                "i64",
                BinaryOp("+", base, BinaryOp("*", i64, n64, "i64"), "i64"),
            ),
            j_loop,
        ),
    )

    kernel = KernelFunc(
        name=f"gc_cuda_batched_cholesky_kernel_{dtype}",
        doc=f"Batched symmetrized lower-triangular Cholesky decomposition ({dtype}, FP64 accumulation).",
        params=(
            BufferParam("a_in", dtype, readonly=True, restrict=True),
            BufferParam("l_out", dtype, readonly=False, restrict=True),
            ScalarParam("batch", "i64"),
            ScalarParam("n", "i32"),
            BufferParam("d_err", "i32", readonly=False, restrict=True),
        ),
        body=(
            Let("b", "i64", _global_linear_idx_i64()),
            IfStmt(BinaryOp(">=", b, batch, "bool"), (ReturnStmt(),)),
            Let("n64", "i64", CastOp(n, "i64")),
            Let("nn", "i64", BinaryOp("*", n64, n64, "i64")),
            Let("base", "i64", BinaryOp("*", b, nn, "i64")),
            ForLoop(
                var="idx",
                start=c0_64,
                stop=nn,
                step=c1_64,
                var_dtype="i64",
                body=(
                    Store(
                        "l_out", BinaryOp("+", base, Var("idx", "i64"), "i64"), c0_dt
                    ),
                ),
            ),
            i_loop,
        ),
        workgroup_size=(64, 1, 1),
    )
    verify_kernel(kernel)
    return kernel


def build_batched_trsm_kernel(dtype: FloatDtype) -> KernelFunc:
    """Build the verified ``low_ir`` batched triangular solve (TRSM) kernel."""
    c0_32 = Const(0, "i32")
    c1_32 = Const(1, "i32")
    c0_f64 = Const(0.0, "f64")

    b = Var("b", "i64")
    batch = Var("batch", "i64")
    n = Var("n", "i32")
    nrhs = Var("nrhs", "i32")
    lower = Var("lower", "i32")
    transpose_a = Var("transpose_a", "i32")
    unit_diag = Var("unit_diag", "i32")

    n64 = Var("n64", "i64")
    nrhs64 = Var("nrhs64", "i64")
    base_a = Var("base_a", "i64")
    base_x = Var("base_x", "i64")
    c = Var("c", "i32")
    c64 = Var("c64", "i64")
    i = Var("i", "i32")
    i64 = Var("i64", "i64")
    k = Var("k", "i32")
    k64 = Var("k64", "i64")
    acc = Var("acc", "f64")
    diag = Var("diag", "f64")
    out_v = Var("out_v", dtype)

    def _build_sub_step(k_start: Expr, k_stop: Expr) -> tuple[Stmt, ...]:
        x_ic = BinaryOp(
            "+",
            base_x,
            BinaryOp("+", BinaryOp("*", i64, nrhs64, "i64"), c64, "i64"),
            "i64",
        )
        x_kc = BinaryOp(
            "+",
            base_x,
            BinaryOp("+", BinaryOp("*", k64, nrhs64, "i64"), c64, "i64"),
            "i64",
        )
        a_ki = BinaryOp(
            "+",
            base_a,
            BinaryOp("+", BinaryOp("*", k64, n64, "i64"), i64, "i64"),
            "i64",
        )
        a_ik_idx = BinaryOp(
            "+",
            base_a,
            BinaryOp("+", BinaryOp("*", i64, n64, "i64"), k64, "i64"),
            "i64",
        )
        a_ii = BinaryOp(
            "+",
            base_a,
            BinaryOp("+", BinaryOp("*", i64, n64, "i64"), i64, "i64"),
            "i64",
        )
        a_sel = SelectOp(
            BinaryOp("!=", transpose_a, c0_32, "bool"),
            a_ki,
            a_ik_idx,
            "i64",
        )
        return (
            Let("i64", "i64", CastOp(i, "i64")),
            DeclVar("acc", "f64", _to_f64(Load("b_in", x_ic, dtype), dtype)),
            ForLoop(
                var="k",
                start=k_start,
                stop=k_stop,
                step=c1_32,
                var_dtype="i32",
                body=(
                    Let("k64", "i64", CastOp(k, "i64")),
                    Let("a_ik", "f64", _to_f64(Load("a_in", a_sel, dtype), dtype)),
                    Assign(
                        "acc",
                        BinaryOp(
                            "-",
                            acc,
                            BinaryOp(
                                "*",
                                Var("a_ik", "f64"),
                                _to_f64(Load("x_out", x_kc, dtype), dtype),
                                "f64",
                            ),
                            "f64",
                        ),
                    ),
                ),
            ),
            IfStmt(
                BinaryOp("==", unit_diag, c0_32, "bool"),
                (
                    Let("diag", "f64", _to_f64(Load("a_in", a_ii, dtype), dtype)),
                    IfStmt(
                        BinaryOp(
                            "||",
                            BinaryOp("==", diag, c0_f64, "bool"),
                            UnaryOp(
                                "not", MathCall("isfinite", (diag,), "bool"), "bool"
                            ),
                            "bool",
                        ),
                        _atomic_record_err(2),
                    ),
                    Assign("acc", BinaryOp("/", acc, diag, "f64")),
                ),
            ),
            Let("out_v", dtype, _from_f64(acc, dtype)),
            IfStmt(
                BinaryOp(
                    "||",
                    UnaryOp("not", MathCall("isfinite", (acc,), "bool"), "bool"),
                    UnaryOp(
                        "not",
                        MathCall("isfinite", (_to_f64(out_v, dtype),), "bool"),
                        "bool",
                    ),
                    "bool",
                ),
                _atomic_record_err(2),
            ),
            Store("x_out", x_ic, out_v),
        )

    fwd_loop = ForLoop(
        var="i",
        start=c0_32,
        stop=n,
        step=c1_32,
        var_dtype="i32",
        body=_build_sub_step(c0_32, i),
    )

    bwd_loop = ForLoop(
        var="rev_i",
        start=c0_32,
        stop=n,
        step=c1_32,
        var_dtype="i32",
        body=(
            Let(
                "i",
                "i32",
                BinaryOp(
                    "-", BinaryOp("-", n, c1_32, "i32"), Var("rev_i", "i32"), "i32"
                ),
            ),
            *_build_sub_step(BinaryOp("+", i, c1_32, "i32"), n),
        ),
    )

    forward_expr = BinaryOp(
        "||",
        BinaryOp(
            "&&",
            BinaryOp("!=", lower, c0_32, "bool"),
            BinaryOp("==", transpose_a, c0_32, "bool"),
            "bool",
        ),
        BinaryOp(
            "&&",
            BinaryOp("==", lower, c0_32, "bool"),
            BinaryOp("!=", transpose_a, c0_32, "bool"),
            "bool",
        ),
        "bool",
    )

    kernel = KernelFunc(
        name=f"gc_cuda_batched_trsm_kernel_{dtype}",
        doc=f"Batched dense triangular solve ({dtype}, FP64 accumulation).",
        params=(
            BufferParam("a_in", dtype, readonly=True, restrict=True),
            BufferParam("b_in", dtype, readonly=True, restrict=True),
            BufferParam("x_out", dtype, readonly=False, restrict=True),
            ScalarParam("batch", "i64"),
            ScalarParam("n", "i32"),
            ScalarParam("nrhs", "i32"),
            ScalarParam("lower", "i32"),
            ScalarParam("transpose_a", "i32"),
            ScalarParam("unit_diag", "i32"),
            BufferParam("d_err", "i32", readonly=False, restrict=True),
        ),
        body=(
            Let("b", "i64", _global_linear_idx_i64()),
            IfStmt(BinaryOp(">=", b, batch, "bool"), (ReturnStmt(),)),
            Let("n64", "i64", CastOp(n, "i64")),
            Let("nrhs64", "i64", CastOp(nrhs, "i64")),
            Let(
                "base_a", "i64", BinaryOp("*", b, BinaryOp("*", n64, n64, "i64"), "i64")
            ),
            Let(
                "base_x",
                "i64",
                BinaryOp("*", b, BinaryOp("*", n64, nrhs64, "i64"), "i64"),
            ),
            Let("forward", "bool", forward_expr),
            ForLoop(
                var="c",
                start=c0_32,
                stop=nrhs,
                step=c1_32,
                var_dtype="i32",
                body=(
                    Let("c64", "i64", CastOp(c, "i64")),
                    IfStmt(Var("forward", "bool"), (fwd_loop,), (bwd_loop,)),
                ),
            ),
        ),
        workgroup_size=(64, 1, 1),
    )
    verify_kernel(kernel)
    return kernel


def build_symmetrize_copy_kernel(dtype: FloatDtype) -> KernelFunc:
    """Build the verified ``low_ir`` matrix symmetrization copy kernel ``0.5 * (A + A^T)``."""
    idx = Var("idx", "i64")
    n = Var("n", "i32")
    n64 = Var("n64", "i64")
    nn = Var("nn", "i64")
    r = Var("r", "i64")
    c = Var("c", "i64")
    sym = Var("sym", "f64")

    kernel = KernelFunc(
        name=f"gc_cuda_symmetrize_copy_kernel_{dtype}",
        doc=f"Symmetrize an N x N matrix into output buffer: 0.5 * (A + A^T) ({dtype}).",
        params=(
            BufferParam("a_in", dtype, readonly=True, restrict=True),
            BufferParam("a_out", dtype, readonly=False, restrict=True),
            ScalarParam("n", "i32"),
        ),
        body=(
            Let("idx", "i64", _global_linear_idx_i64()),
            Let("n64", "i64", CastOp(n, "i64")),
            Let("nn", "i64", BinaryOp("*", n64, n64, "i64")),
            IfStmt(BinaryOp(">=", idx, nn, "bool"), (ReturnStmt(),)),
            Let("r", "i64", BinaryOp("/", idx, n64, "i64")),
            Let("c", "i64", BinaryOp("%", idx, n64, "i64")),
            Let(
                "sym",
                "f64",
                BinaryOp(
                    "*",
                    Const(0.5, "f64"),
                    BinaryOp(
                        "+",
                        _to_f64(Load("a_in", idx, dtype), dtype),
                        _to_f64(
                            Load(
                                "a_in",
                                BinaryOp("+", BinaryOp("*", c, n64, "i64"), r, "i64"),
                                dtype,
                            ),
                            dtype,
                        ),
                        "f64",
                    ),
                    "f64",
                ),
            ),
            Store("a_out", idx, _from_f64(sym, dtype)),
        ),
        workgroup_size=(256, 1, 1),
    )
    verify_kernel(kernel)
    return kernel


def build_zero_upper_rm_kernel(dtype: FloatDtype) -> KernelFunc:
    """Build the verified ``low_ir`` kernel that zeros strict upper triangle of a row-major matrix."""
    idx = Var("idx", "i64")
    n = Var("n", "i32")
    n64 = Var("n64", "i64")
    nn = Var("nn", "i64")
    r = Var("r", "i64")
    c = Var("c", "i64")

    kernel = KernelFunc(
        name=f"gc_cuda_zero_upper_rm_kernel_{dtype}",
        doc=f"Zero strict upper triangle (r < c) of a row-major N x N matrix ({dtype}).",
        params=(
            BufferParam("l_mat", dtype, readonly=False, restrict=True),
            ScalarParam("n", "i32"),
        ),
        body=(
            Let("idx", "i64", _global_linear_idx_i64()),
            Let("n64", "i64", CastOp(n, "i64")),
            Let("nn", "i64", BinaryOp("*", n64, n64, "i64")),
            IfStmt(BinaryOp(">=", idx, nn, "bool"), (ReturnStmt(),)),
            Let("r", "i64", BinaryOp("/", idx, n64, "i64")),
            Let("c", "i64", BinaryOp("%", idx, n64, "i64")),
            IfStmt(
                BinaryOp("<", r, c, "bool"),
                (Store("l_mat", idx, Const(0.0, dtype)),),
            ),
        ),
        workgroup_size=(256, 1, 1),
    )
    verify_kernel(kernel)
    return kernel


def build_transpose_2d_kernel(dtype: FloatDtype) -> KernelFunc:
    """Build the verified ``low_ir`` 2D matrix transpose kernel ``dst[c, r] = src[r, c]``."""
    idx = Var("idx", "i64")
    rows = Var("rows", "i32")
    cols = Var("cols", "i32")
    rows64 = Var("rows64", "i64")
    cols64 = Var("cols64", "i64")
    tot = Var("tot", "i64")
    r = Var("r", "i64")
    c = Var("c", "i64")

    kernel = KernelFunc(
        name=f"gc_cuda_transpose_2d_kernel_{dtype}",
        doc=f"Transpose a row-major rows x cols matrix into cols x rows ({dtype}).",
        params=(
            BufferParam("src", dtype, readonly=True, restrict=True),
            BufferParam("dst", dtype, readonly=False, restrict=True),
            ScalarParam("rows", "i32"),
            ScalarParam("cols", "i32"),
        ),
        body=(
            Let("idx", "i64", _global_linear_idx_i64()),
            Let("rows64", "i64", CastOp(rows, "i64")),
            Let("cols64", "i64", CastOp(cols, "i64")),
            Let("tot", "i64", BinaryOp("*", rows64, cols64, "i64")),
            IfStmt(BinaryOp(">=", idx, tot, "bool"), (ReturnStmt(),)),
            Let("r", "i64", BinaryOp("/", idx, cols64, "i64")),
            Let("c", "i64", BinaryOp("%", idx, cols64, "i64")),
            Store(
                "dst",
                BinaryOp("+", BinaryOp("*", c, rows64, "i64"), r, "i64"),
                Load("src", idx, dtype),
            ),
        ),
        workgroup_size=(256, 1, 1),
    )
    verify_kernel(kernel)
    return kernel


def build_eigh_cm_to_rm_canon_kernel(dtype: FloatDtype) -> KernelFunc:
    """Build the verified ``low_ir`` column-major-to-row-major eigenvector canonicalization kernel."""
    c0_32 = Const(0, "i32")
    c1_32 = Const(1, "i32")
    n = Var("n", "i32")
    j = Var("j", "i32")
    r = Var("r", "i32")
    n64 = Var("n64", "i64")
    j64 = Var("j64", "i64")
    col_base = Var("col_base", "i64")
    max_r = Var("max_r", "i32")
    max_abs = Var("max_abs", "f64")
    av = Var("av", "f64")
    sgn = Var("sgn", "f64")
    r64 = Var("r64", "i64")

    kernel = KernelFunc(
        name=f"gc_cuda_eigh_cm_to_rm_canon_kernel_{dtype}",
        doc=f"Transpose col-major eigenvectors to row-major with deterministic column sign ({dtype}).",
        params=(
            BufferParam("v_cm", dtype, readonly=True, restrict=True),
            BufferParam("v_rm", dtype, readonly=False, restrict=True),
            ScalarParam("n", "i32"),
        ),
        body=(
            Let(
                "j",
                "i32",
                BinaryOp(
                    "+",
                    BinaryOp(
                        "*",
                        IntrinsicIdx("block_id", 0, "i32"),
                        IntrinsicIdx("block_dim", 0, "i32"),
                        "i32",
                    ),
                    IntrinsicIdx("thread_id", 0, "i32"),
                    "i32",
                ),
            ),
            IfStmt(BinaryOp(">=", j, n, "bool"), (ReturnStmt(),)),
            Let("n64", "i64", CastOp(n, "i64")),
            Let("j64", "i64", CastOp(j, "i64")),
            Let("col_base", "i64", BinaryOp("*", j64, n64, "i64")),
            DeclVar("max_r", "i32", c0_32),
            DeclVar("max_abs", "f64", Const(-1.0, "f64")),
            ForLoop(
                var="r",
                start=c0_32,
                stop=n,
                step=c1_32,
                var_dtype="i32",
                body=(
                    Let(
                        "av",
                        "f64",
                        UnaryOp(
                            "abs",
                            _to_f64(
                                Load(
                                    "v_cm",
                                    BinaryOp("+", col_base, CastOp(r, "i64"), "i64"),
                                    dtype,
                                ),
                                dtype,
                            ),
                            "f64",
                        ),
                    ),
                    IfStmt(
                        BinaryOp(">", av, max_abs, "bool"),
                        (
                            Assign("max_abs", av),
                            Assign("max_r", r),
                        ),
                    ),
                ),
            ),
            Let(
                "sgn",
                "f64",
                SelectOp(
                    BinaryOp(
                        "<",
                        _to_f64(
                            Load(
                                "v_cm",
                                BinaryOp("+", col_base, CastOp(max_r, "i64"), "i64"),
                                dtype,
                            ),
                            dtype,
                        ),
                        Const(0.0, "f64"),
                        "bool",
                    ),
                    Const(-1.0, "f64"),
                    Const(1.0, "f64"),
                    "f64",
                ),
            ),
            ForLoop(
                var="r",
                start=c0_32,
                stop=n,
                step=c1_32,
                var_dtype="i32",
                body=(
                    Let("r64", "i64", CastOp(r, "i64")),
                    Store(
                        "v_rm",
                        BinaryOp("+", BinaryOp("*", r64, n64, "i64"), j64, "i64"),
                        _from_f64(
                            BinaryOp(
                                "*",
                                sgn,
                                _to_f64(
                                    Load(
                                        "v_cm",
                                        BinaryOp("+", col_base, r64, "i64"),
                                        dtype,
                                    ),
                                    dtype,
                                ),
                                "f64",
                            ),
                            dtype,
                        ),
                    ),
                ),
            ),
        ),
        workgroup_size=(256, 1, 1),
    )
    verify_kernel(kernel)
    return kernel


def build_propagate_info_err_kernel() -> KernelFunc:
    """Build the verified ``low_ir`` cuSOLVER ``d_info`` -> ``d_err`` propagation kernel."""
    c0_32 = Const(0, "i32")
    kernel = KernelFunc(
        name="gc_cuda_propagate_info_err_kernel",
        doc="Propagate non-zero solver status from d_info[0] into optional d_err[0] via atomicCAS.",
        params=(
            BufferParam("d_info", "i32", readonly=True, restrict=True),
            BufferParam("d_err", "i32", readonly=False, restrict=True),
            ScalarParam("err_code", "i32"),
        ),
        body=(
            IfStmt(
                BinaryOp(
                    "&&",
                    BinaryOp(
                        "&&",
                        BinaryOp(
                            "==", IntrinsicIdx("thread_id", 0, "i32"), c0_32, "bool"
                        ),
                        BinaryOp(
                            "==", IntrinsicIdx("block_id", 0, "i32"), c0_32, "bool"
                        ),
                        "bool",
                    ),
                    BinaryOp(
                        "&&",
                        UnaryOp("not", IsNull("d_info"), "bool"),
                        UnaryOp("not", IsNull("d_err"), "bool"),
                        "bool",
                    ),
                    "bool",
                ),
                (
                    IfStmt(
                        BinaryOp("!=", Load("d_info", c0_32, "i32"), c0_32, "bool"),
                        (
                            AtomicOp(
                                "cas",
                                "d_err",
                                c0_32,
                                Var("err_code", "i32"),
                                dtype="i32",
                                compare=c0_32,
                            ),
                        ),
                    ),
                ),
            ),
        ),
        workgroup_size=(1, 1, 1),
    )
    verify_kernel(kernel)
    return kernel


def build_scale_complex_kernel(dtype: FloatDtype) -> KernelFunc:
    """Build the verified ``low_ir`` in-place real/complex buffer scaling kernel for cuFFT."""
    idx = Var("idx", "i64")
    n_reals = Var("n_reals", "i64")
    scale = Var("scale", dtype)

    kernel = KernelFunc(
        name=f"scale_complex_kernel_{dtype}",
        doc=f"Scale n_reals elements of an interleaved complex buffer in-place ({dtype}).",
        params=(
            BufferParam("data", dtype, readonly=False, restrict=False),
            ScalarParam("n_reals", "i64"),
            ScalarParam("scale", dtype),
        ),
        body=(
            Let("idx", "i64", _global_linear_idx_i64()),
            IfStmt(
                BinaryOp("<", idx, n_reals, "bool"),
                (
                    Store(
                        "data",
                        idx,
                        BinaryOp("*", Load("data", idx, dtype), scale, dtype),
                    ),
                ),
            ),
        ),
        workgroup_size=(256, 1, 1),
    )
    verify_kernel(kernel)
    return kernel


def build_all_linalg_and_fft_low_ir_kernels() -> tuple[KernelFunc, ...]:
    """Return all 15 verified ``low_ir`` linear-algebra and FFT helper kernels."""
    dtypes: tuple[FloatDtype, ...] = ("f32", "f64")
    return (
        *(build_batched_cholesky_kernel(dt) for dt in dtypes),
        *(build_batched_trsm_kernel(dt) for dt in dtypes),
        *(build_symmetrize_copy_kernel(dt) for dt in dtypes),
        *(build_zero_upper_rm_kernel(dt) for dt in dtypes),
        *(build_transpose_2d_kernel(dt) for dt in dtypes),
        *(build_eigh_cm_to_rm_canon_kernel(dt) for dt in dtypes),
        build_propagate_info_err_kernel(),
        *(build_scale_complex_kernel(dt) for dt in dtypes),
    )


def emit_cuda_linalg_low_ir_kernels() -> str:
    """Emit the verified ``low_ir`` batched Cholesky & TRSM CUDA kernels (f32 + f64)."""
    dtypes: tuple[FloatDtype, ...] = ("f32", "f64")
    kernels = (
        *(build_batched_cholesky_kernel(dt) for dt in dtypes),
        *(build_batched_trsm_kernel(dt) for dt in dtypes),
    )
    return "\n" + "\n".join(emit_cuda_kernel(k) for k in kernels)


def emit_cuda_cusolver_low_ir_kernels() -> str:
    """Emit the verified ``low_ir`` cuSOLVER preprocessing/canonicalization CUDA kernels."""
    dtypes: tuple[FloatDtype, ...] = ("f32", "f64")
    parts = (
        [emit_cuda_kernel(build_symmetrize_copy_kernel(dt)) for dt in dtypes]
        + [emit_cuda_kernel(build_zero_upper_rm_kernel(dt)) for dt in dtypes]
        + [emit_cuda_kernel(build_transpose_2d_kernel(dt)) for dt in dtypes]
        + [emit_cuda_kernel(build_eigh_cm_to_rm_canon_kernel(dt)) for dt in dtypes]
        + [emit_cuda_kernel(build_propagate_info_err_kernel(), static_linkage=True)]
    )
    return "\n" + "\n".join(parts)


def emit_cuda_scale_complex_low_ir_kernels() -> str:
    """Emit the verified ``low_ir`` cuFFT complex scaling CUDA kernels (f32 + f64)."""
    return "\n".join(
        emit_cuda_kernel(build_scale_complex_kernel(dt)) for dt in ("f32", "f64")
    )
