"""Verified ``low_ir`` CSR scan and transpose-CSR builder kernel emitters.

Replaces hand-written CUDA C++ scan/histogram/scatter templates in
:mod:`generative_compiler.backends.cuda._cuda_dynamic.dynk_gemm_templates` and
:mod:`generative_compiler.backends.cuda._cuda_dynamic.auto_transpose_csr` with
hardware-agnostic, type-verified :class:`~generative_compiler.low_ir.KernelFunc`
ASTs using ``WarpScan``, ``WarpShuffle("up")``, ``AtomicOp``, ``IsNull``,
``SharedBuffer``, and ``Barrier``.

Strictly stdlib-only (zero NumPy/PyTorch/JAX/CUDA runtime dependencies).
"""

from __future__ import annotations

from ....low_ir import (
    Assign,
    AtomicAdd,
    AtomicOp,
    Barrier,
    BinaryOp,
    BufferParam,
    CastOp,
    Const,
    DeclVar,
    ForLoop,
    IfStmt,
    IntrinsicIdx,
    IsNull,
    KernelFunc,
    Let,
    Load,
    ReturnStmt,
    ScalarParam,
    ScalarType,
    SelectOp,
    SharedBuffer,
    Stmt,
    Store,
    UnaryOp,
    Var,
    WarpScan,
    WarpShuffle,
    emit_cuda_kernel,
    verify_kernel,
)


def build_auto_csr_scan_blk_kernel(prefix: str) -> KernelFunc:
    """Build the 2-level inclusive prefix-max scan kernel over 1024-element blocks."""
    t = Var("t", "i32")
    lane = Var("lane", "i32")
    warp = Var("warp", "i32")
    base = Var("base", "i32")
    m_len = Var("m_len", "i32")
    c0 = Const(0, "i32")

    def _max_i32(a: Var, b: Var) -> SelectOp:
        return SelectOp(BinaryOp(">", a, b, "bool"), a, b, "i32")

    body: list[Stmt] = [
        IfStmt(
            BinaryOp("==", Load("d_valid", c0, "i32"), c0, "bool"),
            (ReturnStmt(),),
            uniform=True,
        ),
        Let("t", "i32", IntrinsicIdx("thread_id", 0, "i32")),
        Let("lane", "i32", IntrinsicIdx("lane_id", 0, "i32")),
        Let("warp", "i32", IntrinsicIdx("warp_id", 0, "i32")),
        Let(
            "base",
            "i32",
            BinaryOp(
                "+",
                BinaryOp(
                    "*", IntrinsicIdx("block_id", 0, "i32"), Const(1024, "i32"), "i32"
                ),
                BinaryOp("*", t, Const(4, "i32"), "i32"),
                "i32",
            ),
        ),
    ]
    for k in range(4):
        idx_k = BinaryOp("+", base, Const(k, "i32"), "i32")
        body.append(
            DeclVar(
                f"v{k}",
                "i32",
                SelectOp(
                    BinaryOp("<", idx_k, m_len, "bool"),
                    Load("arr", idx_k, "i32"),
                    c0,
                    "i32",
                ),
            )
        )
    for k in (1, 2, 3):
        body.append(
            Assign(f"v{k}", _max_i32(Var(f"v{k}", "i32"), Var(f"v{k - 1}", "i32")))
        )

    body.append(DeclVar("w", "i32", Var("v3", "i32")))
    body.append(DeclVar("u", "i32", c0))
    for d in (1, 2, 4, 8, 16):
        body.append(
            WarpShuffle(
                "up", "u", Var("w", "i32"), Const(d, "i32"), width=32, dtype="i32"
            )
        )
        body.append(
            IfStmt(
                BinaryOp(
                    "&&",
                    BinaryOp(">=", lane, Const(d, "i32"), "bool"),
                    BinaryOp(">", Var("u", "i32"), Var("w", "i32"), "bool"),
                    "bool",
                ),
                (Assign("w", Var("u", "i32")),),
            )
        )

    body.extend(
        (
            IfStmt(
                BinaryOp("==", lane, Const(31, "i32"), "bool"),
                (Store("sm_w", warp, Var("w", "i32"), memspace="shared"),),
            ),
            Barrier("block_sync"),
            DeclVar(
                "bw",
                "i32",
                SelectOp(
                    BinaryOp("<", lane, Const(8, "i32"), "bool"),
                    Load("sm_w", lane, "i32", memspace="shared"),
                    c0,
                    "i32",
                ),
            ),
            DeclVar("bu", "i32", c0),
        )
    )
    for d in (1, 2, 4):
        body.append(
            WarpShuffle(
                "up", "bu", Var("bw", "i32"), Const(d, "i32"), width=8, dtype="i32"
            )
        )
        body.append(
            IfStmt(
                BinaryOp(
                    "&&",
                    BinaryOp(">=", lane, Const(d, "i32"), "bool"),
                    BinaryOp(">", Var("bu", "i32"), Var("bw", "i32"), "bool"),
                    "bool",
                ),
                (Assign("bw", Var("bu", "i32")),),
            )
        )

    body.extend(
        (
            IfStmt(
                BinaryOp(
                    "&&",
                    BinaryOp("==", warp, c0, "bool"),
                    BinaryOp("<", lane, Const(8, "i32"), "bool"),
                    "bool",
                ),
                (Store("sm_w", lane, Var("bw", "i32"), memspace="shared"),),
            ),
            Barrier("block_sync"),
            DeclVar(
                "pfx",
                "i32",
                SelectOp(
                    BinaryOp(">", warp, c0, "bool"),
                    Load(
                        "sm_w",
                        BinaryOp("-", warp, Const(1, "i32"), "i32"),
                        "i32",
                        memspace="shared",
                    ),
                    c0,
                    "i32",
                ),
            ),
            DeclVar("prev_l", "i32", c0),
            WarpShuffle(
                "up", "prev_l", Var("w", "i32"), Const(1, "i32"), width=32, dtype="i32"
            ),
            IfStmt(
                BinaryOp(
                    "&&",
                    BinaryOp(">", lane, c0, "bool"),
                    BinaryOp(">", Var("prev_l", "i32"), Var("pfx", "i32"), "bool"),
                    "bool",
                ),
                (Assign("pfx", Var("prev_l", "i32")),),
            ),
        )
    )
    for k in range(4):
        idx_k = BinaryOp("+", base, Const(k, "i32"), "i32")
        body.append(
            IfStmt(
                BinaryOp("<", idx_k, m_len, "bool"),
                (
                    Store(
                        "arr", idx_k, _max_i32(Var(f"v{k}", "i32"), Var("pfx", "i32"))
                    ),
                ),
            )
        )
    body.append(
        IfStmt(
            BinaryOp(
                "&&",
                BinaryOp("==", t, Const(255, "i32"), "bool"),
                UnaryOp("not", IsNull("blk_max"), "bool"),
                "bool",
            ),
            (
                Store(
                    "blk_max",
                    IntrinsicIdx("block_id", 0, "i32"),
                    Load("sm_w", Const(7, "i32"), "i32", memspace="shared"),
                ),
            ),
        )
    )

    kernel = KernelFunc(
        name=f"{prefix}auto_csr_scan_blk",
        doc="2-level inclusive prefix-max scan over 1024-element blocks.",
        params=(
            BufferParam("arr", "i32", readonly=False, restrict=True),
            ScalarParam("m_len", "i32"),
            BufferParam("blk_max", "i32", readonly=False, restrict=True),
            BufferParam("d_valid", "i32", readonly=True, restrict=True),
        ),
        shared_buffers=(SharedBuffer("sm_w", "i32", 8),),
        body=tuple(body),
        launch_bounds=(256,),
        workgroup_size=(256, 1, 1),
    )
    verify_kernel(kernel)
    return kernel


def emit_auto_csr_scan_blk_via_low_ir(prefix: str) -> tuple[str, str]:
    """Emit the verified ``{prefix}auto_csr_scan_blk`` CUDA kernel via ``low_ir``."""
    k = build_auto_csr_scan_blk_kernel(prefix)
    return emit_cuda_kernel(k).rstrip("\n"), k.name


def build_tcsr_builder_kernels(
    prefix: str,
    *,
    max_nodes: int,
    heavy_deg: int,
) -> tuple[KernelFunc, ...]:
    """Build all 7 verified ``low_ir`` transpose-CSR builder kernels (init, hist i32/i64, excl scan, apply, scatter i32/i64)."""
    c0 = Const(0, "i32")
    c1 = Const(1, "i32")
    c0_64 = Const(0, "i64")

    # 1. tcsr_init_counts
    k_init = KernelFunc(
        name=f"{prefix}tcsr_init_counts",
        params=(
            BufferParam("counts", "i32", readonly=False, restrict=True),
            ScalarParam("n_nodes", "i32"),
            ScalarParam("n_edges", "i64"),
            BufferParam("d_valid", "i32", readonly=False, restrict=True),
        ),
        body=(
            Let(
                "idx",
                "i32",
                BinaryOp(
                    "+",
                    BinaryOp(
                        "*",
                        IntrinsicIdx("block_id", 0, "i32"),
                        Const(256, "i32"),
                        "i32",
                    ),
                    IntrinsicIdx("thread_id", 0, "i32"),
                    "i32",
                ),
            ),
            IfStmt(
                BinaryOp("==", Var("idx", "i32"), c0, "bool"),
                (
                    Store(
                        "d_valid",
                        c0,
                        SelectOp(
                            BinaryOp(
                                "&&",
                                BinaryOp(
                                    "&&",
                                    BinaryOp(">", Var("n_nodes", "i32"), c0, "bool"),
                                    BinaryOp(
                                        "<=",
                                        Var("n_nodes", "i32"),
                                        Const(max_nodes, "i32"),
                                        "bool",
                                    ),
                                    "bool",
                                ),
                                BinaryOp(
                                    "&&",
                                    BinaryOp(
                                        ">=", Var("n_edges", "i64"), c0_64, "bool"
                                    ),
                                    BinaryOp(
                                        "<=",
                                        Var("n_edges", "i64"),
                                        Const(2147483647, "i64"),
                                        "bool",
                                    ),
                                    "bool",
                                ),
                                "bool",
                            ),
                            c1,
                            c0,
                            "i32",
                        ),
                    ),
                    Store("d_valid", c1, c0),
                ),
            ),
            IfStmt(
                BinaryOp("<=", Var("idx", "i32"), Var("n_nodes", "i32"), "bool"),
                (Store("counts", Var("idx", "i32"), c0),),
            ),
        ),
        launch_bounds=(256,),
        workgroup_size=(256, 1, 1),
    )

    # 2 & 3. tcsr_histogram_i32 / tcsr_histogram_i64
    def _build_hist(idx_dt: ScalarType, suf: str) -> KernelFunc:
        return KernelFunc(
            name=f"{prefix}tcsr_histogram_{suf}",
            params=(
                BufferParam("map_idx", idx_dt, readonly=True, restrict=True),
                ScalarParam("n_edges", "i64"),
                ScalarParam("n_nodes", "i32"),
                BufferParam("counts", "i32", readonly=False, restrict=True),
                BufferParam("d_valid", "i32", readonly=True, restrict=True),
            ),
            body=(
                IfStmt(
                    BinaryOp("==", Load("d_valid", c0, "i32"), c0, "bool"),
                    (ReturnStmt(),),
                    uniform=True,
                ),
                Let(
                    "e",
                    "i64",
                    BinaryOp(
                        "+",
                        BinaryOp(
                            "*",
                            IntrinsicIdx("block_id", 0, "i64"),
                            Const(256, "i64"),
                            "i64",
                        ),
                        IntrinsicIdx("thread_id", 0, "i64"),
                        "i64",
                    ),
                ),
                IfStmt(
                    BinaryOp(">=", Var("e", "i64"), Var("n_edges", "i64"), "bool"),
                    (ReturnStmt(),),
                ),
                Let(
                    "d",
                    "i64",
                    CastOp(
                        Load("map_idx", Var("e", "i64"), idx_dt, readonly_cache=True),
                        "i64",
                    ),
                ),
                IfStmt(
                    BinaryOp(
                        "&&",
                        BinaryOp(">=", Var("d", "i64"), c0_64, "bool"),
                        BinaryOp(
                            "<",
                            Var("d", "i64"),
                            CastOp(Var("n_nodes", "i32"), "i64"),
                            "bool",
                        ),
                        "bool",
                    ),
                    (AtomicAdd("counts", CastOp(Var("d", "i64"), "i32"), c1),),
                ),
            ),
            launch_bounds=(256,),
            workgroup_size=(256, 1, 1),
        )

    # 4. tcsr_excl_scan_blk (2-level exclusive prefix sum using WarpScan + WarpShuffle("up"))
    t = Var("t", "i32")
    lane = Var("lane", "i32")
    warp = Var("warp", "i32")
    base = Var("base", "i32")
    m_len = Var("m_len", "i32")
    scan_body: list[Stmt] = [
        IfStmt(
            BinaryOp("==", Load("d_valid", c0, "i32"), c0, "bool"),
            (ReturnStmt(),),
            uniform=True,
        ),
        Let("t", "i32", IntrinsicIdx("thread_id", 0, "i32")),
        Let("lane", "i32", IntrinsicIdx("lane_id", 0, "i32")),
        Let("warp", "i32", IntrinsicIdx("warp_id", 0, "i32")),
        Let(
            "base",
            "i32",
            BinaryOp(
                "+",
                BinaryOp(
                    "*", IntrinsicIdx("block_id", 0, "i32"), Const(1024, "i32"), "i32"
                ),
                BinaryOp("*", t, Const(4, "i32"), "i32"),
                "i32",
            ),
        ),
    ]
    for k in range(4):
        idx_k = BinaryOp("+", base, Const(k, "i32"), "i32")
        scan_body.append(
            Let(
                f"c{k}",
                "i32",
                SelectOp(
                    BinaryOp("<", idx_k, m_len, "bool"),
                    Load("in_arr", idx_k, "i32"),
                    c0,
                    "i32",
                ),
            )
        )
    scan_body.extend(
        (
            Let("s1", "i32", Var("c0", "i32")),
            Let("s2", "i32", BinaryOp("+", Var("s1", "i32"), Var("c1", "i32"), "i32")),
            Let("s3", "i32", BinaryOp("+", Var("s2", "i32"), Var("c2", "i32"), "i32")),
            Let("tot", "i32", BinaryOp("+", Var("s3", "i32"), Var("c3", "i32"), "i32")),
            DeclVar("w", "i32", c0),
            WarpScan("inclusive_sum", "tot", "w", width=32, dtype="i32"),
            IfStmt(
                BinaryOp("==", lane, Const(31, "i32"), "bool"),
                (Store("sm_w", warp, Var("w", "i32"), memspace="shared"),),
            ),
            Barrier("block_sync"),
            DeclVar(
                "bw_in",
                "i32",
                SelectOp(
                    BinaryOp("<", lane, Const(8, "i32"), "bool"),
                    Load("sm_w", lane, "i32", memspace="shared"),
                    c0,
                    "i32",
                ),
            ),
            DeclVar("bw", "i32", c0),
            WarpScan("inclusive_sum", "bw_in", "bw", width=8, dtype="i32"),
            IfStmt(
                BinaryOp(
                    "&&",
                    BinaryOp("==", warp, c0, "bool"),
                    BinaryOp("<", lane, Const(8, "i32"), "bool"),
                    "bool",
                ),
                (Store("sm_w", lane, Var("bw", "i32"), memspace="shared"),),
            ),
            Barrier("block_sync"),
            Let(
                "warp_pfx",
                "i32",
                SelectOp(
                    BinaryOp(">", warp, c0, "bool"),
                    Load(
                        "sm_w", BinaryOp("-", warp, c1, "i32"), "i32", memspace="shared"
                    ),
                    c0,
                    "i32",
                ),
            ),
            DeclVar("prev_l", "i32", c0),
            WarpShuffle("up", "prev_l", Var("w", "i32"), c1, width=32, dtype="i32"),
            Let(
                "pfx",
                "i32",
                BinaryOp(
                    "+",
                    Var("warp_pfx", "i32"),
                    SelectOp(
                        BinaryOp(">", lane, c0, "bool"), Var("prev_l", "i32"), c0, "i32"
                    ),
                    "i32",
                ),
            ),
        )
    )
    for k, off_expr in (
        (0, Var("pfx", "i32")),
        (1, BinaryOp("+", Var("pfx", "i32"), Var("s1", "i32"), "i32")),
        (2, BinaryOp("+", Var("pfx", "i32"), Var("s2", "i32"), "i32")),
        (3, BinaryOp("+", Var("pfx", "i32"), Var("s3", "i32"), "i32")),
    ):
        idx_k = BinaryOp("+", base, Const(k, "i32"), "i32")
        scan_body.append(
            IfStmt(
                BinaryOp("<", idx_k, m_len, "bool"),
                (Store("out_arr", idx_k, off_expr),),
            )
        )
    scan_body.append(
        IfStmt(
            BinaryOp(
                "&&",
                BinaryOp("==", t, Const(255, "i32"), "bool"),
                UnaryOp("not", IsNull("blk_sums"), "bool"),
                "bool",
            ),
            (
                Store(
                    "blk_sums",
                    IntrinsicIdx("block_id", 0, "i32"),
                    Load("sm_w", Const(7, "i32"), "i32", memspace="shared"),
                ),
            ),
        )
    )

    k_excl_scan = KernelFunc(
        name=f"{prefix}tcsr_excl_scan_blk",
        doc="2-level exclusive prefix sum over 1024-element blocks (handles up to 1,048,576 nodes).",
        params=(
            BufferParam("in_arr", "i32", readonly=True, restrict=True),
            BufferParam("out_arr", "i32", readonly=False, restrict=True),
            ScalarParam("m_len", "i32"),
            BufferParam("blk_sums", "i32", readonly=False, restrict=True),
            BufferParam("d_valid", "i32", readonly=True, restrict=True),
        ),
        shared_buffers=(SharedBuffer("sm_w", "i32", 8),),
        body=tuple(scan_body),
        launch_bounds=(256,),
        workgroup_size=(256, 1, 1),
    )

    # 5. tcsr_apply_scan_and_cursor
    k_apply = KernelFunc(
        name=f"{prefix}tcsr_apply_scan_and_cursor",
        params=(
            BufferParam("row_ptr", "i32", readonly=False, restrict=True),
            BufferParam("cursor", "i32", readonly=False, restrict=True),
            ScalarParam("m_len", "i32"),
            BufferParam("blk_pfx", "i32", readonly=True, restrict=True),
            BufferParam("d_valid", "i32", readonly=False, restrict=True),
            BufferParam("d_heavy_rows", "i32", readonly=False, restrict=True),
        ),
        body=(
            IfStmt(
                BinaryOp("==", Load("d_valid", c0, "i32"), c0, "bool"),
                (ReturnStmt(),),
                uniform=True,
            ),
            Let("n_nodes", "i32", BinaryOp("-", Var("m_len", "i32"), c1, "i32")),
            Let("bid", "i32", IntrinsicIdx("block_id", 0, "i32")),
            Let(
                "pfx",
                "i32",
                SelectOp(
                    BinaryOp(
                        "&&",
                        UnaryOp("not", IsNull("blk_pfx"), "bool"),
                        BinaryOp(">", Var("bid", "i32"), c0, "bool"),
                        "bool",
                    ),
                    Load("blk_pfx", Var("bid", "i32"), "i32"),
                    c0,
                    "i32",
                ),
            ),
            Let(
                "base",
                "i32",
                BinaryOp(
                    "+",
                    BinaryOp("*", Var("bid", "i32"), Const(1024, "i32"), "i32"),
                    BinaryOp(
                        "*", IntrinsicIdx("thread_id", 0, "i32"), Const(4, "i32"), "i32"
                    ),
                    "i32",
                ),
            ),
            ForLoop(
                "k",
                c0,
                Const(4, "i32"),
                (
                    Let(
                        "idx",
                        "i32",
                        BinaryOp("+", Var("base", "i32"), Var("k", "i32"), "i32"),
                    ),
                    IfStmt(
                        BinaryOp("<", Var("idx", "i32"), Var("m_len", "i32"), "bool"),
                        (
                            Let("deg", "i32", Load("cursor", Var("idx", "i32"), "i32")),
                            Let(
                                "v",
                                "i32",
                                BinaryOp(
                                    "+",
                                    Load("row_ptr", Var("idx", "i32"), "i32"),
                                    Var("pfx", "i32"),
                                    "i32",
                                ),
                            ),
                            Store("row_ptr", Var("idx", "i32"), Var("v", "i32")),
                            Store("cursor", Var("idx", "i32"), Var("v", "i32")),
                            IfStmt(
                                BinaryOp(
                                    "&&",
                                    BinaryOp(
                                        "<",
                                        Var("idx", "i32"),
                                        Var("n_nodes", "i32"),
                                        "bool",
                                    ),
                                    BinaryOp(
                                        ">",
                                        Var("deg", "i32"),
                                        Const(heavy_deg, "i32"),
                                        "bool",
                                    ),
                                    "bool",
                                ),
                                (
                                    DeclVar("hpos", "i32", c0),
                                    AtomicOp(
                                        "add",
                                        "d_valid",
                                        c1,
                                        c1,
                                        dst="hpos",
                                        dtype="i32",
                                    ),
                                    Store(
                                        "d_heavy_rows",
                                        Var("hpos", "i32"),
                                        Var("idx", "i32"),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
                step=c1,
                var_dtype="i32",
                unroll=True,
            ),
        ),
        launch_bounds=(256,),
        workgroup_size=(256, 1, 1),
    )

    # 6 & 7. tcsr_scatter_perm_i32 / tcsr_scatter_perm_i64
    def _build_scatter_perm(idx_dt: ScalarType, suf: str) -> KernelFunc:
        return KernelFunc(
            name=f"{prefix}tcsr_scatter_perm_{suf}",
            params=(
                BufferParam("map_idx", idx_dt, readonly=True, restrict=True),
                ScalarParam("n_edges", "i64"),
                ScalarParam("n_nodes", "i32"),
                BufferParam("cursor", "i32", readonly=False, restrict=True),
                BufferParam("perm", "i32", readonly=False, restrict=True),
                BufferParam("d_valid", "i32", readonly=True, restrict=True),
            ),
            body=(
                IfStmt(
                    BinaryOp("==", Load("d_valid", c0, "i32"), c0, "bool"),
                    (ReturnStmt(),),
                    uniform=True,
                ),
                Let(
                    "e",
                    "i64",
                    BinaryOp(
                        "+",
                        BinaryOp(
                            "*",
                            IntrinsicIdx("block_id", 0, "i64"),
                            Const(256, "i64"),
                            "i64",
                        ),
                        IntrinsicIdx("thread_id", 0, "i64"),
                        "i64",
                    ),
                ),
                IfStmt(
                    BinaryOp(">=", Var("e", "i64"), Var("n_edges", "i64"), "bool"),
                    (ReturnStmt(),),
                ),
                Let(
                    "d",
                    "i64",
                    CastOp(
                        Load("map_idx", Var("e", "i64"), idx_dt, readonly_cache=True),
                        "i64",
                    ),
                ),
                IfStmt(
                    BinaryOp(
                        "&&",
                        BinaryOp(">=", Var("d", "i64"), c0_64, "bool"),
                        BinaryOp(
                            "<",
                            Var("d", "i64"),
                            CastOp(Var("n_nodes", "i32"), "i64"),
                            "bool",
                        ),
                        "bool",
                    ),
                    (
                        DeclVar("pos", "i32", c0),
                        AtomicOp(
                            "add",
                            "cursor",
                            CastOp(Var("d", "i64"), "i32"),
                            c1,
                            dst="pos",
                            dtype="i32",
                        ),
                        Store(
                            "perm", Var("pos", "i32"), CastOp(Var("e", "i64"), "i32")
                        ),
                    ),
                ),
            ),
            launch_bounds=(256,),
            workgroup_size=(256, 1, 1),
        )

    kernels = (
        k_init,
        _build_hist("i32", "i32"),
        _build_hist("i64", "i64"),
        k_excl_scan,
        k_apply,
        _build_scatter_perm("i32", "i32"),
        _build_scatter_perm("i64", "i64"),
    )
    for k in kernels:
        verify_kernel(k)
    return kernels


def emit_tcsr_builder_kernels_via_low_ir(
    prefix: str,
    *,
    max_nodes: int,
    heavy_deg: int,
) -> str:
    """Emit all verified transpose-CSR builder CUDA kernels via ``low_ir``."""
    kernels = build_tcsr_builder_kernels(
        prefix, max_nodes=max_nodes, heavy_deg=heavy_deg
    )
    return "\n" + "\n".join(emit_cuda_kernel(k).rstrip("\n") for k in kernels) + "\n"


__all__ = [
    "build_auto_csr_scan_blk_kernel",
    "build_tcsr_builder_kernels",
    "emit_auto_csr_scan_blk_via_low_ir",
    "emit_tcsr_builder_kernels_via_low_ir",
]
