"""Verified ``low_ir`` kernel builders for runtime-shape AOT CUDA codegen.

Replaces hand-written CUDA C++ kernel strings in
:mod:`generative_compiler.tensor.runtime_aot_cuda` with domain-agnostic,
type-verified :class:`~generative_compiler.low_ir.KernelFunc` ASTs lowered
through :func:`~generative_compiler.low_ir.emit_cuda_kernel`.
"""

from __future__ import annotations

import ast
from fractions import Fraction
from typing import TYPE_CHECKING

from ..low_ir import (
    Assign,
    AtomicAdd,
    AtomicOp,
    Barrier,
    BinaryOp,
    BufferParam,
    CastOp,
    Const,
    DeclVar,
    Expr,
    ForLoop,
    IfStmt,
    IntrinsicIdx,
    KernelFunc,
    Let,
    Load,
    MathCall,
    ReturnStmt,
    ScalarParam,
    ScalarType,
    SelectOp,
    SharedBuffer,
    Stmt,
    Store,
    UnaryOp,
    Var,
    WarpReduce,
    emit_cuda_kernel,
    verify_kernel,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def _scalar_dtype(scalar_type: str) -> ScalarType:
    if scalar_type == "double":
        return "f64"
    if scalar_type == "float":
        return "f32"
    raise ValueError(f"unsupported CUDA AOT scalar_type: {scalar_type!r}")


def _emit_verified_static_cuda(kernel: KernelFunc) -> str:
    """Verify a ``KernelFunc`` and emit it as a ``static __global__`` CUDA kernel."""
    verify_kernel(kernel)
    return emit_cuda_kernel(kernel, static_linkage=True).rstrip("\n")


def _parse_u64_dim_expr(expr_str: str, allowed_vars: frozenset[str]) -> Expr:
    """Parse a simple symbolic unsigned integer dimension expression into ``low_ir``."""
    tree = ast.parse(expr_str, mode="eval").body

    def _conv(node: ast.AST) -> Expr:
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return Const(int(node.value), "u64")
        if isinstance(node, ast.Name):
            if node.id not in allowed_vars:
                raise ValueError(
                    f"unknown symbolic dimension identifier {node.id!r} in {expr_str!r}"
                )
            return Var(node.id, "u64")
        if isinstance(node, ast.BinOp):
            op_map: dict[type[ast.operator], str] = {
                ast.Add: "+",
                ast.Sub: "-",
                ast.Mult: "*",
                ast.FloorDiv: "/",
                ast.Div: "/",
                ast.Mod: "%",
            }
            op_str = op_map.get(type(node.op))
            if op_str is None:
                raise ValueError(
                    f"unsupported operator {type(node.op).__name__} in {expr_str!r}"
                )
            return BinaryOp(op_str, _conv(node.left), _conv(node.right), "u64")
        raise ValueError(
            f"unsupported dimension expression node {type(node).__name__} in {expr_str!r}"
        )

    return _conv(tree)


def _block_reduce_256_stmts(
    src_var: str,
    dst_var: str,
    dt: ScalarType,
    *,
    warp_sums_buf: str = "warp_sums",
) -> tuple[Stmt, ...]:
    """Build verified 256-thread block sum reduction using warp shuffle + shared memory."""
    tid_x = IntrinsicIdx("thread_id", 0, "u32")
    lane = IntrinsicIdx("lane_id", 0, "u32")
    warp = IntrinsicIdx("warp_id", 0, "u32")
    return (
        DeclVar("_br_wsum", dt, Const(0.0, dt)),
        WarpReduce("sum", src_var, "_br_wsum", width=32, dtype=dt),
        IfStmt(
            BinaryOp("==", lane, Const(0, "u32"), "bool"),
            (Store(warp_sums_buf, warp, Var("_br_wsum", dt), memspace="shared"),),
        ),
        Barrier("block_sync"),
        DeclVar(
            "_br_val",
            dt,
            SelectOp(
                BinaryOp("<", tid_x, Const(8, "u32"), "bool"),
                Load(warp_sums_buf, lane, dt, memspace="shared"),
                Const(0.0, dt),
                dt,
            ),
        ),
        DeclVar(dst_var, dt, Const(0.0, dt)),
        WarpReduce("sum", "_br_val", dst_var, width=8, dtype=dt),
    )


def build_aot_helper_kernels(scalar_type: str) -> tuple[KernelFunc, ...]:
    """Build all 13 runtime-shape AOT CUDA helper kernels as verified ``KernelFunc`` ASTs."""
    dt = _scalar_dtype(scalar_type)
    zero = Const(0.0, dt)
    one = Const(1.0, dt)
    gid_u64 = IntrinsicIdx("global_id", 0, "u64")
    stride_u64 = BinaryOp(
        "*",
        IntrinsicIdx("grid_dim", 0, "u64"),
        IntrinsicIdx("block_dim", 0, "u64"),
        "u64",
    )
    tid_x = IntrinsicIdx("thread_id", 0, "u32")
    tid_y = IntrinsicIdx("thread_id", 1, "u32")

    # 1. reduce_sum_all_kernel
    k_reduce_all = KernelFunc(
        name="reduce_sum_all_kernel",
        params=(
            BufferParam("a0", dt, readonly=True, restrict=False),
            BufferParam("out", dt, readonly=False, restrict=False),
            ScalarParam("aot_n", "u64"),
        ),
        shared_buffers=(SharedBuffer("warp_sums", dt, 8),),
        body=(
            DeclVar("sum", dt, zero),
            Let("tid", "u64", gid_u64),
            Let("stride", "u64", stride_u64),
            ForLoop(
                "i",
                Var("tid", "u64"),
                Var("aot_n", "u64"),
                (
                    Assign(
                        "sum",
                        BinaryOp(
                            "+", Var("sum", dt), Load("a0", Var("i", "u64"), dt), dt
                        ),
                    ),
                ),
                step=Var("stride", "u64"),
                var_dtype="u64",
            ),
            *_block_reduce_256_stmts("sum", "block_sum", dt),
            IfStmt(
                BinaryOp("==", tid_x, Const(0, "u32"), "bool"),
                (AtomicAdd("out", Const(0, "u64"), Var("block_sum", dt)),),
            ),
        ),
        workgroup_size=(256, 1, 1),
    )

    # 2. fill_value_kernel
    k_fill_value = KernelFunc(
        name="fill_value_kernel",
        params=(
            BufferParam("out", dt, readonly=False, restrict=False),
            ScalarParam("n", "u64"),
            ScalarParam("val", dt),
        ),
        body=(
            Let("i", "u64", gid_u64),
            IfStmt(
                BinaryOp("<", Var("i", "u64"), Var("n", "u64"), "bool"),
                (Store("out", Var("i", "u64"), Var("val", dt)),),
            ),
        ),
        workgroup_size=(256, 1, 1),
    )

    # 3. identity_matrix_kernel
    k_identity = KernelFunc(
        name="identity_matrix_kernel",
        params=(
            BufferParam("out", dt, readonly=False, restrict=False),
            ScalarParam("n", "u64"),
        ),
        body=(
            Let("idx", "u64", gid_u64),
            IfStmt(
                BinaryOp(
                    "<",
                    Var("idx", "u64"),
                    BinaryOp("*", Var("n", "u64"), Var("n", "u64"), "u64"),
                    "bool",
                ),
                (
                    Store(
                        "out",
                        Var("idx", "u64"),
                        SelectOp(
                            BinaryOp(
                                "==",
                                BinaryOp(
                                    "/", Var("idx", "u64"), Var("n", "u64"), "u64"
                                ),
                                BinaryOp(
                                    "%", Var("idx", "u64"), Var("n", "u64"), "u64"
                                ),
                                "bool",
                            ),
                            one,
                            zero,
                            dt,
                        ),
                    ),
                ),
            ),
        ),
        workgroup_size=(256, 1, 1),
    )

    # 4. audit_finite_kernel (uses AtomicOp("exch") hardware primitive)
    k_audit_finite = KernelFunc(
        name="audit_finite_kernel",
        params=(
            BufferParam("data", dt, readonly=True, restrict=False),
            ScalarParam("n", "u64"),
            BufferParam("flag", "i32", readonly=False, restrict=False),
        ),
        body=(
            Let("i", "u64", gid_u64),
            IfStmt(
                BinaryOp(
                    "&&",
                    BinaryOp("<", Var("i", "u64"), Var("n", "u64"), "bool"),
                    UnaryOp(
                        "not",
                        MathCall(
                            "isfinite", (Load("data", Var("i", "u64"), dt),), "bool"
                        ),
                        "bool",
                    ),
                    "bool",
                ),
                (
                    AtomicOp(
                        "exch",
                        "flag",
                        Const(0, "i32"),
                        Const(1, "i32"),
                        dtype="i32",
                    ),
                ),
            ),
        ),
        workgroup_size=(256, 1, 1),
    )

    # 5. fill_from_scalar_kernel
    k_fill_scalar = KernelFunc(
        name="fill_from_scalar_kernel",
        params=(
            BufferParam("src", dt, readonly=True, restrict=True),
            BufferParam("dst", dt, readonly=False, restrict=True),
            ScalarParam("n", "u64"),
        ),
        body=(
            Let("i", "u64", gid_u64),
            IfStmt(
                BinaryOp("<", Var("i", "u64"), Var("n", "u64"), "bool"),
                (Store("dst", Var("i", "u64"), Load("src", Const(0, "u64"), dt)),),
            ),
        ),
        workgroup_size=(256, 1, 1),
    )

    # 6. broadcast_leading_kernel
    k_bcast_lead = KernelFunc(
        name="broadcast_leading_kernel",
        params=(
            BufferParam("src", dt, readonly=True, restrict=True),
            BufferParam("dst", dt, readonly=False, restrict=True),
            ScalarParam("n", "u64"),
            ScalarParam("repeat_inner", "u64"),
        ),
        body=(
            Let("i", "u64", gid_u64),
            IfStmt(
                BinaryOp("<", Var("i", "u64"), Var("n", "u64"), "bool"),
                (
                    Store(
                        "dst",
                        Var("i", "u64"),
                        Load(
                            "src",
                            BinaryOp(
                                "/", Var("i", "u64"), Var("repeat_inner", "u64"), "u64"
                            ),
                            dt,
                        ),
                    ),
                ),
            ),
        ),
        workgroup_size=(256, 1, 1),
    )

    # 7. broadcast_trailing_kernel
    k_bcast_trail = KernelFunc(
        name="broadcast_trailing_kernel",
        params=(
            BufferParam("src", dt, readonly=True, restrict=True),
            BufferParam("dst", dt, readonly=False, restrict=True),
            ScalarParam("n", "u64"),
            ScalarParam("inner", "u64"),
        ),
        body=(
            Let("i", "u64", gid_u64),
            IfStmt(
                BinaryOp("<", Var("i", "u64"), Var("n", "u64"), "bool"),
                (
                    Store(
                        "dst",
                        Var("i", "u64"),
                        Load(
                            "src",
                            BinaryOp("%", Var("i", "u64"), Var("inner", "u64"), "u64"),
                            dt,
                        ),
                    ),
                ),
            ),
        ),
        workgroup_size=(256, 1, 1),
    )

    # 8. transpose_32x32_batched_kernel (32x33 padded bank-conflict-free tile)
    k_transpose = KernelFunc(
        name="transpose_32x32_batched_kernel",
        doc="Coalesced 32x32 padded shared-memory batched transpose: (batch, rows, cols) -> (batch, cols, rows).",
        params=(
            BufferParam("src", dt, readonly=True, restrict=True),
            BufferParam("dst", dt, readonly=False, restrict=True),
            ScalarParam("batch", "u64"),
            ScalarParam("rows", "u64"),
            ScalarParam("cols", "u64"),
        ),
        shared_buffers=(SharedBuffer("tile", dt, 32 * 33),),
        body=(
            Let(
                "tiles_r",
                "u64",
                BinaryOp(
                    ">>",
                    BinaryOp("+", Var("rows", "u64"), Const(31, "u64"), "u64"),
                    Const(5, "u64"),
                    "u64",
                ),
            ),
            Let(
                "tiles_c",
                "u64",
                BinaryOp(
                    ">>",
                    BinaryOp("+", Var("cols", "u64"), Const(31, "u64"), "u64"),
                    Const(5, "u64"),
                    "u64",
                ),
            ),
            Let(
                "tiles_rc",
                "u64",
                BinaryOp("*", Var("tiles_r", "u64"), Var("tiles_c", "u64"), "u64"),
            ),
            Let(
                "total_tiles",
                "u64",
                BinaryOp("*", Var("batch", "u64"), Var("tiles_rc", "u64"), "u64"),
            ),
            Let(
                "rc",
                "u64",
                BinaryOp("*", Var("rows", "u64"), Var("cols", "u64"), "u64"),
            ),
            Let("tx", "u32", tid_x),
            Let("ty", "u32", tid_y),
            ForLoop(
                "t",
                IntrinsicIdx("block_id", 0, "u64"),
                Var("total_tiles", "u64"),
                (
                    DeclVar("b", "u64", Const(0, "u64")),
                    DeclVar("tr", "u64", Const(0, "u64")),
                    DeclVar("tc", "u64", Const(0, "u64")),
                    IfStmt(
                        BinaryOp(
                            "<=",
                            Var("total_tiles", "u64"),
                            Const(0xFFFF0000, "u64"),
                            "bool",
                        ),
                        (
                            Let("t32", "u32", CastOp(Var("t", "u64"), "u32")),
                            Let("trc32", "u32", CastOp(Var("tiles_rc", "u64"), "u32")),
                            Let("tc32", "u32", CastOp(Var("tiles_c", "u64"), "u32")),
                            Let(
                                "b32",
                                "u32",
                                BinaryOp(
                                    "/", Var("t32", "u32"), Var("trc32", "u32"), "u32"
                                ),
                            ),
                            Let(
                                "rem32",
                                "u32",
                                BinaryOp(
                                    "-",
                                    Var("t32", "u32"),
                                    BinaryOp(
                                        "*",
                                        Var("b32", "u32"),
                                        Var("trc32", "u32"),
                                        "u32",
                                    ),
                                    "u32",
                                ),
                            ),
                            Let(
                                "r32",
                                "u32",
                                BinaryOp(
                                    "/", Var("rem32", "u32"), Var("tc32", "u32"), "u32"
                                ),
                            ),
                            Assign("b", CastOp(Var("b32", "u32"), "u64")),
                            Assign("tr", CastOp(Var("r32", "u32"), "u64")),
                            Assign(
                                "tc",
                                CastOp(
                                    BinaryOp(
                                        "-",
                                        Var("rem32", "u32"),
                                        BinaryOp(
                                            "*",
                                            Var("r32", "u32"),
                                            Var("tc32", "u32"),
                                            "u32",
                                        ),
                                        "u32",
                                    ),
                                    "u64",
                                ),
                            ),
                        ),
                        else_body=(
                            Assign(
                                "b",
                                BinaryOp(
                                    "/", Var("t", "u64"), Var("tiles_rc", "u64"), "u64"
                                ),
                            ),
                            Let(
                                "rem",
                                "u64",
                                BinaryOp(
                                    "-",
                                    Var("t", "u64"),
                                    BinaryOp(
                                        "*",
                                        Var("b", "u64"),
                                        Var("tiles_rc", "u64"),
                                        "u64",
                                    ),
                                    "u64",
                                ),
                            ),
                            Assign(
                                "tr",
                                BinaryOp(
                                    "/", Var("rem", "u64"), Var("tiles_c", "u64"), "u64"
                                ),
                            ),
                            Assign(
                                "tc",
                                BinaryOp(
                                    "-",
                                    Var("rem", "u64"),
                                    BinaryOp(
                                        "*",
                                        Var("tr", "u64"),
                                        Var("tiles_c", "u64"),
                                        "u64",
                                    ),
                                    "u64",
                                ),
                            ),
                        ),
                    ),
                    Let(
                        "base",
                        "u64",
                        BinaryOp("*", Var("b", "u64"), Var("rc", "u64"), "u64"),
                    ),
                    Let(
                        "in_col",
                        "u64",
                        BinaryOp(
                            "+",
                            BinaryOp("<<", Var("tc", "u64"), Const(5, "u64"), "u64"),
                            CastOp(Var("tx", "u32"), "u64"),
                            "u64",
                        ),
                    ),
                    Let(
                        "in_row0",
                        "u64",
                        BinaryOp(
                            "+",
                            BinaryOp("<<", Var("tr", "u64"), Const(5, "u64"), "u64"),
                            CastOp(Var("ty", "u32"), "u64"),
                            "u64",
                        ),
                    ),
                    IfStmt(
                        BinaryOp("<", Var("in_col", "u64"), Var("cols", "u64"), "bool"),
                        (
                            ForLoop(
                                "k",
                                Const(0, "u32"),
                                Const(32, "u32"),
                                (
                                    Let(
                                        "r",
                                        "u64",
                                        BinaryOp(
                                            "+",
                                            Var("in_row0", "u64"),
                                            CastOp(Var("k", "u32"), "u64"),
                                            "u64",
                                        ),
                                    ),
                                    IfStmt(
                                        BinaryOp(
                                            "<",
                                            Var("r", "u64"),
                                            Var("rows", "u64"),
                                            "bool",
                                        ),
                                        (
                                            Store(
                                                "tile",
                                                BinaryOp(
                                                    "+",
                                                    BinaryOp(
                                                        "*",
                                                        BinaryOp(
                                                            "+",
                                                            Var("ty", "u32"),
                                                            Var("k", "u32"),
                                                            "u32",
                                                        ),
                                                        Const(33, "u32"),
                                                        "u32",
                                                    ),
                                                    Var("tx", "u32"),
                                                    "u32",
                                                ),
                                                Load(
                                                    "src",
                                                    BinaryOp(
                                                        "+",
                                                        Var("base", "u64"),
                                                        BinaryOp(
                                                            "+",
                                                            BinaryOp(
                                                                "*",
                                                                Var("r", "u64"),
                                                                Var("cols", "u64"),
                                                                "u64",
                                                            ),
                                                            Var("in_col", "u64"),
                                                            "u64",
                                                        ),
                                                        "u64",
                                                    ),
                                                    dt,
                                                ),
                                                memspace="shared",
                                            ),
                                        ),
                                    ),
                                ),
                                step=Const(8, "u32"),
                                var_dtype="u32",
                                unroll=True,
                            ),
                        ),
                    ),
                    Barrier("block_sync"),
                    Let(
                        "out_col",
                        "u64",
                        BinaryOp(
                            "+",
                            BinaryOp("<<", Var("tr", "u64"), Const(5, "u64"), "u64"),
                            CastOp(Var("tx", "u32"), "u64"),
                            "u64",
                        ),
                    ),
                    Let(
                        "out_row0",
                        "u64",
                        BinaryOp(
                            "+",
                            BinaryOp("<<", Var("tc", "u64"), Const(5, "u64"), "u64"),
                            CastOp(Var("ty", "u32"), "u64"),
                            "u64",
                        ),
                    ),
                    IfStmt(
                        BinaryOp(
                            "<", Var("out_col", "u64"), Var("rows", "u64"), "bool"
                        ),
                        (
                            ForLoop(
                                "k",
                                Const(0, "u32"),
                                Const(32, "u32"),
                                (
                                    Let(
                                        "c",
                                        "u64",
                                        BinaryOp(
                                            "+",
                                            Var("out_row0", "u64"),
                                            CastOp(Var("k", "u32"), "u64"),
                                            "u64",
                                        ),
                                    ),
                                    IfStmt(
                                        BinaryOp(
                                            "<",
                                            Var("c", "u64"),
                                            Var("cols", "u64"),
                                            "bool",
                                        ),
                                        (
                                            Store(
                                                "dst",
                                                BinaryOp(
                                                    "+",
                                                    Var("base", "u64"),
                                                    BinaryOp(
                                                        "+",
                                                        BinaryOp(
                                                            "*",
                                                            Var("c", "u64"),
                                                            Var("rows", "u64"),
                                                            "u64",
                                                        ),
                                                        Var("out_col", "u64"),
                                                        "u64",
                                                    ),
                                                    "u64",
                                                ),
                                                Load(
                                                    "tile",
                                                    BinaryOp(
                                                        "+",
                                                        BinaryOp(
                                                            "*",
                                                            Var("tx", "u32"),
                                                            Const(33, "u32"),
                                                            "u32",
                                                        ),
                                                        BinaryOp(
                                                            "+",
                                                            Var("ty", "u32"),
                                                            Var("k", "u32"),
                                                            "u32",
                                                        ),
                                                        "u32",
                                                    ),
                                                    dt,
                                                    memspace="shared",
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                                step=Const(8, "u32"),
                                var_dtype="u32",
                                unroll=True,
                            ),
                        ),
                    ),
                    Barrier("block_sync"),
                ),
                step=IntrinsicIdx("grid_dim", 0, "u64"),
                var_dtype="u64",
            ),
        ),
        workgroup_size=(32, 8, 1),
    )

    # 9. reduce_trailing_sum_kernel (warp-per-row)
    k_red_trail = KernelFunc(
        name="reduce_trailing_sum_kernel",
        doc="Warp-per-row coalesced reduction over trailing contiguous axes: (outer, inner) -> (outer).",
        params=(
            BufferParam("src", dt, readonly=True, restrict=True),
            BufferParam("dst", dt, readonly=False, restrict=True),
            ScalarParam("outer", "u64"),
            ScalarParam("inner", "u64"),
        ),
        body=(
            Let("lane", "u32", IntrinsicIdx("lane_id", 0, "u32")),
            Let("warp_id", "u64", BinaryOp(">>", gid_u64, Const(5, "u64"), "u64")),
            Let(
                "total_warps", "u64", BinaryOp(">>", stride_u64, Const(5, "u64"), "u64")
            ),
            ForLoop(
                "row",
                Var("warp_id", "u64"),
                Var("outer", "u64"),
                (
                    Let(
                        "row_off",
                        "u64",
                        BinaryOp("*", Var("row", "u64"), Var("inner", "u64"), "u64"),
                    ),
                    DeclVar("sum", dt, zero),
                    ForLoop(
                        "c",
                        CastOp(Var("lane", "u32"), "u64"),
                        Var("inner", "u64"),
                        (
                            Assign(
                                "sum",
                                BinaryOp(
                                    "+",
                                    Var("sum", dt),
                                    Load(
                                        "src",
                                        BinaryOp(
                                            "+",
                                            Var("row_off", "u64"),
                                            Var("c", "u64"),
                                            "u64",
                                        ),
                                        dt,
                                    ),
                                    dt,
                                ),
                            ),
                        ),
                        step=Const(32, "u64"),
                        var_dtype="u64",
                    ),
                    DeclVar("wsum", dt, zero),
                    WarpReduce("sum", "sum", "wsum", width=32, dtype=dt),
                    IfStmt(
                        BinaryOp("==", Var("lane", "u32"), Const(0, "u32"), "bool"),
                        (Store("dst", Var("row", "u64"), Var("wsum", dt)),),
                    ),
                ),
                step=Var("total_warps", "u64"),
                var_dtype="u64",
            ),
        ),
        workgroup_size=(256, 1, 1),
    )

    # 10. reduce_trailing_block_sum_kernel (block-per-row)
    k_red_trail_blk = KernelFunc(
        name="reduce_trailing_block_sum_kernel",
        doc="Block-per-row coalesced reduction over large trailing axes: (outer, inner) -> (outer).",
        params=(
            BufferParam("src", dt, readonly=True, restrict=True),
            BufferParam("dst", dt, readonly=False, restrict=True),
            ScalarParam("outer", "u64"),
            ScalarParam("inner", "u64"),
        ),
        shared_buffers=(SharedBuffer("warp_sums", dt, 8),),
        body=(
            ForLoop(
                "row",
                IntrinsicIdx("block_id", 0, "u64"),
                Var("outer", "u64"),
                (
                    Let(
                        "row_off",
                        "u64",
                        BinaryOp("*", Var("row", "u64"), Var("inner", "u64"), "u64"),
                    ),
                    DeclVar("sum", dt, zero),
                    ForLoop(
                        "c",
                        CastOp(tid_x, "u64"),
                        Var("inner", "u64"),
                        (
                            Assign(
                                "sum",
                                BinaryOp(
                                    "+",
                                    Var("sum", dt),
                                    Load(
                                        "src",
                                        BinaryOp(
                                            "+",
                                            Var("row_off", "u64"),
                                            Var("c", "u64"),
                                            "u64",
                                        ),
                                        dt,
                                    ),
                                    dt,
                                ),
                            ),
                        ),
                        step=Const(256, "u64"),
                        var_dtype="u64",
                    ),
                    *_block_reduce_256_stmts("sum", "block_sum", dt),
                    IfStmt(
                        BinaryOp("==", tid_x, Const(0, "u32"), "bool"),
                        (Store("dst", Var("row", "u64"), Var("block_sum", dt)),),
                    ),
                    # Synchronize before the next grid-stride iteration reuses warp_sums.
                    Barrier("block_sync"),
                ),
                step=IntrinsicIdx("grid_dim", 0, "u64"),
                var_dtype="u64",
            ),
        ),
        workgroup_size=(256, 1, 1),
    )

    # 11. reduce_leading_sum_kernel
    k_red_lead = KernelFunc(
        name="reduce_leading_sum_kernel",
        doc="Coalesced reduction over leading contiguous axes: (outer, inner) -> (inner).",
        params=(
            BufferParam("src", dt, readonly=True, restrict=True),
            BufferParam("dst", dt, readonly=False, restrict=True),
            ScalarParam("outer", "u64"),
            ScalarParam("inner", "u64"),
        ),
        body=(
            Let("tid", "u64", gid_u64),
            Let("stride", "u64", stride_u64),
            ForLoop(
                "col",
                Var("tid", "u64"),
                Var("inner", "u64"),
                (
                    DeclVar("sum", dt, zero),
                    ForLoop(
                        "r",
                        Const(0, "u64"),
                        Var("outer", "u64"),
                        (
                            Assign(
                                "sum",
                                BinaryOp(
                                    "+",
                                    Var("sum", dt),
                                    Load(
                                        "src",
                                        BinaryOp(
                                            "+",
                                            BinaryOp(
                                                "*",
                                                Var("r", "u64"),
                                                Var("inner", "u64"),
                                                "u64",
                                            ),
                                            Var("col", "u64"),
                                            "u64",
                                        ),
                                        dt,
                                    ),
                                    dt,
                                ),
                            ),
                        ),
                        step=Const(1, "u64"),
                        var_dtype="u64",
                    ),
                    Store("dst", Var("col", "u64"), Var("sum", dt)),
                ),
                step=Var("stride", "u64"),
                var_dtype="u64",
            ),
        ),
        workgroup_size=(256, 1, 1),
    )

    # 12. reduce_leading_split_sum_kernel (2D split-K)
    k_red_lead_split = KernelFunc(
        name="reduce_leading_split_sum_kernel",
        doc="2D split-K coalesced reduction over large leading axes when inner is narrow.",
        params=(
            BufferParam("src", dt, readonly=True, restrict=True),
            BufferParam("dst", dt, readonly=False, restrict=True),
            ScalarParam("outer", "u64"),
            ScalarParam("inner", "u64"),
        ),
        body=(
            Let("col", "u64", gid_u64),
            IfStmt(
                BinaryOp(">=", Var("col", "u64"), Var("inner", "u64"), "bool"),
                (ReturnStmt(),),
            ),
            Let("gy", "u64", IntrinsicIdx("grid_dim", 1, "u64")),
            Let(
                "chunk",
                "u64",
                BinaryOp(
                    "/",
                    BinaryOp(
                        "-",
                        BinaryOp("+", Var("outer", "u64"), Var("gy", "u64"), "u64"),
                        Const(1, "u64"),
                        "u64",
                    ),
                    Var("gy", "u64"),
                    "u64",
                ),
            ),
            Let(
                "r_begin",
                "u64",
                BinaryOp(
                    "*", IntrinsicIdx("block_id", 1, "u64"), Var("chunk", "u64"), "u64"
                ),
            ),
            Let(
                "r_end",
                "u64",
                SelectOp(
                    BinaryOp(
                        "&&",
                        BinaryOp(
                            "<", Var("r_begin", "u64"), Var("outer", "u64"), "bool"
                        ),
                        BinaryOp(
                            ">",
                            BinaryOp(
                                "-", Var("outer", "u64"), Var("r_begin", "u64"), "u64"
                            ),
                            Var("chunk", "u64"),
                            "u64",
                        ),
                        "bool",
                    ),
                    BinaryOp("+", Var("r_begin", "u64"), Var("chunk", "u64"), "u64"),
                    Var("outer", "u64"),
                    "u64",
                ),
            ),
            DeclVar("sum", dt, zero),
            ForLoop(
                "r",
                Var("r_begin", "u64"),
                Var("r_end", "u64"),
                (
                    Assign(
                        "sum",
                        BinaryOp(
                            "+",
                            Var("sum", dt),
                            Load(
                                "src",
                                BinaryOp(
                                    "+",
                                    BinaryOp(
                                        "*", Var("r", "u64"), Var("inner", "u64"), "u64"
                                    ),
                                    Var("col", "u64"),
                                    "u64",
                                ),
                                dt,
                            ),
                            dt,
                        ),
                    ),
                ),
                step=Const(1, "u64"),
                var_dtype="u64",
            ),
            IfStmt(
                BinaryOp("<", Var("r_begin", "u64"), Var("r_end", "u64"), "bool"),
                (AtomicAdd("dst", Var("col", "u64"), Var("sum", dt)),),
            ),
        ),
        workgroup_size=(256, 1, 1),
    )

    # 13. scale_inplace_kernel
    k_scale_inplace = KernelFunc(
        name="scale_inplace_kernel",
        params=(
            BufferParam("out", dt, readonly=False, restrict=False),
            ScalarParam("n", "u64"),
            ScalarParam("factor", dt),
        ),
        body=(
            Let("flat", "u64", gid_u64),
            IfStmt(
                BinaryOp("<", Var("flat", "u64"), Var("n", "u64"), "bool"),
                (
                    Store(
                        "out",
                        Var("flat", "u64"),
                        BinaryOp(
                            "*",
                            Load("out", Var("flat", "u64"), dt),
                            Var("factor", dt),
                            dt,
                        ),
                    ),
                ),
            ),
        ),
        workgroup_size=(256, 1, 1),
    )

    return (
        k_reduce_all,
        k_fill_value,
        k_identity,
        k_audit_finite,
        k_fill_scalar,
        k_bcast_lead,
        k_bcast_trail,
        k_transpose,
        k_red_trail,
        k_red_trail_blk,
        k_red_lead,
        k_red_lead_split,
        k_scale_inplace,
    )


def emit_aot_helper_cuda_kernels(scalar_type: str) -> dict[str, str]:
    """Emit all verified AOT CUDA helper kernels keyed by kernel name."""
    return {
        k.name: _emit_verified_static_cuda(k)
        for k in build_aot_helper_kernels(scalar_type)
    }


def emit_ordered_outer_sum_cuda_kernel(
    kernel_name: str,
    output_tail_labels: Sequence[int],
    label_dims: Mapping[int, str],
    dim_names: Sequence[str],
    scalar_type: str,
) -> str:
    """Build and emit a bit-exact ordered outer-product sum kernel via ``low_ir``.

    Uses ``rounding="rn"`` on ``BinaryOp`` so CUDA emits ``__dmul_rn`` /
    ``__dadd_rn`` (or ``__fmul_rn`` / ``__fadd_rn``) without FMA contraction,
    preserving signed-zero underflow bit-for-bit against unfused execution.
    """
    dt = _scalar_dtype(scalar_type)
    zero = Const(0.0, dt)
    dim_set = frozenset(dim_names)
    d_expr = {
        lbl: _parse_u64_dim_expr(expr_s, dim_set) for lbl, expr_s in label_dims.items()
    }

    body: list[Stmt] = [
        Let("_aot_flat", "u64", IntrinsicIdx("global_id", 0, "u64")),
        IfStmt(
            BinaryOp(">=", Var("_aot_flat", "u64"), Var("_aot_n", "u64"), "bool"),
            (ReturnStmt(),),
        ),
        DeclVar("_aot_rem", "u64", Var("_aot_flat", "u64")),
    ]
    for lbl in reversed(output_tail_labels):
        body.append(
            Let(
                f"_aot_l{lbl}",
                "u64",
                BinaryOp("%", Var("_aot_rem", "u64"), d_expr[lbl], "u64"),
            )
        )
        body.append(
            Assign(
                "_aot_rem",
                BinaryOp("/", Var("_aot_rem", "u64"), d_expr[lbl], "u64"),
            )
        )

    idx_a = BinaryOp(
        "+",
        BinaryOp(
            "*",
            BinaryOp(
                "+",
                BinaryOp("*", Var("_aot_q", "u64"), d_expr[1], "u64"),
                Var("_aot_l1", "u64"),
                "u64",
            ),
            d_expr[2],
            "u64",
        ),
        Var("_aot_l2", "u64"),
        "u64",
    )
    idx_b = BinaryOp(
        "+",
        BinaryOp(
            "*",
            BinaryOp(
                "+",
                BinaryOp("*", Var("_aot_q", "u64"), d_expr[3], "u64"),
                Var("_aot_l3", "u64"),
                "u64",
            ),
            d_expr[4],
            "u64",
        ),
        Var("_aot_l4", "u64"),
        "u64",
    )
    body.extend(
        (
            DeclVar("_aot_sum", dt, zero),
            ForLoop(
                "_aot_q",
                Const(0, "u64"),
                d_expr[0],
                (
                    Let("_aot_x", dt, Load("_aot_a", idx_a, dt)),
                    Let("_aot_y", dt, Load("_aot_b", idx_b, dt)),
                    Let(
                        "_aot_prod",
                        dt,
                        BinaryOp(
                            "*", Var("_aot_x", dt), Var("_aot_y", dt), dt, rounding="rn"
                        ),
                    ),
                    Let(
                        "_aot_term",
                        dt,
                        BinaryOp("+", zero, Var("_aot_prod", dt), dt, rounding="rn"),
                    ),
                    Assign(
                        "_aot_sum",
                        BinaryOp(
                            "+",
                            Var("_aot_sum", dt),
                            Var("_aot_term", dt),
                            dt,
                            rounding="rn",
                        ),
                    ),
                ),
                step=Const(1, "u64"),
                var_dtype="u64",
            ),
            Store("_aot_out", Var("_aot_flat", "u64"), Var("_aot_sum", dt)),
        )
    )

    kernel = KernelFunc(
        name=kernel_name,
        params=(
            BufferParam("_aot_a", dt, readonly=True, restrict=False),
            BufferParam("_aot_b", dt, readonly=True, restrict=False),
            BufferParam("_aot_out", dt, readonly=False, restrict=False),
            ScalarParam("_aot_n", "u64"),
            *(ScalarParam(d, "u64") for d in dim_names),
        ),
        body=tuple(body),
        workgroup_size=(256, 1, 1),
    )
    return _emit_verified_static_cuda(kernel)


def emit_elementwise_add_cuda_kernel(
    kernel_name: str,
    coeffs: Sequence[Fraction | float | tuple[int, int]],
    input_is_int64: Sequence[bool],
    scalar_type: str,
    *,
    accumulate_out: bool = False,
) -> str:
    """Build and emit a weighted linear-combination CUDA kernel via ``low_ir``."""
    dt = _scalar_dtype(scalar_type)
    flat = Var("flat", "u64")
    params: list[BufferParam | ScalarParam] = [
        BufferParam(
            f"a{i}",
            "i64" if is_i64 else dt,
            readonly=True,
            restrict=False,
        )
        for i, is_i64 in enumerate(input_is_int64)
    ]
    params.extend(
        (
            BufferParam("out", dt, readonly=False, restrict=False),
            ScalarParam("n", "u64"),
        )
    )

    terms: list[Expr] = []
    if accumulate_out:
        terms.append(Load("out", flat, dt))
    for i, (coeff, is_i64) in enumerate(zip(coeffs, input_is_int64, strict=True)):
        val_e: Expr = Load(f"a{i}", flat, "i64" if is_i64 else dt)
        if is_i64:
            val_e = CastOp(val_e, dt)
        coeff_val: Fraction | float = (
            Fraction(coeff[0], coeff[1]) if isinstance(coeff, tuple) else coeff
        )
        terms.append(BinaryOp("*", Const(coeff_val, dt), val_e, dt))

    acc: Expr = terms[0] if terms else Const(0.0, dt)
    for term in terms[1:]:
        acc = BinaryOp("+", acc, term, dt)

    kernel = KernelFunc(
        name=kernel_name,
        params=tuple(params),
        body=(
            Let("flat", "u64", IntrinsicIdx("global_id", 0, "u64")),
            IfStmt(
                BinaryOp("<", flat, Var("n", "u64"), "bool"),
                (Store("out", flat, acc),),
            ),
        ),
        workgroup_size=(256, 1, 1),
    )
    return _emit_verified_static_cuda(kernel)


def emit_elementwise_binary_cuda_kernel(
    kernel_name: str,
    op: str,
    scalar_type: str,
) -> str:
    """Build and emit an elementwise ``multiply`` or checked ``divide`` CUDA kernel."""
    dt = _scalar_dtype(scalar_type)
    flat = Var("flat", "u64")
    if op == "multiply":
        then_body: tuple[Stmt, ...] = (
            Store(
                "out",
                flat,
                BinaryOp("*", Load("a0", flat, dt), Load("a1", flat, dt), dt),
            ),
        )
    elif op == "divide":
        then_body = (
            Let("d", dt, Load("a1", flat, dt)),
            Store(
                "out",
                flat,
                SelectOp(
                    BinaryOp("==", Var("d", dt), Const(0.0, dt), "bool"),
                    Const(float("nan"), dt),
                    BinaryOp("/", Load("a0", flat, dt), Var("d", dt), dt),
                    dt,
                ),
            ),
        )
    else:
        raise ValueError(f"unsupported binary AOT op: {op!r}")

    kernel = KernelFunc(
        name=kernel_name,
        params=(
            BufferParam("a0", dt, readonly=True, restrict=False),
            BufferParam("a1", dt, readonly=True, restrict=False),
            BufferParam("out", dt, readonly=False, restrict=False),
            ScalarParam("n", "u64"),
        ),
        body=(
            Let("flat", "u64", IntrinsicIdx("global_id", 0, "u64")),
            IfStmt(BinaryOp("<", flat, Var("n", "u64"), "bool"), then_body),
        ),
        workgroup_size=(256, 1, 1),
    )
    return _emit_verified_static_cuda(kernel)


def emit_elementwise_unary_math_cuda_kernel(
    kernel_name: str,
    op: str,
    scalar_type: str,
) -> str:
    """Build and emit a domain-guarded ``sqrt`` / ``exp`` / ``log`` CUDA kernel."""
    dt = _scalar_dtype(scalar_type)
    flat = Var("flat", "u64")
    x = Var("x", dt)
    if op == "sqrt":
        cond: Expr = BinaryOp(">=", x, Const(0.0, dt), "bool")
    elif op == "log":
        cond = BinaryOp(">", x, Const(0.0, dt), "bool")
    elif op == "exp":
        cond = MathCall("isfinite", (x,), "bool")
    else:
        raise ValueError(f"unsupported unary AOT math op: {op!r}")

    kernel = KernelFunc(
        name=kernel_name,
        params=(
            BufferParam("a0", dt, readonly=True, restrict=False),
            BufferParam("out", dt, readonly=False, restrict=False),
            ScalarParam("n", "u64"),
        ),
        body=(
            Let("flat", "u64", IntrinsicIdx("global_id", 0, "u64")),
            IfStmt(
                BinaryOp("<", flat, Var("n", "u64"), "bool"),
                (
                    Let("x", dt, Load("a0", flat, dt)),
                    Store(
                        "out",
                        flat,
                        SelectOp(
                            cond, MathCall(op, (x,), dt), Const(float("nan"), dt), dt
                        ),
                    ),
                ),
            ),
        ),
        workgroup_size=(256, 1, 1),
    )
    return _emit_verified_static_cuda(kernel)
