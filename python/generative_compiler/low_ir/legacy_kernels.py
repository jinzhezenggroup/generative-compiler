"""Pure-AST legacy kernel builders lowered cleanly into ``low_ir``.

Provides stdlib-only (zero NumPy, zero ``RawStmt``) structured ``low_ir`` AST
builders for core legacy GPU/CPU compute kernels, each verified via
:func:`~generative_compiler.low_ir.verify.verify_kernel`, optimized via
:func:`~generative_compiler.low_ir.passes.optimize_kernel`, and portable across
CUDA C++, CPU C++17 / OpenMP, and WebGPU WGSL:

- :func:`build_tiled_transpose_kernel`: coalesced, bank-conflict-free shared
  memory 2D matrix transpose with uniform ``Barrier("block_sync")`` and exact
  non-multiple tail bounds checks.
- :func:`build_batched_axis_reduction_kernel`: general 3D
  ``(outer, reduce_dim, inner_dim) -> (outer, inner_dim)`` ``sum``/``max``/``min``
  reduction coalesced along ``inner_dim``.
- :func:`build_cubic_spline_1d_kernel`: clamped uniform-grid 1D cubic spline
  evaluator using Horner's rule (contracted to hardware FMAs by ``low_ir``).
- :func:`build_segmented_gather_scatter_kernel`: segmented ``gather``,
  atomic ``scatter_add``, and ``segment_broadcast`` kernels.
"""

from __future__ import annotations

import typing

if typing.TYPE_CHECKING:
    from fractions import Fraction

    from .schedule import TargetProfile

from .ir import (
    Assign,
    AtomicAdd,
    Barrier,
    BinaryOp,
    BufferParam,
    CastOp,
    Comment,
    Const,
    DeclVar,
    Expr,
    ForLoop,
    IfStmt,
    IntrinsicIdx,
    KernelFunc,
    KernelParam,
    Let,
    Load,
    MathCall,
    ScalarParam,
    ScalarType,
    SelectOp,
    SharedBuffer,
    Stmt,
    Store,
    Var,
    WarpReduceOp,
    is_float_type,
    is_int_type,
)
from .passes import optimize_kernel
from .verify import verify_kernel

SegmentedOpKind = typing.Literal["gather", "scatter_add", "segment_broadcast"]


def _i64_add(a: Expr, b: Expr) -> Expr:
    return BinaryOp("+", a, b, "i64")


def _i64_mul(a: Expr, b: Expr) -> Expr:
    return BinaryOp("*", a, b, "i64")


def _i64_div(a: Expr, b: Expr) -> Expr:
    return BinaryOp("/", a, b, "i64")


def _i64_mod(a: Expr, b: Expr) -> Expr:
    return BinaryOp("%", a, b, "i64")


def _i64_lt(a: Expr, b: Expr) -> Expr:
    return BinaryOp("<", a, b, "bool")


def _reduce_combine(op: WarpReduceOp, lhs: Expr, rhs: Expr, dtype: ScalarType) -> Expr:
    """Combine two reduction values without assuming float-only math intrinsics."""
    if op == "sum":
        return BinaryOp("+", lhs, rhs, dtype)
    if is_float_type(dtype):
        return MathCall(op, (lhs, rhs), dtype)
    cmp_op = ">" if op == "max" else "<"
    return SelectOp(BinaryOp(cmp_op, lhs, rhs, "bool"), lhs, rhs, dtype)


# ---------------------------------------------------------------------------
# 1. Tiled Bank-Conflict-Free 2D Matrix Transpose
# ---------------------------------------------------------------------------


def build_tiled_transpose_kernel(
    name: str,
    dtype: ScalarType,
    *,
    rows_sym: str = "M",
    cols_val: int,
    tile_dim: int = 16,
    smem_pad: int = 1,
    target: TargetProfile | None = None,
    verify: bool = True,
    optimize: bool = True,
) -> KernelFunc:
    """Build a coalesced, bank-conflict-free 2D tiled transpose ``KernelFunc``.

    Transposes row-major ``x[M, cols_val]`` into row-major ``out[cols_val, M]``
    using a padded shared-memory tile ``tile[tile_dim][tile_dim + smem_pad]``.
    Both the global load and transposed global store are unit-stride coalesced
    along ``thread_id.x``, and ``Barrier("block_sync")`` is placed unconditionally
    at top level so non-multiple ``(M, cols_val)`` shapes never deadlock.

    Parameters
    ----------
    name
        Kernel identifier.
    dtype
        Element scalar type (e.g. ``"f32"``, ``"f64"``, ``"i32"``, ``"i64"``).
    rows_sym
        Dynamic scalar parameter name for the input row count ``M``.
    cols_val
        Static input column count ``N > 0``.
    tile_dim
        Square CTA tile edge length (``tile_dim x tile_dim`` threads per CTA).
    smem_pad
        Shared-memory row stride padding to eliminate 32-bank conflicts.
    target
        Optional :class:`TargetProfile` for shared-memory and thread bounds checks.
    verify
        Run :func:`verify_kernel` before and after optimization.
    optimize
        Run :func:`optimize_kernel` on the constructed AST.
    """
    if cols_val <= 0:
        raise ValueError(f"cols_val must be positive, got {cols_val}")
    if tile_dim <= 0:
        raise ValueError(f"tile_dim must be positive, got {tile_dim}")
    if smem_pad < 0:
        raise ValueError(f"smem_pad must be non-negative, got {smem_pad}")
    num_threads = tile_dim * tile_dim
    if target is not None and num_threads > target.max_threads_per_block:
        raise ValueError(
            f"tile_dim^2 ({num_threads}) exceeds target max_threads_per_block "
            f"({target.max_threads_per_block})"
        )

    tile_stride = tile_dim + smem_pad
    tile_c = Const(tile_dim, "i64")
    stride_c = Const(tile_stride, "i64")
    cols_c = Const(cols_val, "i64")
    m_var = Var(rows_sym, "i64")

    tx = Var("_tx", "i64")
    ty = Var("_ty", "i64")
    bx = Var("_bx", "i64")
    by = Var("_by", "i64")
    in_row = Var("_in_row", "i64")
    in_col = Var("_in_col", "i64")
    out_row = Var("_out_row", "i64")
    out_col = Var("_out_col", "i64")

    params: tuple[KernelParam, ...] = (
        BufferParam("out", dtype, readonly=False),
        BufferParam("x", dtype, readonly=True),
        ScalarParam(rows_sym, "i64"),
    )
    shared_buffers = (SharedBuffer("tile", dtype, tile_dim * tile_stride, align=16),)

    body: tuple[Stmt, ...] = (
        Comment(
            f"Coalesced tiled 2D transpose: ({rows_sym}, {cols_val}) -> "
            f"({cols_val}, {rows_sym}), tile={tile_dim}x{tile_dim}, pad={smem_pad}"
        ),
        Let("_tx", "i64", CastOp(IntrinsicIdx("thread_id", 0, "i32"), "i64")),
        Let("_ty", "i64", CastOp(IntrinsicIdx("thread_id", 1, "i32"), "i64")),
        Let("_bx", "i64", CastOp(IntrinsicIdx("block_id", 0, "i32"), "i64")),
        Let("_by", "i64", CastOp(IntrinsicIdx("block_id", 1, "i32"), "i64")),
        # Phase 1: unit-stride coalesced load of x[in_row, in_col] into tile[ty, tx].
        Let("_in_col", "i64", _i64_add(_i64_mul(bx, tile_c), tx)),
        Let("_in_row", "i64", _i64_add(_i64_mul(by, tile_c), ty)),
        IfStmt(
            cond=BinaryOp(
                "&&",
                _i64_lt(in_row, m_var),
                _i64_lt(in_col, cols_c),
                "bool",
            ),
            then_body=(
                Store(
                    "tile",
                    _i64_add(_i64_mul(ty, stride_c), tx),
                    Load(
                        "x",
                        _i64_add(_i64_mul(in_row, cols_c), in_col),
                        dtype,
                        readonly_cache=True,
                    ),
                    memspace="shared",
                ),
            ),
            uniform=False,
        ),
        # Uniform block barrier outside any thread-divergent guard.
        Barrier("block_sync"),
        # Phase 2: unit-stride coalesced transposed store from tile[tx, ty] to out[out_row, out_col].
        Let("_out_row", "i64", _i64_add(_i64_mul(bx, tile_c), ty)),
        Let("_out_col", "i64", _i64_add(_i64_mul(by, tile_c), tx)),
        IfStmt(
            cond=BinaryOp(
                "&&",
                _i64_lt(out_row, cols_c),
                _i64_lt(out_col, m_var),
                "bool",
            ),
            then_body=(
                Store(
                    "out",
                    _i64_add(_i64_mul(out_row, m_var), out_col),
                    Load(
                        "tile",
                        _i64_add(_i64_mul(tx, stride_c), ty),
                        dtype,
                        memspace="shared",
                    ),
                ),
            ),
            uniform=False,
        ),
    )

    gx = Const((cols_val + tile_dim - 1) // tile_dim, "i64")
    gy = _i64_div(_i64_add(m_var, Const(tile_dim - 1, "i64")), tile_c)
    min_blocks = 2 if num_threads <= 512 else 1
    kernel = KernelFunc(
        name=name,
        params=params,
        body=body,
        shared_buffers=shared_buffers,
        launch_bounds=(num_threads, min_blocks),
        workgroup_size=(tile_dim, tile_dim, 1),
        grid_dims=(gx, gy, Const(1, "i64")),
        doc=f"Tiled 2D transpose (cols={cols_val}, tile={tile_dim}, pad={smem_pad})",
    )

    max_smem = target.max_shared_bytes if target is not None else None
    if verify:
        verify_kernel(kernel, max_shared_bytes=max_smem)
    if optimize:
        kernel, _ = optimize_kernel(kernel)
        if verify:
            verify_kernel(kernel, max_shared_bytes=max_smem)
    return kernel


# ---------------------------------------------------------------------------
# 2. General 3D Batched Axis Reduction: (outer, reduce_dim, inner_dim) -> (outer, inner_dim)
# ---------------------------------------------------------------------------


def build_batched_axis_reduction_kernel(
    name: str,
    dtype: ScalarType,
    *,
    outer_sym: str = "N",
    reduce_dim: int,
    inner_dim: int,
    op: WarpReduceOp = "sum",
    block_size: int = 128,
    target: TargetProfile | None = None,
    verify: bool = True,
    optimize: bool = True,
) -> KernelFunc:
    """Build a 3D batched axis reduction ``KernelFunc``.

    Reduces ``x[outer, reduce_dim, inner_dim]`` along axis 1 into
    ``out[outer, inner_dim]`` using ``op`` in ``{"sum", "max", "min"}``.
    Each thread exclusively computes one ``(o, i)`` output entry so memory
    accesses coalesce along ``inner_dim`` and require zero atomics. For
    ``max`` and ``min``, the accumulator initializes from ``r = 0`` so exact
    extremal values work across ``f32``, ``f64``, integers, and WGSL without
    sentinel-overflow hazards.
    """
    if reduce_dim <= 0:
        raise ValueError(f"reduce_dim must be positive, got {reduce_dim}")
    if inner_dim <= 0:
        raise ValueError(f"inner_dim must be positive, got {inner_dim}")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if op not in ("sum", "max", "min"):
        raise ValueError(f"unsupported reduction op: {op!r}")
    if target is not None and block_size > target.max_threads_per_block:
        raise ValueError(
            f"block_size ({block_size}) exceeds target max_threads_per_block "
            f"({target.max_threads_per_block})"
        )

    outer_var = Var(outer_sym, "i64")
    red_c = Const(reduce_dim, "i64")
    in_c = Const(inner_dim, "i64")
    plane_c = Const(reduce_dim * inner_dim, "i64")
    gid_var = Var("_gid", "i64")
    total_var = Var("_total", "i64")
    o_var = Var("_o", "i64")
    i_var = Var("_i", "i64")
    base_var = Var("_base", "i64")
    r_var = Var("_r", "i64")

    params: tuple[KernelParam, ...] = (
        BufferParam("out", dtype, readonly=False),
        BufferParam("x", dtype, readonly=True),
        ScalarParam(outer_sym, "i64"),
    )

    elem_idx = _i64_add(base_var, _i64_mul(r_var, in_c))
    if op == "sum":
        init_expr: Expr = Const(0.0 if is_float_type(dtype) else 0, dtype)
        loop_start = Const(0, "i64")
        update_stmt: Stmt = Assign(
            "_acc", Load("x", elem_idx, dtype, readonly_cache=True), "+="
        )
    else:
        # Seed max/min from r=0 to avoid non-finite or f32-narrowing sentinels.
        init_expr = Load("x", base_var, dtype, readonly_cache=True)
        loop_start = Const(1, "i64")
        update_stmt = Assign(
            "_acc",
            _reduce_combine(
                op,
                Var("_acc", dtype),
                Load("x", elem_idx, dtype, readonly_cache=True),
                dtype,
            ),
            "=",
        )

    inner_stmts: list[Stmt] = [
        Let("_o", "i64", _i64_div(gid_var, in_c)),
        Let("_i", "i64", _i64_mod(gid_var, in_c)),
        Let("_base", "i64", _i64_add(_i64_mul(o_var, plane_c), i_var)),
        DeclVar("_acc", dtype, init_expr),
    ]
    if op == "sum" or reduce_dim > 1:
        inner_stmts.append(
            ForLoop(
                var="_r",
                start=loop_start,
                stop=red_c,
                step=Const(1, "i64"),
                body=(update_stmt,),
            )
        )
    inner_stmts.append(Store("out", gid_var, Var("_acc", dtype)))

    body: tuple[Stmt, ...] = (
        Comment(
            f"Batched axis {op} reduction: ({outer_sym}, {reduce_dim}, {inner_dim}) -> "
            f"({outer_sym}, {inner_dim})"
        ),
        Let("_gid", "i64", IntrinsicIdx("global_id", 0, "i64")),
        Let("_total", "i64", _i64_mul(outer_var, in_c)),
        IfStmt(
            cond=_i64_lt(gid_var, total_var),
            then_body=tuple(inner_stmts),
            uniform=False,
        ),
    )

    gx = _i64_div(
        _i64_add(_i64_mul(outer_var, in_c), Const(block_size - 1, "i64")),
        Const(block_size, "i64"),
    )
    min_blocks = 2 if block_size <= 512 else 1
    kernel = KernelFunc(
        name=name,
        params=params,
        body=body,
        shared_buffers=(),
        launch_bounds=(block_size, min_blocks),
        workgroup_size=(block_size, 1, 1),
        grid_dims=(gx, Const(1, "i64"), Const(1, "i64")),
        doc=f"Batched axis {op} reduction (R={reduce_dim}, I={inner_dim})",
    )

    max_smem = target.max_shared_bytes if target is not None else None
    if verify:
        verify_kernel(kernel, max_shared_bytes=max_smem)
    if optimize:
        kernel, _ = optimize_kernel(kernel)
        if verify:
            verify_kernel(kernel, max_shared_bytes=max_smem)
    return kernel


# ---------------------------------------------------------------------------
# 3. Clamped Uniform-Grid 1D Cubic Spline Evaluator (Horner Form)
# ---------------------------------------------------------------------------


def build_cubic_spline_1d_kernel(
    name: str,
    dtype: ScalarType,
    *,
    n_sym: str = "N",
    channels: int,
    n_knots: int,
    grid_min: float | Fraction,
    grid_inv_h: float | Fraction,
    deriv: int = 0,
    block_size: int = 128,
    target: TargetProfile | None = None,
    verify: bool = True,
    optimize: bool = True,
) -> KernelFunc:
    """Build a clamped uniform-grid 1D cubic spline evaluator ``KernelFunc``.

    Evaluates ``out[i, ch]`` from query points ``x[i]`` and polynomial
    coefficient table ``coeffs[knot, ch, 4] = (a, b, c, d)`` using Horner's
    rule ``((d * u + c) * u + b) * u + a`` (or its 1st/2nd/3rd derivative when
    ``deriv`` is 1, 2, or 3). Queries outside ``[grid_min, grid_min + n_knots / grid_inv_h]``
    clamp cleanly to the boundary interval endpoints for ``deriv == 0`` (and
    evaluate to exact zero for ``deriv > 0``).
    """
    if not is_float_type(dtype):
        raise ValueError(f"cubic spline kernel requires floating dtype, got {dtype!r}")
    if channels <= 0:
        raise ValueError(f"channels must be positive, got {channels}")
    if n_knots <= 0:
        raise ValueError(f"n_knots must be positive, got {n_knots}")
    if float(grid_inv_h) <= 0.0:
        raise ValueError(f"grid_inv_h must be positive, got {grid_inv_h}")
    if deriv not in (0, 1, 2, 3):
        raise ValueError(f"deriv must be in (0, 1, 2, 3), got {deriv}")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if target is not None and block_size > target.max_threads_per_block:
        raise ValueError(
            f"block_size ({block_size}) exceeds target max_threads_per_block "
            f"({target.max_threads_per_block})"
        )

    n_var = Var(n_sym, "i64")
    ch_c = Const(channels, "i64")
    knots_c = Const(n_knots, "i64")
    last_knot_c = Const(n_knots - 1, "i64")
    knots_f = Const(float(n_knots), dtype)
    zero_f = Const(0.0, dtype)
    gmin_c = Const(float(grid_min), dtype)
    ginvh_c = Const(float(grid_inv_h), dtype)

    gid_var = Var("_gid", "i64")
    total_var = Var("_total", "i64")
    i_var = Var("_i", "i64")
    ch_var = Var("_ch", "i64")
    u_raw = Var("_u_raw", dtype)
    k_raw = Var("_k_raw", "i64")
    k_var = Var("_k", "i64")
    u_var = Var("_u", dtype)
    cbase = Var("_cbase", "i64")

    params: tuple[KernelParam, ...] = (
        BufferParam("out", dtype, readonly=False),
        BufferParam("x", dtype, readonly=True),
        BufferParam("coeffs", dtype, readonly=True),
        ScalarParam(n_sym, "i64"),
    )

    k_clamp = SelectOp(
        _i64_lt(k_raw, Const(0, "i64")),
        Const(0, "i64"),
        SelectOp(
            BinaryOp(">=", k_raw, knots_c, "bool"),
            last_knot_c,
            k_raw,
            "i64",
        ),
        "i64",
    )

    def _coeff_load(offset: int) -> Expr:
        idx = cbase if offset == 0 else _i64_add(cbase, Const(offset, "i64"))
        return Load("coeffs", idx, dtype, readonly_cache=True)

    if deriv == 0:
        u_clamped = Var("_u_clamped", dtype)
        # Horner evaluation ((d * u + c) * u + b) * u + a contracts into 3 FMAs.
        horner = BinaryOp(
            "+",
            BinaryOp(
                "*",
                BinaryOp(
                    "+",
                    BinaryOp(
                        "*",
                        BinaryOp(
                            "+",
                            BinaryOp("*", Var("_d", dtype), u_var, dtype),
                            Var("_c", dtype),
                            dtype,
                        ),
                        u_var,
                        dtype,
                    ),
                    Var("_b", dtype),
                    dtype,
                ),
                u_var,
                dtype,
            ),
            Var("_a", dtype),
            dtype,
        )
        eval_stmts: tuple[Stmt, ...] = (
            Let("_i", "i64", _i64_div(gid_var, ch_c)),
            Let("_ch", "i64", _i64_mod(gid_var, ch_c)),
            Let("_xv", dtype, Load("x", i_var, dtype, readonly_cache=True)),
            Let(
                "_u_raw",
                dtype,
                BinaryOp(
                    "*", BinaryOp("-", Var("_xv", dtype), gmin_c, dtype), ginvh_c, dtype
                ),
            ),
            Let(
                "_u_clamped",
                dtype,
                MathCall(
                    "min", (MathCall("max", (u_raw, zero_f), dtype), knots_f), dtype
                ),
            ),
            Let("_k_raw", "i64", CastOp(MathCall("floor", (u_clamped,), dtype), "i64")),
            Let("_k", "i64", k_clamp),
            Let("_u", dtype, BinaryOp("-", u_clamped, CastOp(k_var, dtype), dtype)),
            Let(
                "_cbase",
                "i64",
                _i64_mul(_i64_add(_i64_mul(k_var, ch_c), ch_var), Const(4, "i64")),
            ),
            Let("_a", dtype, _coeff_load(0)),
            Let("_b", dtype, _coeff_load(1)),
            Let("_c", dtype, _coeff_load(2)),
            Let("_d", dtype, _coeff_load(3)),
            Store("out", gid_var, horner),
        )
    else:
        inv_s = ginvh_c
        if deriv == 1:
            # (b + u * (2*c + 3*d*u)) * inv_h
            deriv_poly = BinaryOp(
                "*",
                BinaryOp(
                    "+",
                    Var("_b", dtype),
                    BinaryOp(
                        "*",
                        u_var,
                        BinaryOp(
                            "+",
                            BinaryOp("*", Const(2.0, dtype), Var("_c", dtype), dtype),
                            BinaryOp(
                                "*",
                                BinaryOp(
                                    "*", Const(3.0, dtype), Var("_d", dtype), dtype
                                ),
                                u_var,
                                dtype,
                            ),
                            dtype,
                        ),
                        dtype,
                    ),
                    dtype,
                ),
                inv_s,
                dtype,
            )
            coeff_lets: tuple[Stmt, ...] = (
                Let("_b", dtype, _coeff_load(1)),
                Let("_c", dtype, _coeff_load(2)),
                Let("_d", dtype, _coeff_load(3)),
            )
        elif deriv == 2:
            # (2*c + 6*d*u) * inv_h^2
            deriv_poly = BinaryOp(
                "*",
                BinaryOp(
                    "+",
                    BinaryOp("*", Const(2.0, dtype), Var("_c", dtype), dtype),
                    BinaryOp(
                        "*",
                        BinaryOp("*", Const(6.0, dtype), Var("_d", dtype), dtype),
                        u_var,
                        dtype,
                    ),
                    dtype,
                ),
                Const(float(grid_inv_h) ** 2, dtype),
                dtype,
            )
            coeff_lets = (
                Let("_c", dtype, _coeff_load(2)),
                Let("_d", dtype, _coeff_load(3)),
            )
        else:
            # 6*d * inv_h^3
            deriv_poly = BinaryOp(
                "*",
                BinaryOp("*", Const(6.0, dtype), Var("_d", dtype), dtype),
                Const(float(grid_inv_h) ** 3, dtype),
                dtype,
            )
            coeff_lets = (Let("_d", dtype, _coeff_load(3)),)

        ib_cond = BinaryOp(
            "&&",
            BinaryOp(">=", u_raw, zero_f, "bool"),
            BinaryOp("<", u_raw, knots_f, "bool"),
            "bool",
        )
        eval_stmts = (
            Let("_i", "i64", _i64_div(gid_var, ch_c)),
            Let("_ch", "i64", _i64_mod(gid_var, ch_c)),
            Let("_xv", dtype, Load("x", i_var, dtype, readonly_cache=True)),
            Let(
                "_u_raw",
                dtype,
                BinaryOp(
                    "*", BinaryOp("-", Var("_xv", dtype), gmin_c, dtype), ginvh_c, dtype
                ),
            ),
            DeclVar("_res", dtype, zero_f),
            IfStmt(
                cond=ib_cond,
                then_body=(
                    Let(
                        "_k_raw",
                        "i64",
                        CastOp(MathCall("floor", (u_raw,), dtype), "i64"),
                    ),
                    Let("_k", "i64", k_clamp),
                    Let("_u", dtype, BinaryOp("-", u_raw, CastOp(k_var, dtype), dtype)),
                    Let(
                        "_cbase",
                        "i64",
                        _i64_mul(
                            _i64_add(_i64_mul(k_var, ch_c), ch_var), Const(4, "i64")
                        ),
                    ),
                    *coeff_lets,
                    Assign("_res", deriv_poly, "="),
                ),
                uniform=False,
            ),
            Store("out", gid_var, Var("_res", dtype)),
        )

    body: tuple[Stmt, ...] = (
        Comment(
            f"Clamped 1D cubic spline (channels={channels}, knots={n_knots}, "
            f"deriv={deriv})"
        ),
        Let("_gid", "i64", IntrinsicIdx("global_id", 0, "i64")),
        Let("_total", "i64", _i64_mul(n_var, ch_c)),
        IfStmt(
            cond=_i64_lt(gid_var, total_var),
            then_body=eval_stmts,
            uniform=False,
        ),
    )

    gx = _i64_div(
        _i64_add(_i64_mul(n_var, ch_c), Const(block_size - 1, "i64")),
        Const(block_size, "i64"),
    )
    min_blocks = 2 if block_size <= 512 else 1
    kernel = KernelFunc(
        name=name,
        params=params,
        body=body,
        shared_buffers=(),
        launch_bounds=(block_size, min_blocks),
        workgroup_size=(block_size, 1, 1),
        grid_dims=(gx, Const(1, "i64"), Const(1, "i64")),
        doc=f"1D cubic spline evaluator (C={channels}, knots={n_knots}, deriv={deriv})",
    )

    max_smem = target.max_shared_bytes if target is not None else None
    if verify:
        verify_kernel(kernel, max_shared_bytes=max_smem)
    if optimize:
        kernel, _ = optimize_kernel(kernel)
        if verify:
            verify_kernel(kernel, max_shared_bytes=max_smem)
    return kernel


# ---------------------------------------------------------------------------
# 4. Segmented Gather, Atomic Scatter-Add, and Segment Broadcast
# ---------------------------------------------------------------------------


def build_segmented_gather_scatter_kernel(
    name: str,
    dtype: ScalarType,
    *,
    kind: SegmentedOpKind,
    n_elems_sym: str = "E",
    feature_dim: int,
    block_size: int = 128,
    index_dtype: ScalarType = "i64",
    target: TargetProfile | None = None,
    verify: bool = True,
    optimize: bool = True,
) -> KernelFunc:
    """Build pure-AST ``gather``, ``scatter_add``, or ``segment_broadcast`` kernels.

    - ``kind == "gather"``: ``out[e, c] = table[idx[e], c]``
      with params ``(out, table, idx, n_elems_sym)``.
    - ``kind == "scatter_add"``: ``atomicAdd(&out[idx[e], c], src[e, c])``
      with params ``(out, src, idx, n_elems_sym)``.
    - ``kind == "segment_broadcast"``: ``out[e, c] = node_feat[seg[e], c]``
      with params ``(out, node_feat, seg, n_elems_sym)``.
    """
    if kind not in ("gather", "scatter_add", "segment_broadcast"):
        raise ValueError(f"unsupported segmented op kind: {kind!r}")
    if feature_dim <= 0:
        raise ValueError(f"feature_dim must be positive, got {feature_dim}")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if not is_int_type(index_dtype):
        raise ValueError(f"index_dtype must be an integer type, got {index_dtype!r}")
    if kind == "scatter_add" and dtype not in ("f32", "f64", "i32", "u32"):
        raise ValueError(
            f"scatter_add requires atomic-capable dtype (f32/f64/i32/u32), got {dtype!r}"
        )
    if target is not None and block_size > target.max_threads_per_block:
        raise ValueError(
            f"block_size ({block_size}) exceeds target max_threads_per_block "
            f"({target.max_threads_per_block})"
        )

    n_var = Var(n_elems_sym, "i64")
    fdim_c = Const(feature_dim, "i64")
    gid_var = Var("_gid", "i64")
    total_var = Var("_total", "i64")
    e_var = Var("_e", "i64")
    c_var = Var("_c", "i64")
    row_var = Var("_row", "i64")

    if kind == "gather":
        src_buf, idx_buf = "table", "idx"
    elif kind == "scatter_add":
        src_buf, idx_buf = "src", "idx"
    else:
        src_buf, idx_buf = "node_feat", "seg"

    params: tuple[KernelParam, ...] = (
        BufferParam("out", dtype, readonly=False),
        BufferParam(src_buf, dtype, readonly=True),
        BufferParam(idx_buf, index_dtype, readonly=True),
        ScalarParam(n_elems_sym, "i64"),
    )

    raw_idx_expr: Expr = Load(idx_buf, e_var, index_dtype, readonly_cache=True)
    row_expr: Expr = (
        raw_idx_expr if index_dtype == "i64" else CastOp(raw_idx_expr, "i64")
    )
    mapped_flat = _i64_add(_i64_mul(row_var, fdim_c), c_var)

    if kind == "scatter_add":
        op_stmt: Stmt = AtomicAdd(
            "out",
            mapped_flat,
            Load(src_buf, gid_var, dtype, readonly_cache=True),
        )
    else:
        op_stmt = Store(
            "out",
            gid_var,
            Load(src_buf, mapped_flat, dtype, readonly_cache=True),
        )

    body: tuple[Stmt, ...] = (
        Comment(f"Segmented {kind}: E={n_elems_sym}, feature_dim={feature_dim}"),
        Let("_gid", "i64", IntrinsicIdx("global_id", 0, "i64")),
        Let("_total", "i64", _i64_mul(n_var, fdim_c)),
        IfStmt(
            cond=_i64_lt(gid_var, total_var),
            then_body=(
                Let("_e", "i64", _i64_div(gid_var, fdim_c)),
                Let("_c", "i64", _i64_mod(gid_var, fdim_c)),
                Let("_row", "i64", row_expr),
                op_stmt,
            ),
            uniform=False,
        ),
    )

    gx = _i64_div(
        _i64_add(_i64_mul(n_var, fdim_c), Const(block_size - 1, "i64")),
        Const(block_size, "i64"),
    )
    min_blocks = 2 if block_size <= 512 else 1
    kernel = KernelFunc(
        name=name,
        params=params,
        body=body,
        shared_buffers=(),
        launch_bounds=(block_size, min_blocks),
        workgroup_size=(block_size, 1, 1),
        grid_dims=(gx, Const(1, "i64"), Const(1, "i64")),
        doc=f"Segmented {kind} (feature_dim={feature_dim})",
    )

    max_smem = target.max_shared_bytes if target is not None else None
    if verify:
        verify_kernel(kernel, max_shared_bytes=max_smem)
    if optimize:
        kernel, _ = optimize_kernel(kernel)
        if verify:
            verify_kernel(kernel, max_shared_bytes=max_smem)
    return kernel


__all__ = [
    "SegmentedOpKind",
    "build_batched_axis_reduction_kernel",
    "build_cubic_spline_1d_kernel",
    "build_segmented_gather_scatter_kernel",
    "build_tiled_transpose_kernel",
]
