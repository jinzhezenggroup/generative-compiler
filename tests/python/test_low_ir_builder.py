"""Tests for the ergonomic ``generative_compiler.low_ir.builder`` API."""

from __future__ import annotations

import shutil
import subprocess
import sys
from fractions import Fraction
from typing import TYPE_CHECKING

import pytest
from generative_compiler.low_ir import (
    AMD_MI300X_CAPABILITIES,
    AMD_RDNA3_CAPABILITIES,
    APPLE_M3_CAPABILITIES,
    AtomicAdd,
    AtomicOp,
    BinaryOp,
    BitCastOp,
    BufferParam,
    BufRef,
    CastOp,
    Const,
    FmaOp,
    ForLoop,
    IfStmt,
    IntrinsicIdx,
    IsNull,
    KernelBuilder,
    KernelFunc,
    Let,
    Load,
    LowIrModule,
    LowIrVerificationError,
    MathCall,
    ReturnStmt,
    ScalarParam,
    SelectOp,
    Store,
    UnaryOp,
    Val,
    Var,
    VectorLoad,
    WarpBallot,
    WarpReduce,
    WarpScan,
    WarpShuffle,
    WarpVote,
    WhileLoop,
    as_expr,
    compile_low_ir_for_target,
    const,
    emit_low_ir_dual_header,
    optimize_kernel,
    verify_kernel,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_val_arithmetic_bitwise_and_reflected_coercion() -> None:
    """Verify Val arithmetic, bitwise, unary, reflected ops, and literal coercion."""
    xf = Val(Var("x", "f32"))
    yf = Val(Var("y", "f32"))
    xi = Val(Var("i", "i32"))
    xu = Val(Var("u", "u32"))

    assert xf.expr == Var("x", "f32")
    assert xf.dtype == "f32"
    assert xf == Val(Var("x", "f32"))
    assert xf != yf
    assert hash(xf) == hash(Var("x", "f32"))
    assert const(3.5, "f32").expr == Const(3.5, "f32")
    assert Val.const(7, "i64").expr == Const(7, "i64")
    assert as_expr(True) == Const(True, "bool")
    assert as_expr(4) == Const(4, "i32")
    assert as_expr(1.25) == Const(1.25, "f64")
    assert as_expr(Fraction(1, 2), "f32") == Const(Fraction(1, 2), "f32")
    assert as_expr(1, "f32") == Const(1.0, "f32")
    assert as_expr(True, "i32") == Const(1, "i32")

    # Arithmetic + auto-coercion of Python ints/floats on both sides
    assert (xf + 2).expr == BinaryOp("+", Var("x", "f32"), Const(2.0, "f32"), "f32")
    assert (2 + xf).expr == BinaryOp("+", Const(2.0, "f32"), Var("x", "f32"), "f32")
    assert (xf - 1.5).expr == BinaryOp("-", Var("x", "f32"), Const(1.5, "f32"), "f32")
    assert (1.5 - xf).expr == BinaryOp("-", Const(1.5, "f32"), Var("x", "f32"), "f32")
    assert (xf * yf).expr == BinaryOp("*", Var("x", "f32"), Var("y", "f32"), "f32")
    assert (3 * xf).expr == BinaryOp("*", Const(3.0, "f32"), Var("x", "f32"), "f32")
    assert (xf / 4).expr == BinaryOp("/", Var("x", "f32"), Const(4.0, "f32"), "f32")
    assert (1.0 / xf).expr == BinaryOp("/", Const(1.0, "f32"), Var("x", "f32"), "f32")
    assert (xi // 4).expr == BinaryOp("/", Var("i", "i32"), Const(4, "i32"), "i32")
    assert (8 // xi).expr == BinaryOp("/", Const(8, "i32"), Var("i", "i32"), "i32")
    assert (xf // 2.0).expr == MathCall(
        "floor",
        (BinaryOp("/", Var("x", "f32"), Const(2.0, "f32"), "f32"),),
        "f32",
    )
    assert (xi % 32).expr == BinaryOp("%", Var("i", "i32"), Const(32, "i32"), "i32")
    assert (32 % xi).expr == BinaryOp("%", Const(32, "i32"), Var("i", "i32"), "i32")

    # Strict round-to-nearest-even helpers
    assert xf.add(yf, rounding="rn").expr == BinaryOp(
        "+", Var("x", "f32"), Var("y", "f32"), "f32", rounding="rn"
    )
    assert xf.sub(yf, rounding="rn").expr == BinaryOp(
        "-", Var("x", "f32"), Var("y", "f32"), "f32", rounding="rn"
    )
    assert xf.mul(yf, rounding="rn").expr == BinaryOp(
        "*", Var("x", "f32"), Var("y", "f32"), "f32", rounding="rn"
    )
    assert xf.div(yf, rounding="rn").expr == BinaryOp(
        "/", Var("x", "f32"), Var("y", "f32"), "f32", rounding="rn"
    )

    # Bitwise + reflected bitwise
    assert (xu & 0xFF).expr == BinaryOp("&", Var("u", "u32"), Const(0xFF, "u32"), "u32")
    assert (0xFF & xu).expr == BinaryOp("&", Const(0xFF, "u32"), Var("u", "u32"), "u32")
    assert (xu | 1).expr == BinaryOp("|", Var("u", "u32"), Const(1, "u32"), "u32")
    assert (1 | xu).expr == BinaryOp("|", Const(1, "u32"), Var("u", "u32"), "u32")
    assert (xu ^ 3).expr == BinaryOp("^", Var("u", "u32"), Const(3, "u32"), "u32")
    assert (3 ^ xu).expr == BinaryOp("^", Const(3, "u32"), Var("u", "u32"), "u32")
    assert (xu << 2).expr == BinaryOp("<<", Var("u", "u32"), Const(2, "u32"), "u32")
    assert (1 << xu).expr == BinaryOp("<<", Const(1, "u32"), Var("u", "u32"), "u32")
    assert (xu >> 1).expr == BinaryOp(">>", Var("u", "u32"), Const(1, "u32"), "u32")
    assert (16 >> xu).expr == BinaryOp(">>", Const(16, "u32"), Var("u", "u32"), "u32")

    # Unary ops
    assert (-xf).expr == UnaryOp("neg", Var("x", "f32"), "f32")
    assert (+xf) == xf
    assert (~xu).expr == UnaryOp("bit_not", Var("u", "u32"), "u32")
    assert abs(xf).expr == UnaryOp("abs", Var("x", "f32"), "f32")

    # Python bool conversion is forbidden so `if v < n:` fails loudly
    with pytest.raises(TypeError, match="cannot be evaluated as a Python bool"):
        bool(xf < yf)

    # Unsupported operand types raise TypeError via NotImplemented
    with pytest.raises(TypeError):
        _ = xf + "bad"  # type: ignore[operator]


def test_val_comparisons_logic_and_helpers() -> None:
    """Verify ordering, logical, cast, bitcast, FMA, select, math, and is_null helpers."""
    x = Val(Var("x", "f32"))
    y = Val(Var("y", "f32"))
    u = Val(Var("u", "u32"))

    # Comparisons and logic
    assert (x < y).expr == BinaryOp("<", Var("x", "f32"), Var("y", "f32"), "bool")
    assert (x <= 1.0).expr == BinaryOp("<=", Var("x", "f32"), Const(1.0, "f32"), "bool")
    assert (x > 0).expr == BinaryOp(">", Var("x", "f32"), Const(0.0, "f32"), "bool")
    assert (0 < x).expr == BinaryOp(">", Var("x", "f32"), Const(0.0, "f32"), "bool")
    assert (x >= y).expr == BinaryOp(">=", Var("x", "f32"), Var("y", "f32"), "bool")
    assert x.eq(0.0).expr == BinaryOp("==", Var("x", "f32"), Const(0.0, "f32"), "bool")
    assert x.ne(y).expr == BinaryOp("!=", Var("x", "f32"), Var("y", "f32"), "bool")

    p = x > 0.0
    q = y < 1.0
    assert p.and_(q).expr == BinaryOp("&&", p.expr, q.expr, "bool")
    assert p.or_(q).expr == BinaryOp("||", p.expr, q.expr, "bool")
    assert p.not_().expr == UnaryOp("not", p.expr, "bool")

    # Cast, bitcast, FMA, select
    assert x.cast("f64").expr == CastOp(Var("x", "f32"), "f64")
    assert x.cast("f16", rounding="rn").expr == CastOp(
        Var("x", "f32"), "f16", rounding="rn"
    )
    assert x.bitcast("u32").expr == BitCastOp(Var("x", "f32"), "u32")
    assert x.fma(y, 1.0).expr == FmaOp(
        Var("x", "f32"), Var("y", "f32"), Const(1.0, "f32"), "f32"
    )
    assert x.fma(y, 1.0, rounding="rn").expr == FmaOp(
        Var("x", "f32"), Var("y", "f32"), Const(1.0, "f32"), "f32", rounding="rn"
    )
    assert p.select(x, 0.0).expr == SelectOp(
        p.expr, Var("x", "f32"), Const(0.0, "f32"), "f32"
    )
    assert p.select(0.0, y).expr == SelectOp(
        p.expr, Const(0.0, "f32"), Var("y", "f32"), "f32"
    )

    # Math helpers
    for fn_name in (
        "sqrt",
        "rsqrt",
        "exp",
        "expm1",
        "log",
        "log1p",
        "sin",
        "cos",
        "asin",
        "acos",
        "tanh",
        "floor",
        "ceil",
        "round",
        "erf",
        "erfc",
    ):
        got = getattr(x, fn_name)()
        assert got.expr == MathCall(fn_name, (Var("x", "f32"),), "f32")

    assert x.abs().expr == UnaryOp("abs", Var("x", "f32"), "f32")
    assert x.min(y).expr == MathCall("min", (Var("x", "f32"), Var("y", "f32")), "f32")
    assert x.max(0.0).expr == MathCall(
        "max", (Var("x", "f32"), Const(0.0, "f32")), "f32"
    )
    assert x.pow(2.0).expr == MathCall(
        "pow", (Var("x", "f32"), Const(2.0, "f32")), "f32"
    )
    assert x.atan2(y).expr == MathCall(
        "atan2", (Var("x", "f32"), Var("y", "f32")), "f32"
    )
    assert x.copysign(y).expr == MathCall(
        "copysign", (Var("x", "f32"), Var("y", "f32")), "f32"
    )
    assert x.isfinite().expr == MathCall("isfinite", (Var("x", "f32"),), "bool")
    assert u.popc().expr == MathCall("popc", (Var("u", "u32"),), "i32")
    assert u.clz().expr == MathCall("clz", (Var("u", "u32"),), "i32")
    assert u.ffs().expr == MathCall("ffs", (Var("u", "u32"),), "i32")
    assert x.math("pow", 3.0).expr == MathCall(
        "pow", (Var("x", "f32"), Const(3.0, "f32")), "f32"
    )

    # Val.is_null()
    assert x.is_null().expr == IsNull("x")
    with pytest.raises(TypeError, match="Val.is_null"):
        _ = (x + 1.0).is_null()


def test_bufref_loads_stores_atomics_and_readonly_verification() -> None:
    """Verify BufRef loads, stores, atomics, shared memory, and readonly checks."""
    b = KernelBuilder("buf_ops", workgroup_size=(64, 1, 1))
    n = b.param("n", "i32")
    src = b.buf("src", "f32", readonly=True, readonly_cache=True)
    opt = b.buf("opt", "u8", readonly=True)
    dst = b.buf("dst", "f32", readonly=False)
    acc = b.buf("acc", "f32", readonly=False)
    lock = b.buf("lock", "i32", readonly=False)
    smem = b.shared("smem", "f32", num_elems=64)

    tid = b.let("tid", b.gid())
    lid = b.let("lid", b.tid())
    with b.if_(tid >= n):
        b.return_()

    v = b.let("v", src[tid])
    assert src[tid].expr == Load(
        "src", Var("tid", "i32"), "f32", readonly_cache=True, memspace="global"
    )
    assert src.vload(tid, lanes=4).expr == VectorLoad(
        "src", Var("tid", "i32"), "f32", lanes=4, readonly_cache=True, memspace="global"
    )
    assert opt.is_null().expr == IsNull("opt")

    smem[lid] = v
    b.barrier("block_sync")
    dst[tid] = smem[lid] + 1.0
    acc.atomic_add(0, v)

    # Auto-declared dst vs pre-declared mutable dst
    prev1 = lock.atomic_op("add", 0, 1, dst="prev1")
    prev2 = b.var("prev2", 0)
    prev2_ret = lock.atomic_op("cas", 0, tid + 1, dst=prev2, compare=0)
    assert prev2_ret == prev2
    lock.atomic_op("or", 0, prev1 | prev2)

    k = b.build()
    stats = verify_kernel(k)
    assert stats.num_loads == 2
    assert stats.num_stores == 2
    assert stats.num_atomics == 4
    assert stats.num_barriers == 1
    assert stats.shared_bytes == 64 * 4
    assert any(isinstance(s, AtomicAdd) for s in k.body)
    assert any(
        isinstance(s, AtomicOp) and s.op == "cas" and s.compare == Const(0, "i32")
        for s in k.body
    )

    # Standalone BufRef allows Load/IsNull but rejects store without a builder
    standalone = BufRef("raw", "f32")
    assert standalone[0].expr == Load("raw", Const(0, "i32"), "f32", memspace="global")
    assert standalone.is_null().expr == IsNull("raw")
    with pytest.raises(RuntimeError, match="not bound to a KernelBuilder"):
        standalone[0] = 1.0

    # Writing to readonly buffer fails verification in build()
    b_bad = KernelBuilder("bad_ro")
    ro = b_bad.buf("ro", "f32", readonly=True)
    ro[0] = 1.0
    with pytest.raises(LowIrVerificationError, match="readonly buffer"):
        b_bad.build()


def test_control_flow_nesting_intrinsics_and_error_guards() -> None:
    """Verify nested if/elif/else, if_else, for_, while_, break_, return_, and guards."""
    b = KernelBuilder("control_flow", workgroup_size=(128, 1, 1))
    n = b.param("n", "i32")
    out = b.buf("out", "i32", readonly=False)

    # Exercise all hardware index intrinsics
    idx = b.let(
        "idx",
        b.bid(0) * b.bdim(0)
        + b.tid(0)
        + b.gdim(0) * 0
        + b.lane_id() * 0
        + b.warp_id() * 0,
    )
    assert b.gid(1, "i64").expr == IntrinsicIdx("global_id", 1, "i64")
    assert b.bid(2, "i32").expr == IntrinsicIdx("block_id", 2, "i32")
    assert b.tid(1, "i32").expr == IntrinsicIdx("thread_id", 1, "i32")
    assert b.bdim(0, "i32").expr == IntrinsicIdx("block_dim", 0, "i32")
    assert b.gdim(0, "i32").expr == IntrinsicIdx("grid_dim", 0, "i32")

    acc = b.var("acc", 0)
    uninit = b.var("uninit", "i32")
    b.assign(uninit, 1)

    with b.if_(idx < 0) as br0:
        b.return_()
    with br0.elif_(idx < n) as br1:
        with b.for_("i", 0, 8, step=2, dtype="i32", unroll=True) as i:
            b.assign(acc, i, "+=")
            with b.if_(i.eq(4)):
                b.break_()
        k_cnt = b.var("k_cnt", 0)
        with b.while_(k_cnt < 3):
            b.assign(acc, 1, "+=")
            b.assign(k_cnt, 1, "+=")
            with b.if_(k_cnt.eq(2)):
                b.break_()
        b.if_else(
            acc > 4,
            lambda: b.store(out, idx, acc + uninit),
            lambda: b.store(out, idx, 0),
        )
    with br1.else_():
        b.return_()

    kernel = b.build()
    stats = verify_kernel(kernel)
    assert stats.num_loops == 2
    assert stats.max_loop_depth == 1
    assert any(isinstance(st, IfStmt) and len(st.else_body) == 1 for st in kernel.body)
    # Check nested IfStmt chain (if -> elif -> else)
    outer_if = next(st for st in kernel.body if isinstance(st, IfStmt))
    assert isinstance(outer_if.else_body[0], IfStmt)
    elif_stmt = outer_if.else_body[0]
    assert any(
        isinstance(st, ForLoop) and st.unroll is True for st in elif_stmt.then_body
    )
    assert any(isinstance(st, WhileLoop) for st in elif_stmt.then_body)
    assert elif_stmt.else_body == (ReturnStmt(),)

    # Misuse guards: else_ inside then, duplicate else_, interleaved statement, open build()
    b_err = KernelBuilder("guards")
    p = b_err.param("p", "i32")
    with b_err.if_(p > 0) as br:
        with pytest.raises(RuntimeError, match="while still inside"), br.else_():
            pass
        with pytest.raises(RuntimeError, match="open control-flow block"):
            b_err.build()
    with br.else_():
        b_err.comment("first else")
    with pytest.raises(RuntimeError, match="more than once"), br.else_():
        pass

    b_interleave = KernelBuilder("interleave")
    q = b_interleave.param("q", "i32")
    with b_interleave.if_(q > 0) as br_i:
        b_interleave.comment("then")
    b_interleave.comment("between")
    with pytest.raises(RuntimeError, match="immediately follow"), br_i.else_():
        pass

    # Exception inside `with` rolls back the block stack cleanly
    b_exc = KernelBuilder("exc_rollback")
    c = b_exc.param("c", "i32")
    with pytest.raises(ValueError, match="boom"), b_exc.if_(c > 0):
        raise ValueError("boom")
    b_exc.return_()
    k_exc = b_exc.build()
    assert k_exc.body == (ReturnStmt(),)


def test_subgroup_ops_builder() -> None:
    """Verify warp_reduce, warp_ballot, warp_shuffle, warp_vote, and warp_scan."""
    b = KernelBuilder("subgroup_all", workgroup_size=(32, 1, 1))
    b.set_grid_dims(1, 1, 1)
    vals = b.buf("vals", "f32", readonly=True)
    ivals = b.buf("ivals", "i32", readonly=True)
    out_f = b.buf("out_f", "f32", readonly=False)
    out_i = b.buf("out_i", "i32", readonly=False)
    out_u = b.buf("out_u", "u32", readonly=False)

    tid = b.let("tid", b.gid())
    v = b.let("v", vals[tid])
    iv = b.let("iv", ivals[tid])
    pos = b.let("pos", iv > 0)

    # Auto-named destination + compound expression auto-binding for warp_reduce
    red_sum = b.warp_reduce("sum", v + 1.0, width=32)
    red_max = b.warp_reduce("max", v, dst="rmax", width=32)
    # Pre-declared mutable dst
    shfl_dst = b.var("shfl_dst", "f32", 0.0)
    shfl_res = b.warp_shuffle("xor", v, 1, dst=shfl_dst, width=8)
    assert shfl_res == shfl_dst

    bmask = b.warp_ballot(pos, dst="bmask", width=32)
    v_any = b.warp_vote("any", pos, width=32)
    v_all = b.warp_vote("all", pos, width=8)
    inc = b.warp_scan("inclusive_sum", iv, width=32)
    exc = b.warp_scan("exclusive_sum", iv + 1, width=8)

    out_f[tid] = red_sum + red_max + shfl_res
    out_i[tid] = inc + exc + v_any.cast("i32") + v_all.cast("i32")
    out_u[tid] = bmask

    kernel = b.build()
    verify_kernel(kernel)
    assert any(isinstance(s, WarpReduce) and s.op == "sum" for s in kernel.body)
    assert any(isinstance(s, WarpReduce) and s.op == "max" for s in kernel.body)
    assert any(isinstance(s, WarpShuffle) and s.op == "xor" for s in kernel.body)
    assert any(isinstance(s, WarpBallot) and s.dst == "bmask" for s in kernel.body)
    assert any(isinstance(s, WarpVote) and s.op == "any" for s in kernel.body)
    assert any(isinstance(s, WarpVote) and s.op == "all" for s in kernel.body)
    assert any(isinstance(s, WarpScan) and s.op == "inclusive_sum" for s in kernel.body)
    assert any(isinstance(s, WarpScan) and s.op == "exclusive_sum" for s in kernel.body)


def test_builder_exact_ast_equivalence() -> None:
    """Verify KernelBuilder emits the exact same AST as manual low_ir construction."""
    manual = KernelFunc(
        name="saxpy_equiv",
        params=(
            ScalarParam("n", "i32"),
            ScalarParam("alpha", "f32"),
            BufferParam("x", "f32", readonly=True),
            BufferParam("y", "f32", readonly=True),
            BufferParam("out", "f32", readonly=False),
        ),
        body=(
            Let("tid", "i32", IntrinsicIdx("global_id", 0, "i32")),
            IfStmt(
                BinaryOp(">=", Var("tid", "i32"), Var("n", "i32"), "bool"),
                (ReturnStmt(),),
            ),
            Store(
                "out",
                Var("tid", "i32"),
                FmaOp(
                    Var("alpha", "f32"),
                    Load("x", Var("tid", "i32"), "f32"),
                    Load("y", Var("tid", "i32"), "f32"),
                    "f32",
                ),
            ),
        ),
        launch_bounds=(256,),
        workgroup_size=(256, 1, 1),
    )

    b = KernelBuilder("saxpy_equiv", launch_bounds=(256,), workgroup_size=(256, 1, 1))
    n = b.param("n", "i32")
    alpha = b.param("alpha", "f32")
    x = b.buf("x", "f32", readonly=True)
    y = b.buf("y", "f32", readonly=True)
    out = b.buf("out", "f32", readonly=False)

    tid = b.let("tid", b.gid())
    with b.if_(tid >= n):
        b.return_()
    out[tid] = alpha.fma(x[tid], y[tid])
    built = b.build()

    assert built == manual
    opt_k, _ = optimize_kernel(built)
    verify_kernel(opt_k)


def _build_full_showcase_module() -> LowIrModule:
    """Build a multi-kernel LowIrModule via KernelBuilder exercising all features."""
    # Kernel 1: math, FMA, select, bitcast, is_null, atomics, nested loops/branches
    b1 = KernelBuilder(
        "builder_math_and_atomics",
        launch_bounds=(128,),
        workgroup_size=(128, 1, 1),
    )
    n = b1.param("n", "i32")
    xs = b1.buf("xs", "f32", readonly=True, readonly_cache=True)
    ys = b1.buf("ys", "f32", readonly=True)
    mask_u8 = b1.buf("mask_u8", "u8", readonly=True)
    out = b1.buf("out", "f32", readonly=False)
    sum_buf = b1.buf("sum_buf", "f32", readonly=False)
    max_bits = b1.buf("max_bits", "u32", readonly=False)
    lock_buf = b1.buf("lock_buf", "i32", readonly=False)
    tile = b1.shared("tile", "f32", num_elems=128)

    tid = b1.let("tid", b1.gid())
    lid = b1.let("lid", b1.tid())
    active = b1.let("active", tid < n)

    x_val = b1.var("x_val", "f32", 0.0)
    with b1.if_(active):
        b1.assign(x_val, xs[tid])
    tile[lid] = x_val
    b1.barrier("block_sync")

    with b1.if_(active.not_()):
        b1.return_()

    use_mask = b1.var("use_mask", "u32", 1)
    with b1.if_(mask_u8.is_null().not_()):
        b1.assign(use_mask, mask_u8[tid].cast("u32"))

    y_val = b1.let("y_val", ys[tid])
    pos_x = b1.let("pos_x", tile[lid].abs() + 1.0)
    poly = b1.let(
        "poly",
        pos_x.sqrt().fma(pos_x.rsqrt(), pos_x.log() + (-pos_x).exp()),
    )
    special = b1.let(
        "special",
        pos_x.erf() + pos_x.erfc() + y_val.floor() + y_val.ceil() + y_val.round(),
    )
    clamped = b1.let("clamped", (poly + special).min(100.0).max(-100.0))

    acc = b1.var("acc", clamped)
    with b1.if_(use_mask.ne(0)) as br, b1.for_("k", 0, 4) as k:
        b1.assign(acc, k.cast("f32") * 0.25, "+=")
        with b1.if_(k.eq(2)):
            b1.break_()
    with br.else_():
        step = b1.var("step", 0)
        with b1.while_(step < 2):
            b1.assign(acc, 0.5, "+=")
            b1.assign(step, 1, "+=")

    final_v = b1.let("final_v", (acc > 0.0).select(acc, -acc))
    out[tid] = final_v
    sum_buf.atomic_add(0, final_v)
    max_bits.atomic_op("max", 0, final_v.bitcast("u32"))
    _ = lock_buf.atomic_op("cas", 0, tid + 1, dst="prev_lock", compare=0)
    k1 = b1.build()

    # Kernel 2: subgroup operations (reduce, ballot, shuffle, vote, scan)
    b2 = KernelBuilder(
        "builder_subgroup_showcase",
        launch_bounds=(64,),
        workgroup_size=(32, 1, 1),
    )
    b2.set_grid_dims(1, 1, 1)
    src_f = b2.buf("src_f", "f32", readonly=True)
    src_i = b2.buf("src_i", "i32", readonly=True)
    out_red = b2.buf("out_red", "f32", readonly=False)
    out_scan = b2.buf("out_scan", "i32", readonly=False)
    out_ballot = b2.buf("out_ballot", "u32", readonly=False)

    g = b2.let("g", b2.gid())
    vf = b2.let("vf", src_f[g])
    vi = b2.let("vi", src_i[g])
    pred = b2.let("pred", vi > 0)

    wsum = b2.warp_reduce("sum", vf, width=32)
    wshfl = b2.warp_shuffle("xor", vf, 1, width=8)
    wbal = b2.warp_ballot(pred, width=32)
    wany = b2.warp_vote("any", pred, width=32)
    winc = b2.warp_scan("inclusive_sum", vi, width=32)

    out_red[g] = wsum + wshfl
    out_scan[g] = winc + wany.cast("i32") + wbal.popc()
    out_ballot[g] = wbal
    k2 = b2.build()

    return LowIrModule(kernels=(k1, k2))


def test_builder_all_five_targets_host_cpp17_and_metal(tmp_path: Path) -> None:
    """Compile builder kernels across all 5 targets + host C++17 & macOS Metal checks."""
    mod = _build_full_showcase_module()

    art_cuda = compile_low_ir_for_target(mod, "cuda")
    assert "__global__" in art_cuda.source
    assert "fmaf(" in art_cuda.source
    assert "__float_as_uint(" in art_cuda.source
    assert "atomicCAS(" in art_cuda.source
    assert "__ballot_sync(" in art_cuda.source
    assert "__shfl_xor_sync(" in art_cuda.source
    assert "__any_sync(" in art_cuda.source

    art_hip64 = compile_low_ir_for_target(
        mod, "hip", capabilities=AMD_MI300X_CAPABILITIES
    )
    assert "#include <hip/hip_runtime.h>" in art_hip64.source
    assert "atomicCAS(" in art_hip64.source
    assert "__shfl_xor(" in art_hip64.source

    art_hip32 = compile_low_ir_for_target(
        mod, "hip", capabilities=AMD_RDNA3_CAPABILITIES
    )
    assert "#include <hip/hip_runtime.h>" in art_hip32.source

    art_metal = compile_low_ir_for_target(
        mod, "metal", capabilities=APPLE_M3_CAPABILITIES
    )
    assert "as_type<uint>(" in art_metal.source
    assert "simd_ballot(" in art_metal.source
    assert "simd_shuffle_xor(" in art_metal.source
    assert "simd_prefix_inclusive_sum(" in art_metal.source
    assert "simd_any(" in art_metal.source

    art_cpp = compile_low_ir_for_target(mod, "cpp", emit_launch_wrappers=False)
    assert "builder_math_and_atomics" in art_cpp.source
    assert "builder_subgroup_showcase" in art_cpp.source

    art_wgsl = compile_low_ir_for_target(mod, "wgsl")
    assert "bitcast<u32>(" in art_wgsl.source
    assert "inverseSqrt(" in art_wgsl.source
    assert "_gc_erf(" in art_wgsl.source
    assert "_gc_erfc(" in art_wgsl.source

    # Dual CUDA + HIP header host C++17 -fsyntax-only check under -Wall -Wextra -Werror
    dual_hdr = emit_low_ir_dual_header(mod, namespace="test_builder::lowir")
    assert "launch_builder_math_and_atomics(" in dual_hdr
    assert "launch_builder_subgroup_showcase(" in dual_hdr

    cxx = shutil.which("c++") or shutil.which("g++")
    if cxx is not None:
        hdr_p = tmp_path / "builder_dual.hpp"
        hdr_p.write_text(dual_hdr, encoding="utf-8")
        tu_p = tmp_path / "check_builder_dual.cpp"
        tu_p.write_text(
            '#include "builder_dual.hpp"\nint main() { return 0; }\n',
            encoding="utf-8",
        )
        res = subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-fsyntax-only",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{tmp_path}",
                str(tu_p),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Dual header C++17 check failed:\n{res.stderr}"

        # Also compile & execute the generated C++17 CPU kernels end-to-end
        cpu_tu = tmp_path / "run_builder_cpu.cpp"
        cpu_tu.write_text(
            art_cpp.source
            + r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>

int main() {
  // 1. Run builder_math_and_atomics on 4 elements
  std::vector<float> xs = {-3.0f, 0.0f, 3.0f, 8.0f};
  std::vector<float> ys = {1.25f, -0.5f, 2.75f, 0.0f};
  std::vector<uint8_t> masks = {1u, 0u, 1u, 0u};
  std::vector<float> out(4, 0.0f);
  float sum_val = 0.0f;
  uint32_t max_bits = 0u;
  int32_t lock_val = 0;

  builder_math_and_atomics(
      4, xs.data(), ys.data(), masks.data(),
      out.data(), &sum_val, &max_bits, &lock_val);

  float expected_sum = 0.0f;
  for (int i = 0; i < 4; ++i) {
    assert(std::isfinite(out[i]) && out[i] > 0.0f);
    expected_sum += out[i];
  }
  assert(std::fabs(sum_val - expected_sum) < 1e-4f);
  assert(max_bits != 0u);
  assert(lock_val >= 1 && lock_val <= 4);

  // 2. Run builder_subgroup_showcase on 32 lanes
  std::vector<float> src_f(32, 1.0f);
  std::vector<int32_t> src_i(32, 1);
  src_i[0] = 0;  // 31 positive lanes
  std::vector<float> out_red(32, 0.0f);
  std::vector<int32_t> out_scan(32, 0);
  std::vector<uint32_t> out_ballot(32, 0u);

  builder_subgroup_showcase(
      src_f.data(), src_i.data(),
      out_red.data(), out_scan.data(), out_ballot.data());

  assert(std::fabs(out_red[0] - 33.0f) < 1e-5f);
  assert(out_ballot[0] == 0xFFFFFFFEu);
  // Lane 31 inclusive sum is 31, wany=1, popc=31 -> 63
  assert(out_scan[31] == 63);
  return 0;
}
""",
            encoding="utf-8",
        )
        exe = tmp_path / "run_builder_cpu"
        cres = subprocess.run(
            [cxx, "-std=c++17", "-Wall", "-Wextra", str(cpu_tu), "-o", str(exe)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert cres.returncode == 0, f"CPU C++17 compile failed:\n{cres.stderr}"
        rres = subprocess.run([str(exe)], check=False, capture_output=True, text=True)
        assert rres.returncode == 0, f"CPU C++17 run failed:\n{rres.stderr}"

    # Real Apple Metal shader compilation on macOS runners
    if sys.platform == "darwin" and shutil.which("xcrun") is not None:
        xcrun = shutil.which("xcrun")
        assert xcrun is not None
        probe = subprocess.run(
            [xcrun, "-sdk", "macosx", "metal", "--version"],
            check=False,
            capture_output=True,
            text=True,
        )
        if probe.returncode == 0:
            msl_p = tmp_path / "builder_showcase.metal"
            air_p = tmp_path / "builder_showcase.air"
            msl_p.write_text(art_metal.source, encoding="utf-8")
            mres = subprocess.run(
                [xcrun, "-sdk", "macosx", "metal", "-c", str(msl_p), "-o", str(air_p)],
                check=False,
                capture_output=True,
                text=True,
            )
            assert mres.returncode == 0, f"Metal compile failed:\n{mres.stderr}"
