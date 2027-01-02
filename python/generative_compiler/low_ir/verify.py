"""Structural and safety verifier for ``generative_compiler.low_ir``.

Catches scoping errors, writes to ``readonly`` buffers, out-of-budget shared
memory allocations, invalid vector widths, and divergent synchronization
barriers inside non-uniform branches before any target code is emitted.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from .ir import (
    Assign,
    AsyncCopy,
    AtomicAdd,
    AtomicOp,
    Barrier,
    BinaryOp,
    BitCastOp,
    BreakStmt,
    BufferParam,
    CastOp,
    Comment,
    Const,
    DeclVar,
    Expr,
    FmaOp,
    ForLoop,
    IfStmt,
    IntrinsicIdx,
    IsNull,
    KernelFunc,
    Let,
    Load,
    LowIrModule,
    MathCall,
    RawStmt,
    ReturnStmt,
    ScalarParam,
    ScalarType,
    SelectOp,
    Stmt,
    Store,
    UnaryOp,
    Var,
    VectorLoad,
    VectorLoadUnpack,
    VectorStore,
    WarpBallot,
    WarpReduce,
    WarpScan,
    WarpShuffle,
    WarpVote,
    WhileLoop,
)


class LowIrVerificationError(ValueError):
    """Raised when a ``low_ir`` kernel violates structural or safety invariants."""


@dataclass(frozen=True)
class LowIrKernelStats:
    """Static resource and structural summary of a verified ``KernelFunc``."""

    name: str
    num_params: int
    shared_bytes: int
    num_lets: int
    num_mutable_vars: int
    num_loops: int
    max_loop_depth: int
    num_barriers: int
    num_loads: int
    num_stores: int
    num_atomics: int
    num_raw_stmts: int


def verify_kernel(
    kernel: KernelFunc,
    *,
    max_shared_bytes: int | None = None,
) -> LowIrKernelStats:
    """Verify scoping, readonly invariants, barrier safety, and shared memory budget."""
    if not kernel.name:
        raise LowIrVerificationError("kernel name must be non-empty")

    buffers: dict[str, BufferParam] = {}
    shared: dict[str, tuple[ScalarType, int]] = {}
    root_vars: dict[str, tuple[ScalarType, bool]] = {}  # name -> (dtype, mutable)

    for p in kernel.params:
        if p.name in buffers or p.name in root_vars:
            raise LowIrVerificationError(
                f"kernel {kernel.name!r}: duplicate parameter {p.name!r}"
            )
        if isinstance(p, BufferParam):
            buffers[p.name] = p
        elif isinstance(p, ScalarParam):
            root_vars[p.name] = (p.dtype, False)

    total_shared_bytes = 0
    for sb in kernel.shared_buffers:
        if sb.name in shared or sb.name in buffers or sb.name in root_vars:
            raise LowIrVerificationError(
                f"kernel {kernel.name!r}: duplicate shared buffer {sb.name!r}"
            )
        if not sb.dynamic and sb.num_elems <= 0:
            raise LowIrVerificationError(
                f"kernel {kernel.name!r}: shared buffer {sb.name!r} has non-positive size {sb.num_elems}"
            )
        shared[sb.name] = (sb.dtype, sb.num_elems)
        total_shared_bytes += sb.nbytes

    if max_shared_bytes is not None and total_shared_bytes > max_shared_bytes:
        raise LowIrVerificationError(
            f"kernel {kernel.name!r}: shared memory {total_shared_bytes} B exceeds budget {max_shared_bytes} B"
        )

    counts = {
        "lets": 0,
        "muts": 0,
        "loops": 0,
        "max_depth": 0,
        "barriers": 0,
        "loads": 0,
        "stores": 0,
        "atomics": 0,
        "raw": 0,
    }

    def _check_buffer(buf: str, *, for_write: bool, memspace: str) -> None:
        if memspace == "shared":
            if buf not in shared:
                raise LowIrVerificationError(
                    f"kernel {kernel.name!r}: unknown shared buffer {buf!r}"
                )
            return
        if buf in shared:
            return
        bp = buffers.get(buf)
        if bp is None:
            raise LowIrVerificationError(
                f"kernel {kernel.name!r}: unknown buffer {buf!r}"
            )
        if for_write and bp.readonly:
            raise LowIrVerificationError(
                f"kernel {kernel.name!r}: cannot write to readonly buffer {buf!r}"
            )

    def _check_expr(expr: Expr, scope: dict[str, tuple[ScalarType, bool]]) -> None:
        if isinstance(expr, Var):
            if expr.name not in scope:
                raise LowIrVerificationError(
                    f"kernel {kernel.name!r}: reference to undeclared variable {expr.name!r}"
                )
        elif isinstance(expr, Const):
            return
        elif isinstance(expr, IntrinsicIdx):
            if expr.axis not in (0, 1, 2):
                raise LowIrVerificationError(
                    f"kernel {kernel.name!r}: invalid intrinsic axis {expr.axis}"
                )
        elif isinstance(expr, UnaryOp):
            _check_expr(expr.operand, scope)
        elif isinstance(expr, (CastOp, BitCastOp)):
            _check_expr(expr.value, scope)
        elif isinstance(expr, IsNull):
            if expr.buf not in buffers:
                raise LowIrVerificationError(
                    f"kernel {kernel.name!r}: IsNull references unknown buffer {expr.buf!r}"
                )
        elif isinstance(expr, BinaryOp):
            _check_expr(expr.lhs, scope)
            _check_expr(expr.rhs, scope)
        elif isinstance(expr, FmaOp):
            _check_expr(expr.a, scope)
            _check_expr(expr.b, scope)
            _check_expr(expr.c, scope)
        elif isinstance(expr, SelectOp):
            _check_expr(expr.cond, scope)
            _check_expr(expr.true_val, scope)
            _check_expr(expr.false_val, scope)
        elif isinstance(expr, MathCall):
            for arg in expr.args:
                _check_expr(arg, scope)
        elif isinstance(expr, Load):
            _check_buffer(expr.buf, for_write=False, memspace=expr.memspace)
            _check_expr(expr.index, scope)
            counts["loads"] += 1
        elif isinstance(expr, VectorLoad):
            if expr.lanes not in (2, 4):
                raise LowIrVerificationError(
                    f"kernel {kernel.name!r}: VectorLoad lanes must be 2 or 4, got {expr.lanes}"
                )
            _check_buffer(expr.buf, for_write=False, memspace=expr.memspace)
            _check_expr(expr.index, scope)
            counts["loads"] += 1

    def _check_block(
        stmts: typing.Sequence[Stmt],
        outer_scope: dict[str, tuple[ScalarType, bool]],
        *,
        depth: int,
        in_divergent: bool,
    ) -> None:
        scope = dict(outer_scope)
        local_names: set[str] = set()
        for st in stmts:
            if isinstance(st, Let):
                if st.name in local_names:
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: duplicate Let binding {st.name!r} in same scope"
                    )
                _check_expr(st.value, scope)
                scope[st.name] = (st.dtype, False)
                local_names.add(st.name)
                counts["lets"] += 1
            elif isinstance(st, DeclVar):
                if st.name in local_names:
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: duplicate DeclVar {st.name!r} in same scope"
                    )
                if st.init is not None:
                    _check_expr(st.init, scope)
                scope[st.name] = (st.dtype, True)
                local_names.add(st.name)
                counts["muts"] += 1
            elif isinstance(st, Assign):
                entry = scope.get(st.name)
                if entry is None:
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: assignment to undeclared variable {st.name!r}"
                    )
                if not entry[1]:
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: cannot assign to immutable variable {st.name!r}"
                    )
                _check_expr(st.value, scope)
            elif isinstance(st, Store):
                _check_buffer(st.buf, for_write=True, memspace=st.memspace)
                _check_expr(st.index, scope)
                _check_expr(st.value, scope)
                counts["stores"] += 1
            elif isinstance(st, VectorLoadUnpack):
                if len(st.dst_names) not in (2, 4):
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: VectorLoadUnpack lanes must be 2 or 4, "
                        f"got {len(st.dst_names)}"
                    )
                _check_buffer(st.buf, for_write=False, memspace=st.memspace)
                _check_expr(st.index, scope)
                for nm in st.dst_names:
                    if nm in local_names:
                        raise LowIrVerificationError(
                            f"kernel {kernel.name!r}: duplicate binding {nm!r} in same scope"
                        )
                    scope[nm] = (st.dtype, False)
                    local_names.add(nm)
                    counts["lets"] += 1
                counts["loads"] += 1
            elif isinstance(st, VectorStore):
                if len(st.values) not in (2, 4):
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: VectorStore lanes must be 2 or 4, "
                        f"got {len(st.values)}"
                    )
                _check_buffer(st.buf, for_write=True, memspace=st.memspace)
                _check_expr(st.index, scope)
                for v in st.values:
                    _check_expr(v, scope)
                counts["stores"] += 1
            elif isinstance(st, AtomicAdd):
                _check_buffer(st.buf, for_write=True, memspace=st.memspace)
                _check_expr(st.index, scope)
                _check_expr(st.value, scope)
                counts["atomics"] += 1
            elif isinstance(st, AtomicOp):
                if st.op == "cas" and st.compare is None:
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: AtomicOp('cas') requires compare expr"
                    )
                if st.op != "cas" and st.compare is not None:
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: AtomicOp({st.op!r}) must not set compare"
                    )
                _check_buffer(st.buf, for_write=True, memspace=st.memspace)
                _check_expr(st.index, scope)
                _check_expr(st.value, scope)
                if st.compare is not None:
                    _check_expr(st.compare, scope)
                if st.dst is not None:
                    dst_entry = scope.get(st.dst)
                    if dst_entry is None or not dst_entry[1]:
                        raise LowIrVerificationError(
                            f"kernel {kernel.name!r}: AtomicOp dst {st.dst!r} must be a mutable DeclVar"
                        )
                counts["atomics"] += 1
            elif isinstance(st, WarpBallot):
                if st.width not in (8, 16, 32):
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: invalid WarpBallot width {st.width}"
                    )
                _check_expr(st.pred, scope)
                dst_entry = scope.get(st.dst)
                if dst_entry is None or not dst_entry[1]:
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: WarpBallot dst {st.dst!r} must be a mutable DeclVar"
                    )
            elif isinstance(st, WarpVote):
                if st.width not in (2, 4, 8, 16, 32):
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: invalid WarpVote width {st.width}"
                    )
                _check_expr(st.pred, scope)
                dst_entry = scope.get(st.dst)
                if dst_entry is None or not dst_entry[1]:
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: WarpVote dst {st.dst!r} must be a mutable DeclVar"
                    )
            elif isinstance(st, WarpScan):
                if st.width not in (2, 4, 8, 16, 32):
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: invalid WarpScan width {st.width}"
                    )
                if st.src not in scope:
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: WarpScan source {st.src!r} undeclared"
                    )
                dst_entry = scope.get(st.dst)
                if dst_entry is None or not dst_entry[1]:
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: WarpScan dst {st.dst!r} must be a mutable DeclVar"
                    )
            elif isinstance(st, WarpShuffle):
                if st.width not in (2, 4, 8, 16, 32):
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: invalid WarpShuffle width {st.width}"
                    )
                _check_expr(st.src, scope)
                _check_expr(st.lane_or_mask, scope)
                dst_entry = scope.get(st.dst)
                if dst_entry is None or not dst_entry[1]:
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: WarpShuffle dst {st.dst!r} must be a mutable DeclVar"
                    )
            elif isinstance(st, BreakStmt):
                if depth <= 0:
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: BreakStmt outside of any loop"
                    )
            elif isinstance(st, ReturnStmt):
                continue
            elif isinstance(st, ForLoop):
                _check_expr(st.start, scope)
                _check_expr(st.stop, scope)
                _check_expr(st.step, scope)
                counts["loops"] += 1
                next_depth = depth + 1
                counts["max_depth"] = max(counts["max_depth"], next_depth)
                loop_scope = dict(scope)
                loop_scope[st.var] = (st.var_dtype, False)
                _check_block(
                    st.body, loop_scope, depth=next_depth, in_divergent=in_divergent
                )
            elif isinstance(st, IfStmt):
                _check_expr(st.cond, scope)
                branch_div = in_divergent or (not st.uniform)
                _check_block(st.then_body, scope, depth=depth, in_divergent=branch_div)
                if st.else_body:
                    _check_block(
                        st.else_body, scope, depth=depth, in_divergent=branch_div
                    )
            elif isinstance(st, WhileLoop):
                _check_expr(st.cond, scope)
                loop_div = in_divergent or (not st.uniform)
                counts["loops"] += 1
                next_depth = depth + 1
                counts["max_depth"] = max(counts["max_depth"], next_depth)
                _check_block(st.body, scope, depth=next_depth, in_divergent=loop_div)
            elif isinstance(st, Barrier):
                if in_divergent and st.kind in ("block_sync", "warp_sync"):
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: Barrier({st.kind!r}) inside non-uniform branch"
                    )
                counts["barriers"] += 1
            elif isinstance(st, WarpReduce):
                if st.width not in (2, 4, 8, 16, 32):
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: invalid WarpReduce width {st.width}"
                    )
                if st.src not in scope:
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: WarpReduce source {st.src!r} undeclared"
                    )
                dst_entry = scope.get(st.dst)
                if dst_entry is None or not dst_entry[1]:
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: WarpReduce dst {st.dst!r} must be a mutable DeclVar"
                    )
            elif isinstance(st, AsyncCopy):
                _check_buffer(st.dst_shared, for_write=True, memspace="shared")
                _check_buffer(st.src_global, for_write=False, memspace="global")
                _check_expr(st.dst_index, scope)
                _check_expr(st.src_index, scope)
                if st.num_bytes not in (4, 8, 16):
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: AsyncCopy num_bytes must be 4, 8, or 16, got {st.num_bytes}"
                    )
            elif isinstance(st, Comment):
                continue
            elif isinstance(st, RawStmt):
                counts["raw"] += 1

    if kernel.grid_dims is not None:
        for gd in kernel.grid_dims:
            _check_expr(gd, root_vars)

    _check_block(kernel.body, root_vars, depth=0, in_divergent=False)
    return LowIrKernelStats(
        name=kernel.name,
        num_params=len(kernel.params),
        shared_bytes=total_shared_bytes,
        num_lets=counts["lets"],
        num_mutable_vars=counts["muts"],
        num_loops=counts["loops"],
        max_loop_depth=counts["max_depth"],
        num_barriers=counts["barriers"],
        num_loads=counts["loads"],
        num_stores=counts["stores"],
        num_atomics=counts["atomics"],
        num_raw_stmts=counts["raw"],
    )


def verify_module(
    module: LowIrModule,
    *,
    max_shared_bytes: int | None = None,
) -> dict[str, LowIrKernelStats]:
    """Verify every kernel in ``module`` and ensure unique kernel names."""
    stats: dict[str, LowIrKernelStats] = {}
    for k in module.kernels:
        if k.name in stats:
            raise LowIrVerificationError(f"duplicate kernel name {k.name!r} in module")
        stats[k.name] = verify_kernel(k, max_shared_bytes=max_shared_bytes)
    return stats
