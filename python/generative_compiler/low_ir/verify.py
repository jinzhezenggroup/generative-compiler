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
    DeclArray,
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
    is_int_type,
    scalar_bytes,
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
    est_regs_per_thread: int = 0


def _reg_slots_for_dtype(dtype: ScalarType) -> int:
    """Return the number of 32-bit hardware registers occupied by one scalar."""
    return max(1, (scalar_bytes(dtype) + 3) // 4)


def _eval_static_int(expr: Expr) -> int | None:
    """Evaluate a pure compile-time integer ``Const`` expression, or return ``None``."""
    if isinstance(expr, Const):
        if isinstance(expr.value, bool):
            return None
        if isinstance(expr.value, int):
            return expr.value
        return None
    if isinstance(expr, UnaryOp) and expr.op == "neg":
        v = _eval_static_int(expr.operand)
        return None if v is None else -v
    if isinstance(expr, CastOp) and is_int_type(expr.dtype):
        return _eval_static_int(expr.value)
    if isinstance(expr, BinaryOp):
        lv = _eval_static_int(expr.lhs)
        rv = _eval_static_int(expr.rhs)
        if lv is None or rv is None:
            return None
        if expr.op == "+":
            return lv + rv
        if expr.op == "-":
            return lv - rv
        if expr.op == "*":
            return lv * rv
        if expr.op == "/" and rv != 0:
            return lv // rv
        if expr.op == "%" and rv != 0:
            return lv % rv
        if expr.op == "<<":
            return lv << rv
        if expr.op == ">>":
            return lv >> rv
        if expr.op == "&":
            return lv & rv
        if expr.op == "|":
            return lv | rv
        if expr.op == "^":
            return lv ^ rv
    return None


def _is_static_local_index(
    expr: Expr,
    unrolled_vars: frozenset[str],
    const_int_vars: frozenset[str],
) -> bool:
    """Return True if ``expr`` evaluates to a compile-time constant after loop unrolling."""
    if isinstance(expr, Const):
        return not isinstance(expr.value, bool) and isinstance(expr.value, int)
    if isinstance(expr, Var):
        return expr.name in unrolled_vars or expr.name in const_int_vars
    if isinstance(expr, UnaryOp) and expr.op == "neg":
        return _is_static_local_index(expr.operand, unrolled_vars, const_int_vars)
    if isinstance(expr, CastOp) and is_int_type(expr.dtype):
        return _is_static_local_index(expr.value, unrolled_vars, const_int_vars)
    if isinstance(expr, BinaryOp) and expr.op in (
        "+",
        "-",
        "*",
        "/",
        "%",
        "<<",
        ">>",
        "&",
        "|",
        "^",
    ):
        return _is_static_local_index(
            expr.lhs, unrolled_vars, const_int_vars
        ) and _is_static_local_index(expr.rhs, unrolled_vars, const_int_vars)
    return False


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
        "peak_regs": 8,
    }

    def _check_buffer(
        buf: str,
        *,
        for_write: bool,
        memspace: str,
        local_arrays: typing.Mapping[str, tuple[ScalarType, int]],
    ) -> None:
        if memspace == "local":
            if buf not in local_arrays:
                raise LowIrVerificationError(
                    f"kernel {kernel.name!r}: unknown local DeclArray {buf!r}"
                )
            return
        if memspace == "shared":
            if buf not in shared:
                raise LowIrVerificationError(
                    f"kernel {kernel.name!r}: unknown shared buffer {buf!r}"
                )
            return
        if buf in shared or buf in local_arrays:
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

    def _check_local_array_index(
        buf: str,
        index: Expr,
        *,
        lanes: int,
        local_arrays: typing.Mapping[str, tuple[ScalarType, int]],
        unrolled_vars: frozenset[str],
        const_int_vars: frozenset[str],
    ) -> None:
        arr_info = local_arrays.get(buf)
        if arr_info is None:
            return
        if not _is_static_local_index(index, unrolled_vars, const_int_vars):
            raise LowIrVerificationError(
                f"kernel {kernel.name!r}: DeclArray {buf!r} index must be a "
                "compile-time Const or unrolled ForLoop variable to guarantee "
                "zero local-memory stack spills"
            )
        const_idx = _eval_static_int(index)
        if const_idx is not None:
            _, num_elems = arr_info
            if const_idx < 0 or (const_idx + lanes) > num_elems:
                raise LowIrVerificationError(
                    f"kernel {kernel.name!r}: DeclArray {buf!r} index {const_idx} "
                    f"(lanes={lanes}) out of bounds for size {num_elems}"
                )

    def _check_expr(
        expr: Expr,
        scope: dict[str, tuple[ScalarType, bool]],
        local_arrays: dict[str, tuple[ScalarType, int]],
        unrolled_vars: frozenset[str],
        const_int_vars: frozenset[str],
    ) -> None:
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
            _check_expr(
                expr.operand, scope, local_arrays, unrolled_vars, const_int_vars
            )
        elif isinstance(expr, (CastOp, BitCastOp)):
            _check_expr(expr.value, scope, local_arrays, unrolled_vars, const_int_vars)
        elif isinstance(expr, IsNull):
            if expr.buf not in buffers:
                raise LowIrVerificationError(
                    f"kernel {kernel.name!r}: IsNull references unknown buffer {expr.buf!r}"
                )
        elif isinstance(expr, BinaryOp):
            _check_expr(expr.lhs, scope, local_arrays, unrolled_vars, const_int_vars)
            _check_expr(expr.rhs, scope, local_arrays, unrolled_vars, const_int_vars)
        elif isinstance(expr, FmaOp):
            _check_expr(expr.a, scope, local_arrays, unrolled_vars, const_int_vars)
            _check_expr(expr.b, scope, local_arrays, unrolled_vars, const_int_vars)
            _check_expr(expr.c, scope, local_arrays, unrolled_vars, const_int_vars)
        elif isinstance(expr, SelectOp):
            _check_expr(expr.cond, scope, local_arrays, unrolled_vars, const_int_vars)
            _check_expr(
                expr.true_val, scope, local_arrays, unrolled_vars, const_int_vars
            )
            _check_expr(
                expr.false_val, scope, local_arrays, unrolled_vars, const_int_vars
            )
        elif isinstance(expr, MathCall):
            for arg in expr.args:
                _check_expr(arg, scope, local_arrays, unrolled_vars, const_int_vars)
        elif isinstance(expr, Load):
            _check_buffer(
                expr.buf,
                for_write=False,
                memspace=expr.memspace,
                local_arrays=local_arrays,
            )
            _check_expr(expr.index, scope, local_arrays, unrolled_vars, const_int_vars)
            if expr.memspace == "local" or expr.buf in local_arrays:
                _check_local_array_index(
                    expr.buf,
                    expr.index,
                    lanes=1,
                    local_arrays=local_arrays,
                    unrolled_vars=unrolled_vars,
                    const_int_vars=const_int_vars,
                )
            counts["loads"] += 1
        elif isinstance(expr, VectorLoad):
            if expr.lanes not in (2, 4):
                raise LowIrVerificationError(
                    f"kernel {kernel.name!r}: VectorLoad lanes must be 2 or 4, got {expr.lanes}"
                )
            _check_buffer(
                expr.buf,
                for_write=False,
                memspace=expr.memspace,
                local_arrays=local_arrays,
            )
            _check_expr(expr.index, scope, local_arrays, unrolled_vars, const_int_vars)
            if expr.memspace == "local" or expr.buf in local_arrays:
                _check_local_array_index(
                    expr.buf,
                    expr.index,
                    lanes=expr.lanes,
                    local_arrays=local_arrays,
                    unrolled_vars=unrolled_vars,
                    const_int_vars=const_int_vars,
                )
            counts["loads"] += 1

    def _check_block(
        stmts: typing.Sequence[Stmt],
        outer_scope: dict[str, tuple[ScalarType, bool]],
        outer_arrays: dict[str, tuple[ScalarType, int]],
        *,
        depth: int,
        in_divergent: bool,
        unrolled_vars: frozenset[str],
        const_int_vars: frozenset[str],
        live_regs: int,
    ) -> None:
        scope = dict(outer_scope)
        local_arrays = dict(outer_arrays)
        cur_const_int = set(const_int_vars)
        local_names: set[str] = set()
        cur_regs = live_regs
        counts["peak_regs"] = max(counts["peak_regs"], cur_regs)
        for st in stmts:
            if isinstance(st, Let):
                if st.name in local_names:
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: duplicate Let binding {st.name!r} in same scope"
                    )
                _check_expr(
                    st.value,
                    scope,
                    local_arrays,
                    unrolled_vars,
                    frozenset(cur_const_int),
                )
                scope[st.name] = (st.dtype, False)
                local_names.add(st.name)
                if is_int_type(st.dtype) and _is_static_local_index(
                    st.value, unrolled_vars, frozenset(cur_const_int)
                ):
                    cur_const_int.add(st.name)
                else:
                    cur_const_int.discard(st.name)
                    cur_regs += _reg_slots_for_dtype(st.dtype)
                    counts["peak_regs"] = max(counts["peak_regs"], cur_regs)
                counts["lets"] += 1
            elif isinstance(st, DeclVar):
                if st.name in local_names:
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: duplicate DeclVar {st.name!r} in same scope"
                    )
                if st.init is not None:
                    _check_expr(
                        st.init,
                        scope,
                        local_arrays,
                        unrolled_vars,
                        frozenset(cur_const_int),
                    )
                scope[st.name] = (st.dtype, True)
                cur_const_int.discard(st.name)
                local_names.add(st.name)
                cur_regs += _reg_slots_for_dtype(st.dtype)
                counts["peak_regs"] = max(counts["peak_regs"], cur_regs)
                counts["muts"] += 1
            elif isinstance(st, DeclArray):
                if st.num_elems <= 0:
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: DeclArray {st.name!r} must have "
                        f"positive num_elems, got {st.num_elems}"
                    )
                if (
                    st.name in local_names
                    or st.name in buffers
                    or st.name in shared
                    or st.name in local_arrays
                ):
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: duplicate DeclArray {st.name!r} in same scope"
                    )
                if st.init is not None:
                    _check_expr(
                        st.init,
                        scope,
                        local_arrays,
                        unrolled_vars,
                        frozenset(cur_const_int),
                    )
                local_arrays[st.name] = (st.dtype, st.num_elems)
                local_names.add(st.name)
                cur_regs += st.num_elems * _reg_slots_for_dtype(st.dtype)
                counts["peak_regs"] = max(counts["peak_regs"], cur_regs)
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
                _check_expr(
                    st.value,
                    scope,
                    local_arrays,
                    unrolled_vars,
                    frozenset(cur_const_int),
                )
            elif isinstance(st, Store):
                _check_buffer(
                    st.buf,
                    for_write=True,
                    memspace=st.memspace,
                    local_arrays=local_arrays,
                )
                _check_expr(
                    st.index,
                    scope,
                    local_arrays,
                    unrolled_vars,
                    frozenset(cur_const_int),
                )
                if st.memspace == "local" or st.buf in local_arrays:
                    _check_local_array_index(
                        st.buf,
                        st.index,
                        lanes=1,
                        local_arrays=local_arrays,
                        unrolled_vars=unrolled_vars,
                        const_int_vars=frozenset(cur_const_int),
                    )
                _check_expr(
                    st.value,
                    scope,
                    local_arrays,
                    unrolled_vars,
                    frozenset(cur_const_int),
                )
                counts["stores"] += 1
            elif isinstance(st, VectorLoadUnpack):
                if len(st.dst_names) not in (2, 4):
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: VectorLoadUnpack lanes must be 2 or 4, "
                        f"got {len(st.dst_names)}"
                    )
                _check_buffer(
                    st.buf,
                    for_write=False,
                    memspace=st.memspace,
                    local_arrays=local_arrays,
                )
                _check_expr(
                    st.index,
                    scope,
                    local_arrays,
                    unrolled_vars,
                    frozenset(cur_const_int),
                )
                if st.memspace == "local" or st.buf in local_arrays:
                    _check_local_array_index(
                        st.buf,
                        st.index,
                        lanes=len(st.dst_names),
                        local_arrays=local_arrays,
                        unrolled_vars=unrolled_vars,
                        const_int_vars=frozenset(cur_const_int),
                    )
                for nm in st.dst_names:
                    if nm in local_names:
                        raise LowIrVerificationError(
                            f"kernel {kernel.name!r}: duplicate binding {nm!r} in same scope"
                        )
                    scope[nm] = (st.dtype, False)
                    local_names.add(nm)
                    cur_regs += _reg_slots_for_dtype(st.dtype)
                    counts["lets"] += 1
                counts["peak_regs"] = max(counts["peak_regs"], cur_regs)
                counts["loads"] += 1
            elif isinstance(st, VectorStore):
                if len(st.values) not in (2, 4):
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: VectorStore lanes must be 2 or 4, "
                        f"got {len(st.values)}"
                    )
                v0_dt = st.values[0].dtype
                if any(v.dtype != v0_dt for v in st.values[1:]):
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: VectorStore values must share a single dtype"
                    )
                _check_buffer(
                    st.buf,
                    for_write=True,
                    memspace=st.memspace,
                    local_arrays=local_arrays,
                )
                _check_expr(
                    st.index,
                    scope,
                    local_arrays,
                    unrolled_vars,
                    frozenset(cur_const_int),
                )
                if st.memspace == "local" or st.buf in local_arrays:
                    _check_local_array_index(
                        st.buf,
                        st.index,
                        lanes=len(st.values),
                        local_arrays=local_arrays,
                        unrolled_vars=unrolled_vars,
                        const_int_vars=frozenset(cur_const_int),
                    )
                for val_e in st.values:
                    _check_expr(
                        val_e,
                        scope,
                        local_arrays,
                        unrolled_vars,
                        frozenset(cur_const_int),
                    )
                counts["stores"] += 1
            elif isinstance(st, AtomicAdd):
                _check_buffer(
                    st.buf,
                    for_write=True,
                    memspace=st.memspace,
                    local_arrays=local_arrays,
                )
                _check_expr(
                    st.index,
                    scope,
                    local_arrays,
                    unrolled_vars,
                    frozenset(cur_const_int),
                )
                _check_expr(
                    st.value,
                    scope,
                    local_arrays,
                    unrolled_vars,
                    frozenset(cur_const_int),
                )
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
                _check_buffer(
                    st.buf,
                    for_write=True,
                    memspace=st.memspace,
                    local_arrays=local_arrays,
                )
                _check_expr(
                    st.index,
                    scope,
                    local_arrays,
                    unrolled_vars,
                    frozenset(cur_const_int),
                )
                _check_expr(
                    st.value,
                    scope,
                    local_arrays,
                    unrolled_vars,
                    frozenset(cur_const_int),
                )
                if st.compare is not None:
                    _check_expr(
                        st.compare,
                        scope,
                        local_arrays,
                        unrolled_vars,
                        frozenset(cur_const_int),
                    )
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
                _check_expr(
                    st.pred,
                    scope,
                    local_arrays,
                    unrolled_vars,
                    frozenset(cur_const_int),
                )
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
                _check_expr(
                    st.pred,
                    scope,
                    local_arrays,
                    unrolled_vars,
                    frozenset(cur_const_int),
                )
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
                _check_expr(
                    st.src, scope, local_arrays, unrolled_vars, frozenset(cur_const_int)
                )
                _check_expr(
                    st.lane_or_mask,
                    scope,
                    local_arrays,
                    unrolled_vars,
                    frozenset(cur_const_int),
                )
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
                const_f = frozenset(cur_const_int)
                _check_expr(st.start, scope, local_arrays, unrolled_vars, const_f)
                _check_expr(st.stop, scope, local_arrays, unrolled_vars, const_f)
                _check_expr(st.step, scope, local_arrays, unrolled_vars, const_f)
                counts["loops"] += 1
                next_depth = depth + 1
                counts["max_depth"] = max(counts["max_depth"], next_depth)
                loop_scope = dict(scope)
                loop_scope[st.var] = (st.var_dtype, False)
                is_full_unroll = False
                if (
                    _is_static_local_index(st.start, unrolled_vars, const_f)
                    and _is_static_local_index(st.stop, unrolled_vars, const_f)
                    and _is_static_local_index(st.step, unrolled_vars, const_f)
                ):
                    if st.unroll is True:
                        is_full_unroll = True
                    elif isinstance(st.unroll, int) and st.unroll > 0:
                        s_val = _eval_static_int(st.start)
                        e_val = _eval_static_int(st.stop)
                        step_val = _eval_static_int(st.step)
                        if (
                            s_val is not None
                            and e_val is not None
                            and step_val is not None
                            and step_val > 0
                        ):
                            trips = max(0, (e_val - s_val + step_val - 1) // step_val)
                            if trips <= st.unroll:
                                is_full_unroll = True
                next_unrolled = (
                    unrolled_vars | frozenset((st.var,))
                    if is_full_unroll
                    else unrolled_vars - frozenset((st.var,))
                )
                loop_regs = cur_regs + (
                    0 if is_full_unroll else _reg_slots_for_dtype(st.var_dtype)
                )
                _check_block(
                    st.body,
                    loop_scope,
                    local_arrays,
                    depth=next_depth,
                    in_divergent=in_divergent,
                    unrolled_vars=next_unrolled,
                    const_int_vars=const_f - frozenset((st.var,)),
                    live_regs=loop_regs,
                )
            elif isinstance(st, IfStmt):
                const_f = frozenset(cur_const_int)
                _check_expr(st.cond, scope, local_arrays, unrolled_vars, const_f)
                branch_div = in_divergent or (not st.uniform)
                _check_block(
                    st.then_body,
                    scope,
                    local_arrays,
                    depth=depth,
                    in_divergent=branch_div,
                    unrolled_vars=unrolled_vars,
                    const_int_vars=const_f,
                    live_regs=cur_regs,
                )
                if st.else_body:
                    _check_block(
                        st.else_body,
                        scope,
                        local_arrays,
                        depth=depth,
                        in_divergent=branch_div,
                        unrolled_vars=unrolled_vars,
                        const_int_vars=const_f,
                        live_regs=cur_regs,
                    )
            elif isinstance(st, WhileLoop):
                const_f = frozenset(cur_const_int)
                _check_expr(st.cond, scope, local_arrays, unrolled_vars, const_f)
                loop_div = in_divergent or (not st.uniform)
                counts["loops"] += 1
                next_depth = depth + 1
                counts["max_depth"] = max(counts["max_depth"], next_depth)
                _check_block(
                    st.body,
                    scope,
                    local_arrays,
                    depth=next_depth,
                    in_divergent=loop_div,
                    unrolled_vars=unrolled_vars,
                    const_int_vars=const_f,
                    live_regs=cur_regs,
                )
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
                _check_buffer(
                    st.dst_shared,
                    for_write=True,
                    memspace="shared",
                    local_arrays=local_arrays,
                )
                _check_buffer(
                    st.src_global,
                    for_write=False,
                    memspace="global",
                    local_arrays=local_arrays,
                )
                const_f = frozenset(cur_const_int)
                _check_expr(st.dst_index, scope, local_arrays, unrolled_vars, const_f)
                _check_expr(st.src_index, scope, local_arrays, unrolled_vars, const_f)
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
            _check_expr(gd, root_vars, {}, frozenset(), frozenset())

    _check_block(
        kernel.body,
        root_vars,
        {},
        depth=0,
        in_divergent=False,
        unrolled_vars=frozenset(),
        const_int_vars=frozenset(),
        live_regs=8,
    )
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
        est_regs_per_thread=counts["peak_regs"],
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
