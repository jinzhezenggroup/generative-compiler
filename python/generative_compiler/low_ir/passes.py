"""Composable target-neutral optimization passes on ``low_ir`` kernels.

Passes operate purely on the structured ``low_ir`` AST before target emission:
- :func:`simplify_kernel`: constant folding, algebraic identities, FMA contraction
- :func:`hoist_loop_invariants`: LICM for pure invariant ``Let`` bindings
- :func:`eliminate_cse`: block-scoped common subexpression elimination
- :func:`eliminate_dead_code`: dead branch folding and unused pure ``Let`` removal
- :func:`optimize_kernel` / :func:`optimize_module`: fixed-point pass pipeline
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, replace

if typing.TYPE_CHECKING:
    from fractions import Fraction

from .ir import (
    Assign,
    AsyncCopy,
    AtomicAdd,
    AtomicOp,
    Barrier,
    BinaryOp,
    BreakStmt,
    CastOp,
    Comment,
    Const,
    DeclArray,
    DeclVar,
    Expr,
    FmaOp,
    ForLoop,
    IfStmt,
    KernelFunc,
    Let,
    Load,
    LowIrModule,
    RawStmt,
    ReturnStmt,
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
    expr_free_vars,
    expr_read_buffers,
    is_float_type,
    is_int_type,
    map_expr,
    map_stmt_exprs,
)


@dataclass(frozen=True)
class LowIrPassReport:
    """Summary counters from running :func:`optimize_kernel`."""

    iterations: int
    simplified_exprs: int
    fmas_contracted: int
    hoisted_lets: int
    cse_eliminated: int
    dce_eliminated: int


def _const_is_zero(e: Expr) -> bool:
    if not isinstance(e, Const) or isinstance(e.value, bool):
        return False
    return float(e.value) == 0.0


def _const_is_one(e: Expr) -> bool:
    if not isinstance(e, Const) or isinstance(e.value, bool):
        return False
    return float(e.value) == 1.0


def _num_val(c: Const) -> int | float | Fraction:
    if isinstance(c.value, bool):
        return int(c.value)
    return c.value


def simplify_expr(expr: Expr, *, enable_fma: bool = True) -> Expr:
    """Bottom-up algebraic simplification, constant folding, and FMA contraction."""

    def _rule(e: Expr) -> Expr:
        if isinstance(e, CastOp):
            if isinstance(e.value, Const):
                v = e.value.value
                if e.dtype == "bool":
                    return Const(bool(v), "bool")
                if is_int_type(e.dtype):
                    return Const(int(v), e.dtype)
                if is_float_type(e.dtype):
                    return Const(float(v), e.dtype)
            if e.value.dtype == e.dtype:
                return e.value
            return e

        if isinstance(e, UnaryOp):
            if e.op == "neg":
                if isinstance(e.operand, Const) and not isinstance(
                    e.operand.value, bool
                ):
                    return Const(-e.operand.value, e.dtype)
                if isinstance(e.operand, UnaryOp) and e.operand.op == "neg":
                    return e.operand.operand
            elif e.op == "abs":
                if isinstance(e.operand, Const) and not isinstance(
                    e.operand.value, bool
                ):
                    return Const(abs(e.operand.value), e.dtype)
            elif e.op == "not" and isinstance(e.operand, Const):
                return Const(not bool(e.operand.value), "bool")
            return e

        if isinstance(e, SelectOp):
            if isinstance(e.cond, Const):
                return e.true_val if bool(e.cond.value) else e.false_val
            if e.true_val == e.false_val:
                return e.true_val
            return e

        if isinstance(e, BinaryOp):
            op, lhs, rhs, dt = e.op, e.lhs, e.rhs, e.dtype
            # Constant folding for integer and float binary ops.
            if isinstance(lhs, Const) and isinstance(rhs, Const):
                lv, rv = _num_val(lhs), _num_val(rhs)
                if op == "+":
                    res = lv + rv
                    return Const(int(res) if is_int_type(dt) else float(res), dt)
                if op == "-":
                    res = lv - rv
                    return Const(int(res) if is_int_type(dt) else float(res), dt)
                if op == "*":
                    res = lv * rv
                    return Const(int(res) if is_int_type(dt) else float(res), dt)
                if op == "/" and float(rv) != 0.0:
                    if is_int_type(dt):
                        return Const(int(lv) // int(rv), dt)
                    return Const(float(lv) / float(rv), dt)
                if op == "%" and is_int_type(dt) and int(rv) != 0:
                    return Const(int(lv) % int(rv), dt)
                if op == "==":
                    return Const(lv == rv, "bool")
                if op == "!=":
                    return Const(lv != rv, "bool")
                if op == "<":
                    return Const(lv < rv, "bool")
                if op == "<=":
                    return Const(lv <= rv, "bool")
                if op == ">":
                    return Const(lv > rv, "bool")
                if op == ">=":
                    return Const(lv >= rv, "bool")
                if op == "&&":
                    return Const(bool(lhs.value) and bool(rhs.value), "bool")
                if op == "||":
                    return Const(bool(lhs.value) or bool(rhs.value), "bool")

            # Algebraic identities (exact for ints and standard IEEE-safe units).
            # Never fold or FMA-contract strict IEEE-754 rounded (``rn``) ops.
            if e.rounding == "rn":
                return e
            if op == "+":
                if _const_is_zero(rhs):
                    return lhs
                if _const_is_zero(lhs):
                    return rhs
                if enable_fma and dt in ("f32", "f64"):
                    if (
                        isinstance(lhs, BinaryOp)
                        and lhs.op == "*"
                        and lhs.dtype == dt
                        and lhs.rounding == "default"
                    ):
                        return FmaOp(lhs.lhs, lhs.rhs, rhs, dt)
                    if (
                        isinstance(rhs, BinaryOp)
                        and rhs.op == "*"
                        and rhs.dtype == dt
                        and rhs.rounding == "default"
                    ):
                        return FmaOp(rhs.lhs, rhs.rhs, lhs, dt)
            elif op == "-":
                if _const_is_zero(rhs):
                    return lhs
                if _const_is_zero(lhs):
                    return UnaryOp("neg", rhs, dt)
                if is_int_type(dt) and lhs == rhs:
                    return Const(0, dt)
            elif op == "*":
                if _const_is_one(rhs):
                    return lhs
                if _const_is_one(lhs):
                    return rhs
                if is_int_type(dt) and (_const_is_zero(lhs) or _const_is_zero(rhs)):
                    return Const(0, dt)
            elif op == "/":
                if _const_is_one(rhs):
                    return lhs
            elif op == "&&":
                if isinstance(lhs, Const):
                    return rhs if bool(lhs.value) else Const(False, "bool")
                if isinstance(rhs, Const):
                    return lhs if bool(rhs.value) else Const(False, "bool")
            elif op == "||":
                if isinstance(lhs, Const):
                    return Const(True, "bool") if bool(lhs.value) else rhs
                if isinstance(rhs, Const):
                    return Const(True, "bool") if bool(rhs.value) else lhs
            return e

        return e

    return map_expr(expr, _rule)


def _count_fmas_in_stmts(stmts: typing.Sequence[Stmt]) -> int:
    total = 0

    def _visit(e: Expr) -> Expr:
        nonlocal total
        if isinstance(e, FmaOp):
            total += 1
        return e

    for st in stmts:
        map_stmt_exprs(st, _visit)
    return total


def simplify_kernel(
    kernel: KernelFunc, *, enable_fma: bool = True
) -> tuple[KernelFunc, int, int]:
    """Simplify all expressions in ``kernel``; returns ``(kernel, changed, fmas)``."""
    before_fmas = _count_fmas_in_stmts(kernel.body)
    changed = 0

    def _simp(e: Expr) -> Expr:
        nonlocal changed
        out = simplify_expr(e, enable_fma=enable_fma)
        if out != e:
            changed += 1
        return out

    new_body = tuple(map_stmt_exprs(st, _simp) for st in kernel.body)
    after_fmas = _count_fmas_in_stmts(new_body)
    return replace(kernel, body=new_body), changed, max(0, after_fmas - before_fmas)


def _collect_written_vars_and_bufs(
    stmts: typing.Sequence[Stmt],
) -> tuple[set[str], set[str], bool]:
    """Collect mutated variable names, written buffer names, and barrier/raw presence."""
    mut_vars: set[str] = set()
    written_bufs: set[str] = set()
    has_side_barrier = False

    def _walk(body: typing.Sequence[Stmt]) -> None:
        nonlocal has_side_barrier
        for st in body:
            if isinstance(st, (Assign, DeclVar)):
                mut_vars.add(st.name)
            elif isinstance(st, DeclArray):
                mut_vars.add(st.name)
                written_bufs.add(st.name)
            elif isinstance(st, (Store, VectorStore, AtomicAdd)):
                written_bufs.add(st.buf)
            elif isinstance(st, AtomicOp):
                written_bufs.add(st.buf)
                if st.dst is not None:
                    mut_vars.add(st.dst)
                has_side_barrier = True
            elif isinstance(st, AsyncCopy):
                written_bufs.add(st.dst_shared)
                has_side_barrier = True
            elif isinstance(
                st, (WarpReduce, WarpBallot, WarpShuffle, WarpVote, WarpScan)
            ):
                mut_vars.add(st.dst)
                has_side_barrier = True
            elif isinstance(st, (Barrier, RawStmt, BreakStmt, ReturnStmt)):
                has_side_barrier = True
            elif isinstance(st, ForLoop):
                mut_vars.add(st.var)
                _walk(st.body)
            elif isinstance(st, IfStmt):
                _walk(st.then_body)
                _walk(st.else_body)
            elif isinstance(st, WhileLoop):
                _walk(st.body)

    _walk(stmts)
    return mut_vars, written_bufs, has_side_barrier


def hoist_loop_invariants(kernel: KernelFunc) -> tuple[KernelFunc, int]:
    """Hoist pure loop-invariant ``Let`` bindings out of ``ForLoop`` bodies (LICM)."""
    hoisted_count = 0

    def _rewrite_block(stmts: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
        nonlocal hoisted_count
        out: list[Stmt] = []
        enclosing_bound: set[str] = set()
        for st in stmts:
            if isinstance(st, (Let, DeclVar, DeclArray)):
                enclosing_bound.add(st.name)
            elif isinstance(st, VectorLoadUnpack):
                enclosing_bound.update(st.dst_names)
        for st in stmts:
            if isinstance(st, ForLoop):
                inner_body = _rewrite_block(st.body)
                mut_vars, written_bufs, has_barrier = _collect_written_vars_and_bufs(
                    inner_body
                )
                # Only hoist top-level Let bindings from the loop body when the loop
                # does not introduce synchronization barriers before them.
                if has_barrier:
                    out.append(replace(st, body=inner_body))
                    continue
                loop_defined: set[str] = {st.var} | mut_vars
                hoisted: list[Let] = []
                remaining: list[Stmt] = []
                for inner in inner_body:
                    if isinstance(inner, Let):
                        fvs = expr_free_vars(inner.value)
                        rbufs = expr_read_buffers(inner.value)
                        if (
                            not (fvs & loop_defined)
                            and not (rbufs & written_bufs)
                            and not isinstance(inner.value, (Load, VectorLoad))
                            and inner.name not in enclosing_bound
                        ):
                            hoisted.append(inner)
                            enclosing_bound.add(inner.name)
                            hoisted_count += 1
                            continue
                        loop_defined.add(inner.name)
                    if isinstance(inner, VectorLoadUnpack):
                        loop_defined.update(inner.dst_names)
                    remaining.append(inner)
                out.extend(hoisted)
                out.append(replace(st, body=tuple(remaining)))
            elif isinstance(st, IfStmt):
                out.append(
                    replace(
                        st,
                        then_body=_rewrite_block(st.then_body),
                        else_body=_rewrite_block(st.else_body),
                    )
                )
            elif isinstance(st, WhileLoop):
                out.append(replace(st, body=_rewrite_block(st.body)))
            else:
                out.append(st)
        return tuple(out)

    new_body = _rewrite_block(kernel.body)
    return replace(kernel, body=new_body), hoisted_count


def _subst_var_in_expr(expr: Expr, subst: dict[str, Var]) -> Expr:
    if not subst:
        return expr
    return map_expr(expr, lambda e: subst.get(e.name, e) if isinstance(e, Var) else e)


def eliminate_cse(kernel: KernelFunc) -> tuple[KernelFunc, int]:
    """Block-scoped common subexpression elimination on pure ``Let`` bindings."""
    eliminated = 0

    def _rewrite_block(
        stmts: tuple[Stmt, ...],
        outer_subst: dict[str, Var],
    ) -> tuple[Stmt, ...]:
        nonlocal eliminated
        # expr -> (canonical Var, read_vars, read_bufs)
        available: dict[Expr, tuple[Var, frozenset[str], frozenset[str]]] = {}
        subst = dict(outer_subst)
        out: list[Stmt] = []

        def _invalidate_var(vname: str) -> None:
            for k in [k for k, (_, rvs, _) in available.items() if vname in rvs]:
                available.pop(k, None)

        def _invalidate_buf(bname: str) -> None:
            for k in [k for k, (_, _, rbs) in available.items() if bname in rbs]:
                available.pop(k, None)

        for st in stmts:
            if isinstance(st, Let):
                val = _subst_var_in_expr(st.value, subst)
                # Only CSE non-trivial pure expressions (avoid aliasing bare Const/Var
                # only when redundant, or deduplicate identical compound/load exprs).
                if not isinstance(val, (Const, Var)):
                    hit = available.get(val)
                    if hit is not None and hit[0].dtype == st.dtype:
                        subst[st.name] = hit[0]
                        eliminated += 1
                        continue
                    available[val] = (
                        Var(st.name, st.dtype),
                        expr_free_vars(val),
                        expr_read_buffers(val),
                    )
                out.append(Let(st.name, st.dtype, val))
            elif isinstance(st, DeclVar):
                init = None if st.init is None else _subst_var_in_expr(st.init, subst)
                _invalidate_var(st.name)
                out.append(DeclVar(st.name, st.dtype, init))
            elif isinstance(st, DeclArray):
                init = None if st.init is None else _subst_var_in_expr(st.init, subst)
                _invalidate_var(st.name)
                _invalidate_buf(st.name)
                out.append(DeclArray(st.name, st.dtype, st.num_elems, init))
            elif isinstance(st, Assign):
                val = _subst_var_in_expr(st.value, subst)
                _invalidate_var(st.name)
                out.append(Assign(st.name, val, st.op))
            elif isinstance(st, Store):
                _invalidate_buf(st.buf)
                out.append(
                    Store(
                        st.buf,
                        _subst_var_in_expr(st.index, subst),
                        _subst_var_in_expr(st.value, subst),
                        st.memspace,
                    )
                )
            elif isinstance(st, VectorLoadUnpack):
                for nm in st.dst_names:
                    _invalidate_var(nm)
                out.append(
                    VectorLoadUnpack(
                        st.buf,
                        _subst_var_in_expr(st.index, subst),
                        st.dst_names,
                        st.dtype,
                        st.readonly_cache,
                        st.memspace,
                    )
                )
            elif isinstance(st, VectorStore):
                _invalidate_buf(st.buf)
                out.append(
                    VectorStore(
                        st.buf,
                        _subst_var_in_expr(st.index, subst),
                        tuple(_subst_var_in_expr(v, subst) for v in st.values),
                        st.dtype,
                        st.memspace,
                    )
                )
            elif isinstance(st, AtomicAdd):
                _invalidate_buf(st.buf)
                out.append(
                    AtomicAdd(
                        st.buf,
                        _subst_var_in_expr(st.index, subst),
                        _subst_var_in_expr(st.value, subst),
                        st.memspace,
                    )
                )
            elif isinstance(st, AtomicOp):
                _invalidate_buf(st.buf)
                if st.dst is not None:
                    _invalidate_var(st.dst)
                out.append(
                    AtomicOp(
                        st.op,
                        st.buf,
                        _subst_var_in_expr(st.index, subst),
                        _subst_var_in_expr(st.value, subst),
                        st.dst,
                        st.dtype,
                        st.memspace,
                        None
                        if st.compare is None
                        else _subst_var_in_expr(st.compare, subst),
                    )
                )
            elif isinstance(st, AsyncCopy):
                _invalidate_buf(st.dst_shared)
                out.append(
                    AsyncCopy(
                        st.dst_shared,
                        _subst_var_in_expr(st.dst_index, subst),
                        st.src_global,
                        _subst_var_in_expr(st.src_index, subst),
                        st.num_bytes,
                    )
                )
            elif isinstance(st, (WarpReduce, WarpScan)):
                _invalidate_var(st.dst)
                out.append(st)
            elif isinstance(st, WarpBallot):
                _invalidate_var(st.dst)
                out.append(
                    WarpBallot(st.dst, _subst_var_in_expr(st.pred, subst), st.width)
                )
            elif isinstance(st, WarpVote):
                _invalidate_var(st.dst)
                out.append(
                    WarpVote(
                        st.op, st.dst, _subst_var_in_expr(st.pred, subst), st.width
                    )
                )
            elif isinstance(st, WarpShuffle):
                _invalidate_var(st.dst)
                out.append(
                    WarpShuffle(
                        st.op,
                        st.dst,
                        _subst_var_in_expr(st.src, subst),
                        _subst_var_in_expr(st.lane_or_mask, subst),
                        st.width,
                        st.dtype,
                    )
                )
            elif isinstance(st, (Barrier, RawStmt, BreakStmt, ReturnStmt)):
                available.clear()
                out.append(st)
            elif isinstance(st, ForLoop):
                mut_v, wr_b, has_bar = _collect_written_vars_and_bufs(st.body)
                if has_bar:
                    available.clear()
                else:
                    for v in mut_v:
                        _invalidate_var(v)
                    for b in wr_b:
                        _invalidate_buf(b)
                inner_subst = {k: v for k, v in subst.items() if k != st.var}
                out.append(
                    ForLoop(
                        st.var,
                        _subst_var_in_expr(st.start, subst),
                        _subst_var_in_expr(st.stop, subst),
                        _rewrite_block(st.body, inner_subst),
                        _subst_var_in_expr(st.step, subst),
                        st.var_dtype,
                        st.parallel,
                        st.unroll,
                    )
                )
            elif isinstance(st, IfStmt):
                mut_v, wr_b, has_bar = _collect_written_vars_and_bufs(
                    (*st.then_body, *st.else_body)
                )
                if has_bar:
                    available.clear()
                else:
                    for v in mut_v:
                        _invalidate_var(v)
                    for b in wr_b:
                        _invalidate_buf(b)
                out.append(
                    IfStmt(
                        _subst_var_in_expr(st.cond, subst),
                        _rewrite_block(st.then_body, subst),
                        _rewrite_block(st.else_body, subst),
                        st.uniform,
                    )
                )
            elif isinstance(st, WhileLoop):
                available.clear()
                out.append(
                    WhileLoop(
                        _subst_var_in_expr(st.cond, subst),
                        _rewrite_block(st.body, subst),
                        st.uniform,
                    )
                )
            else:
                out.append(st)
        return tuple(out)

    new_body = _rewrite_block(kernel.body, {})
    return replace(kernel, body=new_body), eliminated


def eliminate_dead_code(kernel: KernelFunc) -> tuple[KernelFunc, int]:
    """Fold constant-condition branches and remove unused pure ``Let`` bindings."""
    removed = 0

    def _fold_branches(stmts: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
        nonlocal removed
        out: list[Stmt] = []
        for st in stmts:
            if isinstance(st, IfStmt):
                tb = _fold_branches(st.then_body)
                eb = _fold_branches(st.else_body)
                if isinstance(st.cond, Const):
                    removed += 1
                    out.extend(tb if bool(st.cond.value) else eb)
                elif not tb and not eb:
                    removed += 1
                else:
                    out.append(replace(st, then_body=tb, else_body=eb))
            elif isinstance(st, (ForLoop, WhileLoop)):
                out.append(replace(st, body=_fold_branches(st.body)))
            else:
                out.append(st)
        return tuple(out)

    folded = _fold_branches(kernel.body)

    def _dce_block(
        stmts: tuple[Stmt, ...], live_after: set[str]
    ) -> tuple[tuple[Stmt, ...], set[str]]:
        nonlocal removed
        live = set(live_after)
        kept_rev: list[Stmt] = []
        for st in reversed(stmts):
            if isinstance(st, Let):
                if st.name not in live:
                    removed += 1
                    continue
                live.discard(st.name)
                live.update(expr_free_vars(st.value))
                kept_rev.append(st)
            elif isinstance(st, (DeclVar, DeclArray)):
                live.discard(st.name)
                if st.init is not None:
                    live.update(expr_free_vars(st.init))
                kept_rev.append(st)
            elif isinstance(st, Assign):
                live.update(expr_free_vars(st.value))
                if st.op != "=":
                    live.add(st.name)
                kept_rev.append(st)
            elif isinstance(st, (Store, AtomicAdd)):
                live.update(expr_free_vars(st.index))
                live.update(expr_free_vars(st.value))
                kept_rev.append(st)
            elif isinstance(st, VectorStore):
                live.update(expr_free_vars(st.index))
                for v in st.values:
                    live.update(expr_free_vars(v))
                kept_rev.append(st)
            elif isinstance(st, AtomicOp):
                live.update(expr_free_vars(st.index))
                live.update(expr_free_vars(st.value))
                if st.compare is not None:
                    live.update(expr_free_vars(st.compare))
                if st.dst is not None:
                    live.add(st.dst)
                kept_rev.append(st)
            elif isinstance(st, (WarpBallot, WarpVote)):
                live.update(expr_free_vars(st.pred))
                live.add(st.dst)
                kept_rev.append(st)
            elif isinstance(st, WarpShuffle):
                live.update(expr_free_vars(st.src))
                live.update(expr_free_vars(st.lane_or_mask))
                live.add(st.dst)
                kept_rev.append(st)
            elif isinstance(st, (BreakStmt, ReturnStmt)):
                kept_rev.append(st)
            elif isinstance(st, VectorLoadUnpack):
                if not any(nm in live for nm in st.dst_names):
                    removed += 1
                    continue
                live.difference_update(st.dst_names)
                live.update(expr_free_vars(st.index))
                kept_rev.append(st)
            elif isinstance(st, VectorStore):
                live.update(expr_free_vars(st.index))
                for v in st.values:
                    live.update(expr_free_vars(v))
                kept_rev.append(st)
            elif isinstance(st, AsyncCopy):
                live.update(expr_free_vars(st.dst_index))
                live.update(expr_free_vars(st.src_index))
                kept_rev.append(st)
            elif isinstance(st, (WarpReduce, WarpScan)):
                live.add(st.src)
                live.add(st.dst)
                kept_rev.append(st)
            elif isinstance(st, ForLoop):
                # Fixed-point liveness around loop body (vars live at exit may be
                # used on subsequent iterations).
                body_live = set(live)
                for _ in range(2):
                    new_body, next_live = _dce_block(st.body, body_live)
                    body_live = live | next_live
                new_body, body_in = _dce_block(st.body, body_live)
                live = (
                    (live | body_in) - {st.var}
                    | expr_free_vars(st.start)
                    | expr_free_vars(st.stop)
                    | expr_free_vars(st.step)
                )
                kept_rev.append(replace(st, body=new_body))
            elif isinstance(st, IfStmt):
                new_then, then_in = _dce_block(st.then_body, live)
                new_else, else_in = _dce_block(st.else_body, live)
                live = then_in | else_in | expr_free_vars(st.cond)
                kept_rev.append(replace(st, then_body=new_then, else_body=new_else))
            elif isinstance(st, WhileLoop):
                body_live = set(live) | expr_free_vars(st.cond)
                for _ in range(2):
                    new_body, next_live = _dce_block(st.body, body_live)
                    body_live = live | next_live | expr_free_vars(st.cond)
                new_body, body_in = _dce_block(st.body, body_live)
                live = live | body_in | expr_free_vars(st.cond)
                kept_rev.append(replace(st, body=new_body))
            elif isinstance(st, (Barrier, Comment, RawStmt)):
                kept_rev.append(st)
        kept_rev.reverse()
        return tuple(kept_rev), live

    final_body, _ = _dce_block(folded, set())
    return replace(kernel, body=final_body), removed


def optimize_kernel(
    kernel: KernelFunc,
    *,
    enable_fma: bool = True,
    enable_licm: bool = True,
    enable_cse: bool = True,
    enable_dce: bool = True,
    max_iterations: int = 4,
) -> tuple[KernelFunc, LowIrPassReport]:
    """Run the composable ``low_ir`` optimization pipeline to a fixed point."""
    cur = kernel
    tot_simp = 0
    tot_fma = 0
    tot_licm = 0
    tot_cse = 0
    tot_dce = 0
    iters = 0
    for it in range(1, max_iterations + 1):
        iters = it
        prev = cur
        cur, s_cnt, f_cnt = simplify_kernel(cur, enable_fma=enable_fma)
        tot_simp += s_cnt
        tot_fma += f_cnt
        if enable_licm:
            cur, h_cnt = hoist_loop_invariants(cur)
            tot_licm += h_cnt
        if enable_cse:
            cur, c_cnt = eliminate_cse(cur)
            tot_cse += c_cnt
        if enable_dce:
            cur, d_cnt = eliminate_dead_code(cur)
            tot_dce += d_cnt
        if cur == prev:
            break
    return cur, LowIrPassReport(
        iterations=iters,
        simplified_exprs=tot_simp,
        fmas_contracted=tot_fma,
        hoisted_lets=tot_licm,
        cse_eliminated=tot_cse,
        dce_eliminated=tot_dce,
    )


def optimize_module(
    module: LowIrModule,
    *,
    enable_fma: bool = True,
    enable_licm: bool = True,
    enable_cse: bool = True,
    enable_dce: bool = True,
    max_iterations: int = 4,
) -> tuple[LowIrModule, dict[str, LowIrPassReport]]:
    """Optimize every kernel in ``module`` and return per-kernel pass reports."""
    new_kernels: list[KernelFunc] = []
    reports: dict[str, LowIrPassReport] = {}
    for k in module.kernels:
        opt_k, rep = optimize_kernel(
            k,
            enable_fma=enable_fma,
            enable_licm=enable_licm,
            enable_cse=enable_cse,
            enable_dce=enable_dce,
            max_iterations=max_iterations,
        )
        new_kernels.append(opt_k)
        reports[k.name] = rep
    return replace(module, kernels=tuple(new_kernels)), reports
