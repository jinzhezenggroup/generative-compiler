"""Capability-driven IR-to-IR target legalization passes for ``low_ir``.

Every hardware target declares its capabilities via :class:`TargetCapabilities`
(FP64/FP16/BF16 support, shared memory budget, subgroup reduction support,
asynchronous global-to-shared copy, MMA shapes, vector width). Before any
target printer runs, :func:`legalize_kernel_for_capabilities` and
:func:`legalize_module_for_capabilities` transform unsupported IR constructs
into portable, verified ``low_ir`` equivalents:

- :func:`lower_fp64_to_fp32`: demotes ``f64`` to ``f32`` across parameters,
  shared buffers, expressions, and statements when ``not caps.supports_fp64``.
- :func:`lower_async_copy_to_sync`: rewrites :class:`AsyncCopy` (and async
  pipeline commit/wait barriers) into synchronous shared-memory loads/stores.
- :func:`lower_warp_reduce_to_shared`: lowers :class:`WarpReduce` into a
  race-free shared-memory tree reduction with uniform workgroup barriers when
  a target lacks native subgroup shuffle instructions.
- :func:`scalarize_vector_loads`: lowers :class:`VectorLoad` nodes exceeding
  ``caps.max_vec_width`` into scalar :class:`Load` nodes.

This module is strictly stdlib-only (no NumPy, PyTorch, JAX, or GPU runtime).
"""

from __future__ import annotations

import typing
from dataclasses import dataclass, replace

from .ir import (
    Assign,
    AsyncCopy,
    AtomicAdd,
    Barrier,
    BinaryOp,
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
    KernelFunc,
    KernelParam,
    Let,
    Load,
    LowIrModule,
    MathCall,
    ScalarParam,
    ScalarType,
    SelectOp,
    SharedBuffer,
    Stmt,
    Store,
    UnaryOp,
    Var,
    VectorLoad,
    WarpReduce,
    WhileLoop,
    is_float_type,
    map_expr,
    map_stmt_exprs,
)
from .verify import LowIrVerificationError, verify_kernel

if typing.TYPE_CHECKING:
    from .mma import MmaShape


@dataclass(frozen=True)
class TargetCapabilities:
    """Declarative hardware capability contract driving IR legalization."""

    supports_fp64: bool = True
    supports_fp16: bool = True
    supports_bf16: bool = False
    supports_shared_memory: bool = True
    max_shared_bytes: int = 49152
    supports_subgroup_reduce: bool = True
    subgroup_size: int = 32
    supports_async_copy: bool = False
    supports_mma: bool = False
    mma_shapes: tuple[MmaShape, ...] = ()
    supports_atomics_f32: bool = True
    supports_atomics_f64: bool = False
    max_workgroup_size: int = 1024
    max_vec_width: int = 4

    def __post_init__(self) -> None:
        if self.max_shared_bytes < 0:
            raise ValueError("max_shared_bytes must be non-negative")
        if self.subgroup_size < 1:
            raise ValueError("subgroup_size must be positive")
        if self.max_workgroup_size < 1:
            raise ValueError("max_workgroup_size must be positive")
        if self.max_vec_width < 1:
            raise ValueError("max_vec_width must be positive")


@dataclass(frozen=True)
class LegalizationReport:
    """Per-kernel legalization statistics emitted by capability-driven passes."""

    async_copies_lowered: int = 0
    warp_reduces_lowered: int = 0
    vector_loads_scalarized: int = 0
    fp64_demoted: int = 0
    barriers_checked: int = 0


# ---------------------------------------------------------------------------
# Pass 1: AsyncCopy -> Synchronous Shared-Memory Load + Store
# ---------------------------------------------------------------------------


def lower_async_copy_to_sync(kernel: KernelFunc) -> tuple[KernelFunc, int]:
    """Replace ``AsyncCopy`` with synchronous ``Store(dst, Load(src))``.

    Also strips ``cp_async_commit`` / ``cp_async_wait`` barriers into
    non-semantic comments so non-Ampere backends never emit PTX async-pipeline
    directives.
    """
    shared_dtypes: dict[str, ScalarType] = {
        sb.name: sb.dtype for sb in kernel.shared_buffers
    }
    buf_dtypes: dict[str, ScalarType] = {
        p.name: p.dtype for p in kernel.params if isinstance(p, BufferParam)
    }
    lowered = 0

    def _rewrite_block(stmts: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
        nonlocal lowered
        out: list[Stmt] = []
        for st in stmts:
            if isinstance(st, AsyncCopy):
                dst_dt = shared_dtypes.get(st.dst_shared)
                if dst_dt is None:
                    raise LowIrVerificationError(
                        f"kernel {kernel.name!r}: AsyncCopy targets unknown shared buffer {st.dst_shared!r}"
                    )
                src_dt = buf_dtypes.get(st.src_global, dst_dt)
                load_expr: Expr = Load(
                    st.src_global,
                    st.src_index,
                    src_dt,
                    memspace="global",
                )
                if src_dt != dst_dt:
                    load_expr = CastOp(load_expr, dst_dt)
                out.append(
                    Store(
                        st.dst_shared,
                        st.dst_index,
                        load_expr,
                        memspace="shared",
                    )
                )
                lowered += 1
            elif isinstance(st, Barrier) and st.kind in (
                "cp_async_commit",
                "cp_async_wait",
            ):
                out.append(Comment(f"{st.kind} lowered to synchronous copy"))
            elif isinstance(st, ForLoop):
                out.append(replace(st, body=_rewrite_block(st.body)))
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
    if lowered == 0 and new_body == kernel.body:
        return kernel, 0
    return replace(kernel, body=new_body), lowered


# ---------------------------------------------------------------------------
# Pass 2: WarpReduce -> Race-Free Shared-Memory Tree Reduction
# ---------------------------------------------------------------------------


def _linear_tid_expr(workgroup_size: tuple[int, int, int]) -> Expr:
    """Build a 1D workgroup-local linear thread index in ``[0, wx*wy*wz)``."""
    wx, wy, wz = workgroup_size
    tx: Expr = IntrinsicIdx("thread_id", 0, "i32")
    if wy == 1 and wz == 1:
        return tx
    ty: Expr = IntrinsicIdx("thread_id", 1, "i32")
    if wz == 1:
        return BinaryOp("+", BinaryOp("*", ty, Const(wx, "i32"), "i32"), tx, "i32")
    tz: Expr = IntrinsicIdx("thread_id", 2, "i32")
    zy = BinaryOp("+", BinaryOp("*", tz, Const(wy, "i32"), "i32"), ty, "i32")
    return BinaryOp("+", BinaryOp("*", zy, Const(wx, "i32"), "i32"), tx, "i32")


def _reduce_combine_expr(op: str, lhs: Expr, rhs: Expr, dtype: ScalarType) -> Expr:
    """Build the binary reduction combiner expression for ``sum``/``max``/``min``."""
    if op == "sum":
        return BinaryOp("+", lhs, rhs, dtype)
    if op == "max":
        if is_float_type(dtype):
            return MathCall("max", (lhs, rhs), dtype)
        return SelectOp(BinaryOp(">", lhs, rhs, "bool"), lhs, rhs, dtype)
    if op == "min":
        if is_float_type(dtype):
            return MathCall("min", (lhs, rhs), dtype)
        return SelectOp(BinaryOp("<", lhs, rhs, "bool"), lhs, rhs, dtype)
    raise ValueError(f"unsupported WarpReduce op: {op!r}")


def lower_warp_reduce_to_shared(
    kernel: KernelFunc,
    subgroup_size: int = 32,
) -> tuple[KernelFunc, int]:
    """Lower ``WarpReduce`` into a race-free shared-memory tree reduction.

    Allocates one ``SharedBuffer("_lwr_smem_<dtype>", dtype, max_threads)`` per
    distinct reduced scalar type and replaces each :class:`WarpReduce` with a
    double-buffered barrier tree reduction matching ``__shfl_down_sync``
    down-reduction semantics across ``width`` lanes.
    """
    if subgroup_size < 1:
        raise ValueError(f"subgroup_size must be positive, got {subgroup_size}")

    wx, wy, wz = kernel.workgroup_size
    max_threads = max(1, wx * wy * wz)
    existing_names: set[str] = {p.name for p in kernel.params} | {
        sb.name for sb in kernel.shared_buffers
    }
    smem_by_dtype: dict[ScalarType, str] = {}
    added_shared: list[SharedBuffer] = []
    lowered = 0

    def _get_or_alloc_smem(dtype: ScalarType) -> str:
        existing = smem_by_dtype.get(dtype)
        if existing is not None:
            return existing
        base = f"_lwr_smem_{dtype}"
        cand = base
        suffix = 0
        while cand in existing_names:
            cand = f"{base}_{suffix}"
            suffix += 1
        existing_names.add(cand)
        smem_by_dtype[dtype] = cand
        added_shared.append(SharedBuffer(cand, dtype, max_threads))
        return cand

    def _expand_warp_reduce(st: WarpReduce, idx: int) -> tuple[Stmt, ...]:
        smem = _get_or_alloc_smem(st.dtype)
        pfx = f"_lwr_{idx}"
        tid_v = f"{pfx}_tid"
        lane_v = f"{pfx}_lane"
        step_v = f"{pfx}_step"
        off_v = f"{pfx}_off"
        next_v = f"{pfx}_next"
        other_v = f"{pfx}_other"
        num_steps = st.width.bit_length() - 1

        tid_ref = Var(tid_v, "i32")
        lane_ref = Var(lane_v, "i32")
        off_ref = Var(off_v, "i32")
        next_ref = Var(next_v, st.dtype)
        other_ref = Var(other_v, st.dtype)

        # Guard ensures lanes only read partners inside their own width-lane
        # subgroup and strictly within the active workgroup thread range.
        in_subgroup = BinaryOp(
            "<",
            BinaryOp("+", lane_ref, off_ref, "i32"),
            Const(st.width, "i32"),
            "bool",
        )
        in_workgroup = BinaryOp(
            "<",
            BinaryOp("+", tid_ref, off_ref, "i32"),
            Const(max_threads, "i32"),
            "bool",
        )
        partner_idx = BinaryOp("+", tid_ref, off_ref, "i32")

        tree_loop = ForLoop(
            var=step_v,
            start=Const(0, "i32"),
            stop=Const(num_steps, "i32"),
            step=Const(1, "i32"),
            var_dtype="i32",
            body=(
                Let(
                    off_v,
                    "i32",
                    BinaryOp(
                        ">>",
                        Const(st.width // 2, "i32"),
                        Var(step_v, "i32"),
                        "i32",
                    ),
                ),
                DeclVar(
                    next_v,
                    st.dtype,
                    Load(smem, tid_ref, st.dtype, memspace="shared"),
                ),
                IfStmt(
                    cond=BinaryOp("&&", in_subgroup, in_workgroup, "bool"),
                    then_body=(
                        Let(
                            other_v,
                            st.dtype,
                            Load(smem, partner_idx, st.dtype, memspace="shared"),
                        ),
                        Assign(
                            next_v,
                            _reduce_combine_expr(st.op, next_ref, other_ref, st.dtype),
                        ),
                    ),
                    uniform=False,
                ),
                # Uniform barriers separate all reads from all writes to prevent
                # WAR/RAW races across threads when writing back to shared memory.
                Barrier("block_sync"),
                Store(smem, tid_ref, next_ref, memspace="shared"),
                Barrier("block_sync"),
            ),
        )

        return (
            Let(tid_v, "i32", _linear_tid_expr(kernel.workgroup_size)),
            Let(
                lane_v,
                "i32",
                BinaryOp("%", tid_ref, Const(st.width, "i32"), "i32"),
            ),
            Store(smem, tid_ref, Var(st.src, st.dtype), memspace="shared"),
            Barrier("block_sync"),
            tree_loop,
            Assign(st.dst, Load(smem, tid_ref, st.dtype, memspace="shared")),
            # Trailing barrier keeps shared scratch safe if reused later in the block/loop.
            Barrier("block_sync"),
        )

    def _rewrite_block(stmts: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
        nonlocal lowered
        out: list[Stmt] = []
        for st in stmts:
            if isinstance(st, WarpReduce):
                out.extend(_expand_warp_reduce(st, lowered))
                lowered += 1
            elif isinstance(st, ForLoop):
                out.append(replace(st, body=_rewrite_block(st.body)))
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
    if lowered == 0:
        return kernel, 0
    return (
        replace(
            kernel,
            shared_buffers=(*kernel.shared_buffers, *added_shared),
            body=new_body,
        ),
        lowered,
    )


# ---------------------------------------------------------------------------
# Pass 3: Scalarization of Over-Wide VectorLoads
# ---------------------------------------------------------------------------


def scalarize_vector_loads(
    kernel: KernelFunc,
    max_vec_width: int = 1,
) -> tuple[KernelFunc, int]:
    """Lower ``VectorLoad`` expressions wider than ``max_vec_width`` to scalar ``Load``."""
    scalarized = 0

    def _rewrite_expr(expr: Expr) -> Expr:
        nonlocal scalarized
        if isinstance(expr, VectorLoad) and expr.lanes > max_vec_width:
            scalarized += 1
            return Load(
                expr.buf,
                expr.index,
                expr.dtype,
                readonly_cache=expr.readonly_cache,
                memspace=expr.memspace,
            )
        return expr

    new_body = tuple(map_stmt_exprs(st, _rewrite_expr) for st in kernel.body)
    if scalarized == 0:
        return kernel, 0
    return replace(kernel, body=new_body), scalarized


# ---------------------------------------------------------------------------
# Pass 4: FP64 -> FP32 Demotion
# ---------------------------------------------------------------------------


def lower_fp64_to_fp32(kernel: KernelFunc) -> tuple[KernelFunc, int]:
    """Demote all ``f64`` types in ``kernel`` to ``f32``.

    Rewrites buffer/scalar parameters, shared memory declarations, every
    expression node, and every statement binding/reduction dtype. Returns
    ``(demoted_kernel, num_demoted_sites)``.
    """
    demoted = 0

    def _demote_dtype(dt: ScalarType) -> ScalarType:
        nonlocal demoted
        if dt == "f64":
            demoted += 1
            return "f32"
        return dt

    def _demote_expr(expr: Expr) -> Expr:
        nonlocal demoted
        if isinstance(expr, Var) and expr.dtype == "f64":
            demoted += 1
            return Var(expr.name, "f32")
        if isinstance(expr, Const) and expr.dtype == "f64":
            demoted += 1
            return Const(expr.value, "f32")
        if isinstance(expr, UnaryOp) and expr.dtype == "f64":
            demoted += 1
            return UnaryOp(expr.op, expr.operand, "f32")
        if isinstance(expr, BinaryOp) and expr.dtype == "f64":
            demoted += 1
            return BinaryOp(expr.op, expr.lhs, expr.rhs, "f32")
        if isinstance(expr, FmaOp) and expr.dtype == "f64":
            demoted += 1
            return FmaOp(expr.a, expr.b, expr.c, "f32")
        if isinstance(expr, SelectOp) and expr.dtype == "f64":
            demoted += 1
            return SelectOp(expr.cond, expr.true_val, expr.false_val, "f32")
        if isinstance(expr, CastOp) and expr.dtype == "f64":
            demoted += 1
            # Collapse now-redundant f32 -> f32 casts after demotion.
            if expr.value.dtype == "f32":
                return expr.value
            return CastOp(expr.value, "f32")
        if isinstance(expr, MathCall) and expr.dtype == "f64":
            demoted += 1
            return MathCall(expr.fn, expr.args, "f32")
        if isinstance(expr, IntrinsicIdx) and expr.dtype == "f64":
            demoted += 1
            return IntrinsicIdx(expr.kind, expr.axis, "f32")
        if isinstance(expr, Load) and expr.dtype == "f64":
            demoted += 1
            return Load(
                expr.buf,
                expr.index,
                "f32",
                readonly_cache=expr.readonly_cache,
                memspace=expr.memspace,
            )
        if isinstance(expr, VectorLoad) and expr.dtype == "f64":
            demoted += 1
            return VectorLoad(
                expr.buf,
                expr.index,
                "f32",
                lanes=expr.lanes,
                readonly_cache=expr.readonly_cache,
                memspace=expr.memspace,
            )
        return expr

    def _demote_block(stmts: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
        out: list[Stmt] = []
        for st in stmts:
            if isinstance(st, Let):
                out.append(
                    Let(
                        st.name,
                        _demote_dtype(st.dtype),
                        map_expr(st.value, _demote_expr),
                    )
                )
            elif isinstance(st, DeclVar):
                out.append(
                    DeclVar(
                        st.name,
                        _demote_dtype(st.dtype),
                        None if st.init is None else map_expr(st.init, _demote_expr),
                    )
                )
            elif isinstance(st, Assign):
                out.append(Assign(st.name, map_expr(st.value, _demote_expr), st.op))
            elif isinstance(st, Store):
                out.append(
                    Store(
                        st.buf,
                        map_expr(st.index, _demote_expr),
                        map_expr(st.value, _demote_expr),
                        st.memspace,
                    )
                )
            elif isinstance(st, AtomicAdd):
                out.append(
                    AtomicAdd(
                        st.buf,
                        map_expr(st.index, _demote_expr),
                        map_expr(st.value, _demote_expr),
                        st.memspace,
                    )
                )
            elif isinstance(st, ForLoop):
                out.append(
                    ForLoop(
                        st.var,
                        map_expr(st.start, _demote_expr),
                        map_expr(st.stop, _demote_expr),
                        _demote_block(st.body),
                        map_expr(st.step, _demote_expr),
                        _demote_dtype(st.var_dtype),
                        st.parallel,
                        st.unroll,
                    )
                )
            elif isinstance(st, IfStmt):
                out.append(
                    IfStmt(
                        map_expr(st.cond, _demote_expr),
                        _demote_block(st.then_body),
                        _demote_block(st.else_body),
                        st.uniform,
                    )
                )
            elif isinstance(st, WhileLoop):
                out.append(
                    WhileLoop(
                        map_expr(st.cond, _demote_expr),
                        _demote_block(st.body),
                        st.uniform,
                    )
                )
            elif isinstance(st, WarpReduce):
                out.append(
                    WarpReduce(
                        st.op,
                        st.src,
                        st.dst,
                        st.width,
                        _demote_dtype(st.dtype),
                    )
                )
            elif isinstance(st, AsyncCopy):
                out.append(
                    AsyncCopy(
                        st.dst_shared,
                        map_expr(st.dst_index, _demote_expr),
                        st.src_global,
                        map_expr(st.src_index, _demote_expr),
                        st.num_bytes,
                    )
                )
            else:
                out.append(st)
        return tuple(out)

    new_params: list[KernelParam] = []
    for p in kernel.params:
        if isinstance(p, (BufferParam, ScalarParam)):
            new_params.append(replace(p, dtype=_demote_dtype(p.dtype)))

    new_shared = tuple(
        replace(sb, dtype=_demote_dtype(sb.dtype)) for sb in kernel.shared_buffers
    )
    new_grid = (
        None
        if kernel.grid_dims is None
        else (
            map_expr(kernel.grid_dims[0], _demote_expr),
            map_expr(kernel.grid_dims[1], _demote_expr),
            map_expr(kernel.grid_dims[2], _demote_expr),
        )
    )
    new_body = _demote_block(kernel.body)
    if demoted == 0:
        return kernel, 0
    return (
        replace(
            kernel,
            params=tuple(new_params),
            shared_buffers=new_shared,
            grid_dims=new_grid,
            body=new_body,
        ),
        demoted,
    )


# ---------------------------------------------------------------------------
# Unified Capability-Driven Legalization Drivers
# ---------------------------------------------------------------------------


def legalize_kernel_for_capabilities(
    kernel: KernelFunc,
    caps: TargetCapabilities,
) -> tuple[KernelFunc, LegalizationReport]:
    """Run all applicable legalization passes for ``caps`` and verify the result.

    Pass ordering matters:
    1. ``lower_fp64_to_fp32`` runs first so shared-memory buffers and warp
       reductions shrink to 4-byte elements before budget verification and
       before shared-memory tree-reduction buffers are allocated.
    2. ``lower_async_copy_to_sync`` removes PTX ``cp.async`` operations.
    3. ``lower_warp_reduce_to_shared`` expands subgroup shuffles on targets
       without native subgroup reductions.
    4. ``scalarize_vector_loads`` enforces ``caps.max_vec_width``.
    5. :func:`verify_kernel` checks structural invariants and
       ``caps.max_shared_bytes``.
    """
    cur = kernel
    fp64_cnt = 0
    async_cnt = 0
    warp_cnt = 0
    vec_cnt = 0

    if not caps.supports_fp64:
        cur, fp64_cnt = lower_fp64_to_fp32(cur)

    if not caps.supports_async_copy:
        cur, async_cnt = lower_async_copy_to_sync(cur)

    if not caps.supports_subgroup_reduce:
        cur, warp_cnt = lower_warp_reduce_to_shared(cur, caps.subgroup_size)

    cur, vec_cnt = scalarize_vector_loads(cur, caps.max_vec_width)

    if not caps.supports_shared_memory and cur.shared_buffers:
        raise LowIrVerificationError(
            f"kernel {cur.name!r}: target does not support shared memory, "
            f"but kernel declares {len(cur.shared_buffers)} shared buffer(s)"
        )

    wg_threads = cur.workgroup_size[0] * cur.workgroup_size[1] * cur.workgroup_size[2]
    if wg_threads > caps.max_workgroup_size:
        raise LowIrVerificationError(
            f"kernel {cur.name!r}: workgroup size {wg_threads} exceeds target "
            f"limit {caps.max_workgroup_size}"
        )

    stats = verify_kernel(cur, max_shared_bytes=caps.max_shared_bytes)
    report = LegalizationReport(
        async_copies_lowered=async_cnt,
        warp_reduces_lowered=warp_cnt,
        vector_loads_scalarized=vec_cnt,
        fp64_demoted=fp64_cnt,
        barriers_checked=stats.num_barriers,
    )
    return cur, report


def legalize_module_for_capabilities(
    module: LowIrModule,
    caps: TargetCapabilities,
) -> tuple[LowIrModule, tuple[LegalizationReport, ...]]:
    """Legalize every kernel in ``module`` against ``caps``."""
    legalized_kernels: list[KernelFunc] = []
    reports: list[LegalizationReport] = []
    for k in module.kernels:
        lk, rep = legalize_kernel_for_capabilities(k, caps)
        legalized_kernels.append(lk)
        reports.append(rep)
    return replace(module, kernels=tuple(legalized_kernels)), tuple(reports)
