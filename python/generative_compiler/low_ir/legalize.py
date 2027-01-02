"""Capability-driven IR-to-IR target legalization passes for ``low_ir``.

Every hardware target declares its capabilities via :class:`TargetCapabilities`
(FP64/FP16/BF16 support, ``fp64_policy``, unified memory, shared memory budget,
subgroup reduction support, asynchronous global-to-shared copy, MMA shapes,
atomic support, and vector width). Before any target printer runs,
:func:`legalize_kernel_for_capabilities` and
:func:`legalize_module_for_capabilities` transform unsupported IR constructs
into portable, verified ``low_ir`` equivalents:

- :func:`lower_fp64_to_fp32`: demotes ``f64`` to ``f32`` across parameters,
  shared buffers, expressions, and statements when
  ``caps.effective_fp64_policy() == "demote_f32"``.
- :func:`lower_fp64_to_dekker_df64`: lowers ``f64`` into pure-AST Dekker
  double-float ``(hi, lo)`` ``f32`` pairs (~48-bit significand using Knuth
  ``TwoSum`` / ``QuickTwoSum`` and FMA-backed ``TwoProd``) when
  ``caps.effective_fp64_policy() == "dekker_df64"`` — automatically giving
  Apple Metal, WebGPU, and any other FP32-only backend high-precision FP64
  without backend-specific emitter hacks.
- :func:`lower_async_copy_to_sync`: rewrites :class:`AsyncCopy` (and async
  pipeline commit/wait barriers) into synchronous shared-memory loads/stores.
- :func:`lower_warp_reduce_to_shared`: lowers :class:`WarpReduce` into a
  race-free shared-memory tree reduction with uniform workgroup barriers when
  a target lacks native subgroup shuffle instructions.
- :func:`scalarize_vector_loads`: lowers :class:`VectorLoad` nodes exceeding
  ``caps.max_vec_width`` into scalar :class:`Load` nodes.
- :func:`prefers_destination_centric_csr`: advises graph/kernel lowering to
  choose atomic-free destination-centric CSR aggregation whenever the target
  lacks native atomic accumulation for the requested scalar dtype.

This module is strictly stdlib-only (no NumPy, PyTorch, JAX, or GPU runtime).
"""

from __future__ import annotations

import math
import struct
import typing
from dataclasses import dataclass, replace
from fractions import Fraction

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
    KernelParam,
    Let,
    Load,
    LowIrModule,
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
    VectorLoad,
    VectorLoadUnpack,
    VectorStore,
    WarpBallot,
    WarpReduce,
    WarpScan,
    WarpShuffle,
    WarpVote,
    WhileLoop,
    is_float_type,
    map_expr,
    map_stmt_exprs,
    scalar_bytes,
)
from .verify import LowIrVerificationError, verify_kernel

if typing.TYPE_CHECKING:
    from .mma import MmaShape

Fp64Policy = typing.Literal["auto", "native", "demote_f32", "dekker_df64"]
EffectiveFp64Policy = typing.Literal["native", "demote_f32", "dekker_df64"]

_VALID_FP64_POLICIES: frozenset[str] = frozenset(
    {"auto", "native", "demote_f32", "dekker_df64"}
)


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
    fp64_policy: Fp64Policy = "auto"
    unified_memory: bool = False

    def __post_init__(self) -> None:
        if self.max_shared_bytes < 0:
            raise ValueError("max_shared_bytes must be non-negative")
        if self.subgroup_size < 1:
            raise ValueError("subgroup_size must be positive")
        if self.max_workgroup_size < 1:
            raise ValueError("max_workgroup_size must be positive")
        if self.max_vec_width < 1:
            raise ValueError("max_vec_width must be positive")
        if self.fp64_policy not in _VALID_FP64_POLICIES:
            raise ValueError(
                f"unsupported fp64_policy {self.fp64_policy!r}; expected one of "
                f"{sorted(_VALID_FP64_POLICIES)}"
            )
        if self.fp64_policy == "native" and not self.supports_fp64:
            raise ValueError("fp64_policy='native' requires supports_fp64=True")

    def effective_fp64_policy(self) -> EffectiveFp64Policy:
        """Resolve ``'auto'`` against ``supports_fp64`` to a concrete policy."""
        if self.fp64_policy == "auto":
            return "native" if self.supports_fp64 else "demote_f32"
        return self.fp64_policy


def prefers_destination_centric_csr(
    caps: TargetCapabilities,
    dtype: ScalarType = "f64",
) -> bool:
    """Return True when ``caps`` should prefer atomic-free CSR aggregation.

    Targets without native floating-point atomics for ``dtype`` (for example,
    Apple Silicon Metal and WebGPU for ``f64``, or WebGPU for ``f32``) avoid
    slow lock-emulated atomic accumulation by lowering edge/segment scatter-add
    into destination-centric CSR pull loops
    (:func:`~generative_compiler.low_ir.sparse_kernels.build_csr_edge_aggregate_kernel`).
    """
    if dtype == "f64":
        return not caps.supports_atomics_f64
    if dtype == "f32":
        return not caps.supports_atomics_f32
    return False


@dataclass(frozen=True)
class LegalizationReport:
    """Per-kernel legalization statistics emitted by capability-driven passes."""

    async_copies_lowered: int = 0
    warp_reduces_lowered: int = 0
    vector_loads_scalarized: int = 0
    fp64_demoted: int = 0
    barriers_checked: int = 0
    fp64_dekker_lowered: int = 0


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
                n_elems = max(1, st.num_bytes // scalar_bytes(dst_dt))
                for elem_k in range(n_elems):
                    d_idx: Expr = (
                        st.dst_index
                        if elem_k == 0
                        else BinaryOp(
                            "+",
                            st.dst_index,
                            Const(elem_k, st.dst_index.dtype),
                            st.dst_index.dtype,
                        )
                    )
                    s_idx: Expr = (
                        st.src_index
                        if elem_k == 0
                        else BinaryOp(
                            "+",
                            st.src_index,
                            Const(elem_k, st.src_index.dtype),
                            st.src_index.dtype,
                        )
                    )
                    load_expr: Expr = Load(
                        st.src_global,
                        s_idx,
                        src_dt,
                        memspace="global",
                    )
                    if src_dt != dst_dt:
                        load_expr = CastOp(load_expr, dst_dt)
                    out.append(
                        Store(
                            st.dst_shared,
                            d_idx,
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
    *,
    only_dtypes: frozenset[ScalarType] | None = None,
) -> tuple[KernelFunc, int]:
    """Lower ``WarpReduce`` into a race-free shared-memory tree reduction.

    Allocates one ``SharedBuffer("_lwr_smem_<dtype>", dtype, max_threads)`` per
    distinct reduced scalar type and replaces each matching :class:`WarpReduce`
    with a double-buffered barrier tree reduction matching ``__shfl_down_sync``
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
            if isinstance(st, WarpReduce) and (
                only_dtypes is None or st.dtype in only_dtypes
            ):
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


def lower_warp_shuffle_to_shared(
    kernel: KernelFunc,
    subgroup_size: int = 32,
) -> tuple[KernelFunc, int]:
    """Lower workgroup-uniform ``WarpShuffle`` nodes into shared-memory shuffles.

    Targets without native subgroup shuffles (e.g. portable WebGPU 1.0 WGSL)
    emulate ``idx``, ``down``, ``up``, and ``xor`` shuffles via a workgroup
    shared-memory staging buffer separated by uniform ``block_sync`` barriers.
    Shuffles nested inside non-uniform control flow are left untouched so
    workgroup barriers are never inserted inside divergent branches.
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
        base = f"_lws_smem_{dtype}"
        cand = base
        suffix = 0
        while cand in existing_names:
            cand = f"{base}_{suffix}"
            suffix += 1
        existing_names.add(cand)
        smem_by_dtype[dtype] = cand
        added_shared.append(SharedBuffer(cand, dtype, max_threads))
        return cand

    def _expand_shuffle(st: WarpShuffle, idx: int) -> tuple[Stmt, ...]:
        smem = _get_or_alloc_smem(st.dtype)
        pfx = f"_lws_{idx}"
        tid_v = f"{pfx}_tid"
        base_v = f"{pfx}_base"
        lane_v = f"{pfx}_lane"
        arg_v = f"{pfx}_arg"
        src_ln_v = f"{pfx}_sl"
        tid_ref = Var(tid_v, "i32")
        base_ref = Var(base_v, "i32")
        lane_ref = Var(lane_v, "i32")
        arg_ref = Var(arg_v, "i32")
        w_c = Const(st.width, "i32")
        mask_c = Const(st.width - 1, "i32")
        arg_i32 = (
            st.lane_or_mask
            if st.lane_or_mask.dtype == "i32"
            else CastOp(st.lane_or_mask, "i32")
        )
        if st.op == "idx":
            src_lane_expr: Expr = BinaryOp("&", arg_ref, mask_c, "i32")
        elif st.op == "down":
            tgt = BinaryOp("+", lane_ref, arg_ref, "i32")
            src_lane_expr = SelectOp(
                BinaryOp("<", tgt, w_c, "bool"), tgt, lane_ref, "i32"
            )
        elif st.op == "up":
            tgt = BinaryOp("-", lane_ref, arg_ref, "i32")
            src_lane_expr = SelectOp(
                BinaryOp(">=", lane_ref, arg_ref, "bool"), tgt, lane_ref, "i32"
            )
        else:  # xor
            src_lane_expr = BinaryOp(
                "&", BinaryOp("^", lane_ref, arg_ref, "i32"), mask_c, "i32"
            )
        raw_partner = BinaryOp("+", base_ref, Var(src_ln_v, "i32"), "i32")
        partner_idx = SelectOp(
            BinaryOp("<", raw_partner, Const(max_threads, "i32"), "bool"),
            raw_partner,
            tid_ref,
            "i32",
        )
        return (
            Let(tid_v, "i32", _linear_tid_expr(kernel.workgroup_size)),
            Let(lane_v, "i32", BinaryOp("&", tid_ref, mask_c, "i32")),
            Let(base_v, "i32", BinaryOp("-", tid_ref, lane_ref, "i32")),
            Let(arg_v, "i32", arg_i32),
            Store(smem, tid_ref, st.src, memspace="shared"),
            Barrier("block_sync"),
            Let(src_ln_v, "i32", src_lane_expr),
            Assign(st.dst, Load(smem, partner_idx, st.dtype, memspace="shared")),
            Barrier("block_sync"),
        )

    def _rewrite_block(
        stmts: tuple[Stmt, ...], *, in_divergent: bool
    ) -> tuple[Stmt, ...]:
        nonlocal lowered
        out: list[Stmt] = []
        for st in stmts:
            if isinstance(st, WarpShuffle) and not in_divergent:
                out.extend(_expand_shuffle(st, lowered))
                lowered += 1
            elif isinstance(st, ForLoop):
                out.append(
                    replace(st, body=_rewrite_block(st.body, in_divergent=in_divergent))
                )
            elif isinstance(st, IfStmt):
                bdiv = in_divergent or (not st.uniform)
                out.append(
                    replace(
                        st,
                        then_body=_rewrite_block(st.then_body, in_divergent=bdiv),
                        else_body=_rewrite_block(st.else_body, in_divergent=bdiv),
                    )
                )
            elif isinstance(st, WhileLoop):
                ldiv = in_divergent or (not st.uniform)
                out.append(replace(st, body=_rewrite_block(st.body, in_divergent=ldiv)))
            else:
                out.append(st)
        return tuple(out)

    new_body = _rewrite_block(kernel.body, in_divergent=False)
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
# Pass 3: Scalarization of Over-Wide VectorLoads / VectorStores
# ---------------------------------------------------------------------------


def scalarize_vector_loads(
    kernel: KernelFunc,
    max_vec_width: int = 1,
) -> tuple[KernelFunc, int]:
    """Lower ``VectorLoad`` and ``VectorStore`` nodes wider than ``max_vec_width`` to scalar ops."""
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

    def _rewrite_block(stmts: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
        nonlocal scalarized
        out: list[Stmt] = []
        for st in stmts:
            if isinstance(st, VectorLoadUnpack) and len(st.dst_names) > max_vec_width:
                scalarized += 1
                idx_e = map_expr(st.index, _rewrite_expr)
                for lane_i, nm in enumerate(st.dst_names):
                    lane_idx: Expr = (
                        idx_e
                        if lane_i == 0
                        else BinaryOp(
                            "+", idx_e, Const(lane_i, idx_e.dtype), idx_e.dtype
                        )
                    )
                    out.append(
                        Let(
                            nm,
                            st.dtype,
                            Load(
                                st.buf,
                                lane_idx,
                                st.dtype,
                                readonly_cache=st.readonly_cache,
                                memspace=st.memspace,
                            ),
                        )
                    )
            elif isinstance(st, VectorStore) and len(st.values) > max_vec_width:
                scalarized += 1
                idx_e = map_expr(st.index, _rewrite_expr)
                for lane_i, val_e in enumerate(st.values):
                    lane_idx = (
                        idx_e
                        if lane_i == 0
                        else BinaryOp(
                            "+", idx_e, Const(lane_i, idx_e.dtype), idx_e.dtype
                        )
                    )
                    out.append(
                        Store(
                            st.buf,
                            lane_idx,
                            map_expr(val_e, _rewrite_expr),
                            st.memspace,
                        )
                    )
            elif isinstance(st, ForLoop):
                out.append(
                    replace(
                        st,
                        start=map_expr(st.start, _rewrite_expr),
                        stop=map_expr(st.stop, _rewrite_expr),
                        step=map_expr(st.step, _rewrite_expr),
                        body=_rewrite_block(st.body),
                    )
                )
            elif isinstance(st, IfStmt):
                out.append(
                    replace(
                        st,
                        cond=map_expr(st.cond, _rewrite_expr),
                        then_body=_rewrite_block(st.then_body),
                        else_body=_rewrite_block(st.else_body),
                    )
                )
            elif isinstance(st, WhileLoop):
                out.append(
                    replace(
                        st,
                        cond=map_expr(st.cond, _rewrite_expr),
                        body=_rewrite_block(st.body),
                    )
                )
            else:
                out.append(map_stmt_exprs(st, _rewrite_expr))
        return tuple(out)

    new_body = _rewrite_block(kernel.body)
    if scalarized == 0:
        return kernel, 0
    return replace(kernel, body=new_body), scalarized


# ---------------------------------------------------------------------------
# Pass 4a: FP64 -> FP32 Demotion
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
            return BinaryOp(expr.op, expr.lhs, expr.rhs, "f32", expr.rounding)
        if isinstance(expr, FmaOp) and expr.dtype == "f64":
            demoted += 1
            return FmaOp(expr.a, expr.b, expr.c, "f32", expr.rounding)
        if isinstance(expr, SelectOp) and expr.dtype == "f64":
            demoted += 1
            return SelectOp(expr.cond, expr.true_val, expr.false_val, "f32")
        if isinstance(expr, CastOp) and expr.dtype == "f64":
            demoted += 1
            # Collapse now-redundant f32 -> f32 casts after demotion.
            if expr.value.dtype == "f32":
                return expr.value
            return CastOp(expr.value, "f32", expr.rounding)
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
            elif isinstance(st, DeclArray):
                out.append(
                    DeclArray(
                        st.name,
                        _demote_dtype(st.dtype),
                        st.num_elems,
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
            elif isinstance(st, VectorLoadUnpack):
                out.append(
                    VectorLoadUnpack(
                        st.buf,
                        map_expr(st.index, _demote_expr),
                        st.dst_names,
                        _demote_dtype(st.dtype),
                        st.readonly_cache,
                        st.memspace,
                    )
                )
            elif isinstance(st, VectorStore):
                out.append(
                    VectorStore(
                        st.buf,
                        map_expr(st.index, _demote_expr),
                        tuple(map_expr(v, _demote_expr) for v in st.values),
                        _demote_dtype(st.dtype),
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
            elif isinstance(st, AtomicOp):
                out.append(
                    AtomicOp(
                        st.op,
                        st.buf,
                        map_expr(st.index, _demote_expr),
                        map_expr(st.value, _demote_expr),
                        st.dst,
                        _demote_dtype(st.dtype),
                        st.memspace,
                        None
                        if st.compare is None
                        else map_expr(st.compare, _demote_expr),
                    )
                )
            elif isinstance(st, WarpBallot):
                out.append(
                    WarpBallot(st.dst, map_expr(st.pred, _demote_expr), st.width)
                )
            elif isinstance(st, WarpVote):
                out.append(
                    WarpVote(st.op, st.dst, map_expr(st.pred, _demote_expr), st.width)
                )
            elif isinstance(st, WarpScan):
                out.append(
                    WarpScan(st.op, st.src, st.dst, st.width, _demote_dtype(st.dtype))
                )
            elif isinstance(st, WarpShuffle):
                out.append(
                    WarpShuffle(
                        st.op,
                        st.dst,
                        map_expr(st.src, _demote_expr),
                        map_expr(st.lane_or_mask, _demote_expr),
                        st.width,
                        _demote_dtype(st.dtype),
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
# Pass 4b: FP64 -> Pure-AST Dekker Double-Float (df64, ~48-bit significand)
# ---------------------------------------------------------------------------


def split_f64_to_df64_pair(value: float | Fraction) -> tuple[float, float]:
    """Split an IEEE-754 ``float64`` into an exact Dekker ``(hi, lo)`` ``f32`` pair.

    Uses only Python stdlib ``struct`` (no NumPy). Reconstructing
    ``float(hi) + float(lo)`` recovers ~48 bits of significand (~14 decimal
    digits), matching ``VF64-metal`` ``fast48`` and WebGPU double-single math.
    """
    fv = float(value)
    if not math.isfinite(fv):
        return (fv, 0.0)
    max_f32 = 3.4028234663852886e38
    if abs(fv) > max_f32:
        clamped = math.copysign(max_f32, fv)
        return (clamped, 0.0)
    hi = float(struct.unpack("<f", struct.pack("<f", fv))[0])
    residual = fv - hi
    lo = float(struct.unpack("<f", struct.pack("<f", residual))[0])
    return (hi, lo)


def _expr_mentions_f64(expr: Expr) -> bool:
    """Return True if ``expr`` or any child has ``dtype == 'f64'``."""
    if expr.dtype == "f64":
        return True
    if isinstance(expr, UnaryOp):
        return _expr_mentions_f64(expr.operand)
    if isinstance(expr, (CastOp, BitCastOp)):
        return _expr_mentions_f64(expr.value)
    if isinstance(expr, BinaryOp):
        return _expr_mentions_f64(expr.lhs) or _expr_mentions_f64(expr.rhs)
    if isinstance(expr, FmaOp):
        return (
            _expr_mentions_f64(expr.a)
            or _expr_mentions_f64(expr.b)
            or _expr_mentions_f64(expr.c)
        )
    if isinstance(expr, SelectOp):
        return (
            _expr_mentions_f64(expr.cond)
            or _expr_mentions_f64(expr.true_val)
            or _expr_mentions_f64(expr.false_val)
        )
    if isinstance(expr, MathCall):
        return any(_expr_mentions_f64(a) for a in expr.args)
    if isinstance(expr, (Load, VectorLoad)):
        return _expr_mentions_f64(expr.index)
    return False


def _stmts_mention_f64(stmts: tuple[Stmt, ...]) -> bool:
    """Return True if any statement in ``stmts`` touches ``f64``."""
    for st in stmts:
        if isinstance(st, Let):
            if st.dtype == "f64" or _expr_mentions_f64(st.value):
                return True
        elif isinstance(st, (DeclVar, DeclArray)):
            if st.dtype == "f64" or (
                st.init is not None and _expr_mentions_f64(st.init)
            ):
                return True
        elif isinstance(st, Assign):
            if _expr_mentions_f64(st.value):
                return True
        elif isinstance(st, (Store, AtomicAdd)):
            if _expr_mentions_f64(st.index) or _expr_mentions_f64(st.value):
                return True
        elif isinstance(st, VectorStore):
            if _expr_mentions_f64(st.index) or any(
                _expr_mentions_f64(v) for v in st.values
            ):
                return True
        elif isinstance(st, AtomicOp):
            if (
                _expr_mentions_f64(st.index)
                or _expr_mentions_f64(st.value)
                or (st.compare is not None and _expr_mentions_f64(st.compare))
            ):
                return True
        elif isinstance(st, (WarpBallot, WarpVote)):
            if _expr_mentions_f64(st.pred):
                return True
        elif isinstance(st, WarpScan):
            if st.dtype == "f64":
                return True
        elif isinstance(st, WarpShuffle):
            if (
                st.dtype == "f64"
                or _expr_mentions_f64(st.src)
                or _expr_mentions_f64(st.lane_or_mask)
            ):
                return True
        elif isinstance(st, VectorLoadUnpack):
            if st.dtype == "f64" or _expr_mentions_f64(st.index):
                return True
        elif isinstance(st, VectorStore):
            if (
                st.dtype == "f64"
                or _expr_mentions_f64(st.index)
                or any(_expr_mentions_f64(v) for v in st.values)
            ):
                return True
        elif isinstance(st, ForLoop):
            if (
                st.var_dtype == "f64"
                or _expr_mentions_f64(st.start)
                or _expr_mentions_f64(st.stop)
                or _expr_mentions_f64(st.step)
                or _stmts_mention_f64(st.body)
            ):
                return True
        elif isinstance(st, IfStmt):
            if (
                _expr_mentions_f64(st.cond)
                or _stmts_mention_f64(st.then_body)
                or _stmts_mention_f64(st.else_body)
            ):
                return True
        elif isinstance(st, WhileLoop):
            if _expr_mentions_f64(st.cond) or _stmts_mention_f64(st.body):
                return True
        elif isinstance(st, WarpReduce):
            if st.dtype == "f64":
                return True
        elif isinstance(st, AsyncCopy) and (
            _expr_mentions_f64(st.dst_index) or _expr_mentions_f64(st.src_index)
        ):
            return True
    return False


def _kernel_has_f64(kernel: KernelFunc) -> bool:
    if any(
        isinstance(p, (BufferParam, ScalarParam)) and p.dtype == "f64"
        for p in kernel.params
    ):
        return True
    if any(sb.dtype == "f64" for sb in kernel.shared_buffers):
        return True
    return _stmts_mention_f64(kernel.body)


def lower_fp64_to_dekker_df64(
    kernel: KernelFunc,
    *,
    subgroup_size: int = 32,
) -> tuple[KernelFunc, int]:
    """Lower ``f64`` operations into pure-AST Dekker double-float ``f32`` pairs.

    ABI convention (identical across Metal, WebGPU, CPU, CUDA, and HIP):

    - Every ``BufferParam(name, "f64")`` becomes ``BufferParam(name, "f32")``
      storing interleaved ``(hi, lo)`` pairs at ``2 * idx`` and ``2 * idx + 1``
      (matching C ``struct { float hi; float lo; }``, Metal ``float2``, and
      WGSL ``vec2<f32>``).
    - Every ``SharedBuffer(name, "f64", n)`` becomes
      ``SharedBuffer(name, "f32", 2 * n)``.
    - Every ``ScalarParam(name, "f64")`` splits into ``ScalarParam(name_hi, "f32")``
      and ``ScalarParam(name_lo, "f32")``.
    - Every ``f64`` ``WarpReduce`` is first lowered to a shared-memory tree
      reduction so full ~48-bit precision is preserved across threads.
    - ``AtomicAdd`` on an ``f64`` buffer is rejected with a clear diagnostic
      recommending atomic-free destination-centric CSR aggregation.

    Note: When compiling the resulting MSL with ``xcrun metal`` or Metal's
    runtime compiler, disable fast-math (``-fno-fast-math`` /
    ``MTLMathModeSafe`` / ``fastMathEnabled = NO``) so Knuth ``TwoSum`` error
    terms are not reassociated away.
    """
    if not _kernel_has_f64(kernel):
        return kernel, 0

    # Lower f64 WarpReduces to shared-memory trees before Dekker expansion so
    # reductions accumulate full (hi, lo) pairs rather than single-float shuffles.
    f64_only: frozenset[ScalarType] = frozenset(("f64",))
    cur_kernel, _ = lower_warp_reduce_to_shared(
        kernel,
        subgroup_size=subgroup_size,
        only_dtypes=f64_only,
    )

    f64_buffers: set[str] = {
        p.name
        for p in cur_kernel.params
        if isinstance(p, BufferParam) and p.dtype == "f64"
    } | {sb.name for sb in cur_kernel.shared_buffers if sb.dtype == "f64"}
    f64_vars: set[str] = {
        p.name
        for p in cur_kernel.params
        if isinstance(p, ScalarParam) and p.dtype == "f64"
    }

    # Pre-scan local f64 declarations so Assign knows which names are f64 pairs.
    def _scan_f64_vars(stmts: tuple[Stmt, ...]) -> None:
        for st in stmts:
            if isinstance(st, (Let, DeclVar)) and st.dtype == "f64":
                f64_vars.add(st.name)
            elif isinstance(st, ForLoop):
                _scan_f64_vars(st.body)
            elif isinstance(st, IfStmt):
                _scan_f64_vars(st.then_body)
                _scan_f64_vars(st.else_body)
            elif isinstance(st, WhileLoop):
                _scan_f64_vars(st.body)

    _scan_f64_vars(cur_kernel.body)

    used_names: set[str] = (
        {p.name for p in cur_kernel.params}
        | {sb.name for sb in cur_kernel.shared_buffers}
        | {f"{v}_hi" for v in f64_vars}
        | {f"{v}_lo" for v in f64_vars}
    )
    tmp_counter = 0
    lowered_ops = 0

    def _fresh(tag: str) -> str:
        nonlocal tmp_counter
        while True:
            cand = f"_df{tmp_counter}_{tag}"
            tmp_counter += 1
            if cand not in used_names:
                used_names.add(cand)
                return cand

    def _bind(tag: str, dtype: ScalarType, expr: Expr, out: list[Stmt]) -> Var:
        name = _fresh(tag)
        out.append(Let(name, dtype, expr))
        return Var(name, dtype)

    def _quick_two_sum(a: Expr, b: Expr, out: list[Stmt]) -> tuple[Expr, Expr]:
        # Exact when |a| >= |b|: s = a + b, e = b - (s - a).
        s = _bind("qs", "f32", BinaryOp("+", a, b, "f32"), out)
        sa = _bind("qsa", "f32", BinaryOp("-", s, a, "f32"), out)
        e = _bind("qe", "f32", BinaryOp("-", b, sa, "f32"), out)
        return s, e

    def _two_sum(a: Expr, b: Expr, out: list[Stmt]) -> tuple[Expr, Expr]:
        # Knuth error-free transformation without magnitude ordering assumption.
        s = _bind("ts", "f32", BinaryOp("+", a, b, "f32"), out)
        v = _bind("tv", "f32", BinaryOp("-", s, a, "f32"), out)
        sv = _bind("tsv", "f32", BinaryOp("-", s, v, "f32"), out)
        da = _bind("tda", "f32", BinaryOp("-", a, sv, "f32"), out)
        db = _bind("tdb", "f32", BinaryOp("-", b, v, "f32"), out)
        e = _bind("te", "f32", BinaryOp("+", da, db, "f32"), out)
        return s, e

    def _two_prod(a: Expr, b: Expr, out: list[Stmt]) -> tuple[Expr, Expr]:
        # Hardware FMA error-free product: p = a * b, e = fma(a, b, -p).
        p = _bind("tp", "f32", BinaryOp("*", a, b, "f32"), out)
        e = _bind("te", "f32", FmaOp(a, b, UnaryOp("neg", p, "f32"), "f32"), out)
        return p, e

    def _df_add(
        a: tuple[Expr, Expr], b: tuple[Expr, Expr], out: list[Stmt]
    ) -> tuple[Expr, Expr]:
        ah, al = a
        bh, bl = b
        sh, sl = _two_sum(ah, bh, out)
        th, tl = _two_sum(al, bl, out)
        c = _bind("ac", "f32", BinaryOp("+", sl, th, "f32"), out)
        vh, vl = _quick_two_sum(sh, c, out)
        w = _bind("aw", "f32", BinaryOp("+", tl, vl, "f32"), out)
        return _quick_two_sum(vh, w, out)

    def _df_neg(a: tuple[Expr, Expr]) -> tuple[Expr, Expr]:
        return UnaryOp("neg", a[0], "f32"), UnaryOp("neg", a[1], "f32")

    def _df_sub(
        a: tuple[Expr, Expr], b: tuple[Expr, Expr], out: list[Stmt]
    ) -> tuple[Expr, Expr]:
        return _df_add(a, _df_neg(b), out)

    def _df_mul(
        a: tuple[Expr, Expr], b: tuple[Expr, Expr], out: list[Stmt]
    ) -> tuple[Expr, Expr]:
        ah, al = a
        bh, bl = b
        ph, pl = _two_prod(ah, bh, out)
        cross = _bind(
            "mc",
            "f32",
            FmaOp(ah, bl, BinaryOp("*", al, bh, "f32"), "f32"),
            out,
        )
        pl_c = _bind("mpl", "f32", BinaryOp("+", pl, cross, "f32"), out)
        return _quick_two_sum(ph, pl_c, out)

    def _df_div(
        a: tuple[Expr, Expr], b: tuple[Expr, Expr], out: list[Stmt]
    ) -> tuple[Expr, Expr]:
        ah, al = a
        bh, bl = b
        q1 = _bind("dq1", "f32", BinaryOp("/", ah, bh, "f32"), out)
        prod = _df_mul((q1, Const(0.0, "f32")), (bh, bl), out)
        rem_h, _rem_l = _df_sub((ah, al), prod, out)
        q2 = _bind("dq2", "f32", BinaryOp("/", rem_h, bh, "f32"), out)
        return _quick_two_sum(q1, q2, out)

    def _df_sqrt(a: tuple[Expr, Expr], out: list[Stmt]) -> tuple[Expr, Expr]:
        ah, al = a
        pos = _bind("sq_pos", "bool", BinaryOp(">", ah, Const(0.0, "f32"), "bool"), out)
        safe_ah = _bind("sq_a", "f32", SelectOp(pos, ah, Const(1.0, "f32"), "f32"), out)
        x = _bind("sq_x", "f32", MathCall("sqrt", (safe_ah,), "f32"), out)
        x2 = _df_mul((x, Const(0.0, "f32")), (x, Const(0.0, "f32")), out)
        rh, _rl = _df_sub((ah, al), x2, out)
        two_x = _bind("sq_2x", "f32", BinaryOp("*", Const(2.0, "f32"), x, "f32"), out)
        dx = _bind("sq_dx", "f32", BinaryOp("/", rh, two_x, "f32"), out)
        qh, ql = _quick_two_sum(x, dx, out)
        out_h = _bind("sq_h", "f32", SelectOp(pos, qh, Const(0.0, "f32"), "f32"), out)
        out_l = _bind("sq_l", "f32", SelectOp(pos, ql, Const(0.0, "f32"), "f32"), out)
        return out_h, out_l

    def _df_cmp(
        op: str, a: tuple[Expr, Expr], b: tuple[Expr, Expr], out: list[Stmt]
    ) -> Expr:
        ah, al = a
        bh, bl = b
        eq_hi = _bind("ceq", "bool", BinaryOp("==", ah, bh, "bool"), out)
        if op == "==":
            return BinaryOp("&&", eq_hi, BinaryOp("==", al, bl, "bool"), "bool")
        if op == "!=":
            return BinaryOp(
                "||",
                BinaryOp("!=", ah, bh, "bool"),
                BinaryOp("!=", al, bl, "bool"),
                "bool",
            )
        if op in ("<", "<=", ">", ">="):
            strict_hi = "<" if op in ("<", "<=") else ">"
            return BinaryOp(
                "||",
                BinaryOp(strict_hi, ah, bh, "bool"),
                BinaryOp("&&", eq_hi, BinaryOp(op, al, bl, "bool"), "bool"),
                "bool",
            )
        raise ValueError(f"unsupported f64 comparison op: {op!r}")

    def _pair_index(idx_expr: Expr, out: list[Stmt]) -> tuple[Expr, Expr]:
        idx_low = _lower_non_f64_expr(idx_expr, out)
        dt = idx_low.dtype
        two = Const(2, dt)
        one = Const(1, dt)
        base = _bind("idx2", dt, BinaryOp("*", idx_low, two, dt), out)
        return base, BinaryOp("+", base, one, dt)

    def _lower_f64_expr(expr: Expr, out: list[Stmt]) -> tuple[Expr, Expr]:
        nonlocal lowered_ops
        lowered_ops += 1
        if isinstance(expr, Var):
            return Var(f"{expr.name}_hi", "f32"), Var(f"{expr.name}_lo", "f32")
        if isinstance(expr, Const):
            v = expr.value
            fv = float(v) if isinstance(v, (int, float, Fraction)) else float(int(v))
            hi_f, lo_f = split_f64_to_df64_pair(fv)
            return Const(hi_f, "f32"), Const(lo_f, "f32")
        if isinstance(expr, (Load, VectorLoad)):
            idx0, idx1 = _pair_index(expr.index, out)
            hi = _bind(
                "ldh",
                "f32",
                Load(
                    expr.buf,
                    idx0,
                    "f32",
                    readonly_cache=expr.readonly_cache,
                    memspace=expr.memspace,
                ),
                out,
            )
            lo = _bind(
                "ldl",
                "f32",
                Load(
                    expr.buf,
                    idx1,
                    "f32",
                    readonly_cache=expr.readonly_cache,
                    memspace=expr.memspace,
                ),
                out,
            )
            return hi, lo
        if isinstance(expr, CastOp):
            if expr.value.dtype == "f64":
                return _lower_f64_expr(expr.value, out)
            val_low = _lower_non_f64_expr(expr.value, out)
            hi_e = val_low if val_low.dtype == "f32" else CastOp(val_low, "f32")
            return hi_e, Const(0.0, "f32")
        if isinstance(expr, UnaryOp):
            inner = _lower_f64_expr(expr.operand, out)
            if expr.op == "neg":
                return _df_neg(inner)
            if expr.op == "abs":
                neg = _bind(
                    "aneg",
                    "bool",
                    BinaryOp("<", inner[0], Const(0.0, "f32"), "bool"),
                    out,
                )
                return (
                    SelectOp(neg, UnaryOp("neg", inner[0], "f32"), inner[0], "f32"),
                    SelectOp(neg, UnaryOp("neg", inner[1], "f32"), inner[1], "f32"),
                )
            raise ValueError(f"unsupported f64 UnaryOp under dekker_df64: {expr.op!r}")
        if isinstance(expr, BinaryOp):
            lhs = _lower_f64_expr(expr.lhs, out)
            rhs = _lower_f64_expr(expr.rhs, out)
            if expr.op == "+":
                return _df_add(lhs, rhs, out)
            if expr.op == "-":
                return _df_sub(lhs, rhs, out)
            if expr.op == "*":
                return _df_mul(lhs, rhs, out)
            if expr.op == "/":
                return _df_div(lhs, rhs, out)
            raise ValueError(f"unsupported f64 BinaryOp under dekker_df64: {expr.op!r}")
        if isinstance(expr, FmaOp):
            a_df = _lower_f64_expr(expr.a, out)
            b_df = _lower_f64_expr(expr.b, out)
            c_df = _lower_f64_expr(expr.c, out)
            return _df_add(_df_mul(a_df, b_df, out), c_df, out)
        if isinstance(expr, SelectOp):
            cond = _lower_non_f64_expr(expr.cond, out)
            t_df = _lower_f64_expr(expr.true_val, out)
            f_df = _lower_f64_expr(expr.false_val, out)
            return (
                SelectOp(cond, t_df[0], f_df[0], "f32"),
                SelectOp(cond, t_df[1], f_df[1], "f32"),
            )
        if isinstance(expr, MathCall):
            if expr.fn == "sqrt":
                return _df_sqrt(_lower_f64_expr(expr.args[0], out), out)
            if expr.fn == "rsqrt":
                sq = _df_sqrt(_lower_f64_expr(expr.args[0], out), out)
                return _df_div((Const(1.0, "f32"), Const(0.0, "f32")), sq, out)
            if expr.fn in ("min", "max"):
                a_df = _lower_f64_expr(expr.args[0], out)
                b_df = _lower_f64_expr(expr.args[1], out)
                cmp_op = "<" if expr.fn == "min" else ">"
                pick_a = _bind("mm", "bool", _df_cmp(cmp_op, a_df, b_df, out), out)
                return (
                    SelectOp(pick_a, a_df[0], b_df[0], "f32"),
                    SelectOp(pick_a, a_df[1], b_df[1], "f32"),
                )
            if expr.fn == "copysign":
                a_df = _lower_f64_expr(expr.args[0], out)
                b_df = _lower_f64_expr(expr.args[1], out)
                a_neg = BinaryOp("<", a_df[0], Const(0.0, "f32"), "bool")
                b_neg = BinaryOp("<", b_df[0], Const(0.0, "f32"), "bool")
                flip = _bind("cs", "bool", BinaryOp("!=", a_neg, b_neg, "bool"), out)
                return (
                    SelectOp(flip, UnaryOp("neg", a_df[0], "f32"), a_df[0], "f32"),
                    SelectOp(flip, UnaryOp("neg", a_df[1], "f32"), a_df[1], "f32"),
                )
            # Transcendental / rounding fallback evaluates in f32 on (hi + lo).
            f32_args: list[Expr] = []
            for a in expr.args:
                if a.dtype == "f64":
                    ah, al = _lower_f64_expr(a, out)
                    f32_args.append(BinaryOp("+", ah, al, "f32"))
                else:
                    f32_args.append(_lower_non_f64_expr(a, out))
            return MathCall(expr.fn, tuple(f32_args), "f32"), Const(0.0, "f32")
        raise TypeError(
            f"unsupported f64 Expr node under dekker_df64: {type(expr).__name__}"
        )

    def _lower_non_f64_expr(expr: Expr, out: list[Stmt]) -> Expr:
        nonlocal lowered_ops
        if expr.dtype == "f64":
            ah, al = _lower_f64_expr(expr, out)
            return BinaryOp("+", ah, al, "f32")
        if isinstance(expr, (Var, Const, IntrinsicIdx, IsNull)):
            return expr
        if isinstance(expr, BitCastOp):
            return BitCastOp(_lower_non_f64_expr(expr.value, out), expr.dtype)
        if isinstance(expr, UnaryOp):
            return UnaryOp(expr.op, _lower_non_f64_expr(expr.operand, out), expr.dtype)
        if isinstance(expr, CastOp):
            if expr.value.dtype == "f64":
                lowered_ops += 1
                ah, al = _lower_f64_expr(expr.value, out)
                summed = BinaryOp("+", ah, al, "f32")
                if expr.dtype == "f32":
                    return summed
                return CastOp(summed, expr.dtype)
            return CastOp(_lower_non_f64_expr(expr.value, out), expr.dtype)
        if isinstance(expr, BinaryOp):
            if expr.lhs.dtype == "f64" or expr.rhs.dtype == "f64":
                lowered_ops += 1
                lhs_df = (
                    _lower_f64_expr(expr.lhs, out)
                    if expr.lhs.dtype == "f64"
                    else (_lower_non_f64_expr(expr.lhs, out), Const(0.0, "f32"))
                )
                rhs_df = (
                    _lower_f64_expr(expr.rhs, out)
                    if expr.rhs.dtype == "f64"
                    else (_lower_non_f64_expr(expr.rhs, out), Const(0.0, "f32"))
                )
                return _df_cmp(expr.op, lhs_df, rhs_df, out)
            return BinaryOp(
                expr.op,
                _lower_non_f64_expr(expr.lhs, out),
                _lower_non_f64_expr(expr.rhs, out),
                expr.dtype,
            )
        if isinstance(expr, FmaOp):
            return FmaOp(
                _lower_non_f64_expr(expr.a, out),
                _lower_non_f64_expr(expr.b, out),
                _lower_non_f64_expr(expr.c, out),
                expr.dtype,
            )
        if isinstance(expr, SelectOp):
            return SelectOp(
                _lower_non_f64_expr(expr.cond, out),
                _lower_non_f64_expr(expr.true_val, out),
                _lower_non_f64_expr(expr.false_val, out),
                expr.dtype,
            )
        if isinstance(expr, MathCall):
            if (
                expr.fn == "isfinite"
                and len(expr.args) == 1
                and expr.args[0].dtype == "f64"
            ):
                lowered_ops += 1
                ah, al = _lower_f64_expr(expr.args[0], out)
                return BinaryOp(
                    "&&",
                    MathCall("isfinite", (ah,), "bool"),
                    MathCall("isfinite", (al,), "bool"),
                    "bool",
                )
            return MathCall(
                expr.fn,
                tuple(_lower_non_f64_expr(a, out) for a in expr.args),
                expr.dtype,
            )
        if isinstance(expr, Load):
            return Load(
                expr.buf,
                _lower_non_f64_expr(expr.index, out),
                expr.dtype,
                readonly_cache=expr.readonly_cache,
                memspace=expr.memspace,
            )
        if isinstance(expr, VectorLoad):
            return VectorLoad(
                expr.buf,
                _lower_non_f64_expr(expr.index, out),
                expr.dtype,
                lanes=expr.lanes,
                readonly_cache=expr.readonly_cache,
                memspace=expr.memspace,
            )
        raise TypeError(f"unsupported Expr node: {type(expr).__name__}")

    def _lower_block(stmts: tuple[Stmt, ...]) -> tuple[Stmt, ...]:
        nonlocal lowered_ops
        out: list[Stmt] = []
        for st in stmts:
            if isinstance(st, Let):
                if st.dtype == "f64":
                    hi_e, lo_e = _lower_f64_expr(st.value, out)
                    out.append(Let(f"{st.name}_hi", "f32", hi_e))
                    out.append(Let(f"{st.name}_lo", "f32", lo_e))
                else:
                    out.append(
                        Let(st.name, st.dtype, _lower_non_f64_expr(st.value, out))
                    )
            elif isinstance(st, DeclVar):
                if st.dtype == "f64":
                    if st.init is None:
                        out.append(DeclVar(f"{st.name}_hi", "f32", None))
                        out.append(DeclVar(f"{st.name}_lo", "f32", None))
                    else:
                        hi_e, lo_e = _lower_f64_expr(st.init, out)
                        out.append(DeclVar(f"{st.name}_hi", "f32", hi_e))
                        out.append(DeclVar(f"{st.name}_lo", "f32", lo_e))
                else:
                    init_e = (
                        None if st.init is None else _lower_non_f64_expr(st.init, out)
                    )
                    out.append(DeclVar(st.name, st.dtype, init_e))
            elif isinstance(st, DeclArray):
                if st.dtype == "f64":
                    f64_buffers.add(st.name)
                    if st.init is None:
                        out.append(DeclArray(st.name, "f32", st.num_elems * 2, None))
                    else:
                        hi_e, lo_e = _lower_f64_expr(st.init, out)
                        out.append(DeclArray(st.name, "f32", st.num_elems * 2, None))
                        idx_v = f"_df_da_{st.name}"
                        out.append(
                            ForLoop(
                                var=idx_v,
                                start=Const(0, "i32"),
                                stop=Const(st.num_elems, "i32"),
                                step=Const(1, "i32"),
                                var_dtype="i32",
                                unroll=True,
                                body=(
                                    Store(
                                        st.name,
                                        BinaryOp(
                                            "*",
                                            Var(idx_v, "i32"),
                                            Const(2, "i32"),
                                            "i32",
                                        ),
                                        hi_e,
                                        memspace="local",
                                    ),
                                    Store(
                                        st.name,
                                        BinaryOp(
                                            "+",
                                            BinaryOp(
                                                "*",
                                                Var(idx_v, "i32"),
                                                Const(2, "i32"),
                                                "i32",
                                            ),
                                            Const(1, "i32"),
                                            "i32",
                                        ),
                                        lo_e,
                                        memspace="local",
                                    ),
                                ),
                            )
                        )
                else:
                    init_e = (
                        None if st.init is None else _lower_non_f64_expr(st.init, out)
                    )
                    out.append(DeclArray(st.name, st.dtype, st.num_elems, init_e))
            elif isinstance(st, Assign):
                if st.name in f64_vars:
                    rhs_expr: Expr = st.value
                    if st.op != "=":
                        bin_op = st.op[0]  # "+=" -> "+", etc.
                        rhs_expr = BinaryOp(
                            typing.cast("typing.Any", bin_op),
                            Var(st.name, "f64"),
                            st.value,
                            "f64",
                        )
                    hi_e, lo_e = _lower_f64_expr(rhs_expr, out)
                    out.append(Assign(f"{st.name}_hi", hi_e, "="))
                    out.append(Assign(f"{st.name}_lo", lo_e, "="))
                else:
                    out.append(
                        Assign(st.name, _lower_non_f64_expr(st.value, out), st.op)
                    )
            elif isinstance(st, Store):
                if st.buf in f64_buffers or st.value.dtype == "f64":
                    idx0, idx1 = _pair_index(st.index, out)
                    hi_e, lo_e = _lower_f64_expr(st.value, out)
                    out.append(Store(st.buf, idx0, hi_e, st.memspace))
                    out.append(Store(st.buf, idx1, lo_e, st.memspace))
                else:
                    out.append(
                        Store(
                            st.buf,
                            _lower_non_f64_expr(st.index, out),
                            _lower_non_f64_expr(st.value, out),
                            st.memspace,
                        )
                    )
            elif isinstance(st, VectorLoadUnpack):
                if st.buf in f64_buffers or st.dtype == "f64":
                    idx_l = _lower_non_f64_expr(st.index, out)
                    for lane_i, nm in enumerate(st.dst_names):
                        lane_idx = (
                            idx_l
                            if lane_i == 0
                            else BinaryOp(
                                "+", idx_l, Const(lane_i, idx_l.dtype), idx_l.dtype
                            )
                        )
                        idx0, idx1 = _pair_index(lane_idx, out)
                        out.append(
                            Let(
                                f"{nm}_hi",
                                "f32",
                                Load(
                                    st.buf,
                                    idx0,
                                    "f32",
                                    readonly_cache=st.readonly_cache,
                                    memspace=st.memspace,
                                ),
                            )
                        )
                        out.append(
                            Let(
                                f"{nm}_lo",
                                "f32",
                                Load(
                                    st.buf,
                                    idx1,
                                    "f32",
                                    readonly_cache=st.readonly_cache,
                                    memspace=st.memspace,
                                ),
                            )
                        )
                else:
                    out.append(
                        VectorLoadUnpack(
                            st.buf,
                            _lower_non_f64_expr(st.index, out),
                            st.dst_names,
                            st.dtype,
                            st.readonly_cache,
                            st.memspace,
                        )
                    )
            elif isinstance(st, VectorStore):
                if st.buf in f64_buffers or st.dtype == "f64":
                    idx_l = _lower_non_f64_expr(st.index, out)
                    for lane_i, val_e in enumerate(st.values):
                        lane_idx = (
                            idx_l
                            if lane_i == 0
                            else BinaryOp(
                                "+", idx_l, Const(lane_i, idx_l.dtype), idx_l.dtype
                            )
                        )
                        idx0, idx1 = _pair_index(lane_idx, out)
                        hi_e, lo_e = _lower_f64_expr(val_e, out)
                        out.append(Store(st.buf, idx0, hi_e, st.memspace))
                        out.append(Store(st.buf, idx1, lo_e, st.memspace))
                else:
                    out.append(
                        VectorStore(
                            st.buf,
                            _lower_non_f64_expr(st.index, out),
                            tuple(_lower_non_f64_expr(v, out) for v in st.values),
                            st.dtype,
                            st.memspace,
                        )
                    )
            elif isinstance(st, AtomicAdd):
                if st.buf in f64_buffers or st.value.dtype == "f64":
                    raise LowIrVerificationError(
                        f"kernel {cur_kernel.name!r}: AtomicAdd on f64 buffer {st.buf!r} "
                        "is unsupported under fp64_policy='dekker_df64'; prefer "
                        "atomic-free destination-centric CSR aggregation "
                        "(build_csr_edge_aggregate_kernel / prefers_destination_centric_csr)"
                    )
                out.append(
                    AtomicAdd(
                        st.buf,
                        _lower_non_f64_expr(st.index, out),
                        _lower_non_f64_expr(st.value, out),
                        st.memspace,
                    )
                )
            elif isinstance(st, AtomicOp):
                if st.buf in f64_buffers or st.value.dtype == "f64":
                    raise LowIrVerificationError(
                        f"kernel {cur_kernel.name!r}: AtomicOp on f64 buffer {st.buf!r} "
                        "is unsupported under fp64_policy='dekker_df64'"
                    )
                out.append(
                    AtomicOp(
                        st.op,
                        st.buf,
                        _lower_non_f64_expr(st.index, out),
                        _lower_non_f64_expr(st.value, out),
                        st.dst,
                        st.dtype,
                        st.memspace,
                        None
                        if st.compare is None
                        else _lower_non_f64_expr(st.compare, out),
                    )
                )
            elif isinstance(st, WarpBallot):
                out.append(
                    WarpBallot(st.dst, _lower_non_f64_expr(st.pred, out), st.width)
                )
            elif isinstance(st, WarpVote):
                out.append(
                    WarpVote(st.op, st.dst, _lower_non_f64_expr(st.pred, out), st.width)
                )
            elif isinstance(st, WarpScan):
                if st.dtype == "f64":
                    raise LowIrVerificationError(
                        f"kernel {cur_kernel.name!r}: f64 WarpScan is unsupported "
                        "under fp64_policy='dekker_df64'"
                    )
                out.append(st)
            elif isinstance(st, WarpShuffle):
                if st.dtype == "f64" or st.src.dtype == "f64":
                    src_hi, src_lo = _lower_f64_expr(st.src, out)
                    lm_e = _lower_non_f64_expr(st.lane_or_mask, out)
                    out.append(
                        WarpShuffle(
                            st.op, f"{st.dst}_hi", src_hi, lm_e, st.width, "f32"
                        )
                    )
                    out.append(
                        WarpShuffle(
                            st.op, f"{st.dst}_lo", src_lo, lm_e, st.width, "f32"
                        )
                    )
                else:
                    out.append(
                        WarpShuffle(
                            st.op,
                            st.dst,
                            _lower_non_f64_expr(st.src, out),
                            _lower_non_f64_expr(st.lane_or_mask, out),
                            st.width,
                            st.dtype,
                        )
                    )
            elif isinstance(st, (BreakStmt, ReturnStmt)):
                out.append(st)
            elif isinstance(st, ForLoop):
                out.append(
                    ForLoop(
                        st.var,
                        _lower_non_f64_expr(st.start, out),
                        _lower_non_f64_expr(st.stop, out),
                        _lower_block(st.body),
                        _lower_non_f64_expr(st.step, out),
                        st.var_dtype,
                        st.parallel,
                        st.unroll,
                    )
                )
            elif isinstance(st, IfStmt):
                cond_e = _lower_non_f64_expr(st.cond, out)
                out.append(
                    IfStmt(
                        cond_e,
                        _lower_block(st.then_body),
                        _lower_block(st.else_body),
                        st.uniform,
                    )
                )
            elif isinstance(st, WhileLoop):
                cond_prelude: list[Stmt] = []
                cond_e = _lower_non_f64_expr(st.cond, cond_prelude)
                if not cond_prelude:
                    out.append(WhileLoop(cond_e, _lower_block(st.body), st.uniform))
                else:
                    cond_flag = _fresh("wcond")
                    out.extend(cond_prelude)
                    out.append(DeclVar(cond_flag, "bool", cond_e))
                    re_eval: list[Stmt] = []
                    cond_next = _lower_non_f64_expr(st.cond, re_eval)
                    re_eval.append(Assign(cond_flag, cond_next))
                    out.append(
                        WhileLoop(
                            Var(cond_flag, "bool"),
                            (*_lower_block(st.body), *re_eval),
                            st.uniform,
                        )
                    )
            elif isinstance(st, AsyncCopy):
                if st.dst_shared in f64_buffers or st.src_global in f64_buffers:
                    lowered_ops += 1
                    dst0, dst1 = _pair_index(st.dst_index, out)
                    src0, src1 = _pair_index(st.src_index, out)
                    out.append(
                        Store(
                            st.dst_shared,
                            dst0,
                            Load(st.src_global, src0, "f32", memspace="global"),
                            memspace="shared",
                        )
                    )
                    out.append(
                        Store(
                            st.dst_shared,
                            dst1,
                            Load(st.src_global, src1, "f32", memspace="global"),
                            memspace="shared",
                        )
                    )
                else:
                    out.append(
                        AsyncCopy(
                            st.dst_shared,
                            _lower_non_f64_expr(st.dst_index, out),
                            st.src_global,
                            _lower_non_f64_expr(st.src_index, out),
                            st.num_bytes,
                        )
                    )
            else:
                out.append(st)
        return tuple(out)

    new_params: list[KernelParam] = []
    for p in cur_kernel.params:
        if isinstance(p, BufferParam):
            if p.dtype == "f64":
                lowered_ops += 1
                new_params.append(replace(p, dtype="f32"))
            else:
                new_params.append(p)
        elif isinstance(p, ScalarParam):
            if p.dtype == "f64":
                lowered_ops += 1
                new_params.append(ScalarParam(f"{p.name}_hi", "f32"))
                new_params.append(ScalarParam(f"{p.name}_lo", "f32"))
            else:
                new_params.append(p)

    new_shared: list[SharedBuffer] = []
    for sb in cur_kernel.shared_buffers:
        if sb.dtype == "f64":
            lowered_ops += 1
            new_shared.append(
                SharedBuffer(
                    sb.name,
                    "f32",
                    2 * sb.num_elems,
                    align=sb.align,
                    dynamic=sb.dynamic,
                )
            )
        else:
            new_shared.append(sb)

    new_body = _lower_block(cur_kernel.body)
    return (
        replace(
            cur_kernel,
            params=tuple(new_params),
            shared_buffers=tuple(new_shared),
            body=new_body,
        ),
        lowered_ops,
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

    1. ``lower_async_copy_to_sync`` removes PTX ``cp.async`` operations before
       ``dekker_df64`` so global-to-shared ``f64`` copies become paired ``f32``
       loads/stores cleanly.
    2. FP64 legalization dispatches on ``caps.effective_fp64_policy()``:

       - ``"native"``: keeps ``f64`` intact.
       - ``"demote_f32"``: runs :func:`lower_fp64_to_fp32` (halving shared-memory
         footprint before budget verification).
       - ``"dekker_df64"``: runs :func:`lower_fp64_to_dekker_df64` (preserving
         ~48-bit significand precision in portable ``f32`` pairs).

    3. ``lower_warp_reduce_to_shared`` expands remaining subgroup shuffles on
       targets without native subgroup reductions.
    4. ``scalarize_vector_loads`` enforces ``caps.max_vec_width``.
    5. :func:`verify_kernel` checks structural invariants and
       ``caps.max_shared_bytes``.
    """
    cur = kernel
    fp64_cnt = 0
    dekker_cnt = 0
    async_cnt = 0
    warp_cnt = 0
    vec_cnt = 0

    if not caps.supports_async_copy:
        cur, async_cnt = lower_async_copy_to_sync(cur)

    policy = caps.effective_fp64_policy()
    if policy == "demote_f32":
        cur, fp64_cnt = lower_fp64_to_fp32(cur)
    elif policy == "dekker_df64":
        f64_only: frozenset[ScalarType] = frozenset(("f64",))
        cur, f64_warp_cnt = lower_warp_reduce_to_shared(
            cur, caps.subgroup_size, only_dtypes=f64_only
        )
        warp_cnt += f64_warp_cnt
        cur, dekker_cnt = lower_fp64_to_dekker_df64(
            cur, subgroup_size=caps.subgroup_size
        )

    if not caps.supports_subgroup_reduce:
        cur, rem_warp_cnt = lower_warp_reduce_to_shared(cur, caps.subgroup_size)
        warp_cnt += rem_warp_cnt
        cur, shfl_cnt = lower_warp_shuffle_to_shared(cur, caps.subgroup_size)
        warp_cnt += shfl_cnt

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
        fp64_dekker_lowered=dekker_cnt,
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
