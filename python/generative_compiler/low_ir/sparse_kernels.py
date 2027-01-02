"""Pure-AST sparse/CSR and fused NodeLocal MLP kernel builders for ``low_ir``.

Provides immutable schedule descriptors and structured ``low_ir`` AST builders
(zero ``RawStmt``, strictly pure stdlib / zero NumPy) that verify via
:func:`~generative_compiler.low_ir.verify.verify_kernel`, optimize via
:func:`~generative_compiler.low_ir.passes.optimize_kernel`, and emit portable
CUDA C++, CPU C++17 / OpenMP, and WebGPU WGSL compute kernels:

- :class:`CsrEdgeSchedule` & :func:`build_csr_edge_aggregate_kernel`:
  destination-centric CSR gather-reduce edge aggregation with zero atomics.
- :class:`NodeLocalMlpSchedule` & :func:`build_nodelocal_fused_mlp_kernel`:
  CTA-cooperative 2-layer per-node MLP fusing layer 1 + activation + layer 2
  (+ optional residual connection) entirely in shared memory with zero HBM
  materialization of the hidden layer.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from .ir import (
    Assign,
    Barrier,
    BinaryOp,
    BufferParam,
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
    ScalarParam,
    ScalarType,
    SharedBuffer,
    Stmt,
    Store,
    Var,
    is_float_type,
    scalar_bytes,
)
from .passes import optimize_kernel
from .schedule import TargetProfile, _apply_activation
from .verify import verify_kernel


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


# ---------------------------------------------------------------------------
# Schedule Parameter Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CsrEdgeSchedule:
    """Parameterized schedule for destination-centric CSR edge aggregation kernels."""

    block_size: int = 128
    unroll: int = 1
    use_readonly_cache: bool = True

    def __post_init__(self) -> None:
        if self.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {self.block_size}")
        if self.unroll < 1:
            raise ValueError(f"unroll must be >= 1, got {self.unroll}")

    def to_dict(self) -> dict[str, typing.Any]:
        return {
            "block_size": self.block_size,
            "unroll": self.unroll,
            "use_readonly_cache": self.use_readonly_cache,
        }


@dataclass(frozen=True)
class NodeLocalMlpSchedule:
    """Parameterized schedule for shared-memory fused 2-layer NodeLocal MLP kernels."""

    block_size: int = 128
    smem_pad: int = 1
    unroll: int = 1
    use_readonly_cache: bool = True

    def __post_init__(self) -> None:
        if self.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {self.block_size}")
        if self.smem_pad < 0:
            raise ValueError(f"smem_pad must be non-negative, got {self.smem_pad}")
        if self.unroll < 1:
            raise ValueError(f"unroll must be >= 1, got {self.unroll}")

    def shared_bytes(self, dtype: ScalarType, in_dim: int, hidden_dim: int) -> int:
        """Compute CTA shared-memory footprint in bytes for ``s_x`` and ``s_h``."""
        elems = (in_dim + self.smem_pad) + (hidden_dim + self.smem_pad)
        return elems * scalar_bytes(dtype)

    def to_dict(self) -> dict[str, typing.Any]:
        return {
            "block_size": self.block_size,
            "smem_pad": self.smem_pad,
            "unroll": self.unroll,
            "use_readonly_cache": self.use_readonly_cache,
        }


# ---------------------------------------------------------------------------
# Pure-AST CSR Edge Aggregation Kernel Builder
# ---------------------------------------------------------------------------


def build_csr_edge_aggregate_kernel(
    name: str,
    dtype: ScalarType,
    *,
    feature_dim: int,
    schedule: CsrEdgeSchedule | None = None,
    activation: str | None = None,
    scale_by_edge_weight: bool = True,
    n_nodes_sym: str = "n_nodes",
    target: TargetProfile | None = None,
    verify: bool = True,
    optimize: bool = True,
) -> KernelFunc:
    """Build a destination-centric segmented CSR edge aggregation ``KernelFunc``.

    Computes for dynamic ``v in 0 .. n_nodes - 1`` and ``c in 0 .. feature_dim - 1``::

        out[v, c] = sum_{e = row_ptr[v]}^{row_ptr[v + 1] - 1}
                        act(src_feat[src_idx[e], c]) * edge_w[e]

    (omitting the ``edge_w[e]`` factor when ``scale_by_edge_weight=False``).
    Because each thread exclusively owns one destination ``(v, c)`` entry,
    accumulation requires zero atomics and zero synchronization barriers, while
    adjacent threads along ``c`` coalesce ``src_feat`` loads and broadcast CSR
    metadata (``row_ptr``, ``src_idx``, ``edge_w``).

    Parameters
    ----------
    name
        C/CUDA/WGSL kernel identifier.
    dtype
        Floating-point scalar type (e.g. ``"f32"`` or ``"f64"``).
    feature_dim
        Static channel width ``C`` per node.
    schedule
        Optional :class:`CsrEdgeSchedule` (defaults to ``CsrEdgeSchedule()``).
    activation
        Optional fused pointwise activation applied to gathered source features
        (``None``, ``"relu"``, ``"tanh"``, ``"sigmoid"``, ``"silu"``, ``"gelu"``).
    scale_by_edge_weight
        When ``True``, multiplies each activated source feature by ``edge_w[e]``.
    n_nodes_sym
        Scalar parameter name for dynamic destination node count.
    target
        Optional :class:`TargetProfile` for shared-memory / thread verification.
    verify
        Run :func:`verify_kernel` on the constructed (and optimized) AST.
    optimize
        Run :func:`optimize_kernel` (FMA contraction, LICM, CSE, DCE).
    """
    if feature_dim <= 0:
        raise ValueError(f"feature_dim must be positive, got {feature_dim}")
    if not is_float_type(dtype):
        raise ValueError(f"CSR edge aggregate requires floating dtype, got {dtype!r}")

    sched = schedule if schedule is not None else CsrEdgeSchedule()
    if target is not None and sched.block_size > target.max_threads_per_block:
        raise ValueError(
            f"CsrEdgeSchedule.block_size ({sched.block_size}) exceeds target "
            f"max_threads_per_block ({target.max_threads_per_block})"
        )

    n_nodes_var = Var(n_nodes_sym, "i64")
    fdim_c = Const(feature_dim, "i64")
    zero = Const(0.0, dtype)

    params: list[KernelParam] = [
        BufferParam("out", dtype, readonly=False),
        BufferParam("src_feat", dtype, readonly=True),
        BufferParam("row_ptr", "i64", readonly=True),
        BufferParam("src_idx", "i64", readonly=True),
    ]
    if scale_by_edge_weight:
        params.append(BufferParam("edge_w", dtype, readonly=True))
    params.append(ScalarParam(n_nodes_sym, "i64"))

    e_var = Var("_e", "i64")
    u_var = Var("_u", "i64")
    c_var = Var("_c", "i64")
    feat_idx = _i64_add(_i64_mul(u_var, fdim_c), c_var)

    edge_body: list[Stmt] = [
        Let(
            "_u",
            "i64",
            Load("src_idx", e_var, "i64", readonly_cache=sched.use_readonly_cache),
        ),
        Let(
            "_feat",
            dtype,
            Load("src_feat", feat_idx, dtype, readonly_cache=sched.use_readonly_cache),
        ),
    ]

    val_expr: Expr = Var("_feat", dtype)
    if activation is not None and activation != "none":
        act_expr = _apply_activation(val_expr, activation, dtype)
        edge_body.append(Let("_act_feat", dtype, act_expr))
        val_expr = Var("_act_feat", dtype)

    if scale_by_edge_weight:
        edge_body.append(
            Let(
                "_ew",
                dtype,
                Load("edge_w", e_var, dtype, readonly_cache=sched.use_readonly_cache),
            )
        )
        # Written as val * ew + acc so simplify_kernel contracts to FmaOp.
        edge_body.append(
            Assign(
                "_acc",
                BinaryOp(
                    "+",
                    BinaryOp("*", val_expr, Var("_ew", dtype), dtype),
                    Var("_acc", dtype),
                    dtype,
                ),
                "=",
            )
        )
    else:
        edge_body.append(Assign("_acc", val_expr, "+="))

    unroll_hint: int | None = sched.unroll if sched.unroll > 1 else None
    gid_var = Var("_gid", "i64")
    total_var = Var("_total", "i64")
    v_var = Var("_v", "i64")

    body: tuple[Stmt, ...] = (
        Comment(
            f"Destination-centric CSR edge aggregate (zero atomics): "
            f"feature_dim={feature_dim} act={activation} weighted={scale_by_edge_weight}"
        ),
        Let("_gid", "i64", IntrinsicIdx("global_id", 0, "i64")),
        Let("_total", "i64", _i64_mul(n_nodes_var, fdim_c)),
        IfStmt(
            cond=_i64_lt(gid_var, total_var),
            then_body=(
                Let("_v", "i64", _i64_div(gid_var, fdim_c)),
                Let("_c", "i64", _i64_mod(gid_var, fdim_c)),
                Let(
                    "_e_start",
                    "i64",
                    Load(
                        "row_ptr",
                        v_var,
                        "i64",
                        readonly_cache=sched.use_readonly_cache,
                    ),
                ),
                Let(
                    "_e_end",
                    "i64",
                    Load(
                        "row_ptr",
                        _i64_add(v_var, Const(1, "i64")),
                        "i64",
                        readonly_cache=sched.use_readonly_cache,
                    ),
                ),
                DeclVar("_acc", dtype, zero),
                ForLoop(
                    var="_e",
                    start=Var("_e_start", "i64"),
                    stop=Var("_e_end", "i64"),
                    step=Const(1, "i64"),
                    body=tuple(edge_body),
                    unroll=unroll_hint,
                ),
                Store("out", gid_var, Var("_acc", dtype)),
            ),
            uniform=False,
        ),
    )

    grid_x: Expr = _i64_div(
        _i64_add(_i64_mul(n_nodes_var, fdim_c), Const(sched.block_size - 1, "i64")),
        Const(sched.block_size, "i64"),
    )
    min_blocks = 2 if sched.block_size <= 512 else 1
    kernel = KernelFunc(
        name=name,
        params=tuple(params),
        body=body,
        shared_buffers=(),
        launch_bounds=(sched.block_size, min_blocks),
        workgroup_size=(sched.block_size, 1, 1),
        grid_dims=(grid_x, Const(1, "i64"), Const(1, "i64")),
        doc=f"CSR edge aggregate (C={feature_dim}, weighted={scale_by_edge_weight})",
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
# Pure-AST Fused 2-Layer NodeLocal MLP Kernel Builder
# ---------------------------------------------------------------------------


def build_nodelocal_fused_mlp_kernel(
    name: str,
    dtype: ScalarType,
    *,
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    activation: str = "tanh",
    residual: bool = False,
    schedule: NodeLocalMlpSchedule | None = None,
    n_nodes_sym: str = "n_nodes",
    target: TargetProfile | None = None,
    verify: bool = True,
    optimize: bool = True,
) -> KernelFunc:
    """Build a shared-memory fused 2-layer per-node MLP ``KernelFunc``.

    Computes for dynamic ``v in 0 .. n_nodes - 1``::

        h[v, :] = act(x[v, :] @ W1 + b1)
        out[v, :] = h[v, :] @ W2 + b2  (+ x[v, :] if residual)

    One CTA/workgroup processes one node ``v = block_id.x``. Input features
    ``x[v, :]`` and hidden activations ``h[v, :]`` live exclusively in padded
    CTA shared memory (``s_x`` and ``s_h``) so ``h`` is never materialized to
    global HBM. All global weight/feature loads are stride-1 coalesced across
    threads, and all ``Barrier("block_sync")`` points are top-level uniform.

    Parameters
    ----------
    name
        C/CUDA/WGSL kernel identifier.
    dtype
        Floating-point scalar type (e.g. ``"f32"`` or ``"f64"``).
    in_dim, hidden_dim, out_dim
        Static MLP layer widths. ``residual=True`` requires ``in_dim == out_dim``.
    activation
        Hidden-layer activation (``"tanh"``, ``"silu"``, ``"relu"``, ``"sigmoid"``,
        ``"gelu"``, or ``"none"``).
    residual
        When ``True``, adds the cached input ``s_x[o]`` to ``out[v, o]`` without
        re-reading global memory.
    schedule
        Optional :class:`NodeLocalMlpSchedule` (defaults to ``NodeLocalMlpSchedule()``).
    n_nodes_sym
        Scalar parameter name for dynamic node count.
    target
        Optional :class:`TargetProfile` for shared-memory / thread verification.
    verify
        Run :func:`verify_kernel` on the constructed (and optimized) AST.
    optimize
        Run :func:`optimize_kernel` (FMA contraction, LICM, CSE, DCE).
    """
    if in_dim <= 0 or hidden_dim <= 0 or out_dim <= 0:
        raise ValueError(
            f"MLP dimensions must be positive, got ({in_dim}, {hidden_dim}, {out_dim})"
        )
    if not is_float_type(dtype):
        raise ValueError(f"NodeLocal MLP requires floating dtype, got {dtype!r}")
    if residual and in_dim != out_dim:
        raise ValueError(
            f"residual=True requires in_dim == out_dim, got in_dim={in_dim}, out_dim={out_dim}"
        )

    sched = schedule if schedule is not None else NodeLocalMlpSchedule()
    if target is not None and sched.block_size > target.max_threads_per_block:
        raise ValueError(
            f"NodeLocalMlpSchedule.block_size ({sched.block_size}) exceeds target "
            f"max_threads_per_block ({target.max_threads_per_block})"
        )

    bs_c = Const(sched.block_size, "i64")
    in_c = Const(in_dim, "i64")
    hid_c = Const(hidden_dim, "i64")
    out_c = Const(out_dim, "i64")
    unroll_hint: int | None = sched.unroll if sched.unroll > 1 else None

    params: tuple[KernelParam, ...] = (
        BufferParam("out", dtype, readonly=False),
        BufferParam("x", dtype, readonly=True),
        BufferParam("w1", dtype, readonly=True),
        BufferParam("b1", dtype, readonly=True),
        BufferParam("w2", dtype, readonly=True),
        BufferParam("b2", dtype, readonly=True),
        ScalarParam(n_nodes_sym, "i64"),
    )

    # Padded shared buffers avoid bank conflicts while keeping h strictly on-chip.
    shared_buffers = (
        SharedBuffer("s_x", dtype, in_dim + sched.smem_pad, align=16),
        SharedBuffer("s_h", dtype, hidden_dim + sched.smem_pad, align=16),
    )

    tid_var = Var("_tid", "i64")
    v_var = Var("_v", "i64")
    x_base_var = Var("_x_base", "i64")
    o_base_var = Var("_o_base", "i64")

    # Phase 1: Cooperative coalesced load of x[v, 0..in_dim) into s_x.
    j_ld = Var("_j_ld", "i64")
    load_x_loop = ForLoop(
        var="_j_ld",
        start=tid_var,
        stop=in_c,
        step=bs_c,
        body=(
            Store(
                "s_x",
                j_ld,
                Load(
                    "x",
                    _i64_add(x_base_var, j_ld),
                    dtype,
                    readonly_cache=sched.use_readonly_cache,
                ),
                memspace="shared",
            ),
        ),
    )

    # Phase 2: Layer 1 (s_x @ W1 + b1 -> act -> s_h), zero HBM traffic for h.
    k1_var = Var("_k1", "i64")
    j1_var = Var("_j1", "i64")
    w1_idx = _i64_add(_i64_mul(j1_var, hid_c), k1_var)
    dot1_loop = ForLoop(
        var="_j1",
        start=Const(0, "i64"),
        stop=in_c,
        step=Const(1, "i64"),
        body=(
            Assign(
                "_acc1",
                BinaryOp(
                    "+",
                    BinaryOp(
                        "*",
                        Load("s_x", j1_var, dtype, memspace="shared"),
                        Load(
                            "w1", w1_idx, dtype, readonly_cache=sched.use_readonly_cache
                        ),
                        dtype,
                    ),
                    Var("_acc1", dtype),
                    dtype,
                ),
                "=",
            ),
        ),
        unroll=unroll_hint,
    )
    h_pre_stmts: list[Stmt] = [
        DeclVar(
            "_acc1",
            dtype,
            Load("b1", k1_var, dtype, readonly_cache=sched.use_readonly_cache),
        ),
        dot1_loop,
    ]
    if activation is not None and activation != "none":
        h_pre_stmts.append(Let("_h_pre", dtype, Var("_acc1", dtype)))
        h_val_expr = _apply_activation(Var("_h_pre", dtype), activation, dtype)
    else:
        h_val_expr = Var("_acc1", dtype)
    h_pre_stmts.append(Store("s_h", k1_var, h_val_expr, memspace="shared"))

    layer1_loop = ForLoop(
        var="_k1",
        start=tid_var,
        stop=hid_c,
        step=bs_c,
        body=tuple(h_pre_stmts),
    )

    # Phase 3: Layer 2 (s_h @ W2 + b2 [+ s_x if residual] -> out[v, :]).
    o_var = Var("_o", "i64")
    k2_var = Var("_k2", "i64")
    w2_idx = _i64_add(_i64_mul(k2_var, out_c), o_var)
    dot2_loop = ForLoop(
        var="_k2",
        start=Const(0, "i64"),
        stop=hid_c,
        step=Const(1, "i64"),
        body=(
            Assign(
                "_acc2",
                BinaryOp(
                    "+",
                    BinaryOp(
                        "*",
                        Load("s_h", k2_var, dtype, memspace="shared"),
                        Load(
                            "w2", w2_idx, dtype, readonly_cache=sched.use_readonly_cache
                        ),
                        dtype,
                    ),
                    Var("_acc2", dtype),
                    dtype,
                ),
                "=",
            ),
        ),
        unroll=unroll_hint,
    )
    out_val: Expr = Var("_acc2", dtype)
    if residual:
        out_val = BinaryOp(
            "+",
            out_val,
            Load("s_x", o_var, dtype, memspace="shared"),
            dtype,
        )
    layer2_loop = ForLoop(
        var="_o",
        start=tid_var,
        stop=out_c,
        step=bs_c,
        body=(
            DeclVar(
                "_acc2",
                dtype,
                Load("b2", o_var, dtype, readonly_cache=sched.use_readonly_cache),
            ),
            dot2_loop,
            Store("out", _i64_add(o_base_var, o_var), out_val),
        ),
    )

    body: tuple[Stmt, ...] = (
        Comment(
            f"Fused NodeLocal 2-layer MLP (in={in_dim}, hid={hidden_dim}, out={out_dim}, "
            f"act={activation}, residual={residual}, zero HBM hidden)"
        ),
        Let("_tid", "i64", IntrinsicIdx("thread_id", 0, "i64")),
        Let("_v", "i64", IntrinsicIdx("block_id", 0, "i64")),
        Let("_x_base", "i64", _i64_mul(v_var, in_c)),
        Let("_o_base", "i64", _i64_mul(v_var, out_c)),
        load_x_loop,
        Barrier("block_sync"),
        layer1_loop,
        Barrier("block_sync"),
        layer2_loop,
    )

    n_nodes_var = Var(n_nodes_sym, "i64")
    min_blocks = 2 if sched.block_size <= 512 else 1
    kernel = KernelFunc(
        name=name,
        params=params,
        body=body,
        shared_buffers=shared_buffers,
        launch_bounds=(sched.block_size, min_blocks),
        workgroup_size=(sched.block_size, 1, 1),
        grid_dims=(n_nodes_var, Const(1, "i64"), Const(1, "i64")),
        doc=(
            f"Fused NodeLocal MLP ({in_dim}->{hidden_dim}->{out_dim}, "
            f"act={activation}, residual={residual})"
        ),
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
    "CsrEdgeSchedule",
    "NodeLocalMlpSchedule",
    "build_csr_edge_aggregate_kernel",
    "build_nodelocal_fused_mlp_kernel",
]
