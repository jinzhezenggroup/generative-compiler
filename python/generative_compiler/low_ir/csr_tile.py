"""Structured register/SMEM-resident ``CsrTileLoop`` IR builder and resource guardrails.

Provides a generic, model-agnostic Layer-4 ``low_ir`` abstraction for
destination-centric CSR message-passing kernels that fuse:

- Cooperative hoisted shared-memory weight panel loading (supporting single-
  and double-buffered ``stages=1`` / ``stages=2`` pipelines with ``AsyncCopy``
  on ``sm_80+`` and automatic capability legalization elsewhere),
- Per-warp CSR neighborhood traversal ``e in [row_ptr[dst], row_ptr[dst + 1])``
  with lane-0 ``src_idx[e]`` load + ``WarpShuffle("idx")`` broadcast and
  coalesced ``src_feat`` gathers,
- Register-scoped custom ``basis_stmts``,
- Optional :class:`BlockSparseContractStage` (block-diagonal / block-sparse
  linear contraction),
- Optional :class:`LinearGateStage` (dense or fused gated ``act(u) * v`` linear
  projection entirely in registers against hoisted SMEM weights),
- Optional :class:`OnlineSoftmaxStage` (single-pass online segmented softmax
  ``(m, l, o)`` rescaling in registers), and
- Atomic-free coalesced destination writes (``VectorStore`` when aligned,
  naturally writing ``0`` for empty CSR rows).

Strict analytical resource guardrails (:func:`estimate_csr_tile_resources` and
:func:`enumerate_csr_tile_schedules`) enforce ``alloc_regs <= 64`` and
shared-memory occupancy budgets (including automatic ``split_out_blocks``
channel splitting) to prevent ``sm_120`` register-file occupancy cliffs and
local-memory stack spills.

This module is strictly stdlib-only (no NumPy, PyTorch, JAX, or GPU runtime).
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from .ir import (
    Assign,
    AsyncCopy,
    Barrier,
    BinaryOp,
    BufferParam,
    CastOp,
    Comment,
    Const,
    DeclArray,
    DeclVar,
    Expr,
    ForLoop,
    IfStmt,
    IntrinsicIdx,
    IsNull,
    KernelFunc,
    KernelParam,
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
    VectorStore,
    WarpShuffle,
    is_float_type,
    scalar_bytes,
)
from .passes import optimize_kernel
from .schedule import TargetProfile, _apply_activation, _ceil_div, _cuda_sm_limits
from .verify import verify_kernel

# Hardware register guardrail ceiling to stay on or below the 64-reg/thread
# occupancy plateau (32 resident warps/SM on 64K-reg SMs such as sm_120).
MAX_CSR_TILE_REGS_PER_THREAD: int = 64
_CUDA_REG_GRANULARITY: int = 8
_CUDA_REGS_PER_SM: int = 65536


def _i32_add(a: Expr, b: Expr) -> Expr:
    return BinaryOp("+", a, b, "i32")


def _i32_mul(a: Expr, b: Expr) -> Expr:
    return BinaryOp("*", a, b, "i32")


def _i32_lt(a: Expr, b: Expr) -> Expr:
    return BinaryOp("<", a, b, "bool")


def _i64_add(a: Expr, b: Expr) -> Expr:
    return BinaryOp("+", a, b, "i64")


def _i64_mul(a: Expr, b: Expr) -> Expr:
    return BinaryOp("*", a, b, "i64")


def _i64_div(a: Expr, b: Expr) -> Expr:
    return BinaryOp("/", a, b, "i64")


def _i64_lt(a: Expr, b: Expr) -> Expr:
    return BinaryOp("<", a, b, "bool")


# ---------------------------------------------------------------------------
# Schedule, Stage, Spec, and Resource Estimate Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CsrTileSchedule:
    """Parameterized tiling and occupancy schedule for a ``CsrTileLoop`` kernel."""

    tm: int = 2
    pk: int = 32
    warps: int = 4
    occ: int = 4
    stages: int = 1
    edge_unroll: int = 1
    split_out_blocks: int = 1
    use_mma: bool = False

    def __post_init__(self) -> None:
        if self.tm < 1:
            raise ValueError(f"tm must be >= 1, got {self.tm}")
        if self.pk < 1:
            raise ValueError(f"pk must be >= 1, got {self.pk}")
        if self.warps < 1:
            raise ValueError(f"warps must be >= 1, got {self.warps}")
        if self.occ < 1:
            raise ValueError(f"occ must be >= 1, got {self.occ}")
        if self.stages not in (1, 2):
            raise ValueError(f"stages must be 1 or 2, got {self.stages}")
        if self.edge_unroll < 1:
            raise ValueError(f"edge_unroll must be >= 1, got {self.edge_unroll}")
        if self.split_out_blocks < 1:
            raise ValueError(
                f"split_out_blocks must be >= 1, got {self.split_out_blocks}"
            )

    @property
    def threads_per_block(self) -> int:
        return self.warps * 32

    @property
    def out_tile(self) -> int:
        return 32 * self.tm

    def to_dict(self) -> dict[str, typing.Any]:
        return {
            "tm": self.tm,
            "pk": self.pk,
            "warps": self.warps,
            "occ": self.occ,
            "stages": self.stages,
            "edge_unroll": self.edge_unroll,
            "split_out_blocks": self.split_out_blocks,
            "use_mma": self.use_mma,
        }

    @classmethod
    def from_dict(cls, data: typing.Mapping[str, typing.Any]) -> CsrTileSchedule:
        return cls(
            tm=int(data["tm"]),
            pk=int(data["pk"]),
            warps=int(data["warps"]),
            occ=int(data["occ"]),
            stages=int(data["stages"]),
            edge_unroll=int(data["edge_unroll"]),
            split_out_blocks=int(data["split_out_blocks"]),
            use_mma=bool(data.get("use_mma", False)),
        )


@dataclass(frozen=True)
class LinearGateStage:
    """Register-resident dense or gated linear projection stage.

    When ``gated=False``, ``weight_buf`` has row-major shape ``(in_dim, out_dim)``
    and optional ``bias_buf`` has shape ``(out_dim,)``.
    When ``gated=True``, ``weight_buf`` has row-major shape
    ``(in_dim, 2 * out_dim)`` (gate columns ``[0:out_dim]`` and value columns
    ``[out_dim:2*out_dim]``), optional ``bias_buf`` has shape ``(2 * out_dim,)``,
    and the stage computes ``act(u + b_u) * (v + b_v)`` entirely in registers.
    """

    weight_buf: str
    bias_buf: str | None = None
    in_dim: int = 32
    out_dim: int = 32
    activation: str | None = "silu"
    gated: bool = False

    def __post_init__(self) -> None:
        if not self.weight_buf:
            raise ValueError("LinearGateStage.weight_buf must be non-empty")
        if self.in_dim < 1 or self.out_dim < 1:
            raise ValueError(
                f"LinearGateStage dims must be positive, got ({self.in_dim}, {self.out_dim})"
            )


@dataclass(frozen=True)
class OnlineSoftmaxStage:
    """Single-pass online segmented softmax ``(m, l, o)`` accumulation stage.

    When ``logit_expr`` is ``None``, edge logits are read from an automatically
    added ``edge_logit`` buffer of shape ``(E, num_heads)`` (or ``(E,)`` for
    ``num_heads == 1``). When ``logit_expr`` is provided, it is evaluated in the
    per-edge register scope (with ``_e``, ``_u``, ``_dst``, ``_lane``, ``_h``
    available).
    """

    num_heads: int = 1
    logit_expr: Expr | None = None
    value_reg: str = "_msg"
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.num_heads < 1:
            raise ValueError(f"num_heads must be >= 1, got {self.num_heads}")
        if self.eps < 0.0:
            raise ValueError(f"eps must be non-negative, got {self.eps}")


@dataclass(frozen=True)
class BlockSparseContractStage:
    """Block-sparse / block-diagonal edge feature contraction stage.

    ``blocks`` is a tuple of ``(in_start, in_len, out_start, out_len)`` tuples.
    Weights for each block are packed sequentially in ``weight_buf`` in
    row-major ``(in_len, out_len)`` order. When ``blocks`` is empty, defaults to
    a single dense block ``(0, in_dim, 0, out_dim)``.
    """

    weight_buf: str
    in_dim: int
    out_dim: int
    blocks: tuple[tuple[int, int, int, int], ...] = ()

    def __post_init__(self) -> None:
        if not self.weight_buf:
            raise ValueError("BlockSparseContractStage.weight_buf must be non-empty")
        if self.in_dim < 1 or self.out_dim < 1:
            raise ValueError(
                f"BlockSparseContractStage dims must be positive, got ({self.in_dim}, {self.out_dim})"
            )
        for b in self.blocks:
            in_s, in_l, out_s, out_l = b
            if in_s < 0 or in_l < 1 or in_s + in_l > self.in_dim:
                raise ValueError(
                    f"invalid block input slice {b} for in_dim={self.in_dim}"
                )
            if out_s < 0 or out_l < 1 or out_s + out_l > self.out_dim:
                raise ValueError(
                    f"invalid block output slice {b} for out_dim={self.out_dim}"
                )

    def resolved_blocks(self) -> tuple[tuple[int, int, int, int], ...]:
        if self.blocks:
            return self.blocks
        return ((0, self.in_dim, 0, self.out_dim),)

    def total_weight_elems(self) -> int:
        return sum(in_l * out_l for _, in_l, _, out_l in self.resolved_blocks())


@dataclass(frozen=True)
class CsrTileLoopSpec:
    """High-level specification for a register/SMEM-resident ``CsrTileLoop`` kernel."""

    name: str
    dtype: ScalarType = "f32"
    in_dim: int = 32
    out_dim: int = 32
    n_nodes_sym: str = "n_nodes"
    n_edges_sym: str = "n_edges"
    idx_dtype: ScalarType = "i64"
    row_ptr_dtype: ScalarType | None = None
    basis_stmts: tuple[Stmt, ...] = ()
    extra_params: tuple[KernelParam, ...] = ()
    block_sparse_stage: BlockSparseContractStage | None = None
    linear_gate_stage: LinearGateStage | None = None
    online_softmax_stage: OnlineSoftmaxStage | None = None
    edge_weight_buf: str | None = None
    csr_valid_buf: str | None = None
    activation: str | None = None
    use_readonly_cache: bool = True
    doc: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("CsrTileLoopSpec.name must be non-empty")
        if not is_float_type(self.dtype):
            raise ValueError(
                f"CsrTileLoopSpec requires float dtype, got {self.dtype!r}"
            )
        if self.idx_dtype not in ("i32", "i64"):
            raise ValueError(
                f"CsrTileLoopSpec.idx_dtype must be 'i32' or 'i64', got {self.idx_dtype!r}"
            )
        if self.row_ptr_dtype is not None and self.row_ptr_dtype not in ("i32", "i64"):
            raise ValueError(
                f"CsrTileLoopSpec.row_ptr_dtype must be 'i32', 'i64', or None, got {self.row_ptr_dtype!r}"
            )
        if self.in_dim < 1 or self.out_dim < 1:
            raise ValueError(
                f"CsrTileLoopSpec dims must be positive, got ({self.in_dim}, {self.out_dim})"
            )
        if self.block_sparse_stage is not None:
            if self.block_sparse_stage.in_dim != self.in_dim:
                raise ValueError(
                    f"block_sparse_stage.in_dim ({self.block_sparse_stage.in_dim}) "
                    f"must match spec.in_dim ({self.in_dim})"
                )
            if self.linear_gate_stage is None:
                if self.block_sparse_stage.out_dim != self.out_dim:
                    raise ValueError(
                        f"block_sparse_stage.out_dim ({self.block_sparse_stage.out_dim}) "
                        f"must match spec.out_dim ({self.out_dim})"
                    )
            else:
                if self.block_sparse_stage.out_dim != self.linear_gate_stage.in_dim:
                    raise ValueError(
                        f"block_sparse_stage.out_dim ({self.block_sparse_stage.out_dim}) "
                        f"must match linear_gate_stage.in_dim ({self.linear_gate_stage.in_dim})"
                    )
        if self.linear_gate_stage is not None:
            if self.block_sparse_stage is None and (
                self.linear_gate_stage.in_dim != self.in_dim
            ):
                raise ValueError(
                    f"linear_gate_stage.in_dim ({self.linear_gate_stage.in_dim}) "
                    f"must match spec.in_dim ({self.in_dim})"
                )
            if self.linear_gate_stage.out_dim != self.out_dim:
                raise ValueError(
                    f"linear_gate_stage.out_dim ({self.linear_gate_stage.out_dim}) "
                    f"must match spec.out_dim ({self.out_dim})"
                )
        if (
            self.block_sparse_stage is None
            and self.linear_gate_stage is None
            and self.in_dim != self.out_dim
        ):
            raise ValueError(
                f"direct gather CsrTileLoopSpec requires in_dim == out_dim, "
                f"got ({self.in_dim}, {self.out_dim})"
            )
        if (
            self.online_softmax_stage is not None
            and self.out_dim % self.online_softmax_stage.num_heads != 0
        ):
            raise ValueError(
                f"out_dim ({self.out_dim}) must be divisible by "
                f"online_softmax_stage.num_heads ({self.online_softmax_stage.num_heads})"
            )


@dataclass(frozen=True)
class CsrTileResourceEstimate:
    """Analytical register, SMEM, and occupancy assessment for one schedule."""

    alloc_regs: int
    smem_bytes: int
    achievable_occ: int
    feasible: bool
    reason: str = ""


# ---------------------------------------------------------------------------
# Internal Layout & Resource Helpers
# ---------------------------------------------------------------------------


def _uses_lane_contiguous_layout(spec: CsrTileLoopSpec, sched: CsrTileSchedule) -> bool:
    """Decide whether lane ``l`` owns contiguous channels ``[l*tm, l*tm + tm)``.

    When a hoisted SMEM weight panel (``LinearGateStage``) is active with
    ``tm > 1``, warp-strided ``j = t * 32 + lane`` is preferred so every lane
    hits a distinct SMEM bank (32-way conflict-free ``LDS.32``) while still
    emitting 128-byte coalesced global stores. For direct gather / non-hoisted
    kernels (or ``tm == 1``), lane-contiguous mapping enables 64/128-bit
    ``VectorStore`` and single-head sharing per lane.
    """
    if sched.tm == 1:
        return True
    if spec.linear_gate_stage is not None:
        return False
    if sched.tm in (2, 4) and (spec.out_dim % sched.tm == 0):
        return True
    if spec.online_softmax_stage is not None:
        head_dim = spec.out_dim // spec.online_softmax_stage.num_heads
        if head_dim % sched.tm == 0:
            return True
    return False


def _softmax_shared_head_per_lane(
    spec: CsrTileLoopSpec, sched: CsrTileSchedule
) -> bool:
    """Return True when all ``tm`` channels owned by a lane share a single softmax head."""
    sm = spec.online_softmax_stage
    if sm is None:
        return False
    if sm.num_heads == 1 or sched.tm == 1:
        return True
    head_dim = spec.out_dim // sm.num_heads
    return _uses_lane_contiguous_layout(spec, sched) and (head_dim % sched.tm == 0)


def _compute_smem_plan(
    spec: CsrTileLoopSpec,
    sched: CsrTileSchedule,
    smem_budget: int,
) -> tuple[bool, bool, int]:
    """Compute ``(hoist_lg_smem, hoist_bs_smem, total_smem_bytes)`` for ``sched``."""
    eb = scalar_bytes(spec.dtype)
    aux_bytes = 0
    hoist_bs = False
    hoist_lg = False

    bs = spec.block_sparse_stage
    lg = spec.linear_gate_stage

    # Block-sparse per-warp scratch buffers (src gather + optional chained mid buffer).
    if bs is not None:
        aux_bytes += sched.warps * spec.in_dim * eb
        if lg is not None:
            aux_bytes += sched.warps * bs.out_dim * eb

    bs_w_bytes = bs.total_weight_elems() * eb if bs is not None else 0
    if bs is not None and (aux_bytes + bs_w_bytes) <= smem_budget:
        hoist_bs = True
        aux_bytes += bs_w_bytes

    lg_w_bytes = 0
    if lg is not None:
        mult = 2 if lg.gated else 1
        lg_w_bytes = lg.in_dim * sched.out_tile * mult * eb
        if (aux_bytes + lg_w_bytes) <= smem_budget:
            hoist_lg = True
            aux_bytes += lg_w_bytes

    return hoist_lg, hoist_bs, aux_bytes


def _target_sm_limits(target: TargetProfile) -> tuple[int, int, int]:
    """Return ``(max_threads_per_sm, smem_per_sm, max_blocks_per_sm)``."""
    if target.backend == "cuda":
        return _cuda_sm_limits(target)
    return (target.max_threads_per_block * 4, target.max_shared_bytes * 2, 16)


# ---------------------------------------------------------------------------
# Analytical Resource Estimator & Schedule Enumerator
# ---------------------------------------------------------------------------


def estimate_csr_tile_resources(
    spec: CsrTileLoopSpec,
    sched: CsrTileSchedule,
    target: TargetProfile | str,
) -> CsrTileResourceEstimate:
    """Estimate register allocation, SMEM footprint, occupancy, and feasibility.

    Enforces ``sm_120`` anti-cliff guardrails:
    - ``alloc_regs <= 64`` (aligned up to 8-register hardware granularity on CUDA),
    - ``smem_bytes <= min(target.max_shared_bytes, smem_per_sm // sched.occ)``,
    - ``threads_per_block <= target.max_threads_per_block``,
    - full channel coverage ``32 * tm * split_out_blocks >= spec.out_dim``.
    """
    resolved = (
        target if isinstance(target, TargetProfile) else TargetProfile.from_name(target)
    )
    max_thr_sm, smem_sm, max_blk_sm = _target_sm_limits(resolved)
    threads = sched.threads_per_block
    eb = scalar_bytes(spec.dtype)
    elem_regs = max(1, (eb + 3) // 4)

    # Conservative register model calibrated against ptxas on sm_80..sm_120:
    # Base covers pointer params, dst/e/e_start/e_end/u/lane/warp_id/c_base/preds.
    raw_regs = 20 if elem_regs == 1 else 26
    # Persistent destination accumulators: out_acc[tm].
    raw_regs += sched.tm * elem_regs
    if spec.linear_gate_stage is not None:
        # Per-edge linear accumulators u_acc[tm] (+ v_acc[tm] when gated) + x_lane/xk.
        raw_regs += sched.tm * elem_regs
        if spec.linear_gate_stage.gated:
            raw_regs += sched.tm * elem_regs + 6 * elem_regs
        raw_regs += 4 * elem_regs
        if spec.linear_gate_stage.bias_buf is not None:
            raw_regs += 2
    if spec.block_sparse_stage is not None:
        raw_regs += 4 * elem_regs
    if spec.online_softmax_stage is not None:
        if _softmax_shared_head_per_lane(spec, sched):
            raw_regs += 4 * elem_regs
        else:
            raw_regs += (2 * sched.tm + 2) * elem_regs
    if spec.edge_weight_buf is not None:
        raw_regs += elem_regs
    if spec.basis_stmts:
        raw_regs += min(8, len(spec.basis_stmts) * 2)
    if sched.edge_unroll > 1:
        raw_regs += (sched.edge_unroll - 1) * 4
    if sched.stages == 2:
        raw_regs += 4

    if resolved.backend == "cuda":
        alloc_regs = (
            (raw_regs + _CUDA_REG_GRANULARITY - 1) // _CUDA_REG_GRANULARITY
        ) * _CUDA_REG_GRANULARITY
    else:
        alloc_regs = raw_regs

    # Compute ideal hoisted SMEM requirement (for LinearGate/BlockSparse stages).
    lg = spec.linear_gate_stage
    bs = spec.block_sparse_stage
    smem_bytes = 0
    if bs is not None:
        smem_bytes += sched.warps * spec.in_dim * eb
        if lg is not None:
            smem_bytes += sched.warps * bs.out_dim * eb
        smem_bytes += bs.total_weight_elems() * eb
    if lg is not None:
        mult = 2 if lg.gated else 1
        smem_bytes += lg.in_dim * sched.out_tile * mult * eb

    occ_smem_cap = min(resolved.max_shared_bytes, smem_sm // max(1, sched.occ))

    # Achievable CTA occupancy from threads, SMEM, and register file.
    if threads > resolved.max_threads_per_block or threads > max_thr_sm:
        occ_thr = 0
    else:
        occ_thr = min(max_blk_sm, max_thr_sm // threads)

    if smem_bytes == 0:
        occ_smem = max_blk_sm
    elif smem_bytes > resolved.max_shared_bytes:
        occ_smem = 0
    else:
        occ_smem = min(max_blk_sm, smem_sm // smem_bytes)

    if resolved.backend == "cuda":
        occ_regs = min(max_blk_sm, _CUDA_REGS_PER_SM // max(1, threads * alloc_regs))
    else:
        occ_regs = max_blk_sm

    achievable_occ = min(occ_thr, occ_smem, occ_regs)

    # Check hard feasibility constraints in deterministic priority order.
    if sched.out_tile * sched.split_out_blocks < spec.out_dim:
        return CsrTileResourceEstimate(
            alloc_regs=alloc_regs,
            smem_bytes=smem_bytes,
            achievable_occ=achievable_occ,
            feasible=False,
            reason=(
                f"channel coverage 32*tm*split_out_blocks="
                f"{sched.out_tile * sched.split_out_blocks} < out_dim={spec.out_dim}"
            ),
        )
    if threads > resolved.max_threads_per_block:
        return CsrTileResourceEstimate(
            alloc_regs=alloc_regs,
            smem_bytes=smem_bytes,
            achievable_occ=achievable_occ,
            feasible=False,
            reason=(
                f"threads_per_block={threads} exceeds target max_threads_per_block="
                f"{resolved.max_threads_per_block}"
            ),
        )
    if resolved.backend == "cuda" and alloc_regs > MAX_CSR_TILE_REGS_PER_THREAD:
        return CsrTileResourceEstimate(
            alloc_regs=alloc_regs,
            smem_bytes=smem_bytes,
            achievable_occ=achievable_occ,
            feasible=False,
            reason=(
                f"alloc_regs={alloc_regs} exceeds sm_120 anti-cliff ceiling "
                f"{MAX_CSR_TILE_REGS_PER_THREAD} (increase split_out_blocks or reduce tm)"
            ),
        )
    if smem_bytes > occ_smem_cap:
        return CsrTileResourceEstimate(
            alloc_regs=alloc_regs,
            smem_bytes=smem_bytes,
            achievable_occ=achievable_occ,
            feasible=False,
            reason=(
                f"smem_bytes={smem_bytes} exceeds occupancy budget {occ_smem_cap} "
                f"(max_shared={resolved.max_shared_bytes}, smem_sm//{sched.occ}={smem_sm // sched.occ})"
            ),
        )
    if achievable_occ < sched.occ:
        return CsrTileResourceEstimate(
            alloc_regs=alloc_regs,
            smem_bytes=smem_bytes,
            achievable_occ=achievable_occ,
            feasible=False,
            reason=(f"achievable_occ={achievable_occ} < target occ={sched.occ}"),
        )
    return CsrTileResourceEstimate(
        alloc_regs=alloc_regs,
        smem_bytes=smem_bytes,
        achievable_occ=achievable_occ,
        feasible=True,
        reason="ok",
    )


def enumerate_csr_tile_schedules(
    spec: CsrTileLoopSpec,
    target: TargetProfile | str,
    *,
    include_infeasible: bool = False,
) -> list[tuple[CsrTileSchedule, CsrTileResourceEstimate]]:
    """Enumerate and rank candidate :class:`CsrTileSchedule` options for ``spec``.

    Automatically computes ``split_out_blocks = ceil(C_out / (32 * tm))`` so
    wide output dimensions never force ``tm`` across the 64-register cliff.
    Feasible schedules are sorted by descending analytical score (favoring high
    resident warps, coalesced vector width ``tm in (2, 4)``, minimal
    ``split_out_blocks``, and double-buffered async weight staging on ``sm_80+``).
    """
    resolved = (
        target if isinstance(target, TargetProfile) else TargetProfile.from_name(target)
    )
    is_cuda_async = resolved.backend == "cuda" and resolved.sm_major >= 8
    if resolved.max_threads_per_block >= 512:
        warps_choices: tuple[int, ...] = (8, 16, 4, 2)
    elif resolved.max_threads_per_block >= 256:
        warps_choices = (4, 8, 2)
    else:
        warps_choices = (4, 2, 1)
    stage_choices = (
        (2, 1) if (is_cuda_async and spec.linear_gate_stage is not None) else (1,)
    )
    unroll_choices = (1, 2)
    occ_choices = (4, 3, 2, 1)

    seen: set[CsrTileSchedule] = set()
    candidates: list[tuple[CsrTileSchedule, CsrTileResourceEstimate]] = []

    for tm in (1, 2, 4, 8):
        # Skip overly wide tm if a smaller tm already covers out_dim in 1 block.
        if tm > 1 and 32 * (tm // 2) >= spec.out_dim:
            continue
        split_blocks = _ceil_div(spec.out_dim, 32 * tm)
        pk = (
            min(32, spec.in_dim)
            if spec.linear_gate_stage is None
            else min(32, spec.linear_gate_stage.in_dim)
        )
        for warps in warps_choices:
            if warps * 32 > resolved.max_threads_per_block:
                continue
            for stages in stage_choices:
                for edge_unroll in unroll_choices:
                    for occ in occ_choices:
                        sched = CsrTileSchedule(
                            tm=tm,
                            pk=pk,
                            warps=warps,
                            occ=occ,
                            stages=stages,
                            edge_unroll=edge_unroll,
                            split_out_blocks=split_blocks,
                            use_mma=False,
                        )
                        if sched in seen:
                            continue
                        seen.add(sched)
                        est = estimate_csr_tile_resources(spec, sched, resolved)
                        if est.feasible or include_infeasible:
                            candidates.append((sched, est))
                        if est.feasible:
                            # Highest feasible occ for this (tm, warps, stages, unroll) wins.
                            break

    # Deterministic fallback when hoisted SMEM exceeds target limits even at tm=1:
    # produce a guaranteed-safe low-register direct-streaming fallback schedule.
    if not any(est.feasible for _, est in candidates):
        fallback_tm = 1
        fallback_sched = CsrTileSchedule(
            tm=fallback_tm,
            pk=min(32, spec.in_dim),
            warps=min(4, max(1, resolved.max_threads_per_block // 32)),
            occ=1,
            stages=1,
            edge_unroll=1,
            split_out_blocks=_ceil_div(spec.out_dim, 32 * fallback_tm),
            use_mma=False,
        )
        fallback_est = estimate_csr_tile_resources(spec, fallback_sched, resolved)
        if fallback_sched not in seen:
            candidates.append((fallback_sched, fallback_est))

    def _rank_key(
        item: tuple[CsrTileSchedule, CsrTileResourceEstimate],
    ) -> tuple[int, float, int, int, int]:
        sc, est = item
        if not est.feasible:
            return (1, 0.0, est.alloc_regs, est.smem_bytes, sc.split_out_blocks)
        resident_warps = est.achievable_occ * sc.warps
        # Diminishing returns past 16 resident warps/SM so high-reuse tm=2/4
        # single-pass schedules beat split_out_blocks>1 schedules that duplicate
        # all CSR gathers, shuffles, and softmax exponentials.
        occ_eff = float(min(resident_warps, 16)) + 0.15 * float(
            max(0, resident_warps - 16)
        )
        tm_bonus = 1.0 + 0.45 * float(min(sc.tm - 1, 3))
        stage_bonus = 1.05 if sc.stages == 2 else 1.0
        split_factor = 1.0 / float(sc.split_out_blocks)
        score = occ_eff * tm_bonus * stage_bonus * split_factor
        return (0, -score, est.alloc_regs, sc.split_out_blocks, -sc.tm)

    candidates.sort(key=_rank_key)
    return candidates


# ---------------------------------------------------------------------------
# Pure-AST CsrTileLoop Kernel Builder
# ---------------------------------------------------------------------------


def build_csr_tile_kernel(
    spec: CsrTileLoopSpec,
    sched: CsrTileSchedule | None = None,
    target: TargetProfile | str | None = None,
    *,
    verify: bool = True,
    optimize: bool = True,
) -> KernelFunc:
    """Build a 100% pure verified ``low_ir`` ``KernelFunc`` for ``spec``.

    Zero ``RawStmt`` escape hatches are emitted. The returned kernel passes
    :func:`verify_kernel`, :func:`optimize_kernel`, and capability legalization
    for CUDA, HIP, Metal, WebGPU WGSL, and C++17.
    """
    resolved_target = (
        TargetProfile.cuda_sm120()
        if target is None
        else (
            target
            if isinstance(target, TargetProfile)
            else TargetProfile.from_name(target)
        )
    )
    if sched is None:
        ranked = enumerate_csr_tile_schedules(spec, resolved_target)
        sched = ranked[0][0]

    dt = spec.dtype
    idx_dt = spec.idx_dtype
    rp_dt = spec.row_ptr_dtype if spec.row_ptr_dtype is not None else idx_dt
    zero_f = Const(0.0, dt)
    one_f = Const(1.0, dt)
    threads = sched.threads_per_block
    out_tile = sched.out_tile
    ldg = spec.use_readonly_cache
    bs = spec.block_sparse_stage
    lg = spec.linear_gate_stage
    sm = spec.online_softmax_stage

    if sched.out_tile * sched.split_out_blocks < spec.out_dim:
        raise ValueError(
            f"CsrTileSchedule covers {sched.out_tile * sched.split_out_blocks} "
            f"channels < spec.out_dim={spec.out_dim}"
        )

    # Determine SMEM allocation budget & hoisting flags.
    _, smem_sm, _ = _target_sm_limits(resolved_target)
    smem_cap = min(resolved_target.max_shared_bytes, smem_sm // max(1, sched.occ))
    hoist_lg, hoist_bs, _ = _compute_smem_plan(spec, sched, smem_cap)
    # If SMEM didn't fit at target occ, still allow hoisting if it fits block max.
    if lg is not None and not hoist_lg:
        hoist_lg, hoist_bs, _ = _compute_smem_plan(
            spec, sched, resolved_target.max_shared_bytes
        )

    lane_contig = _uses_lane_contiguous_layout(spec, sched)
    use_vec_store = (
        lane_contig and (sched.tm in (2, 4)) and (spec.out_dim % sched.tm == 0)
    )
    shared_head = _softmax_shared_head_per_lane(spec, sched)

    # -----------------------------------------------------------------------
    # 1. Kernel Parameters & Shared Buffers
    # -----------------------------------------------------------------------
    params: list[KernelParam] = [
        BufferParam("out", dt, readonly=False),
        BufferParam("src_feat", dt, readonly=True),
        BufferParam("row_ptr", rp_dt, readonly=True),
        BufferParam("src_idx", idx_dt, readonly=True),
    ]
    param_names: set[str] = {"out", "src_feat", "row_ptr", "src_idx"}

    def _add_param(p: KernelParam) -> None:
        if p.name not in param_names:
            params.append(p)
            param_names.add(p.name)

    if bs is not None:
        _add_param(BufferParam(bs.weight_buf, dt, readonly=True))
    if lg is not None:
        _add_param(BufferParam(lg.weight_buf, dt, readonly=True))
        if lg.bias_buf is not None:
            _add_param(BufferParam(lg.bias_buf, dt, readonly=True))
    if spec.edge_weight_buf is not None:
        _add_param(BufferParam(spec.edge_weight_buf, dt, readonly=True))
    if sm is not None and sm.logit_expr is None:
        _add_param(BufferParam("edge_logit", dt, readonly=True))
    for ep in spec.extra_params:
        _add_param(ep)
    if spec.csr_valid_buf is not None:
        _add_param(BufferParam(spec.csr_valid_buf, "i32", readonly=True))
    _add_param(ScalarParam(spec.n_nodes_sym, "i64"))
    _add_param(ScalarParam(spec.n_edges_sym, "i64"))

    shared_buffers: list[SharedBuffer] = []
    if bs is not None:
        shared_buffers.append(SharedBuffer("s_x", dt, sched.warps * spec.in_dim))
        if lg is not None:
            shared_buffers.append(SharedBuffer("s_mid", dt, sched.warps * bs.out_dim))
        if hoist_bs:
            shared_buffers.append(SharedBuffer("s_bs_w", dt, bs.total_weight_elems()))
    if lg is not None and hoist_lg:
        mult = 2 if lg.gated else 1
        shared_buffers.append(SharedBuffer("s_w", dt, lg.in_dim * out_tile * mult))

    # -----------------------------------------------------------------------
    # 2. Thread / Warp / Output-Block Coordinates & Optional csr_valid Guard
    # -----------------------------------------------------------------------
    body: list[Stmt] = [
        Comment(
            f"CsrTileLoop({spec.name}): in={spec.in_dim} out={spec.out_dim} "
            f"tm={sched.tm} warps={sched.warps} stages={sched.stages} "
            f"split={sched.split_out_blocks} hoist_lg={hoist_lg}"
        )
    ]

    if spec.csr_valid_buf is not None:
        body.append(
            IfStmt(
                cond=BinaryOp(
                    "&&",
                    UnaryOp("not", IsNull(spec.csr_valid_buf), "bool"),
                    BinaryOp(
                        "==",
                        Load(spec.csr_valid_buf, Const(0, "i32"), "i32"),
                        Const(0, "i32"),
                        "bool",
                    ),
                    "bool",
                ),
                then_body=(ReturnStmt(),),
                uniform=True,
            )
        )

    tid_v = Var("_tid", "i32")
    lane_v = Var("_lane", "i32")
    warp_v = Var("_warp_id", "i32")
    bx_v = Var("_bx", "i64")
    by_v = Var("_by", "i64")
    dst_v = Var("_dst", "i64")
    c_base_v = Var("_c_base", "i64")
    n_nodes_v = Var(spec.n_nodes_sym, "i64")

    body.extend(
        [
            Let("_tid", "i32", IntrinsicIdx("thread_id", 0, "i32")),
            Let("_lane", "i32", BinaryOp("&", tid_v, Const(31, "i32"), "i32")),
            Let("_warp_id", "i32", BinaryOp(">>", tid_v, Const(5, "i32"), "i32")),
            Let("_bx", "i64", IntrinsicIdx("block_id", 0, "i64")),
            Let("_by", "i64", IntrinsicIdx("block_id", 1, "i64")),
            Let(
                "_dst",
                "i64",
                _i64_add(
                    _i64_mul(bx_v, Const(sched.warps, "i64")),
                    CastOp(warp_v, "i64"),
                ),
            ),
            Let("_c_base", "i64", _i64_mul(by_v, Const(out_tile, "i64"))),
        ]
    )

    # -----------------------------------------------------------------------
    # 3. Cooperative Hoisted SMEM Weight Panel Preload (CTA-Uniform)
    # -----------------------------------------------------------------------
    need_pre_sync = False

    if bs is not None and hoist_bs:
        total_bs_w = bs.total_weight_elems()
        bs_load_i = Var("_bs_wi", "i32")
        body.append(
            ForLoop(
                var="_bs_wi",
                start=tid_v,
                stop=Const(total_bs_w, "i32"),
                step=Const(threads, "i32"),
                var_dtype="i32",
                body=(
                    Store(
                        "s_bs_w",
                        bs_load_i,
                        Load(bs.weight_buf, bs_load_i, dt, readonly_cache=ldg),
                        memspace="shared",
                    ),
                ),
            )
        )
        need_pre_sync = True

    if lg is not None and hoist_lg:
        mult = 2 if lg.gated else 1
        row_tile_w = out_tile * mult
        # Global W has shape (in_dim, out_dim) or (in_dim, 2 * out_dim).
        # For gated=True, global W stores [W_u (0..out_dim), W_v (out_dim..2*out_dim)],
        # while s_w stores [W_u_tile (0..out_tile), W_v_tile (out_tile..2*out_tile)] per row k.
        can_async_16 = (
            sched.stages == 2
            and dt == "f32"
            and (out_tile % 4 == 0)
            and (lg.out_dim % 4 == 0)
            and (lg.out_dim % out_tile == 0)
        )
        if can_async_16:
            # Pipelined 2-stage 16-byte cp.async panel loading over pk-row K-chunks.
            panel_h = max(1, min(sched.pk, lg.in_dim))
            num_panels = _ceil_div(lg.in_dim, panel_h)
            vecs_per_half = out_tile // 4
            for p_idx in range(num_panels):
                k_lo = p_idx * panel_h
                k_hi = min(lg.in_dim, k_lo + panel_h)
                rows_in_p = k_hi - k_lo
                total_vecs = rows_in_p * vecs_per_half * mult
                vi_v = Var(f"_cp_v_{p_idx}", "i32")
                body.append(
                    ForLoop(
                        var=f"_cp_v_{p_idx}",
                        start=tid_v,
                        stop=Const(total_vecs, "i32"),
                        step=Const(threads, "i32"),
                        var_dtype="i32",
                        body=_build_async_panel_copy_stmts(
                            vi_v=vi_v,
                            k_lo=k_lo,
                            out_tile=out_tile,
                            vecs_per_half=vecs_per_half,
                            lg=lg,
                            c_base_v=c_base_v,
                        ),
                    )
                )
                body.append(Barrier("cp_async_commit"))
                if p_idx >= 1:
                    body.append(Barrier("cp_async_wait", wait_groups=1))
            body.append(Barrier("cp_async_wait", wait_groups=0))
        else:
            total_w = lg.in_dim * row_tile_w
            wi_v = Var("_wi", "i32")
            k_expr = BinaryOp("/", wi_v, Const(row_tile_w, "i32"), "i32")
            rem_expr = BinaryOp("%", wi_v, Const(row_tile_w, "i32"), "i32")
            if lg.gated:
                is_v = BinaryOp(">=", rem_expr, Const(out_tile, "i32"), "bool")
                j_expr = SelectOp(
                    is_v,
                    BinaryOp("-", rem_expr, Const(out_tile, "i32"), "i32"),
                    rem_expr,
                    "i32",
                )
                c_expr = _i64_add(c_base_v, CastOp(j_expr, "i64"))
                col_expr = SelectOp(
                    is_v,
                    _i64_add(c_expr, Const(lg.out_dim, "i64")),
                    c_expr,
                    "i64",
                )
                g_idx = _i64_add(
                    _i64_mul(CastOp(k_expr, "i64"), Const(2 * lg.out_dim, "i64")),
                    col_expr,
                )
            else:
                j_expr = rem_expr
                c_expr = _i64_add(c_base_v, CastOp(j_expr, "i64"))
                g_idx = _i64_add(
                    _i64_mul(CastOp(k_expr, "i64"), Const(lg.out_dim, "i64")),
                    c_expr,
                )
            body.append(
                ForLoop(
                    var="_wi",
                    start=tid_v,
                    stop=Const(total_w, "i32"),
                    step=Const(threads, "i32"),
                    var_dtype="i32",
                    body=(
                        Let("_wc", "i64", c_expr),
                        DeclVar("_wv", dt, zero_f),
                        IfStmt(
                            cond=_i64_lt(Var("_wc", "i64"), Const(lg.out_dim, "i64")),
                            then_body=(
                                Assign(
                                    "_wv",
                                    Load(lg.weight_buf, g_idx, dt, readonly_cache=ldg),
                                ),
                            ),
                        ),
                        Store("s_w", wi_v, Var("_wv", dt), memspace="shared"),
                    ),
                )
            )
        need_pre_sync = True

    if need_pre_sync:
        body.append(Barrier("block_sync"))

    # -----------------------------------------------------------------------
    # 4. Per-Warp CSR Bounds & Register-Resident Accumulator Declarations
    # -----------------------------------------------------------------------
    valid_dst_v = Var("_valid_dst", "bool")
    body.append(Let("_valid_dst", "bool", _i64_lt(dst_v, n_nodes_v)))
    body.append(
        Let(
            "_dst_safe",
            "i64",
            SelectOp(valid_dst_v, dst_v, Const(0, "i64"), "i64"),
        )
    )
    dst_safe_v = Var("_dst_safe", "i64")
    e_start_load = Load("row_ptr", dst_safe_v, rp_dt, readonly_cache=ldg)
    e_end_load = Load(
        "row_ptr", _i64_add(dst_safe_v, Const(1, "i64")), rp_dt, readonly_cache=ldg
    )
    e_start_i64 = e_start_load if rp_dt == "i64" else CastOp(e_start_load, "i64")
    e_end_i64 = e_end_load if rp_dt == "i64" else CastOp(e_end_load, "i64")
    body.extend(
        [
            Let(
                "_e_start",
                "i64",
                SelectOp(valid_dst_v, e_start_i64, Const(0, "i64"), "i64"),
            ),
            Let(
                "_e_end",
                "i64",
                SelectOp(valid_dst_v, e_end_i64, Const(0, "i64"), "i64"),
            ),
            DeclArray("_out_acc", dt, sched.tm, init=zero_f),
        ]
    )

    if sm is not None:
        neg_inf = Const(-1e30, dt)
        if shared_head:
            body.append(DeclVar("_sm_m", dt, neg_inf))
            body.append(DeclVar("_sm_l", dt, zero_f))
        else:
            body.append(DeclArray("_sm_m", dt, sched.tm, init=neg_inf))
            body.append(DeclArray("_sm_l", dt, sched.tm, init=zero_f))

    # Helper: lane-local tile offset j(t) in [0, out_tile)
    def _tile_j_expr(t_expr: Expr) -> Expr:
        if lane_contig:
            return _i32_add(_i32_mul(lane_v, Const(sched.tm, "i32")), t_expr)
        return _i32_add(_i32_mul(t_expr, Const(32, "i32")), lane_v)

    # -----------------------------------------------------------------------
    # 5. Per-Edge CSR Loop Body (Zero Atomics, Zero HBM Spills)
    # -----------------------------------------------------------------------
    e_v = Var("_e", "i64")
    u_v = Var("_u", idx_dt)
    u_i64: Expr = u_v if idx_dt == "i64" else CastOp(u_v, "i64")

    edge_body: list[Stmt] = [
        # Lane-0 src_idx[e] load + WarpShuffle("idx") broadcast to all 32 lanes.
        DeclVar("_u0", idx_dt, Const(0, idx_dt)),
        IfStmt(
            cond=BinaryOp("==", lane_v, Const(0, "i32"), "bool"),
            then_body=(
                Assign("_u0", Load("src_idx", e_v, idx_dt, readonly_cache=ldg)),
            ),
        ),
        DeclVar("_u", idx_dt, Const(0, idx_dt)),
        WarpShuffle(
            op="idx",
            dst="_u",
            src=Var("_u0", idx_dt),
            lane_or_mask=Const(0, "i32"),
            width=32,
            dtype=idx_dt,
        ),
    ]

    # Inject user-provided register-scoped basis transforms.
    if spec.basis_stmts:
        edge_body.extend(spec.basis_stmts)

    # Prepare register array _msg[tm] holding this edge's per-lane feature message.
    edge_body.append(DeclArray("_msg", dt, sched.tm, init=zero_f))

    # Stage A: Optional BlockSparseContractStage
    if bs is not None:
        warp_x_base = _i32_mul(warp_v, Const(spec.in_dim, "i32"))
        # Coalesced warp gather of src_feat[u, 0..in_dim) into per-warp s_x.
        k_g_v = Var("_kg", "i32")
        edge_body.append(
            ForLoop(
                var="_kg",
                start=lane_v,
                stop=Const(spec.in_dim, "i32"),
                step=Const(32, "i32"),
                var_dtype="i32",
                body=(
                    Store(
                        "s_x",
                        _i32_add(warp_x_base, k_g_v),
                        Load(
                            "src_feat",
                            _i64_add(
                                _i64_mul(u_i64, Const(spec.in_dim, "i64")),
                                CastOp(k_g_v, "i64"),
                            ),
                            dt,
                            readonly_cache=ldg,
                        ),
                        memspace="shared",
                    ),
                ),
            )
        )
        edge_body.append(Barrier("warp_sync"))

        bs_w_buf = "s_bs_w" if hoist_bs else bs.weight_buf
        bs_w_space = "shared" if hoist_bs else "global"
        blocks = bs.resolved_blocks()

        if lg is not None:
            # Chained BlockSparse -> LinearGate: write block-sparse output into s_mid.
            warp_m_base = _i32_mul(warp_v, Const(bs.out_dim, "i32"))
            m_v = Var("_bs_m", "i32")
            mid_stmts: list[Stmt] = [DeclVar("_bs_acc", dt, zero_f)]
            blk_off = 0
            for b_idx, (in_s, in_l, out_s, out_l) in enumerate(blocks):
                bk_v = Var(f"_bk_{b_idx}", "i32")
                in_cond = BinaryOp(
                    "&&",
                    BinaryOp(">=", m_v, Const(out_s, "i32"), "bool"),
                    BinaryOp("<", m_v, Const(out_s + out_l, "i32"), "bool"),
                    "bool",
                )
                w_idx = _i32_add(
                    Const(blk_off, "i32"),
                    _i32_add(
                        _i32_mul(bk_v, Const(out_l, "i32")),
                        BinaryOp("-", m_v, Const(out_s, "i32"), "i32"),
                    ),
                )
                x_idx = _i32_add(warp_x_base, _i32_add(Const(in_s, "i32"), bk_v))
                mid_stmts.append(
                    IfStmt(
                        cond=in_cond,
                        then_body=(
                            ForLoop(
                                var=f"_bk_{b_idx}",
                                start=Const(0, "i32"),
                                stop=Const(in_l, "i32"),
                                step=Const(1, "i32"),
                                var_dtype="i32",
                                unroll=min(4, in_l),
                                body=(
                                    Assign(
                                        "_bs_acc",
                                        BinaryOp(
                                            "+",
                                            BinaryOp(
                                                "*",
                                                Load(
                                                    "s_x", x_idx, dt, memspace="shared"
                                                ),
                                                Load(
                                                    bs_w_buf,
                                                    w_idx,
                                                    dt,
                                                    readonly_cache=(
                                                        not hoist_bs and ldg
                                                    ),
                                                    memspace=bs_w_space,
                                                ),
                                                dt,
                                            ),
                                            Var("_bs_acc", dt),
                                            dt,
                                        ),
                                        "=",
                                    ),
                                ),
                            ),
                        ),
                    )
                )
                blk_off += in_l * out_l
            mid_stmts.append(
                Store(
                    "s_mid",
                    _i32_add(warp_m_base, m_v),
                    Var("_bs_acc", dt),
                    memspace="shared",
                )
            )
            edge_body.append(
                ForLoop(
                    var="_bs_m",
                    start=lane_v,
                    stop=Const(bs.out_dim, "i32"),
                    step=Const(32, "i32"),
                    var_dtype="i32",
                    body=tuple(mid_stmts),
                )
            )
            edge_body.append(Barrier("warp_sync"))
        else:
            # Terminal BlockSparse stage: compute directly into _msg[t].
            t_v = Var("_t", "i32")
            blk_stmts: list[Stmt] = [
                Let("_cj", "i32", _tile_j_expr(t_v)),
                Let("_c", "i32", _i32_add(CastOp(c_base_v, "i32"), Var("_cj", "i32"))),
                DeclVar("_bs_acc", dt, zero_f),
            ]
            c_i32 = Var("_c", "i32")
            blk_off = 0
            for b_idx, (in_s, in_l, out_s, out_l) in enumerate(blocks):
                bk_v = Var(f"_bk_{b_idx}", "i32")
                in_cond = BinaryOp(
                    "&&",
                    BinaryOp(">=", c_i32, Const(out_s, "i32"), "bool"),
                    BinaryOp("<", c_i32, Const(out_s + out_l, "i32"), "bool"),
                    "bool",
                )
                w_idx = _i32_add(
                    Const(blk_off, "i32"),
                    _i32_add(
                        _i32_mul(bk_v, Const(out_l, "i32")),
                        BinaryOp("-", c_i32, Const(out_s, "i32"), "i32"),
                    ),
                )
                x_idx = _i32_add(warp_x_base, _i32_add(Const(in_s, "i32"), bk_v))
                blk_stmts.append(
                    IfStmt(
                        cond=in_cond,
                        then_body=(
                            ForLoop(
                                var=f"_bk_{b_idx}",
                                start=Const(0, "i32"),
                                stop=Const(in_l, "i32"),
                                step=Const(1, "i32"),
                                var_dtype="i32",
                                unroll=min(4, in_l),
                                body=(
                                    Assign(
                                        "_bs_acc",
                                        BinaryOp(
                                            "+",
                                            BinaryOp(
                                                "*",
                                                Load(
                                                    "s_x", x_idx, dt, memspace="shared"
                                                ),
                                                Load(
                                                    bs_w_buf,
                                                    w_idx,
                                                    dt,
                                                    readonly_cache=(
                                                        not hoist_bs and ldg
                                                    ),
                                                    memspace=bs_w_space,
                                                ),
                                                dt,
                                            ),
                                            Var("_bs_acc", dt),
                                            dt,
                                        ),
                                        "=",
                                    ),
                                ),
                            ),
                        ),
                    )
                )
                blk_off += in_l * out_l
            val_e: Expr = Var("_bs_acc", dt)
            if spec.activation is not None and spec.activation != "none":
                val_e = _apply_activation(val_e, spec.activation, dt)
            blk_stmts.append(Store("_msg", t_v, val_e, memspace="local"))
            edge_body.append(
                ForLoop(
                    var="_t",
                    start=Const(0, "i32"),
                    stop=Const(sched.tm, "i32"),
                    step=Const(1, "i32"),
                    var_dtype="i32",
                    unroll=True,
                    body=tuple(blk_stmts),
                )
            )

    # Stage B: Optional LinearGateStage (dense or gated act(u) * v in registers)
    if lg is not None:
        edge_body.append(DeclArray("_u_acc", dt, sched.tm, init=zero_f))
        if lg.gated:
            edge_body.append(DeclArray("_v_acc", dt, sched.tm, init=zero_f))

        # Stream input K in 32-wide warp-coalesced chunks using WarpShuffle("idx").
        # Preload all chunks up front when k_chunks <= 4 so L2/DRAM gathers
        # overlap with the K-loop FMAs instead of stalling between chunks.
        k_chunks = _ceil_div(lg.in_dim, 32)
        preload_all_chunks = k_chunks <= 4

        def _emit_chunk_load(ch_i: int) -> None:
            k0_l = ch_i * 32
            clen_l = min(32, lg.in_dim - k0_l)
            k_glob_l = _i32_add(Const(k0_l, "i32"), lane_v)
            if bs is not None:
                x_ld: Expr = Load(
                    "s_mid",
                    _i32_add(_i32_mul(warp_v, Const(lg.in_dim, "i32")), k_glob_l),
                    dt,
                    memspace="shared",
                )
            else:
                x_ld = Load(
                    "src_feat",
                    _i64_add(
                        _i64_mul(u_i64, Const(lg.in_dim, "i64")),
                        CastOp(k_glob_l, "i64"),
                    ),
                    dt,
                    readonly_cache=ldg,
                )
            xv_nm = f"_xl_{ch_i}"
            if clen_l == 32:
                edge_body.append(Let(xv_nm, dt, x_ld))
            else:
                edge_body.append(DeclVar(xv_nm, dt, zero_f))
                edge_body.append(
                    IfStmt(
                        cond=_i32_lt(lane_v, Const(clen_l, "i32")),
                        then_body=(Assign(xv_nm, x_ld),),
                    )
                )

        if preload_all_chunks:
            for ch_idx in range(k_chunks):
                _emit_chunk_load(ch_idx)

        for ch_idx in range(k_chunks):
            k0 = ch_idx * 32
            chunk_len = min(32, lg.in_dim - k0)
            x_var_name = f"_xl_{ch_idx}"
            if not preload_all_chunks:
                _emit_chunk_load(ch_idx)

            dk_name = f"_dk_{ch_idx}"
            dk_v = Var(dk_name, "i32")
            t_v = Var("_t", "i32")
            j_expr = _tile_j_expr(t_v)

            def _make_k_fma_stmts(k_abs_expr: Expr, xk_ref: Var) -> list[Stmt]:
                if hoist_lg:
                    row_stride = out_tile * (2 if lg.gated else 1)
                    wu_expr: Expr = Load(
                        "s_w",
                        _i32_add(
                            _i32_mul(k_abs_expr, Const(row_stride, "i32")), j_expr
                        ),
                        dt,
                        memspace="shared",
                    )
                    stmts_t: list[Stmt] = [
                        Store(
                            "_u_acc",
                            t_v,
                            BinaryOp(
                                "+",
                                BinaryOp("*", xk_ref, wu_expr, dt),
                                Load("_u_acc", t_v, dt, memspace="local"),
                                dt,
                            ),
                            memspace="local",
                        )
                    ]
                    if lg.gated:
                        wv_expr: Expr = Load(
                            "s_w",
                            _i32_add(
                                _i32_mul(k_abs_expr, Const(row_stride, "i32")),
                                _i32_add(Const(out_tile, "i32"), j_expr),
                            ),
                            dt,
                            memspace="shared",
                        )
                        stmts_t.append(
                            Store(
                                "_v_acc",
                                t_v,
                                BinaryOp(
                                    "+",
                                    BinaryOp("*", xk_ref, wv_expr, dt),
                                    Load("_v_acc", t_v, dt, memspace="local"),
                                    dt,
                                ),
                                memspace="local",
                            )
                        )
                    return stmts_t

                # Direct __ldg streaming fallback when full W exceeds SMEM.
                c_i64 = _i64_add(c_base_v, CastOp(j_expr, "i64"))
                c_safe = SelectOp(
                    _i64_lt(c_i64, Const(lg.out_dim, "i64")),
                    c_i64,
                    Const(0, "i64"),
                    "i64",
                )
                g_stride = lg.out_dim * (2 if lg.gated else 1)
                wu_expr = Load(
                    lg.weight_buf,
                    _i64_add(
                        _i64_mul(CastOp(k_abs_expr, "i64"), Const(g_stride, "i64")),
                        c_safe,
                    ),
                    dt,
                    readonly_cache=ldg,
                )
                stmts_t = [
                    Store(
                        "_u_acc",
                        t_v,
                        BinaryOp(
                            "+",
                            BinaryOp("*", xk_ref, wu_expr, dt),
                            Load("_u_acc", t_v, dt, memspace="local"),
                            dt,
                        ),
                        memspace="local",
                    )
                ]
                if lg.gated:
                    wv_expr = Load(
                        lg.weight_buf,
                        _i64_add(
                            _i64_mul(CastOp(k_abs_expr, "i64"), Const(g_stride, "i64")),
                            _i64_add(Const(lg.out_dim, "i64"), c_safe),
                        ),
                        dt,
                        readonly_cache=ldg,
                    )
                    stmts_t.append(
                        Store(
                            "_v_acc",
                            t_v,
                            BinaryOp(
                                "+",
                                BinaryOp("*", xk_ref, wv_expr, dt),
                                Load("_v_acc", t_v, dt, memspace="local"),
                                dt,
                            ),
                            memspace="local",
                        )
                    )
                return stmts_t

            # Pipeline 4 independent WarpShuffle broadcasts per K-step when
            # chunk_len % 4 == 0 to hide SHFL.IDX latency with 4x ILP!
            if chunk_len % 4 == 0:
                k_step = 4
                shfl_stmts: list[Stmt] = []
                fma_t_stmts: list[Stmt] = []
                for sub_i in range(4):
                    xk_sub = f"_xk_{ch_idx}_{sub_i}"
                    lane_arg: Expr = (
                        dk_v if sub_i == 0 else _i32_add(dk_v, Const(sub_i, "i32"))
                    )
                    shfl_stmts.append(DeclVar(xk_sub, dt, zero_f))
                    shfl_stmts.append(
                        WarpShuffle(
                            op="idx",
                            dst=xk_sub,
                            src=Var(x_var_name, dt),
                            lane_or_mask=lane_arg,
                            width=32,
                            dtype=dt,
                        )
                    )
                    k_abs_sub = _i32_add(Const(k0 + sub_i, "i32"), dk_v)
                    fma_t_stmts.extend(_make_k_fma_stmts(k_abs_sub, Var(xk_sub, dt)))
                dk_body: tuple[Stmt, ...] = (
                    *shfl_stmts,
                    ForLoop(
                        var="_t",
                        start=Const(0, "i32"),
                        stop=Const(sched.tm, "i32"),
                        step=Const(1, "i32"),
                        var_dtype="i32",
                        unroll=True,
                        body=tuple(fma_t_stmts),
                    ),
                )
                edge_body.append(
                    ForLoop(
                        var=dk_name,
                        start=Const(0, "i32"),
                        stop=Const(chunk_len, "i32"),
                        step=Const(k_step, "i32"),
                        var_dtype="i32",
                        unroll=True,
                        body=dk_body,
                    )
                )
            else:
                xk_name = f"_xk_{ch_idx}"
                k_abs = _i32_add(Const(k0, "i32"), dk_v)
                edge_body.append(
                    ForLoop(
                        var=dk_name,
                        start=Const(0, "i32"),
                        stop=Const(chunk_len, "i32"),
                        step=Const(1, "i32"),
                        var_dtype="i32",
                        unroll=min(4, chunk_len),
                        body=(
                            DeclVar(xk_name, dt, zero_f),
                            WarpShuffle(
                                op="idx",
                                dst=xk_name,
                                src=Var(x_var_name, dt),
                                lane_or_mask=dk_v,
                                width=32,
                                dtype=dt,
                            ),
                            ForLoop(
                                var="_t",
                                start=Const(0, "i32"),
                                stop=Const(sched.tm, "i32"),
                                step=Const(1, "i32"),
                                var_dtype="i32",
                                unroll=True,
                                body=tuple(_make_k_fma_stmts(k_abs, Var(xk_name, dt))),
                            ),
                        ),
                    )
                )

        # Register epilogue of LinearGateStage: bias + activation (+ gate multiply).
        t_v = Var("_t", "i32")
        c_i64 = _i64_add(c_base_v, CastOp(_tile_j_expr(t_v), "i64"))
        c_safe = SelectOp(
            _i64_lt(c_i64, Const(lg.out_dim, "i64")), c_i64, Const(0, "i64"), "i64"
        )
        ep_stmts: list[Stmt] = []
        u_expr: Expr = Load("_u_acc", t_v, dt, memspace="local")
        if lg.bias_buf is not None:
            u_expr = BinaryOp(
                "+",
                u_expr,
                Load(lg.bias_buf, c_safe, dt, readonly_cache=ldg),
                dt,
            )
        if lg.activation is not None and lg.activation != "none":
            ep_stmts.append(Let("_u_pre", dt, u_expr))
            u_expr = _apply_activation(Var("_u_pre", dt), lg.activation, dt)
        if lg.gated:
            v_expr: Expr = Load("_v_acc", t_v, dt, memspace="local")
            if lg.bias_buf is not None:
                v_expr = BinaryOp(
                    "+",
                    v_expr,
                    Load(
                        lg.bias_buf,
                        _i64_add(Const(lg.out_dim, "i64"), c_safe),
                        dt,
                        readonly_cache=ldg,
                    ),
                    dt,
                )
            msg_expr: Expr = BinaryOp("*", u_expr, v_expr, dt)
        else:
            msg_expr = u_expr
        ep_stmts.append(Store("_msg", t_v, msg_expr, memspace="local"))
        edge_body.append(
            ForLoop(
                var="_t",
                start=Const(0, "i32"),
                stop=Const(sched.tm, "i32"),
                step=Const(1, "i32"),
                var_dtype="i32",
                unroll=True,
                body=tuple(ep_stmts),
            )
        )
    elif bs is None:
        # Direct gather mode (no BlockSparse, no LinearGate): load src_feat[u, c].
        t_v = Var("_t", "i32")
        c_i64 = _i64_add(c_base_v, CastOp(_tile_j_expr(t_v), "i64"))
        in_b = _i64_lt(c_i64, Const(spec.out_dim, "i64"))
        c_safe = SelectOp(in_b, c_i64, Const(0, "i64"), "i64")
        raw_val = Load(
            "src_feat",
            _i64_add(_i64_mul(u_i64, Const(spec.in_dim, "i64")), c_safe),
            dt,
            readonly_cache=ldg,
        )
        d_stmts: list[Stmt] = [Let("_raw_f", dt, SelectOp(in_b, raw_val, zero_f, dt))]
        val_e = Var("_raw_f", dt)
        if spec.activation is not None and spec.activation != "none":
            val_e = _apply_activation(val_e, spec.activation, dt)
        d_stmts.append(Store("_msg", t_v, val_e, memspace="local"))
        edge_body.append(
            ForLoop(
                var="_t",
                start=Const(0, "i32"),
                stop=Const(sched.tm, "i32"),
                step=Const(1, "i32"),
                var_dtype="i32",
                unroll=True,
                body=tuple(d_stmts),
            )
        )

    # Optional scalar edge weight scaling.
    if spec.edge_weight_buf is not None:
        edge_body.append(
            Let(
                "_ew",
                dt,
                Load(spec.edge_weight_buf, e_v, dt, readonly_cache=ldg),
            )
        )
        t_v = Var("_t", "i32")
        edge_body.append(
            ForLoop(
                var="_t",
                start=Const(0, "i32"),
                stop=Const(sched.tm, "i32"),
                step=Const(1, "i32"),
                var_dtype="i32",
                unroll=True,
                body=(
                    Store(
                        "_msg",
                        t_v,
                        BinaryOp(
                            "*",
                            Load("_msg", t_v, dt, memspace="local"),
                            Var("_ew", dt),
                            dt,
                        ),
                        memspace="local",
                    ),
                ),
            )
        )

    # Stage C: Accumulation (OnlineSoftmaxStage or direct sum into _out_acc[tm])
    if sm is not None:
        head_dim = spec.out_dim // sm.num_heads
        if shared_head:
            # All tm channels in this lane belong to one head h -> 1 exp pair per edge!
            c0_i64 = _i64_add(c_base_v, CastOp(_tile_j_expr(Const(0, "i32")), "i64"))
            c0_safe = SelectOp(
                _i64_lt(c0_i64, Const(spec.out_dim, "i64")),
                c0_i64,
                Const(0, "i64"),
                "i64",
            )
            h_expr: Expr = (
                Const(0, "i64")
                if sm.num_heads == 1
                else _i64_div(c0_safe, Const(head_dim, "i64"))
            )
            edge_body.append(Let("_h", "i64", h_expr))
            if sm.logit_expr is not None:
                logit_e = sm.logit_expr
            elif sm.num_heads == 1:
                logit_e = Load("edge_logit", e_v, dt, readonly_cache=ldg)
            else:
                logit_e = Load(
                    "edge_logit",
                    _i64_add(
                        _i64_mul(e_v, Const(sm.num_heads, "i64")), Var("_h", "i64")
                    ),
                    dt,
                    readonly_cache=ldg,
                )
            m_old = Var("_sm_m", dt)
            l_old = Var("_sm_l", dt)
            m_new_v = Var("_sm_m_new", dt)
            alpha_v = Var("_sm_alpha", dt)
            beta_v = Var("_sm_beta", dt)
            t_v = Var("_t", "i32")
            edge_body.extend(
                [
                    Let("_sm_s", dt, logit_e),
                    Let(
                        "_sm_m_new", dt, MathCall("max", (m_old, Var("_sm_s", dt)), dt)
                    ),
                    Let(
                        "_sm_alpha",
                        dt,
                        SelectOp(
                            BinaryOp(">", l_old, zero_f, "bool"),
                            MathCall("exp", (BinaryOp("-", m_old, m_new_v, dt),), dt),
                            zero_f,
                            dt,
                        ),
                    ),
                    Let(
                        "_sm_beta",
                        dt,
                        MathCall(
                            "exp", (BinaryOp("-", Var("_sm_s", dt), m_new_v, dt),), dt
                        ),
                    ),
                    Assign(
                        "_sm_l",
                        BinaryOp("+", BinaryOp("*", l_old, alpha_v, dt), beta_v, dt),
                        "=",
                    ),
                    Assign("_sm_m", m_new_v, "="),
                    ForLoop(
                        var="_t",
                        start=Const(0, "i32"),
                        stop=Const(sched.tm, "i32"),
                        step=Const(1, "i32"),
                        var_dtype="i32",
                        unroll=True,
                        body=(
                            Store(
                                "_out_acc",
                                t_v,
                                BinaryOp(
                                    "+",
                                    BinaryOp(
                                        "*",
                                        Load("_out_acc", t_v, dt, memspace="local"),
                                        alpha_v,
                                        dt,
                                    ),
                                    BinaryOp(
                                        "*",
                                        beta_v,
                                        Load("_msg", t_v, dt, memspace="local"),
                                        dt,
                                    ),
                                    dt,
                                ),
                                memspace="local",
                            ),
                        ),
                    ),
                ]
            )
        else:
            # General multi-head per-channel online softmax (unaligned head_dim).
            t_v = Var("_t", "i32")
            ct_i64 = _i64_add(c_base_v, CastOp(_tile_j_expr(t_v), "i64"))
            ct_safe = SelectOp(
                _i64_lt(ct_i64, Const(spec.out_dim, "i64")),
                ct_i64,
                Const(0, "i64"),
                "i64",
            )
            ht_expr = _i64_div(ct_safe, Const(head_dim, "i64"))
            if sm.logit_expr is not None:
                logit_t = sm.logit_expr
            else:
                logit_t = Load(
                    "edge_logit",
                    _i64_add(
                        _i64_mul(e_v, Const(sm.num_heads, "i64")), Var("_h", "i64")
                    ),
                    dt,
                    readonly_cache=ldg,
                )
            m_old_t = Var("_mt_old", dt)
            l_old_t = Var("_lt_old", dt)
            m_new_t = Var("_mt_new", dt)
            alpha_t = Var("_at", dt)
            beta_t = Var("_bt", dt)
            edge_body.append(
                ForLoop(
                    var="_t",
                    start=Const(0, "i32"),
                    stop=Const(sched.tm, "i32"),
                    step=Const(1, "i32"),
                    var_dtype="i32",
                    unroll=True,
                    body=(
                        Let("_h", "i64", ht_expr),
                        Let("_st", dt, logit_t),
                        Let("_mt_old", dt, Load("_sm_m", t_v, dt, memspace="local")),
                        Let("_lt_old", dt, Load("_sm_l", t_v, dt, memspace="local")),
                        Let(
                            "_mt_new",
                            dt,
                            MathCall("max", (m_old_t, Var("_st", dt)), dt),
                        ),
                        Let(
                            "_at",
                            dt,
                            SelectOp(
                                BinaryOp(">", l_old_t, zero_f, "bool"),
                                MathCall(
                                    "exp", (BinaryOp("-", m_old_t, m_new_t, dt),), dt
                                ),
                                zero_f,
                                dt,
                            ),
                        ),
                        Let(
                            "_bt",
                            dt,
                            MathCall(
                                "exp", (BinaryOp("-", Var("_st", dt), m_new_t, dt),), dt
                            ),
                        ),
                        Store(
                            "_sm_l",
                            t_v,
                            BinaryOp(
                                "+", BinaryOp("*", l_old_t, alpha_t, dt), beta_t, dt
                            ),
                            memspace="local",
                        ),
                        Store("_sm_m", t_v, m_new_t, memspace="local"),
                        Store(
                            "_out_acc",
                            t_v,
                            BinaryOp(
                                "+",
                                BinaryOp(
                                    "*",
                                    Load("_out_acc", t_v, dt, memspace="local"),
                                    alpha_t,
                                    dt,
                                ),
                                BinaryOp(
                                    "*",
                                    beta_t,
                                    Load("_msg", t_v, dt, memspace="local"),
                                    dt,
                                ),
                                dt,
                            ),
                            memspace="local",
                        ),
                    ),
                )
            )
    else:
        # Plain register accumulation: _out_acc[t] += _msg[t]
        t_v = Var("_t", "i32")
        edge_body.append(
            ForLoop(
                var="_t",
                start=Const(0, "i32"),
                stop=Const(sched.tm, "i32"),
                step=Const(1, "i32"),
                var_dtype="i32",
                unroll=True,
                body=(
                    Store(
                        "_out_acc",
                        t_v,
                        BinaryOp(
                            "+",
                            Load("_out_acc", t_v, dt, memspace="local"),
                            Load("_msg", t_v, dt, memspace="local"),
                            dt,
                        ),
                        memspace="local",
                    ),
                ),
            )
        )

    unroll_hint: int | None = sched.edge_unroll if sched.edge_unroll > 1 else None
    body.append(
        ForLoop(
            var="_e",
            start=Var("_e_start", "i64"),
            stop=Var("_e_end", "i64"),
            step=Const(1, "i64"),
            var_dtype="i64",
            body=tuple(edge_body),
            unroll=unroll_hint,
        )
    )

    # -----------------------------------------------------------------------
    # 6. Zero-Atomic Coalesced Destination Write Epilogue
    # -----------------------------------------------------------------------
    def _final_val_expr(t_const: Expr) -> Expr:
        acc_e = Load("_out_acc", t_const, dt, memspace="local")
        if sm is None:
            return acc_e
        eps_c = Const(sm.eps, dt)
        l_e: Expr = (
            Var("_sm_l", dt)
            if shared_head
            else Load("_sm_l", t_const, dt, memspace="local")
        )
        inv_l = BinaryOp("/", one_f, BinaryOp("+", l_e, eps_c, dt), dt)
        return SelectOp(
            BinaryOp(">", l_e, zero_f, "bool"),
            BinaryOp("*", acc_e, inv_l, dt),
            zero_f,
            dt,
        )

    out_row_off = _i64_mul(dst_v, Const(spec.out_dim, "i64"))
    write_stmts: list[Stmt] = []
    if use_vec_store:
        c0_i64 = _i64_add(
            c_base_v, CastOp(_i32_mul(lane_v, Const(sched.tm, "i32")), "i64")
        )
        vals = tuple(_final_val_expr(Const(t, "i32")) for t in range(sched.tm))
        write_stmts.append(
            IfStmt(
                cond=_i64_lt(c0_i64, Const(spec.out_dim, "i64")),
                then_body=(
                    VectorStore(
                        "out",
                        _i64_add(out_row_off, c0_i64),
                        vals,
                        dt,
                        memspace="global",
                    ),
                ),
            )
        )
    else:
        t_v = Var("_t", "i32")
        c_i64 = _i64_add(c_base_v, CastOp(_tile_j_expr(t_v), "i64"))
        write_stmts.append(
            ForLoop(
                var="_t",
                start=Const(0, "i32"),
                stop=Const(sched.tm, "i32"),
                step=Const(1, "i32"),
                var_dtype="i32",
                unroll=True,
                body=(
                    Let("_wc_out", "i64", c_i64),
                    IfStmt(
                        cond=_i64_lt(Var("_wc_out", "i64"), Const(spec.out_dim, "i64")),
                        then_body=(
                            Store(
                                "out",
                                _i64_add(out_row_off, Var("_wc_out", "i64")),
                                _final_val_expr(t_v),
                                memspace="global",
                            ),
                        ),
                    ),
                ),
            )
        )

    body.append(IfStmt(cond=valid_dst_v, then_body=tuple(write_stmts)))

    grid_x = _i64_div(
        _i64_add(n_nodes_v, Const(sched.warps - 1, "i64")),
        Const(sched.warps, "i64"),
    )
    grid_y = Const(sched.split_out_blocks, "i64")
    # Pin CUDA __launch_bounds__ min_blocks to at least 1024 // threads so ptxas
    # enforces the 64-reg/thread anti-cliff ceiling (65536 / 1024 = 64 regs).
    lb_min_blocks = (
        max(sched.occ, 1024 // threads)
        if resolved_target.backend == "cuda"
        else sched.occ
    )
    kernel = KernelFunc(
        name=spec.name,
        params=tuple(params),
        body=tuple(body),
        shared_buffers=tuple(shared_buffers),
        launch_bounds=(threads, lb_min_blocks),
        workgroup_size=(threads, 1, 1),
        grid_dims=(grid_x, grid_y, Const(1, "i64")),
        doc=spec.doc
        or f"CsrTileLoop (in={spec.in_dim}, out={spec.out_dim}, tm={sched.tm}, warps={sched.warps})",
    )

    max_smem = resolved_target.max_shared_bytes
    if verify:
        verify_kernel(kernel, max_shared_bytes=max_smem)
    if optimize:
        kernel, _ = optimize_kernel(kernel)
        if verify:
            verify_kernel(kernel, max_shared_bytes=max_smem)
    return kernel


def _build_async_panel_copy_stmts(
    *,
    vi_v: Var,
    k_lo: int,
    out_tile: int,
    vecs_per_half: int,
    lg: LinearGateStage,
    c_base_v: Var,
) -> tuple[Stmt, ...]:
    """Build cooperative 16-byte ``AsyncCopy`` index expressions for one K-panel."""
    mult = 2 if lg.gated else 1
    vecs_per_row = vecs_per_half * mult
    dk = BinaryOp("/", vi_v, Const(vecs_per_row, "i32"), "i32")
    rem_v = BinaryOp("%", vi_v, Const(vecs_per_row, "i32"), "i32")
    k_glob = _i32_add(Const(k_lo, "i32"), dk)
    dst_s_idx = _i32_add(
        _i32_mul(k_glob, Const(out_tile * mult, "i32")),
        _i32_mul(rem_v, Const(4, "i32")),
    )
    if lg.gated:
        is_v = BinaryOp(">=", rem_v, Const(vecs_per_half, "i32"), "bool")
        half_v = SelectOp(
            is_v,
            BinaryOp("-", rem_v, Const(vecs_per_half, "i32"), "i32"),
            rem_v,
            "i32",
        )
        col_local = _i64_add(c_base_v, CastOp(_i32_mul(half_v, Const(4, "i32")), "i64"))
        col_g = SelectOp(
            is_v,
            _i64_add(col_local, Const(lg.out_dim, "i64")),
            col_local,
            "i64",
        )
        src_g_idx = _i64_add(
            _i64_mul(CastOp(k_glob, "i64"), Const(2 * lg.out_dim, "i64")),
            col_g,
        )
    else:
        col_g = _i64_add(c_base_v, CastOp(_i32_mul(rem_v, Const(4, "i32")), "i64"))
        src_g_idx = _i64_add(
            _i64_mul(CastOp(k_glob, "i64"), Const(lg.out_dim, "i64")),
            col_g,
        )
    return (
        AsyncCopy(
            dst_shared="s_w",
            dst_index=dst_s_idx,
            src_global=lg.weight_buf,
            src_index=src_g_idx,
            num_bytes=16,
        ),
    )


__all__ = [
    "MAX_CSR_TILE_REGS_PER_THREAD",
    "BlockSparseContractStage",
    "CsrTileLoopSpec",
    "CsrTileResourceEstimate",
    "CsrTileSchedule",
    "LinearGateStage",
    "OnlineSoftmaxStage",
    "build_csr_tile_kernel",
    "enumerate_csr_tile_schedules",
    "estimate_csr_tile_resources",
]
