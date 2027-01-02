"""Parameterized ``low_ir`` schedule space, target cost model, and kernel builders.

Provides a pure-stdlib (zero NumPy) hardware-aware scheduling and structured
AST kernel generation layer on top of :mod:`generative_compiler.low_ir.ir`,
:mod:`generative_compiler.low_ir.verify`, and :mod:`generative_compiler.low_ir.passes`:

- :class:`TargetProfile`: hardware limits and cache metadata for CUDA
  (``sm_80``, ``sm_89``, ``sm_90``, ``sm_120``), CPU (AVX2 / AVX-512), and
  WebGPU (WGSL).
- :class:`GemmSchedule`, :class:`ElementwiseSchedule`,
  :class:`ReductionSchedule`: immutable tile/register-blocking/pipeline knobs.
- :func:`enumerate_gemm_schedules` and :func:`select_best_gemm_schedule`:
  analytical hardware cost model computing SMEM footprint, CTA thread/register
  occupancy, tile utilization, and arithmetic intensity while enforcing target
  hardware limits.
- :func:`build_tiled_gemm_kernel`, :func:`build_dynk_gemm_kernel`, and
  :func:`build_warp_reduction_kernel`: pure ``low_ir`` AST builders (zero raw
  source templates) verified against target shared-memory budgets and optimized
  via :func:`~generative_compiler.low_ir.passes.optimize_kernel`.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass

from generative_compiler.common.cuda_target import (
    cuda_hardware_profile,
    cuda_target_info,
    normalize_cuda_architecture,
)

from .ir import (
    Assign,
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
    UnaryOp,
    Var,
    WarpReduce,
    WarpReduceOp,
    is_float_type,
    scalar_bytes,
)
from .passes import optimize_kernel
from .verify import verify_kernel

TargetBackend = typing.Literal["cuda", "cpu", "wgsl"]


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


# ---------------------------------------------------------------------------
# Hardware Target Profiles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetProfile:
    """Hardware capability profile driving ``low_ir`` schedule selection and verification."""

    name: str
    backend: TargetBackend
    sm_major: int
    sm_minor: int
    max_shared_bytes: int
    max_threads_per_block: int
    warp_size: int
    simd_width: int
    l2_bytes: int

    def __post_init__(self) -> None:
        if self.backend not in ("cuda", "cpu", "wgsl"):
            raise ValueError(f"unsupported target backend: {self.backend!r}")
        if self.max_shared_bytes < 0:
            raise ValueError("max_shared_bytes must be non-negative")
        if self.max_threads_per_block < 1:
            raise ValueError("max_threads_per_block must be positive")
        if self.warp_size < 1:
            raise ValueError("warp_size must be positive")
        if self.simd_width < 1:
            raise ValueError("simd_width must be positive")
        if self.l2_bytes < 0:
            raise ValueError("l2_bytes must be non-negative")

    @classmethod
    def cuda_sm80(cls) -> TargetProfile:
        """NVIDIA Ampere (A100, ``sm_80``) target profile."""
        return cls(
            name="sm_80",
            backend="cuda",
            sm_major=8,
            sm_minor=0,
            max_shared_bytes=49152,
            max_threads_per_block=1024,
            warp_size=32,
            simd_width=32,
            l2_bytes=40 * 1024 * 1024,
        )

    @classmethod
    def cuda_sm89(cls) -> TargetProfile:
        """NVIDIA Ada Lovelace (RTX 4090 / L40S, ``sm_89``) target profile."""
        return cls(
            name="sm_89",
            backend="cuda",
            sm_major=8,
            sm_minor=9,
            max_shared_bytes=49152,
            max_threads_per_block=1024,
            warp_size=32,
            simd_width=32,
            l2_bytes=72 * 1024 * 1024,
        )

    @classmethod
    def cuda_sm90(cls) -> TargetProfile:
        """NVIDIA Hopper (H100, ``sm_90``) target profile."""
        return cls(
            name="sm_90",
            backend="cuda",
            sm_major=9,
            sm_minor=0,
            max_shared_bytes=49152,
            max_threads_per_block=1024,
            warp_size=32,
            simd_width=32,
            l2_bytes=50 * 1024 * 1024,
        )

    @classmethod
    def cuda_sm120(cls) -> TargetProfile:
        """NVIDIA Blackwell GeForce (RTX 5090, ``sm_120``) target profile."""
        return cls(
            name="sm_120",
            backend="cuda",
            sm_major=12,
            sm_minor=0,
            max_shared_bytes=49152,
            max_threads_per_block=1024,
            warp_size=32,
            simd_width=32,
            l2_bytes=96 * 1024 * 1024,
        )

    @classmethod
    def cpu_avx2(cls) -> TargetProfile:
        """x86-64 AVX2 CPU target profile (32 KiB L1d, 256-bit SIMD)."""
        return cls(
            name="cpu_avx2",
            backend="cpu",
            sm_major=0,
            sm_minor=0,
            max_shared_bytes=32768,
            max_threads_per_block=256,
            warp_size=1,
            simd_width=8,
            l2_bytes=256 * 1024,
        )

    @classmethod
    def cpu_avx512(cls) -> TargetProfile:
        """x86-64 AVX-512 CPU target profile (48 KiB L1d, 512-bit SIMD)."""
        return cls(
            name="cpu_avx512",
            backend="cpu",
            sm_major=0,
            sm_minor=0,
            max_shared_bytes=49152,
            max_threads_per_block=256,
            warp_size=1,
            simd_width=16,
            l2_bytes=1024 * 1024,
        )

    @classmethod
    def webgpu_default(cls) -> TargetProfile:
        """Portable WebGPU 1.0 guaranteed-minimum target profile (16 KiB workgroup storage)."""
        return cls(
            name="webgpu_default",
            backend="wgsl",
            sm_major=0,
            sm_minor=0,
            max_shared_bytes=16384,
            max_threads_per_block=256,
            warp_size=32,
            simd_width=4,
            l2_bytes=4 * 1024 * 1024,
        )

    @classmethod
    def from_name(cls, name: str) -> TargetProfile:
        """Resolve a target profile from a canonical name or architecture alias."""
        key = name.strip().lower().replace("-", "_")
        presets: dict[str, typing.Callable[[], TargetProfile]] = {
            "sm_80": cls.cuda_sm80,
            "sm80": cls.cuda_sm80,
            "cuda_sm80": cls.cuda_sm80,
            "cuda_sm_80": cls.cuda_sm80,
            "cuda": cls.cuda_sm80,
            "sm_89": cls.cuda_sm89,
            "sm89": cls.cuda_sm89,
            "cuda_sm89": cls.cuda_sm89,
            "cuda_sm_89": cls.cuda_sm89,
            "sm_90": cls.cuda_sm90,
            "sm90": cls.cuda_sm90,
            "cuda_sm90": cls.cuda_sm90,
            "cuda_sm_90": cls.cuda_sm90,
            "sm_120": cls.cuda_sm120,
            "sm120": cls.cuda_sm120,
            "cuda_sm120": cls.cuda_sm120,
            "cuda_sm_120": cls.cuda_sm120,
            "cpu": cls.cpu_avx2,
            "cpu_avx2": cls.cpu_avx2,
            "avx2": cls.cpu_avx2,
            "cpu_avx512": cls.cpu_avx512,
            "avx512": cls.cpu_avx512,
            "webgpu": cls.webgpu_default,
            "webgpu_default": cls.webgpu_default,
            "wgsl": cls.webgpu_default,
        }
        factory = presets.get(key)
        if factory is not None:
            return factory()
        # Fall back to CUDA architecture parser for other sm_XX / compute_XX strings.
        if key.startswith(("sm_", "compute_", "cuda_sm")):
            arch_str = key.removeprefix("cuda_")
            canon = normalize_cuda_architecture(arch_str)
            info = cuda_target_info(canon)
            hw = cuda_hardware_profile(info)
            return cls(
                name=canon,
                backend="cuda",
                sm_major=info.compute_capability_major,
                sm_minor=info.compute_capability_minor,
                max_shared_bytes=info.shared_memory_per_block,
                max_threads_per_block=info.maximum_threads_per_block,
                warp_size=info.warp_size,
                simd_width=info.warp_size,
                l2_bytes=hw.l2_cache_bytes or (16 * 1024 * 1024),
            )
        raise ValueError(f"unknown low_ir TargetProfile name: {name!r}")


# ---------------------------------------------------------------------------
# Schedule Parameter Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GemmSchedule:
    """Parameterized shared-memory + register-blocked GEMM schedule."""

    bm: int = 32
    bn: int = 32
    bk: int = 16
    tm: int = 4
    tn: int = 4
    vec_width: int = 1
    smem_pad: int = 1
    double_buffer: bool = False
    unroll_k: bool = True
    use_readonly_cache: bool = True
    split_k: int = 1

    def __post_init__(self) -> None:
        if self.bm <= 0 or self.bn <= 0 or self.bk <= 0 or self.tm <= 0 or self.tn <= 0:
            raise ValueError("GEMM tile and register-block dimensions must be positive")
        if self.bm % self.tm != 0 or self.bn % self.tn != 0:
            raise ValueError(
                f"tile ({self.bm}, {self.bn}) must be divisible by register block ({self.tm}, {self.tn})"
            )
        if self.vec_width not in (1, 2, 4):
            raise ValueError(f"vec_width must be 1, 2, or 4, got {self.vec_width}")
        if self.smem_pad < 0:
            raise ValueError("smem_pad must be non-negative")
        if self.split_k < 1:
            raise ValueError("split_k must be >= 1")

    @property
    def threads_m(self) -> int:
        return self.bm // self.tm

    @property
    def threads_n(self) -> int:
        return self.bn // self.tn

    @property
    def num_threads(self) -> int:
        return self.threads_m * self.threads_n

    def shared_bytes(self, dtype: ScalarType) -> int:
        """Compute static CTA shared-memory footprint in bytes for tiled GEMM."""
        stages = 2 if self.double_buffer else 1
        a_elems = self.bm * (self.bk + self.smem_pad)
        b_elems = self.bk * (self.bn + self.smem_pad)
        return stages * (a_elems + b_elems) * scalar_bytes(dtype)

    def to_dict(self) -> dict[str, typing.Any]:
        return {
            "bm": self.bm,
            "bn": self.bn,
            "bk": self.bk,
            "tm": self.tm,
            "tn": self.tn,
            "vec_width": self.vec_width,
            "smem_pad": self.smem_pad,
            "double_buffer": self.double_buffer,
            "unroll_k": self.unroll_k,
            "use_readonly_cache": self.use_readonly_cache,
            "split_k": self.split_k,
        }


@dataclass(frozen=True)
class ElementwiseSchedule:
    """Parameterized schedule for fused pointwise/elementwise kernels."""

    block_size: int = 256
    vec_width: int = 1
    unroll: int = 1
    use_readonly_cache: bool = True

    def __post_init__(self) -> None:
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if self.vec_width not in (1, 2, 4):
            raise ValueError(f"vec_width must be 1, 2, or 4, got {self.vec_width}")
        if self.unroll < 1:
            raise ValueError("unroll must be >= 1")


@dataclass(frozen=True)
class ReductionSchedule:
    """Parameterized schedule for row-wise warp/workgroup reduction kernels."""

    block_size: int = 128
    warp_reduce: bool = True
    unroll: int = 1

    def __post_init__(self) -> None:
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if self.unroll < 1:
            raise ValueError("unroll must be >= 1")


# ---------------------------------------------------------------------------
# Analytical Hardware Cost Model & Schedule Selection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScheduleCandidate:
    """One evaluated GEMM schedule candidate and its analytical hardware metrics."""

    schedule: GemmSchedule
    shared_bytes: int
    num_threads: int
    estimated_registers_per_thread: int
    arithmetic_intensity: float
    tile_utilization: float
    estimated_occupancy: float
    score: float
    feasible: bool
    rejection_reason: str | None = None


@dataclass(frozen=True)
class ScheduleSelection:
    """Result of analytical GEMM schedule selection for a concrete shape and target."""

    target: TargetProfile
    dtype: ScalarType
    m: int
    n: int
    k: int
    best: ScheduleCandidate
    candidates: tuple[ScheduleCandidate, ...]
    rejected: tuple[ScheduleCandidate, ...]

    @property
    def schedule(self) -> GemmSchedule:
        return self.best.schedule

    def to_manifest_dict(self) -> dict[str, typing.Any]:
        """Serialize selection summary for JSON build manifests."""
        return {
            "target": self.target.name,
            "backend": self.target.backend,
            "dtype": self.dtype,
            "shape": [self.m, self.n, self.k],
            "selected": self.best.schedule.to_dict(),
            "shared_bytes": self.best.shared_bytes,
            "num_threads": self.best.num_threads,
            "estimated_registers_per_thread": self.best.estimated_registers_per_thread,
            "arithmetic_intensity": round(self.best.arithmetic_intensity, 4),
            "tile_utilization": round(self.best.tile_utilization, 4),
            "estimated_occupancy": round(self.best.estimated_occupancy, 4),
            "score": round(self.best.score, 4),
            "num_evaluated": len(self.candidates) + len(self.rejected),
            "num_rejected": len(self.rejected),
            "rejected_reasons": [
                {
                    "tile": [
                        r.schedule.bm,
                        r.schedule.bn,
                        r.schedule.bk,
                        r.schedule.tm,
                        r.schedule.tn,
                    ],
                    "double_buffer": r.schedule.double_buffer,
                    "reason": r.rejection_reason,
                }
                for r in self.rejected
            ],
        }


# Candidate tile grid covering tiny, rectangular, medium, large, and aggressive
# double-buffered configurations so hardware limits actively prune infeasible
# schedules per target/dtype.
_GEMM_TILE_SPACE: tuple[tuple[int, int, int, int, int, bool], ...] = (
    # (bm, bn, bk, tm, tn, double_buffer)
    (16, 16, 8, 2, 2, False),
    (16, 16, 16, 2, 2, False),
    (16, 32, 16, 2, 4, False),
    (32, 16, 16, 4, 2, False),
    (16, 64, 16, 2, 4, False),
    (64, 16, 16, 4, 2, False),
    (32, 32, 16, 4, 4, False),
    (32, 32, 16, 2, 2, False),
    (32, 32, 16, 4, 4, True),
    (32, 64, 16, 4, 4, False),
    (64, 32, 16, 4, 4, False),
    (32, 64, 16, 4, 4, True),
    (64, 32, 16, 4, 4, True),
    (64, 64, 16, 4, 4, False),
    (64, 64, 16, 4, 4, True),
    (64, 64, 32, 4, 4, False),
    (64, 64, 32, 4, 4, True),
    (64, 128, 16, 4, 8, False),
    (128, 64, 16, 8, 4, False),
    (64, 128, 32, 4, 8, True),
    (128, 128, 16, 8, 8, False),
    (128, 128, 32, 8, 8, True),
    (64, 64, 16, 2, 2, False),  # 1024 threads -> exceeds CPU/WebGPU block limit
)


def _cuda_sm_limits(target: TargetProfile) -> tuple[int, int, int]:
    """Return ``(max_threads_per_sm, smem_per_sm, max_blocks_per_sm)`` for a CUDA profile."""
    if (target.sm_major, target.sm_minor) == (9, 0):
        return (2048, 232448, 32)
    if (target.sm_major, target.sm_minor) == (8, 0):
        return (2048, 163840, 32)
    if target.sm_major >= 12 or (target.sm_major, target.sm_minor) == (8, 9):
        return (1536, 101376, 24)
    return (1536, max(target.max_shared_bytes, 65536), 16)


def _evaluate_gemm_candidate(
    sched: GemmSchedule,
    *,
    m: int,
    n: int,
    k: int,
    dtype: ScalarType,
    target: TargetProfile,
) -> ScheduleCandidate:
    """Analytically evaluate one GEMM schedule candidate against ``target``."""
    elem_bytes = scalar_bytes(dtype)
    smem_bytes = sched.shared_bytes(dtype)
    num_threads = sched.num_threads

    # Estimate per-thread register usage: accumulators + A/B fragments + loop/index state.
    elem_regs = 2 if elem_bytes >= 8 else 1
    est_regs = (sched.tm * sched.tn + sched.tm + sched.tn) * elem_regs + 18

    # Arithmetic intensity (FLOPs per byte loaded from global memory per tile).
    flops_tile = 2.0 * sched.bm * sched.bn * sched.bk
    bytes_tile = float((sched.bm * sched.bk + sched.bk * sched.bn) * elem_bytes)
    ai = flops_tile / max(1.0, bytes_tile)

    tiles_m = _ceil_div(max(1, m), sched.bm)
    tiles_n = _ceil_div(max(1, n), sched.bn)
    tiles_k = _ceil_div(max(1, k), sched.bk)
    tile_util = (max(1, m) * max(1, n)) / float(tiles_m * sched.bm * tiles_n * sched.bn)
    k_util = max(1, k) / float(tiles_k * sched.bk)

    # Hard hardware resource feasibility checks.
    rejection: str | None = None
    if smem_bytes > target.max_shared_bytes:
        rejection = (
            f"shared memory {smem_bytes} B exceeds target budget "
            f"{target.max_shared_bytes} B"
        )
    elif num_threads > target.max_threads_per_block:
        rejection = (
            f"threads per block {num_threads} exceeds target limit "
            f"{target.max_threads_per_block}"
        )
    elif target.backend == "cuda" and (
        num_threads < target.warp_size or num_threads % target.warp_size != 0
    ):
        rejection = (
            f"threads per block {num_threads} is not a positive multiple of "
            f"warp_size {target.warp_size}"
        )
    elif target.backend == "cuda" and est_regs > 255:
        rejection = f"estimated registers/thread ({est_regs}) exceeds CUDA limit 255"

    if rejection is not None:
        return ScheduleCandidate(
            schedule=sched,
            shared_bytes=smem_bytes,
            num_threads=num_threads,
            estimated_registers_per_thread=est_regs,
            arithmetic_intensity=ai,
            tile_utilization=tile_util,
            estimated_occupancy=0.0,
            score=-1.0,
            feasible=False,
            rejection_reason=rejection,
        )

    # Estimate occupancy / execution efficiency.
    if target.backend == "cuda":
        max_t_sm, smem_sm, max_blk_sm = _cuda_sm_limits(target)
        blk_by_t = max_t_sm // num_threads
        blk_by_smem = smem_sm // max(1, smem_bytes)
        blk_by_reg = 65536 // max(1, num_threads * est_regs)
        active_blks = max(1, min(max_blk_sm, blk_by_t, blk_by_smem, blk_by_reg))
        occupancy = min(1.0, (active_blks * num_threads) / float(max_t_sm))
    elif target.backend == "cpu":
        # Favor tiles aligned to SIMD width with L1-friendly working set.
        simd_align = 1.0 if (sched.bn % target.simd_width == 0) else 0.72
        l1_ratio = smem_bytes / float(max(1, target.max_shared_bytes))
        l1_fit = 1.0 if l1_ratio <= 0.75 else max(0.55, 1.0 - (l1_ratio - 0.75))
        occupancy = min(1.0, simd_align * l1_fit)
    else:
        # WebGPU workgroup thread utilization within 16 KiB / 256-thread limits.
        occupancy = min(1.0, num_threads / float(target.max_threads_per_block))

    # CTA parallelism wave efficiency (penalizes under-populating SMs on small shapes).
    ref_ctas = 16.0 if target.backend == "cuda" else 4.0
    wave_eff = 0.55 + 0.45 * min(1.0, (tiles_m * tiles_n) / ref_ctas)

    # Architecture-aware pipeline & L2 cache bonuses.
    db_bonus = 1.0
    if sched.double_buffer and k >= 2 * sched.bk:
        if target.backend == "cuda":
            # Hopper / Blackwell / Ampere benefit strongly from software pipelining.
            db_bonus = 1.10 if target.sm_major >= 9 else 1.06
        else:
            # Double buffering has no async overlap benefit on scalar CPU / core WGSL.
            db_bonus = 0.90

    total_footprint = (m * k + k * n + m * n) * elem_bytes
    l2_bonus = 1.05 if total_footprint <= target.l2_bytes else 1.0

    # Mild penalty on very large register tiles when occupancy drops.
    reg_pressure = 1.0 if est_regs <= 96 else max(0.70, 96.0 / float(est_regs))

    score = (
        ai
        * (tile_util**1.35)
        * (0.65 + 0.35 * k_util)
        * (0.35 + 0.65 * occupancy)
        * wave_eff
        * db_bonus
        * l2_bonus
        * reg_pressure
    )

    return ScheduleCandidate(
        schedule=sched,
        shared_bytes=smem_bytes,
        num_threads=num_threads,
        estimated_registers_per_thread=est_regs,
        arithmetic_intensity=ai,
        tile_utilization=tile_util,
        estimated_occupancy=occupancy,
        score=score,
        feasible=True,
        rejection_reason=None,
    )


def enumerate_gemm_schedules(
    m: int,
    n: int,
    k: int,
    dtype: ScalarType,
    target: TargetProfile,
) -> list[ScheduleCandidate]:
    """Enumerate and analytically score candidate GEMM schedules for ``(m, n, k, dtype, target)``."""
    if m < 0 or n < 0 or k < 0:
        raise ValueError(f"GEMM dimensions must be non-negative, got ({m}, {n}, {k})")
    eval_m = max(1, m)
    eval_n = max(1, n)
    eval_k = max(1, k)
    use_ro = target.backend == "cuda"
    smem_pad = 1 if target.backend in ("cuda", "wgsl") else 0

    candidates: list[ScheduleCandidate] = []
    for bm, bn, bk, tm, tn, db in _GEMM_TILE_SPACE:
        sched = GemmSchedule(
            bm=bm,
            bn=bn,
            bk=bk,
            tm=tm,
            tn=tn,
            vec_width=1,
            smem_pad=smem_pad,
            double_buffer=db,
            unroll_k=True,
            use_readonly_cache=use_ro,
            split_k=1,
        )
        candidates.append(
            _evaluate_gemm_candidate(
                sched, m=eval_m, n=eval_n, k=eval_k, dtype=dtype, target=target
            )
        )
    # Deterministic sort: feasible first (descending score), then rejected.
    candidates.sort(
        key=lambda c: (
            0 if c.feasible else 1,
            -c.score,
            c.shared_bytes,
            c.num_threads,
            c.schedule.bm,
            c.schedule.bn,
            c.schedule.bk,
            c.schedule.tm,
            c.schedule.tn,
            1 if c.schedule.double_buffer else 0,
        )
    )
    return candidates


def select_best_gemm_schedule(
    m: int,
    n: int,
    k: int,
    dtype: ScalarType,
    target: TargetProfile,
) -> ScheduleSelection:
    """Select the highest-scoring feasible :class:`GemmSchedule` for ``target``."""
    evaluated = enumerate_gemm_schedules(m, n, k, dtype, target)
    feasible = tuple(c for c in evaluated if c.feasible)
    rejected = tuple(c for c in evaluated if not c.feasible)
    if not feasible:
        reasons = "; ".join(
            f"{c.schedule.bm}x{c.schedule.bn}x{c.schedule.bk}: {c.rejection_reason}"
            for c in rejected[:4]
        )
        raise ValueError(
            f"no feasible GemmSchedule for shape=({m},{n},{k}) dtype={dtype!r} "
            f"target={target.name!r}: {reasons}"
        )
    return ScheduleSelection(
        target=target,
        dtype=dtype,
        m=m,
        n=n,
        k=k,
        best=feasible[0],
        candidates=feasible,
        rejected=rejected,
    )


# ---------------------------------------------------------------------------
# Pure low_ir AST Kernel Builders
# ---------------------------------------------------------------------------


def _apply_activation(expr: Expr, activation: str | None, dtype: ScalarType) -> Expr:
    """Apply an optional fused epilogue activation strictly in ``low_ir`` AST."""
    if activation is None or activation == "none":
        return expr
    act = activation.strip().lower()
    if act == "relu":
        return MathCall("max", (expr, Const(0.0, dtype)), dtype)
    if act == "tanh":
        return MathCall("tanh", (expr,), dtype)
    if act == "sigmoid":
        denom = BinaryOp(
            "+",
            Const(1.0, dtype),
            MathCall("exp", (UnaryOp("neg", expr, dtype),), dtype),
            dtype,
        )
        return BinaryOp("/", Const(1.0, dtype), denom, dtype)
    if act in ("silu", "swish"):
        denom = BinaryOp(
            "+",
            Const(1.0, dtype),
            MathCall("exp", (UnaryOp("neg", expr, dtype),), dtype),
            dtype,
        )
        return BinaryOp("/", expr, denom, dtype)
    if act == "gelu":
        # Portable tanh-GELU approximation supported identically across CUDA/CPU/WGSL.
        c_sqrt_2_over_pi = Const(math.sqrt(2.0 / math.pi), dtype)
        c_cubic = Const(0.044715, dtype)
        x3 = BinaryOp("*", BinaryOp("*", expr, expr, dtype), expr, dtype)
        inner = BinaryOp(
            "*",
            c_sqrt_2_over_pi,
            BinaryOp("+", expr, BinaryOp("*", c_cubic, x3, dtype), dtype),
            dtype,
        )
        return BinaryOp(
            "*",
            BinaryOp("*", Const(0.5, dtype), expr, dtype),
            BinaryOp("+", Const(1.0, dtype), MathCall("tanh", (inner,), dtype), dtype),
            dtype,
        )
    raise ValueError(
        f"unsupported GEMM epilogue activation {activation!r}; "
        "expected None, 'relu', 'tanh', 'sigmoid', 'silu', or 'gelu'"
    )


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


def _bool_and(a: Expr, b: Expr) -> Expr:
    return BinaryOp("&&", a, b, "bool")


def _emit_coop_load_ab_stmts(
    *,
    dtype: ScalarType,
    k0_expr: Expr,
    m_expr: Expr,
    n_val: int,
    k_val: int,
    sa_base: Expr,
    sb_base: Expr,
    schedule: GemmSchedule,
    trans_b: bool,
    tag: str,
) -> tuple[Stmt, ...]:
    """Build cooperative CTA global->shared tile loads for ``A`` and ``B``."""
    bm, bn, bk = schedule.bm, schedule.bn, schedule.bk
    sa_stride = bk + schedule.smem_pad
    sb_stride = bn + schedule.smem_pad
    num_threads = schedule.num_threads
    zero = Const(0.0 if is_float_type(dtype) else 0, dtype)

    tid = Var("_tid_flat", "i64")
    block_m = Var("_block_m", "i64")
    block_n = Var("_block_n", "i64")

    # Cooperative load of A[block_m .. block_m+bm, k0 .. k0+bk] into sA.
    ld_a_var = f"_lda_{tag}"
    ld_a = Var(ld_a_var, "i64")
    a_r = f"_ar_{tag}"
    a_c = f"_ac_{tag}"
    ga_r = f"_gar_{tag}"
    ga_c = f"_gac_{tag}"
    sa_dst = _i64_add(
        sa_base,
        _i64_add(_i64_mul(Var(a_r, "i64"), Const(sa_stride, "i64")), Var(a_c, "i64")),
    )
    a_gidx = _i64_add(_i64_mul(Var(ga_r, "i64"), Const(k_val, "i64")), Var(ga_c, "i64"))
    load_a_loop = ForLoop(
        var=ld_a_var,
        start=tid,
        stop=Const(bm * bk, "i64"),
        step=Const(num_threads, "i64"),
        body=(
            Let(a_r, "i64", _i64_div(ld_a, Const(bk, "i64"))),
            Let(a_c, "i64", _i64_mod(ld_a, Const(bk, "i64"))),
            Let(ga_r, "i64", _i64_add(block_m, Var(a_r, "i64"))),
            Let(ga_c, "i64", _i64_add(k0_expr, Var(a_c, "i64"))),
            IfStmt(
                cond=_bool_and(
                    _i64_lt(Var(ga_r, "i64"), m_expr),
                    _i64_lt(Var(ga_c, "i64"), Const(k_val, "i64")),
                ),
                then_body=(
                    Store(
                        "sA",
                        sa_dst,
                        Load(
                            "A",
                            a_gidx,
                            dtype,
                            readonly_cache=schedule.use_readonly_cache,
                        ),
                        memspace="shared",
                    ),
                ),
                else_body=(Store("sA", sa_dst, zero, memspace="shared"),),
                uniform=False,
            ),
        ),
    )

    # Cooperative load of B[k0 .. k0+bk, block_n .. block_n+bn] (or B^T) into sB.
    ld_b_var = f"_ldb_{tag}"
    ld_b = Var(ld_b_var, "i64")
    b_r = f"_br_{tag}"
    b_c = f"_bc_{tag}"
    gb_k = f"_gbk_{tag}"
    gb_n = f"_gbn_{tag}"
    sb_dst = _i64_add(
        sb_base,
        _i64_add(_i64_mul(Var(b_r, "i64"), Const(sb_stride, "i64")), Var(b_c, "i64")),
    )
    if trans_b:
        b_gidx = _i64_add(
            _i64_mul(Var(gb_n, "i64"), Const(k_val, "i64")), Var(gb_k, "i64")
        )
    else:
        b_gidx = _i64_add(
            _i64_mul(Var(gb_k, "i64"), Const(n_val, "i64")), Var(gb_n, "i64")
        )
    load_b_loop = ForLoop(
        var=ld_b_var,
        start=tid,
        stop=Const(bk * bn, "i64"),
        step=Const(num_threads, "i64"),
        body=(
            Let(b_r, "i64", _i64_div(ld_b, Const(bn, "i64"))),
            Let(b_c, "i64", _i64_mod(ld_b, Const(bn, "i64"))),
            Let(gb_k, "i64", _i64_add(k0_expr, Var(b_r, "i64"))),
            Let(gb_n, "i64", _i64_add(block_n, Var(b_c, "i64"))),
            IfStmt(
                cond=_bool_and(
                    _i64_lt(Var(gb_k, "i64"), Const(k_val, "i64")),
                    _i64_lt(Var(gb_n, "i64"), Const(n_val, "i64")),
                ),
                then_body=(
                    Store(
                        "sB",
                        sb_dst,
                        Load(
                            "B",
                            b_gidx,
                            dtype,
                            readonly_cache=schedule.use_readonly_cache,
                        ),
                        memspace="shared",
                    ),
                ),
                else_body=(Store("sB", sb_dst, zero, memspace="shared"),),
                uniform=False,
            ),
        ),
    )
    return (load_a_loop, load_b_loop)


def _emit_register_fma_loop(
    *,
    dtype: ScalarType,
    sa_base: Expr,
    sb_base: Expr,
    sa_stride: int,
    sb_stride: int,
    schedule: GemmSchedule,
    a_transposed_in_smem: bool = False,
) -> ForLoop:
    """Build the inner ``kk = 0..bk`` register-blocked ``(tm x tn)`` FMA loop."""
    tm, tn, bk = schedule.tm, schedule.tn, schedule.bk
    ty = Var("_ty_i64", "i64")
    tx = Var("_tx_i64", "i64")
    kk = Var("_kk", "i64")

    inner: list[Stmt] = []
    for r in range(tm):
        row_in_tile = _i64_add(_i64_mul(ty, Const(tm, "i64")), Const(r, "i64"))
        if a_transposed_in_smem:
            # sA layout is (bk, bm + pad) for dynamic-K TN GEMM.
            idx = _i64_add(
                sa_base, _i64_add(_i64_mul(kk, Const(sa_stride, "i64")), row_in_tile)
            )
        else:
            # sA layout is (bm, bk + pad) for standard tiled GEMM.
            idx = _i64_add(
                sa_base, _i64_add(_i64_mul(row_in_tile, Const(sa_stride, "i64")), kk)
            )
        inner.append(Let(f"_ra_{r}", dtype, Load("sA", idx, dtype, memspace="shared")))

    for c in range(tn):
        col_in_tile = _i64_add(_i64_mul(tx, Const(tn, "i64")), Const(c, "i64"))
        idx = _i64_add(
            sb_base, _i64_add(_i64_mul(kk, Const(sb_stride, "i64")), col_in_tile)
        )
        inner.append(Let(f"_rb_{c}", dtype, Load("sB", idx, dtype, memspace="shared")))

    for r in range(tm):
        ra = Var(f"_ra_{r}", dtype)
        for c in range(tn):
            rb = Var(f"_rb_{c}", dtype)
            acc = f"_acc_{r}_{c}"
            # Written as a * b + acc so simplify_kernel contracts it to FmaOp.
            inner.append(
                Assign(
                    acc,
                    BinaryOp(
                        "+",
                        BinaryOp("*", ra, rb, dtype),
                        Var(acc, dtype),
                        dtype,
                    ),
                    "=",
                )
            )

    return ForLoop(
        var="_kk",
        start=Const(0, "i64"),
        stop=Const(bk, "i64"),
        step=Const(1, "i64"),
        body=tuple(inner),
        unroll=True if schedule.unroll_k else None,
    )


def build_tiled_gemm_kernel(
    name: str,
    dtype: ScalarType,
    *,
    m_sym: str = "M",
    n_val: int,
    k_val: int,
    schedule: GemmSchedule,
    trans_b: bool = False,
    bias: bool = False,
    activation: str | None = None,
    target: TargetProfile | None = None,
    verify: bool = True,
    optimize: bool = True,
) -> KernelFunc:
    """Build a genuine shared-memory, register-blocked tiled GEMM ``KernelFunc``.

    Computes ``C[m, n] = act(sum_{k=0}^{K-1} A[m, k] * B_eff[k, n] + bias[n])``
    for arbitrary dynamic ``M`` and arbitrary (including non-multiple) static
    ``N`` and ``K``. Constructed purely from ``low_ir`` AST nodes with bank-conflict
    padding (``smem_pad``), optional software-pipelined double buffering, uniform
    ``Barrier("block_sync")`` synchronization, and fused epilogue.
    """
    if n_val <= 0 or k_val <= 0:
        raise ValueError(f"n_val and k_val must be positive, got ({n_val}, {k_val})")
    bm, bn, bk = schedule.bm, schedule.bn, schedule.bk
    tm, tn = schedule.tm, schedule.tn
    sa_stride = bk + schedule.smem_pad
    sb_stride = bn + schedule.smem_pad
    sa_tile = bm * sa_stride
    sb_tile = bk * sb_stride
    stages = 2 if schedule.double_buffer else 1
    num_threads = schedule.num_threads
    threads_n = schedule.threads_n
    threads_m = schedule.threads_m

    zero = Const(0.0 if is_float_type(dtype) else 0, dtype)
    m_var = Var(m_sym, "i64")

    params: list[KernelParam] = [
        BufferParam("C", dtype, readonly=False),
        BufferParam("A", dtype, readonly=True),
        BufferParam("B", dtype, readonly=True),
    ]
    if bias:
        params.append(BufferParam("bias", dtype, readonly=True))
    params.append(ScalarParam(m_sym, "i64"))

    shared_buffers = (
        SharedBuffer("sA", dtype, stages * sa_tile, align=16),
        SharedBuffer("sB", dtype, stages * sb_tile, align=16),
    )

    body: list[Stmt] = [
        Comment(
            f"Tiled GEMM: M={m_sym} N={n_val} K={k_val} "
            f"tile=({bm},{bn},{bk}) reg=({tm},{tn}) pad={schedule.smem_pad} "
            f"double_buf={schedule.double_buffer}"
        ),
        Let("_tx_i64", "i64", CastOp(IntrinsicIdx("thread_id", 0, "i32"), "i64")),
        Let("_ty_i64", "i64", CastOp(IntrinsicIdx("thread_id", 1, "i32"), "i64")),
        Let(
            "_tid_flat",
            "i64",
            _i64_add(
                _i64_mul(Var("_ty_i64", "i64"), Const(threads_n, "i64")),
                Var("_tx_i64", "i64"),
            ),
        ),
        Let(
            "_block_m",
            "i64",
            _i64_mul(
                CastOp(IntrinsicIdx("block_id", 1, "i32"), "i64"), Const(bm, "i64")
            ),
        ),
        Let(
            "_block_n",
            "i64",
            _i64_mul(
                CastOp(IntrinsicIdx("block_id", 0, "i32"), "i64"), Const(bn, "i64")
            ),
        ),
    ]

    for r in range(tm):
        for c in range(tn):
            body.append(DeclVar(f"_acc_{r}_{c}", dtype, zero))

    if schedule.double_buffer:
        num_k_tiles = _ceil_div(k_val, bk)
        # Prologue: load tile 0 into stage 0 and synchronize.
        body.extend(
            _emit_coop_load_ab_stmts(
                dtype=dtype,
                k0_expr=Const(0, "i64"),
                m_expr=m_var,
                n_val=n_val,
                k_val=k_val,
                sa_base=Const(0, "i64"),
                sb_base=Const(0, "i64"),
                schedule=schedule,
                trans_b=trans_b,
                tag="pro",
            )
        )
        body.append(Barrier("block_sync"))

        # Pipelined main loop: overlap tile (kt+1) load into nxt_stage with
        # FMA compute from cur_stage using only 1 block_sync per K-tile.
        kt = Var("_kt", "i64")
        cur_stage = _i64_mod(kt, Const(2, "i64"))
        nxt_stage = BinaryOp("-", Const(1, "i64"), Var("_cur_st", "i64"), "i64")
        prefetch_body = (
            Let(
                "_nxt_k0",
                "i64",
                _i64_mul(_i64_add(kt, Const(1, "i64")), Const(bk, "i64")),
            ),
            Let(
                "_nxt_sa",
                "i64",
                _i64_mul(Var("_nxt_st", "i64"), Const(sa_tile, "i64")),
            ),
            Let(
                "_nxt_sb",
                "i64",
                _i64_mul(Var("_nxt_st", "i64"), Const(sb_tile, "i64")),
            ),
            *_emit_coop_load_ab_stmts(
                dtype=dtype,
                k0_expr=Var("_nxt_k0", "i64"),
                m_expr=m_var,
                n_val=n_val,
                k_val=k_val,
                sa_base=Var("_nxt_sa", "i64"),
                sb_base=Var("_nxt_sb", "i64"),
                schedule=schedule,
                trans_b=trans_b,
                tag="pf",
            ),
        )
        fma_loop = _emit_register_fma_loop(
            dtype=dtype,
            sa_base=Var("_cur_sa", "i64"),
            sb_base=Var("_cur_sb", "i64"),
            sa_stride=sa_stride,
            sb_stride=sb_stride,
            schedule=schedule,
        )
        body.append(
            ForLoop(
                var="_kt",
                start=Const(0, "i64"),
                stop=Const(num_k_tiles, "i64"),
                step=Const(1, "i64"),
                body=(
                    Let("_cur_st", "i64", cur_stage),
                    Let("_nxt_st", "i64", nxt_stage),
                    Let(
                        "_cur_sa",
                        "i64",
                        _i64_mul(Var("_cur_st", "i64"), Const(sa_tile, "i64")),
                    ),
                    Let(
                        "_cur_sb",
                        "i64",
                        _i64_mul(Var("_cur_st", "i64"), Const(sb_tile, "i64")),
                    ),
                    IfStmt(
                        cond=_i64_lt(
                            _i64_add(kt, Const(1, "i64")), Const(num_k_tiles, "i64")
                        ),
                        then_body=prefetch_body,
                        uniform=True,
                    ),
                    fma_loop,
                    Barrier("block_sync"),
                ),
            )
        )
    else:
        k0 = Var("_k0", "i64")
        load_stmts = _emit_coop_load_ab_stmts(
            dtype=dtype,
            k0_expr=k0,
            m_expr=m_var,
            n_val=n_val,
            k_val=k_val,
            sa_base=Const(0, "i64"),
            sb_base=Const(0, "i64"),
            schedule=schedule,
            trans_b=trans_b,
            tag="k",
        )
        fma_loop = _emit_register_fma_loop(
            dtype=dtype,
            sa_base=Const(0, "i64"),
            sb_base=Const(0, "i64"),
            sa_stride=sa_stride,
            sb_stride=sb_stride,
            schedule=schedule,
        )
        body.append(
            ForLoop(
                var="_k0",
                start=Const(0, "i64"),
                stop=Const(k_val, "i64"),
                step=Const(bk, "i64"),
                body=(
                    *load_stmts,
                    Barrier("block_sync"),
                    fma_loop,
                    Barrier("block_sync"),
                ),
            )
        )

    # Epilogue: bounds-checked writeback with optional fused bias + activation.
    block_m = Var("_block_m", "i64")
    block_n = Var("_block_n", "i64")
    ty = Var("_ty_i64", "i64")
    tx = Var("_tx_i64", "i64")
    for r in range(tm):
        gm_name = f"_gm_{r}"
        body.append(
            Let(
                gm_name,
                "i64",
                _i64_add(
                    block_m, _i64_add(_i64_mul(ty, Const(tm, "i64")), Const(r, "i64"))
                ),
            )
        )
    for c in range(tn):
        gn_name = f"_gn_{c}"
        body.append(
            Let(
                gn_name,
                "i64",
                _i64_add(
                    block_n, _i64_add(_i64_mul(tx, Const(tn, "i64")), Const(c, "i64"))
                ),
            )
        )
    for r in range(tm):
        gm = Var(f"_gm_{r}", "i64")
        for c in range(tn):
            gn = Var(f"_gn_{c}", "i64")
            ep_stmts: list[Stmt] = []
            val_e: Expr = Var(f"_acc_{r}_{c}", dtype)
            if bias:
                val_e = BinaryOp(
                    "+",
                    val_e,
                    Load(
                        "bias",
                        gn,
                        dtype,
                        readonly_cache=schedule.use_readonly_cache,
                    ),
                    dtype,
                )
            if activation is not None and activation != "none":
                tmp_nm = f"_ep_{r}_{c}"
                ep_stmts.append(Let(tmp_nm, dtype, val_e))
                val_e = _apply_activation(Var(tmp_nm, dtype), activation, dtype)
            c_idx = _i64_add(_i64_mul(gm, Const(n_val, "i64")), gn)
            ep_stmts.append(Store("C", c_idx, val_e))
            body.append(
                IfStmt(
                    cond=_bool_and(
                        _i64_lt(gm, m_var), _i64_lt(gn, Const(n_val, "i64"))
                    ),
                    then_body=tuple(ep_stmts),
                    uniform=False,
                )
            )

    grid_x: Expr = Const(_ceil_div(n_val, bn), "i64")
    grid_y: Expr = _i64_div(_i64_add(m_var, Const(bm - 1, "i64")), Const(bm, "i64"))
    grid_z: Expr = Const(1, "i64")

    min_blocks = 2 if num_threads <= 512 else 1
    kernel = KernelFunc(
        name=name,
        params=tuple(params),
        body=tuple(body),
        shared_buffers=shared_buffers,
        launch_bounds=(num_threads, min_blocks),
        workgroup_size=(threads_n, threads_m, 1),
        grid_dims=(grid_x, grid_y, grid_z),
        doc=f"Shared-memory tiled GEMM ({bm}x{bn}x{bk}, reg {tm}x{tn})",
    )
    max_smem = target.max_shared_bytes if target is not None else None
    if verify:
        verify_kernel(kernel, max_shared_bytes=max_smem)
    if optimize:
        kernel, _ = optimize_kernel(kernel)
        if verify:
            verify_kernel(kernel, max_shared_bytes=max_smem)
    return kernel


def _emit_coop_load_dynk_stmts(
    *,
    dtype: ScalarType,
    k0_expr: Expr,
    m_val: int,
    n_val: int,
    k_expr: Expr,
    sa_base: Expr,
    sb_base: Expr,
    schedule: GemmSchedule,
    tag: str,
) -> tuple[Stmt, ...]:
    """Build coalesced CTA global->shared loads for dynamic-K TN GEMM (``A[K, M]``, ``B[K, N]``)."""
    bm, bn, bk = schedule.bm, schedule.bn, schedule.bk
    sa_stride = bm + schedule.smem_pad
    sb_stride = bn + schedule.smem_pad
    num_threads = schedule.num_threads
    zero = Const(0.0 if is_float_type(dtype) else 0, dtype)

    tid = Var("_tid_flat", "i64")
    block_m = Var("_block_m", "i64")
    block_n = Var("_block_n", "i64")

    # A has shape (K, M) row-major -> load sA[lk, lm] = A[(k0 + lk) * M + (block_m + lm)].
    ld_a_var = f"_lda_{tag}"
    ld_a = Var(ld_a_var, "i64")
    a_k = f"_ak_{tag}"
    a_m = f"_am_{tag}"
    ga_k = f"_gak_{tag}"
    ga_m = f"_gam_{tag}"
    sa_dst = _i64_add(
        sa_base,
        _i64_add(_i64_mul(Var(a_k, "i64"), Const(sa_stride, "i64")), Var(a_m, "i64")),
    )
    a_gidx = _i64_add(_i64_mul(Var(ga_k, "i64"), Const(m_val, "i64")), Var(ga_m, "i64"))
    load_a = ForLoop(
        var=ld_a_var,
        start=tid,
        stop=Const(bk * bm, "i64"),
        step=Const(num_threads, "i64"),
        body=(
            Let(a_k, "i64", _i64_div(ld_a, Const(bm, "i64"))),
            Let(a_m, "i64", _i64_mod(ld_a, Const(bm, "i64"))),
            Let(ga_k, "i64", _i64_add(k0_expr, Var(a_k, "i64"))),
            Let(ga_m, "i64", _i64_add(block_m, Var(a_m, "i64"))),
            IfStmt(
                cond=_bool_and(
                    _i64_lt(Var(ga_k, "i64"), k_expr),
                    _i64_lt(Var(ga_m, "i64"), Const(m_val, "i64")),
                ),
                then_body=(
                    Store(
                        "sA",
                        sa_dst,
                        Load(
                            "A",
                            a_gidx,
                            dtype,
                            readonly_cache=schedule.use_readonly_cache,
                        ),
                        memspace="shared",
                    ),
                ),
                else_body=(Store("sA", sa_dst, zero, memspace="shared"),),
                uniform=False,
            ),
        ),
    )

    # B has shape (K, N) row-major -> load sB[lk, ln] = B[(k0 + lk) * N + (block_n + ln)].
    ld_b_var = f"_ldb_{tag}"
    ld_b = Var(ld_b_var, "i64")
    b_k = f"_bk_{tag}"
    b_n = f"_bn_{tag}"
    gb_k = f"_gbk_{tag}"
    gb_n = f"_gbn_{tag}"
    sb_dst = _i64_add(
        sb_base,
        _i64_add(_i64_mul(Var(b_k, "i64"), Const(sb_stride, "i64")), Var(b_n, "i64")),
    )
    b_gidx = _i64_add(_i64_mul(Var(gb_k, "i64"), Const(n_val, "i64")), Var(gb_n, "i64"))
    load_b = ForLoop(
        var=ld_b_var,
        start=tid,
        stop=Const(bk * bn, "i64"),
        step=Const(num_threads, "i64"),
        body=(
            Let(b_k, "i64", _i64_div(ld_b, Const(bn, "i64"))),
            Let(b_n, "i64", _i64_mod(ld_b, Const(bn, "i64"))),
            Let(gb_k, "i64", _i64_add(k0_expr, Var(b_k, "i64"))),
            Let(gb_n, "i64", _i64_add(block_n, Var(b_n, "i64"))),
            IfStmt(
                cond=_bool_and(
                    _i64_lt(Var(gb_k, "i64"), k_expr),
                    _i64_lt(Var(gb_n, "i64"), Const(n_val, "i64")),
                ),
                then_body=(
                    Store(
                        "sB",
                        sb_dst,
                        Load(
                            "B",
                            b_gidx,
                            dtype,
                            readonly_cache=schedule.use_readonly_cache,
                        ),
                        memspace="shared",
                    ),
                ),
                else_body=(Store("sB", sb_dst, zero, memspace="shared"),),
                uniform=False,
            ),
        ),
    )
    return (load_a, load_b)


def build_dynk_gemm_kernel(
    name: str,
    dtype: ScalarType,
    *,
    m_val: int,
    n_val: int,
    k_sym: str = "K",
    schedule: GemmSchedule,
    target: TargetProfile | None = None,
    verify: bool = True,
    optimize: bool = True,
) -> KernelFunc:
    """Build a parameterized dynamic-K TN GEMM ``KernelFunc`` strictly in ``low_ir`` AST.

    Computes ``C[m, n] = sum_{k=0}^{K-1} A[k, m] * B[k, n]`` with static
    ``M = m_val``, ``N = n_val``, and runtime-dynamic reduction dimension ``K``.
    Both ``A[k, m]`` and ``B[k, n]`` are loaded with stride-1 coalesced access
    into padded shared-memory tiles ``sA[bk, bm + pad]`` and ``sB[bk, bn + pad]``.
    """
    if m_val <= 0 or n_val <= 0:
        raise ValueError(f"m_val and n_val must be positive, got ({m_val}, {n_val})")
    bm, bn, bk = schedule.bm, schedule.bn, schedule.bk
    tm, tn = schedule.tm, schedule.tn
    sa_stride = bm + schedule.smem_pad
    sb_stride = bn + schedule.smem_pad
    sa_tile = bk * sa_stride
    sb_tile = bk * sb_stride
    stages = 2 if schedule.double_buffer else 1
    num_threads = schedule.num_threads
    threads_n = schedule.threads_n
    threads_m = schedule.threads_m

    zero = Const(0.0 if is_float_type(dtype) else 0, dtype)
    k_var = Var(k_sym, "i64")

    params: tuple[KernelParam, ...] = (
        BufferParam("C", dtype, readonly=False),
        BufferParam("A", dtype, readonly=True),
        BufferParam("B", dtype, readonly=True),
        ScalarParam(k_sym, "i64"),
    )
    shared_buffers = (
        SharedBuffer("sA", dtype, stages * sa_tile, align=16),
        SharedBuffer("sB", dtype, stages * sb_tile, align=16),
    )

    body: list[Stmt] = [
        Comment(
            f"Dynamic-K TN GEMM: M={m_val} N={n_val} K={k_sym} "
            f"tile=({bm},{bn},{bk}) reg=({tm},{tn}) pad={schedule.smem_pad} "
            f"double_buf={schedule.double_buffer}"
        ),
        Let("_tx_i64", "i64", CastOp(IntrinsicIdx("thread_id", 0, "i32"), "i64")),
        Let("_ty_i64", "i64", CastOp(IntrinsicIdx("thread_id", 1, "i32"), "i64")),
        Let(
            "_tid_flat",
            "i64",
            _i64_add(
                _i64_mul(Var("_ty_i64", "i64"), Const(threads_n, "i64")),
                Var("_tx_i64", "i64"),
            ),
        ),
        Let(
            "_block_m",
            "i64",
            _i64_mul(
                CastOp(IntrinsicIdx("block_id", 1, "i32"), "i64"), Const(bm, "i64")
            ),
        ),
        Let(
            "_block_n",
            "i64",
            _i64_mul(
                CastOp(IntrinsicIdx("block_id", 0, "i32"), "i64"), Const(bn, "i64")
            ),
        ),
    ]
    for r in range(tm):
        for c in range(tn):
            body.append(DeclVar(f"_acc_{r}_{c}", dtype, zero))

    if schedule.double_buffer:
        num_k_tiles_e = _i64_div(
            _i64_add(k_var, Const(bk - 1, "i64")), Const(bk, "i64")
        )
        body.append(Let("_num_kt", "i64", num_k_tiles_e))
        num_kt = Var("_num_kt", "i64")
        kt = Var("_kt", "i64")
        prefetch_body = (
            Let(
                "_nxt_k0",
                "i64",
                _i64_mul(_i64_add(kt, Const(1, "i64")), Const(bk, "i64")),
            ),
            Let(
                "_nxt_sa",
                "i64",
                _i64_mul(Var("_nxt_st", "i64"), Const(sa_tile, "i64")),
            ),
            Let(
                "_nxt_sb",
                "i64",
                _i64_mul(Var("_nxt_st", "i64"), Const(sb_tile, "i64")),
            ),
            *_emit_coop_load_dynk_stmts(
                dtype=dtype,
                k0_expr=Var("_nxt_k0", "i64"),
                m_val=m_val,
                n_val=n_val,
                k_expr=k_var,
                sa_base=Var("_nxt_sa", "i64"),
                sb_base=Var("_nxt_sb", "i64"),
                schedule=schedule,
                tag="pf",
            ),
        )
        fma_loop = _emit_register_fma_loop(
            dtype=dtype,
            sa_base=Var("_cur_sa", "i64"),
            sb_base=Var("_cur_sb", "i64"),
            sa_stride=sa_stride,
            sb_stride=sb_stride,
            schedule=schedule,
            a_transposed_in_smem=True,
        )
        body.append(
            IfStmt(
                cond=BinaryOp(">", num_kt, Const(0, "i64"), "bool"),
                then_body=(
                    *_emit_coop_load_dynk_stmts(
                        dtype=dtype,
                        k0_expr=Const(0, "i64"),
                        m_val=m_val,
                        n_val=n_val,
                        k_expr=k_var,
                        sa_base=Const(0, "i64"),
                        sb_base=Const(0, "i64"),
                        schedule=schedule,
                        tag="pro",
                    ),
                    Barrier("block_sync"),
                    ForLoop(
                        var="_kt",
                        start=Const(0, "i64"),
                        stop=num_kt,
                        step=Const(1, "i64"),
                        body=(
                            Let("_cur_st", "i64", _i64_mod(kt, Const(2, "i64"))),
                            Let(
                                "_nxt_st",
                                "i64",
                                BinaryOp(
                                    "-", Const(1, "i64"), Var("_cur_st", "i64"), "i64"
                                ),
                            ),
                            Let(
                                "_cur_sa",
                                "i64",
                                _i64_mul(Var("_cur_st", "i64"), Const(sa_tile, "i64")),
                            ),
                            Let(
                                "_cur_sb",
                                "i64",
                                _i64_mul(Var("_cur_st", "i64"), Const(sb_tile, "i64")),
                            ),
                            IfStmt(
                                cond=_i64_lt(_i64_add(kt, Const(1, "i64")), num_kt),
                                then_body=prefetch_body,
                                uniform=True,
                            ),
                            fma_loop,
                            Barrier("block_sync"),
                        ),
                    ),
                ),
                uniform=True,
            )
        )
    else:
        k0 = Var("_k0", "i64")
        load_stmts = _emit_coop_load_dynk_stmts(
            dtype=dtype,
            k0_expr=k0,
            m_val=m_val,
            n_val=n_val,
            k_expr=k_var,
            sa_base=Const(0, "i64"),
            sb_base=Const(0, "i64"),
            schedule=schedule,
            tag="k",
        )
        fma_loop = _emit_register_fma_loop(
            dtype=dtype,
            sa_base=Const(0, "i64"),
            sb_base=Const(0, "i64"),
            sa_stride=sa_stride,
            sb_stride=sb_stride,
            schedule=schedule,
            a_transposed_in_smem=True,
        )
        body.append(
            ForLoop(
                var="_k0",
                start=Const(0, "i64"),
                stop=k_var,
                step=Const(bk, "i64"),
                body=(
                    *load_stmts,
                    Barrier("block_sync"),
                    fma_loop,
                    Barrier("block_sync"),
                ),
            )
        )

    block_m = Var("_block_m", "i64")
    block_n = Var("_block_n", "i64")
    ty = Var("_ty_i64", "i64")
    tx = Var("_tx_i64", "i64")
    for r in range(tm):
        body.append(
            Let(
                f"_gm_{r}",
                "i64",
                _i64_add(
                    block_m, _i64_add(_i64_mul(ty, Const(tm, "i64")), Const(r, "i64"))
                ),
            )
        )
    for c in range(tn):
        body.append(
            Let(
                f"_gn_{c}",
                "i64",
                _i64_add(
                    block_n, _i64_add(_i64_mul(tx, Const(tn, "i64")), Const(c, "i64"))
                ),
            )
        )
    for r in range(tm):
        gm = Var(f"_gm_{r}", "i64")
        for c in range(tn):
            gn = Var(f"_gn_{c}", "i64")
            body.append(
                IfStmt(
                    cond=_bool_and(
                        _i64_lt(gm, Const(m_val, "i64")),
                        _i64_lt(gn, Const(n_val, "i64")),
                    ),
                    then_body=(
                        Store(
                            "C",
                            _i64_add(_i64_mul(gm, Const(n_val, "i64")), gn),
                            Var(f"_acc_{r}_{c}", dtype),
                        ),
                    ),
                    uniform=False,
                )
            )

    min_blocks = 2 if num_threads <= 512 else 1
    kernel = KernelFunc(
        name=name,
        params=params,
        body=tuple(body),
        shared_buffers=shared_buffers,
        launch_bounds=(num_threads, min_blocks),
        workgroup_size=(threads_n, threads_m, 1),
        grid_dims=(
            Const(_ceil_div(n_val, bn), "i64"),
            Const(_ceil_div(m_val, bm), "i64"),
            Const(1, "i64"),
        ),
        doc=f"Dynamic-K TN GEMM ({m_val}x{n_val}x{k_sym}, tile {bm}x{bn}x{bk})",
    )
    max_smem = target.max_shared_bytes if target is not None else None
    if verify:
        verify_kernel(kernel, max_shared_bytes=max_smem)
    if optimize:
        kernel, _ = optimize_kernel(kernel)
        if verify:
            verify_kernel(kernel, max_shared_bytes=max_smem)
    return kernel


def _reduce_identity(op: WarpReduceOp, dtype: ScalarType) -> Const:
    if op == "sum":
        return Const(0.0 if is_float_type(dtype) else 0, dtype)
    if op == "max":
        if dtype == "f32":
            return Const(-3.4e38, dtype)
        if dtype == "f64":
            return Const(-1.0e300, dtype)
        return Const(-(1 << 30), dtype)
    # min
    if dtype == "f32":
        return Const(3.4e38, dtype)
    if dtype == "f64":
        return Const(1.0e300, dtype)
    return Const(1 << 30, dtype)


def _reduce_combine(op: WarpReduceOp, a: Expr, b: Expr, dtype: ScalarType) -> Expr:
    if op == "sum":
        return BinaryOp("+", a, b, dtype)
    if is_float_type(dtype):
        return MathCall(op, (a, b), dtype)
    cmp_op = ">" if op == "max" else "<"
    return SelectOp(BinaryOp(cmp_op, a, b, "bool"), a, b, dtype)


def build_warp_reduction_kernel(
    name: str,
    dtype: ScalarType,
    *,
    n_sym: str = "N",
    reduce_dim: int,
    schedule: ReductionSchedule,
    op: WarpReduceOp = "sum",
    target: TargetProfile | None = None,
    verify: bool = True,
    optimize: bool = True,
) -> KernelFunc:
    """Build a warp-shuffle + shared-memory row reduction ``KernelFunc`` in ``low_ir`` AST.

    Reduces ``x[N, reduce_dim] -> out[N]`` with one CTA per output row,
    combining thread-local strided accumulation, optional :class:`WarpReduce`
    subgroup butterfly shuffles, and shared-memory cross-warp reduction.
    """
    if reduce_dim <= 0:
        raise ValueError(f"reduce_dim must be positive, got {reduce_dim}")
    block_size = schedule.block_size
    use_warp = schedule.warp_reduce and block_size >= 32 and (block_size % 32 == 0)
    ident = _reduce_identity(op, dtype)
    n_var = Var(n_sym, "i64")

    params: tuple[KernelParam, ...] = (
        BufferParam("out", dtype, readonly=False),
        BufferParam("x", dtype, readonly=True),
        ScalarParam(n_sym, "i64"),
    )

    body: list[Stmt] = [
        Comment(
            f"Row {op} reduction: ({n_sym}, {reduce_dim}) -> ({n_sym},) "
            f"block_size={block_size} warp_reduce={use_warp}"
        ),
        Let("_row", "i64", CastOp(IntrinsicIdx("block_id", 0, "i32"), "i64")),
        Let("_tid", "i64", CastOp(IntrinsicIdx("thread_id", 0, "i32"), "i64")),
        DeclVar("_acc", dtype, ident),
        ForLoop(
            var="_col",
            start=Var("_tid", "i64"),
            stop=Const(reduce_dim, "i64"),
            step=Const(block_size, "i64"),
            body=(
                Let(
                    "_elem",
                    dtype,
                    Load(
                        "x",
                        _i64_add(
                            _i64_mul(Var("_row", "i64"), Const(reduce_dim, "i64")),
                            Var("_col", "i64"),
                        ),
                        dtype,
                        readonly_cache=True,
                    ),
                ),
                Assign(
                    "_acc",
                    _reduce_combine(op, Var("_acc", dtype), Var("_elem", dtype), dtype),
                    "=",
                ),
            ),
            unroll=schedule.unroll if schedule.unroll > 1 else None,
        ),
    ]

    shared_buffers: tuple[SharedBuffer, ...]
    if use_warp:
        num_warps = block_size // 32
        body.append(DeclVar("_wval", dtype, Var("_acc", dtype)))
        body.append(WarpReduce(op, "_wval", "_wval", width=32, dtype=dtype))
        if num_warps == 1:
            shared_buffers = ()
            body.append(
                IfStmt(
                    cond=BinaryOp("==", Var("_tid", "i64"), Const(0, "i64"), "bool"),
                    then_body=(Store("out", Var("_row", "i64"), Var("_wval", dtype)),),
                    uniform=False,
                )
            )
        else:
            shared_buffers = (
                SharedBuffer("warp_partials", dtype, num_warps, align=16),
            )
            body.extend(
                (
                    Let(
                        "_lane",
                        "i64",
                        CastOp(IntrinsicIdx("lane_id", 0, "i32"), "i64"),
                    ),
                    Let(
                        "_warp",
                        "i64",
                        CastOp(IntrinsicIdx("warp_id", 0, "i32"), "i64"),
                    ),
                    IfStmt(
                        cond=BinaryOp(
                            "==", Var("_lane", "i64"), Const(0, "i64"), "bool"
                        ),
                        then_body=(
                            Store(
                                "warp_partials",
                                Var("_warp", "i64"),
                                Var("_wval", dtype),
                                memspace="shared",
                            ),
                        ),
                        uniform=False,
                    ),
                    Barrier("block_sync"),
                    IfStmt(
                        cond=BinaryOp(
                            "==", Var("_tid", "i64"), Const(0, "i64"), "bool"
                        ),
                        then_body=(
                            DeclVar("_total", dtype, ident),
                            ForLoop(
                                var="_wi",
                                start=Const(0, "i64"),
                                stop=Const(num_warps, "i64"),
                                step=Const(1, "i64"),
                                body=(
                                    Assign(
                                        "_total",
                                        _reduce_combine(
                                            op,
                                            Var("_total", dtype),
                                            Load(
                                                "warp_partials",
                                                Var("_wi", "i64"),
                                                dtype,
                                                memspace="shared",
                                            ),
                                            dtype,
                                        ),
                                        "=",
                                    ),
                                ),
                                unroll=True,
                            ),
                            Store("out", Var("_row", "i64"), Var("_total", dtype)),
                        ),
                        uniform=False,
                    ),
                )
            )
    else:
        shared_buffers = (SharedBuffer("red_smem", dtype, block_size, align=16),)
        body.append(
            Store("red_smem", Var("_tid", "i64"), Var("_acc", dtype), memspace="shared")
        )
        body.append(Barrier("block_sync"))
        # Shared-memory reduction by thread 0 (exact for arbitrary non-power-of-two block_size).
        stride = 1
        while stride * 2 <= block_size:
            stride *= 2
        if stride == block_size and block_size >= 2:
            # Power-of-two tree reduction with uniform barriers.
            s = block_size // 2
            while s >= 1:
                body.append(
                    IfStmt(
                        cond=_i64_lt(Var("_tid", "i64"), Const(s, "i64")),
                        then_body=(
                            Store(
                                "red_smem",
                                Var("_tid", "i64"),
                                _reduce_combine(
                                    op,
                                    Load(
                                        "red_smem",
                                        Var("_tid", "i64"),
                                        dtype,
                                        memspace="shared",
                                    ),
                                    Load(
                                        "red_smem",
                                        _i64_add(Var("_tid", "i64"), Const(s, "i64")),
                                        dtype,
                                        memspace="shared",
                                    ),
                                    dtype,
                                ),
                                memspace="shared",
                            ),
                        ),
                        uniform=False,
                    )
                )
                body.append(Barrier("block_sync"))
                s //= 2
            body.append(
                IfStmt(
                    cond=BinaryOp("==", Var("_tid", "i64"), Const(0, "i64"), "bool"),
                    then_body=(
                        Store(
                            "out",
                            Var("_row", "i64"),
                            Load("red_smem", Const(0, "i64"), dtype, memspace="shared"),
                        ),
                    ),
                    uniform=False,
                )
            )
        else:
            body.append(
                IfStmt(
                    cond=BinaryOp("==", Var("_tid", "i64"), Const(0, "i64"), "bool"),
                    then_body=(
                        DeclVar("_total", dtype, ident),
                        ForLoop(
                            var="_ri",
                            start=Const(0, "i64"),
                            stop=Const(block_size, "i64"),
                            step=Const(1, "i64"),
                            body=(
                                Assign(
                                    "_total",
                                    _reduce_combine(
                                        op,
                                        Var("_total", dtype),
                                        Load(
                                            "red_smem",
                                            Var("_ri", "i64"),
                                            dtype,
                                            memspace="shared",
                                        ),
                                        dtype,
                                    ),
                                    "=",
                                ),
                            ),
                        ),
                        Store("out", Var("_row", "i64"), Var("_total", dtype)),
                    ),
                    uniform=False,
                )
            )

    kernel = KernelFunc(
        name=name,
        params=params,
        body=tuple(body),
        shared_buffers=shared_buffers,
        launch_bounds=(block_size, 2 if block_size <= 512 else 1),
        workgroup_size=(block_size, 1, 1),
        grid_dims=(n_var, Const(1, "i64"), Const(1, "i64")),
        doc=f"Row {op} reduction (reduce_dim={reduce_dim}, block={block_size})",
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
    "ElementwiseSchedule",
    "GemmSchedule",
    "ReductionSchedule",
    "ScheduleCandidate",
    "ScheduleSelection",
    "TargetBackend",
    "TargetProfile",
    "build_dynk_gemm_kernel",
    "build_tiled_gemm_kernel",
    "build_warp_reduction_kernel",
    "enumerate_gemm_schedules",
    "select_best_gemm_schedule",
]
