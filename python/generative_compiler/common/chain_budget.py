"""Target-agnostic hardware resource budget for fused static-weight contraction chains.

Kept in Layer 0 (``common``) with pure stdlib dependencies so both Layer 2
rematerialization passes (``ad.dynamic_remat``) and Layer 5 CUDA emitters can
reason about SMEM/register residency limits without creating upward or
cross-layer imports into CUDA backend modules.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

# Pure lane-private scalar/pointwise ops legal inside fused chain prologue /
# epilogue DAGs.
CHAIN_POINTWISE_OPS: frozenset[str] = frozenset(
    {
        "add",
        "subtract",
        "multiply",
        "divide",
        "safe_divide",
        "neg",
        "abs",
        "square",
        "sqrt",
        "rsqrt",
        "exp",
        "expm1",
        "log",
        "log1p",
        "tanh",
        "sin",
        "cos",
        "where",
        "less",
        "less_equal",
        "greater",
        "greater_equal",
        "equal",
        "not_equal",
        "logical_and",
        "logical_or",
        "logical_not",
        "scale",
        "scaled_bilinear",
        "cast",
        "reshape",
        "broadcast",
        "stop_gradient",
    }
)


@dataclass(frozen=True)
class FusedStaticChainBudget:
    """Hardware resource budget for fused static-weight chains derived from target info."""

    supported_simt: bool
    supported_mma: bool
    warp_size: int
    max_threads_per_block: int
    max_threads_per_sm: int
    max_blocks_per_sm: int
    registers_per_sm: int
    max_regs_per_thread: int
    smem_per_block_bytes: int
    smem_per_sm_bytes: int
    max_dim: int
    max_stages: int
    max_r: int
    max_pointwise_ops: int

    @classmethod
    def from_target(
        cls,
        target: typing.Any,
        *,
        max_dim: int = 192,
        max_stages: int = 4,
    ) -> FusedStaticChainBudget:
        """Derive SMEM, register, occupancy, and tile budgets from target metadata."""
        cc_major = int(getattr(target, "compute_capability_major", 8))
        warp_size = max(1, int(getattr(target, "warp_size", 32)))
        max_tpb = max(
            warp_size, int(getattr(target, "maximum_threads_per_block", 1024))
        )
        max_tpsm = max(max_tpb, int(getattr(target, "maximum_threads_per_sm", 1536)))
        max_bpsm = max(1, int(getattr(target, "maximum_blocks_per_sm", 16)))
        regs_per_sm = max(1, int(getattr(target, "registers_per_sm", 65536)))
        hw_max_regs = max(1, int(getattr(target, "maximum_registers_per_thread", 255)))
        smem_per_block = max(1, int(getattr(target, "shared_memory_per_block", 49152)))
        smem_per_sm = max(
            smem_per_block, int(getattr(target, "shared_memory_per_sm", 102400))
        )
        # Cap target registers/thread at 128 so emitted kernels guarantee STACK: 0
        # and sustain >= 2 resident CTAs/SM across all modern NVIDIA GPUs.
        max_regs = min(hw_max_regs, 128)
        return cls(
            supported_simt=(max_tpb >= 256 and smem_per_block >= 16384),
            supported_mma=(
                cc_major >= 8
                and warp_size == 32
                and max_tpb >= 128
                and smem_per_block >= 16384
            ),
            warp_size=warp_size,
            max_threads_per_block=max_tpb,
            max_threads_per_sm=max_tpsm,
            max_blocks_per_sm=max_bpsm,
            registers_per_sm=regs_per_sm,
            max_regs_per_thread=max_regs,
            smem_per_block_bytes=smem_per_block,
            smem_per_sm_bytes=smem_per_sm,
            max_dim=max_dim,
            max_stages=max_stages,
            max_r=2,
            max_pointwise_ops=64,
        )

    def select_simt_config(
        self,
        stage_dims: typing.Sequence[tuple[int, int]],
        *,
        needs_pingpong: bool,
        max_act_primary: int,
        max_act_secondary: int = 0,
    ) -> tuple[int, int, int, int, int, int] | None:
        """Select ``(bm, bn, bk, threads, smem_bytes, min_ctas)`` for strict FP32 SIMT."""
        if not self.supported_simt or not stage_dims:
            return None
        max_n = max(n for _, n in stage_dims)
        max_k = max(k for k, _ in stage_dims)
        if max(max_k, max_n) > self.max_dim or min(max_k, max_n) < 4:
            return None
        bk = 16
        bn = 32 if max_n <= 32 else 64
        w_ring_bytes = 2 * bk * (bn + 4) * 4

        if bn == 64:
            candidates = [(64, 256, 72), (32, 128, 72), (16, 128, 64)]
        else:
            candidates = [(64, 128, 64), (32, 128, 56)]

        best: tuple[int, int, int, int, int, int] | None = None
        for bm, threads, est_regs in candidates:
            if threads > self.max_threads_per_block:
                continue
            if est_regs > self.max_regs_per_thread:
                continue
            act_cols = (
                (max_act_primary + max_act_secondary)
                if needs_pingpong
                else max_act_primary
            )
            act_bytes = act_cols * (bm + 4) * 4
            smem_bytes = w_ring_bytes + act_bytes
            if smem_bytes > self.smem_per_block_bytes:
                continue
            smem_ctas = self.smem_per_sm_bytes // max(1, smem_bytes)
            reg_ctas = self.registers_per_sm // (est_regs * threads)
            thr_ctas = self.max_threads_per_sm // threads
            ctas = min(self.max_blocks_per_sm, smem_ctas, reg_ctas, thr_ctas)
            if ctas < 2:
                continue
            if bm == 64 and ctas < 3 and len(stage_dims) >= 2 and max_k >= 128:
                if best is None:
                    best = (bm, bn, bk, threads, smem_bytes, ctas)
                continue
            return (bm, bn, bk, threads, smem_bytes, min(4, ctas))
        return best

    def select_mma_config(
        self,
        stage_dims: typing.Sequence[tuple[int, int]],
        *,
        needs_pingpong: bool,
        max_act_primary: int,
        max_act_secondary: int = 0,
    ) -> tuple[int, int, int, int, int, int] | None:
        """Select ``(bm, bn, bk, threads, smem_bytes, min_ctas)`` for ``sm_80+`` MMA."""
        if not self.supported_mma or not stage_dims:
            return None
        max_n = max(n for _, n in stage_dims)
        max_k = max(k for k, _ in stage_dims)
        if max(max_k, max_n) > self.max_dim or min(max_k, max_n) < 4:
            return None
        bk = 32
        bn = 32 if max_n <= 32 else 64
        w_ring_bytes = 2 * bk * (bn + 8) * 2

        p1_pad = ((max(16, max_act_primary) + 15) // 16) * 16 + 8
        p2_pad = (
            (((max(16, max_act_secondary) + 15) // 16) * 16 + 8)
            if needs_pingpong
            else 0
        )

        if bn == 64:
            candidates = [(64, 128, 64), (32, 128, 48), (16, 64, 48)]
        else:
            candidates = [(64, 128, 48), (32, 64, 48)]

        for bm, threads, est_regs in candidates:
            if threads > self.max_threads_per_block:
                continue
            if est_regs > self.max_regs_per_thread:
                continue
            act_bytes = bm * (p1_pad + p2_pad) * 2
            smem_bytes = w_ring_bytes + act_bytes
            if smem_bytes > self.smem_per_block_bytes:
                continue
            smem_ctas = self.smem_per_sm_bytes // max(1, smem_bytes)
            reg_ctas = self.registers_per_sm // (est_regs * threads)
            thr_ctas = self.max_threads_per_sm // threads
            ctas = min(self.max_blocks_per_sm, smem_ctas, reg_ctas, thr_ctas)
            if ctas < 2:
                continue
            return (bm, bn, bk, threads, smem_bytes, min(4, ctas))
        return None
