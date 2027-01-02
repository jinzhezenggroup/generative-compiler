"""General Tile-IR Cross-GEMM 2-Layer BF16/FP16 Tensor Core fusion pass.

Detects arbitrary 2-GEMM producer-consumer chains on any dynamic leading axis
(``E``, ``N``, etc.) separated by a lane-private pointwise/activation/derivative
DAG:

    Z = X @ op(W1)                      (M_dyn, K_in) -> (M_dyn, H)
    H_act = Phi(Z, E_1, ..., E_p)       (compiled arbitrary scalar TensorIR DAG)
    Y = H_act @ op(W2)                  (M_dyn, H)    -> (M_dyn, D_out)

and lowers each matched ``TileCrossGemmRegion`` to a single ``sm_80+`` Tensor
Core MMA (``ldmatrix`` + ``mma.sync.aligned.m16n8k16``) kernel that:

1. Keeps ``H_act`` completely tile-resident in bank-conflict-free shared memory
   (``+8`` BF16/FP16 padded stride), eliminating intermediate HBM materialization
   and separate ``NodeLocal`` activation launches.
2. Optionally writes ``Z`` back to HBM when ``G1`` has external downstream
   consumers (e.g., forward pre-activations saved for backward AD), and elides
   ``Z`` from HBM completely when ``G1`` is purely internal (e.g., backward
   chains ``dY @ W2^T -> * act'(Z) -> @ W1^T``).
3. Loads small static or mutable/trainable weights ``W1``, ``W2`` cooperatively
   into shared memory on-the-fly, supporting both inference and training with
   zero cuBLAS calls (enabling 4-stream CUDA DAG overlap and L2 chunking).
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from ....ir.dynamic_symbolic import SymDim, _sym_product
from ..cuda_resident_dynamic_expr import _emit_step_compute_stmt
from ..cuda_resident_dynamic_plan import _cuda_lit, _leading_sym_axis

# Pure lane-private scalar/pointwise ops legal inside the fused Phi stage.
_TILE_PHI_OPS: frozenset[str] = frozenset(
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


def _resolve_phi_expr_impl(
    s_end: int,
    fallback: str,
    *,
    plan: typing.Any,
    lvars_phi: typing.Mapping[int, str],
    pw_steps: typing.Container[int],
    emit_phi_step: typing.Callable[[int], str],
) -> str:
    """Resolve a phi-stage output expression through virtual reshape/stop_gradient views."""
    cur = s_end
    while (
        cur not in lvars_phi
        and plan.steps[cur].virtual
        and plan.steps[cur].node.op in ("reshape", "stop_gradient")
        and len(plan.steps[cur].inputs) == 1
    ):
        cur = plan.steps[cur].inputs[0]
    if cur in lvars_phi:
        return lvars_phi[cur]
    if cur in pw_steps:
        return emit_phi_step(cur)
    return fallback


@dataclass(frozen=True)
class TileGemmBudget:
    """Hardware resource budget for Tile-IR Cross-GEMM fusion derived from ``CudaTargetInfo``."""

    supported: bool
    warp_size: int
    max_threads_per_block: int
    max_threads_per_sm: int
    max_blocks_per_sm: int
    registers_per_sm: int
    max_regs_per_thread: int
    smem_per_block_bytes: int
    smem_per_sm_bytes: int
    smem_per_cta_bytes: int
    target_ctas_per_sm: int
    min_active_warps: int
    max_bm: int
    max_phi_steps: int

    @classmethod
    def from_target(
        cls,
        target: typing.Any,
        *,
        target_ctas_per_sm: int = 3,
        max_phi_steps: int | None = None,
    ) -> TileGemmBudget:
        """Derive SMEM, register, occupancy, and tile-M budgets from ``CudaTargetInfo``."""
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

        # Static SMEM per CTA capped by both per-block non-opt-in hardware limit
        # and multi-CTA residency on each SM.
        eff_ctas = min(max(1, target_ctas_per_sm), max_bpsm)
        smem_per_cta = min(smem_per_block, smem_per_sm // eff_ctas)

        # Tile M dimension is a multiple of the 16-row MMA warp tile (m16n8k16).
        max_warps_per_cta = max(1, max_tpb // warp_size)
        max_bm = min(64, max_warps_per_cta * 16)
        warps_for_max_bm = max(1, max_bm // 16)

        # Require register file occupancy >= max(2x SMEM-resident warps, 37.5% SM warps)
        # so the register file never bottlenecks Tensor Core issue bandwidth.
        warps_per_sm = max(1, max_tpsm // warp_size)
        min_active_warps = min(
            warps_per_sm,
            max(eff_ctas * warps_for_max_bm * 2, (warps_per_sm * 3) // 8),
        )
        raw_regs = regs_per_sm // (max(1, min_active_warps) * warp_size)
        max_regs = min(hw_max_regs, (raw_regs // 8) * 8)
        # Second-order reverse-mode pointwise stages (e.g. gated-activation
        # Hessian-vector products) have ~45-75 scalar lane-private ops with low
        # live register pressure; scale the phi step limit with target registers.
        resolved_max_phi = (
            int(max_phi_steps)
            if max_phi_steps is not None
            else (80 if max_regs >= 64 else 40)
        )

        return cls(
            supported=(cc_major >= 8 and warp_size == 32),
            warp_size=warp_size,
            max_threads_per_block=max_tpb,
            max_threads_per_sm=max_tpsm,
            max_blocks_per_sm=max_bpsm,
            registers_per_sm=regs_per_sm,
            max_regs_per_thread=max_regs,
            smem_per_block_bytes=smem_per_block,
            smem_per_sm_bytes=smem_per_sm,
            smem_per_cta_bytes=smem_per_cta,
            target_ctas_per_sm=eff_ctas,
            min_active_warps=min_active_warps,
            max_bm=max_bm,
            max_phi_steps=resolved_max_phi,
        )

    def select_tile_m(
        self,
        k1: int,
        h: int,
        d2: int,
        *,
        h2: int | None = None,
        elem_bytes: int = 2,
    ) -> tuple[int, int] | None:
        """Select ``(bm_small, bm_large)`` that fit this target's SMEM and register budgets.

        Supports both standard 2-layer MLPs (``h2 is None``, where ``h1 == h2 == h``)
        and gated MLPs where GEMM 1 outputs ``h1 = h`` and GEMM 2 consumes ``h2``
        (e.g., split-gate ``2H -> H`` or concat-gate ``H -> 2H``).

        Returns ``None`` if ``(k1, h, h2, d2)`` cannot sustain the target residency
        and warp-occupancy budgets without spilling.
        """
        h1 = h
        h2_eff = h if h2 is None else h2
        if not self.supported or k1 < 1 or h1 < 16 or h2_eff < 16 or d2 < 4:
            return None
        k1_pad = ((k1 + 15) // 16) * 16
        h1_pad = ((h1 + 15) // 16) * 16
        h2_pad = ((h2_eff + 15) // 16) * 16
        d2_pad = ((d2 + 15) // 16) * 16

        # Register estimate per thread: max(acc1, acc2) FP32 fragment accumulators
        # (4 regs per 8 output columns) + 24 regs for ldmatrix fragments, addresses,
        # and pointwise Phi temporaries, rounded up to 8-register granularity.
        acc_regs = (max(h1_pad, d2_pad) // 8) * 4
        est_regs = ((acc_regs + 24 + 7) // 8) * 8
        if est_regs > self.max_regs_per_thread:
            return None

        act_stride = max(k1_pad, h1_pad, h2_pad, d2_pad) + 8
        w1_stride = h1_pad + 8
        w2_stride = d2_pad + 8
        sm_w_elems = max(k1_pad * w1_stride, h2_pad * w2_stride)

        valid_bms: list[int] = []
        for bm in (16, 32, 48, 64):
            if bm > self.max_bm:
                continue
            warps = bm // 16
            threads = warps * self.warp_size
            if threads > self.max_threads_per_block:
                continue
            smem_bytes = (bm * act_stride + sm_w_elems) * elem_bytes
            if smem_bytes > self.smem_per_cta_bytes:
                continue
            reg_ctas = min(
                self.max_blocks_per_sm,
                self.registers_per_sm // (est_regs * threads),
                self.max_threads_per_sm // threads,
            )
            if reg_ctas < self.target_ctas_per_sm:
                continue
            if reg_ctas * warps < self.min_active_warps:
                continue
            valid_bms.append(bm)

        if not valid_bms:
            return None
        bm_large = valid_bms[-1]
        bm_small = 32 if 32 in valid_bms else valid_bms[0]
        return (bm_small, bm_large)

    def select_tile_m_nk_tiled(
        self,
        k1: int,
        h: int,
        d2: int,
        *,
        h2: int | None = None,
        elem_bytes: int = 2,
        bn_pass: int = 64,
        bk_tile: int = 64,
    ) -> tuple[int, int] | None:
        """Select ``(bm_small, bm_large)`` for N/K-column-tiled Tensor Core 2-GEMM fusion.

        Bounds FP32 accumulator registers to ``bn_pass`` output columns per pass
        (``<= 32`` regs for ``bn_pass=64``, keeping total ``est_regs <= 56``) and
        bounds weight SMEM to a single ``(bk_tile, bn_pass + 8)`` tile (~9 KiB),
        unlocking wide hidden/output layers (e.g. ``96, 128, 160, 192, 256, 512``)
        within ``CudaTargetInfo`` register and SMEM residency budgets.
        """
        h1 = h
        h2_eff = h if h2 is None else h2
        if not self.supported or k1 < 1 or h1 < 16 or h2_eff < 16 or d2 < 4:
            return None
        if max(k1, h1, h2_eff, d2) > 512:
            return None
        k1_pad = ((k1 + 15) // 16) * 16
        h1_pad = ((h1 + 15) // 16) * 16
        h2_pad = ((h2_eff + 15) // 16) * 16
        d2_pad = ((d2 + 15) // 16) * 16

        eff_bn = min(bn_pass, max(h1_pad, d2_pad))
        acc_regs = (eff_bn // 8) * 4
        est_regs = ((acc_regs + 24 + 7) // 8) * 8
        if est_regs > self.max_regs_per_thread:
            return None

        x_stride = k1_pad + 8
        h_stride = h2_pad + 8
        w_stride = bn_pass + 8
        sm_w_elems = bk_tile * w_stride
        # Require at least 2 resident CTAs/SM for wide N/K-tiled regions while
        # respecting the target's static per-block SMEM limit.
        min_wide_ctas = min(self.target_ctas_per_sm, 2)
        smem_cap = min(
            self.smem_per_block_bytes,
            self.smem_per_sm_bytes // max(1, min_wide_ctas),
        )

        valid_bms: list[int] = []
        for bm in (16, 32, 48, 64):
            if bm > self.max_bm:
                continue
            warps = bm // 16
            threads = warps * self.warp_size
            if threads > self.max_threads_per_block:
                continue
            smem_bytes = (bm * (x_stride + h_stride) + sm_w_elems) * elem_bytes
            if smem_bytes > smem_cap:
                continue
            smem_ctas = self.smem_per_sm_bytes // max(1, smem_bytes)
            if smem_ctas < min_wide_ctas:
                continue
            reg_ctas = min(
                self.max_blocks_per_sm,
                self.registers_per_sm // (est_regs * threads),
                self.max_threads_per_sm // threads,
            )
            if reg_ctas < min_wide_ctas:
                continue
            if reg_ctas * warps < self.min_active_warps:
                continue
            valid_bms.append(bm)

        if not valid_bms:
            return None
        bm_large = valid_bms[-1]
        bm_small = 32 if 32 in valid_bms else valid_bms[0]
        return (bm_small, bm_large)

    def select_tile_m_simt(
        self,
        k1: int,
        h: int,
        d2: int,
        *,
        h2: int | None = None,
        gate_mode: str = "standard",
        bk: int = 16,
    ) -> tuple[int, int] | None:
        """Select ``(bm_small, bm_large)`` for strict IEEE FP32 N-tiled SIMT 2-GEMM fusion.

        Targets a 2-stage ``cp.async.cg`` weight ring (``sm_w[2][bk][bn + 4]``)
        and transposed bank-conflict-free activation tiles (``sm_act[cols][bm + 4]``)
        with ``float4`` ``LDS.128`` 4x4 outer-product FMAs (8 FMA/LDS, bounded
        ``<= 16`` accumulator registers per thread) so wide hidden/output layers
        (e.g. ``96, 128, 192, 256`` standard, ``split_gate``, and ``concat_gate``)
        execute with zero register spills and ``>= 2`` CTAs/SM residency on
        ``CudaTargetInfo``.
        """
        h1 = h
        h2_eff = h if h2 is None else h2
        if k1 < 1 or h1 < 8 or h2_eff < 8 or d2 < 4:
            return None
        if max(k1, h1, h2_eff, d2) > 512:
            return None

        bn = 32 if max(h1, d2) <= 32 else 64
        w_ring_bytes = 2 * bk * (bn + 4) * 4
        # In-place activation reuse is valid whenever GEMM 1 completes in one
        # BN pass (h1 <= bn) and does not need a second pass over X (split_gate).
        # For split_gate (K1 -> 2*H -> H -> D2), Pass 1 stores z0 into sm_act1[H]
        # and Pass 2 overwrites sm_act1[H] in-place with Phi(z0, z1), so sm_act1
        # only requires H = h2_eff columns instead of 2*H.
        needs_pingpong = (gate_mode == "split_gate") or (h1 > bn)
        act_cols = (k1 + h2_eff) if needs_pingpong else max(k1, h2_eff)

        if bn == 64:
            candidates = [(16, 128, 64), (32, 128, 72), (64, 256, 72)]
        else:
            candidates = [(16, 64, 56), (32, 128, 56), (64, 128, 64)]

        valid_bms: list[int] = []
        for bm, threads, est_regs in candidates:
            if threads > self.max_threads_per_block:
                continue
            if est_regs > self.max_regs_per_thread:
                continue
            smem_bytes = w_ring_bytes + act_cols * (bm + 4) * 4
            if smem_bytes > self.smem_per_block_bytes:
                continue
            smem_ctas = self.smem_per_sm_bytes // max(1, smem_bytes)
            reg_ctas = self.registers_per_sm // (est_regs * threads)
            thr_ctas = self.max_threads_per_sm // threads
            ctas = min(self.max_blocks_per_sm, smem_ctas, reg_ctas, thr_ctas)
            if ctas < 2:
                continue
            valid_bms.append(bm)
        if not valid_bms:
            return None
        bm_large = valid_bms[-1]
        bm_small = 32 if 32 in valid_bms else valid_bms[0]
        return (bm_small, bm_large)


@dataclass(frozen=True)
class TileGemmOp:
    """One 2D matrix contraction inside a fused Tile-IR region."""

    gemm_step: int
    in_step: int
    weight_step: int
    k_dim: int
    n_dim: int
    weight_transposed: bool
    coeff: tuple[int, int]


@dataclass(frozen=True)
class TilePointwiseStage:
    """Compiled lane-private pointwise DAG connecting GEMM 1 to GEMM 2."""

    steps: tuple[int, ...]
    in_step: int
    out_step: int
    ext_inputs: tuple[int, ...]
    width: int
    gate_mode: typing.Literal["standard", "split_gate", "concat_gate"] = "standard"
    g1_slice_lo_steps: tuple[int, ...] = ()
    g1_slice_hi_steps: tuple[int, ...] = ()
    concat_branches: tuple[int, int] = (-1, -1)


@dataclass(frozen=True)
class TileCrossGemmRegion:
    """Fused 2-GEMM + arbitrary scalar pointwise Tile-IR region."""

    region_id: int
    sym_name: str
    gemm1: TileGemmOp
    pointwise: TilePointwiseStage
    gemm2: TileGemmOp
    save_z: bool
    save_h: bool
    h_save_step: int
    bm_small: int
    bm_large: int
    absorbed_steps: frozenset[int]
    first_step: int
    anchor_step: int
    sym_factor: int = 1
    nk_tiled: bool = False
    phi_save_step: int = -1

    @property
    def hbm_output_steps(self) -> tuple[int, ...]:
        """All non-virtual step indices materialized to HBM by this fused kernel."""
        outs = [self.gemm2.gemm_step]
        if self.save_z:
            outs.append(self.gemm1.gemm_step)
        if self.save_h:
            outs.append(self.h_save_step)
        if self.phi_save_step >= 0:
            outs.append(self.phi_save_step)
        return tuple(outs)


def _parse_unbatched_2d_gemm(
    plan: typing.Any,
    g_step: int,
    sym_shapes: list[tuple[SymDim, ...]],
    is_dynamic_step: list[bool],
) -> tuple[str, int, TileGemmOp] | None:
    """Parse an unbatched dynamic-M (``sym * factor``), static-(K, N) float32 GEMM."""
    st = plan.steps[g_step]
    if st.virtual or st.node.op != "einsum" or len(st.inputs) != 2:
        return None
    if st.node.spec.dtype != "float32" or not st.gemm:
        return None
    in0, in1 = st.inputs
    if is_dynamic_step[in0] == is_dynamic_step[in1]:
        return None
    dyn_pos = 0 if is_dynamic_step[in0] else 1
    wt_pos = 1 - dyn_pos
    a_step = st.inputs[dyn_pos]
    b_step = st.inputs[wt_pos]
    lbls = st.node.attrs["labels"]
    dyn_lbls = tuple(lbls[dyn_pos])
    wt_lbls = tuple(lbls[wt_pos])
    out_lbls = tuple(st.node.attrs["output"])
    sh_a = sym_shapes[a_step]
    sh_b = sym_shapes[b_step]
    sh_o = sym_shapes[g_step]
    # Support 2D `(M, K) @ (K, N) -> (M, N)`, batch-1 3D
    # `(1, M, K) @ (1, K, N) -> (1, M, N)`, and general leading-batch ND
    # `(sym, f1, ..., K) @ (K, N) -> (sym, f1, ..., N)` (memory-identical to
    # `(sym * prod(f_i), K) @ (K, N)` whenever leading axes match and contain
    # one leading dynamic symbol).
    if len(dyn_lbls) == 3 and len(wt_lbls) == 3 and len(out_lbls) == 3:
        if not (
            dyn_lbls[0] == wt_lbls[0] == out_lbls[0]
            and sh_a[0].is_static
            and sh_a[0].factor == 1
            and sh_b[0].is_static
            and sh_b[0].factor == 1
            and sh_o[0].is_static
            and sh_o[0].factor == 1
        ):
            return None
        dyn_lbls = dyn_lbls[1:]
        wt_lbls = wt_lbls[1:]
        out_lbls = out_lbls[1:]
        sh_a = sh_a[1:]
        sh_b = sh_b[1:]
        sh_o = sh_o[1:]
    if not (
        len(wt_lbls) == 2
        and len(sh_b) == 2
        and len(dyn_lbls) >= 2
        and len(dyn_lbls) == len(out_lbls)
        and len(sh_a) == len(dyn_lbls)
        and len(sh_o) == len(out_lbls)
        and dyn_lbls[:-1] == out_lbls[:-1]
        and sh_a[:-1] == sh_o[:-1]
    ):
        return None
    k_lbl = dyn_lbls[-1]
    n_lbl = out_lbls[-1]
    if k_lbl in out_lbls or n_lbl in dyn_lbls[:-1]:
        return None
    if wt_lbls == (k_lbl, n_lbl):
        tb = False
    elif wt_lbls == (n_lbl, k_lbl):
        tb = True
    else:
        return None
    lead_a = sh_a[:-1]
    # Find the unique dynamic symbol across the leading batch axes. Any static
    # batch factors before or after the dynamic symbol flatten contiguously in
    # row-major layout whenever the weight is shared (2D, unbatched).
    sym_nm: str | None = None
    for ax_l, d_l in enumerate(lead_a):
        if not d_l.is_static:
            if d_l.sym is None or not all(x.is_static for x in lead_a[ax_l + 1 :]):
                return None
            sym_nm = d_l.sym
            break
    if sym_nm is None:
        return None
    if not (
        sh_a[-1].is_static
        and sh_o[-1].is_static
        and sh_b[0].is_static
        and sh_b[1].is_static
    ):
        return None
    sym_fac = int(_sym_product(lead_a).factor)
    k_dim = int(sh_a[-1].factor)
    n_dim = int(sh_o[-1].factor)
    exp_b = (n_dim, k_dim) if tb else (k_dim, n_dim)
    if (int(sh_b[0].factor), int(sh_b[1].factor)) != exp_b:
        return None
    coeff = tuple(int(x) for x in st.node.attrs.get("coefficient", (1, 1)))
    return (
        sym_nm,
        sym_fac,
        TileGemmOp(
            gemm_step=g_step,
            in_step=a_step,
            weight_step=b_step,
            k_dim=k_dim,
            n_dim=n_dim,
            weight_transposed=tb,
            coeff=(coeff[0], coeff[1]),
        ),
    )


def match_tile_cross_gemm_regions(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    is_dynamic_step: list[bool],
    unbatched_gemm_steps: frozenset[int],
    *,
    target: typing.Any,
    excluded_steps: frozenset[int],
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    output_step_set: typing.AbstractSet[int],
    budget: TileGemmBudget | None = None,
    simt_fp32: bool = False,
    allowed_syms: frozenset[str] | None = None,
    nk_allowed_syms: frozenset[str] | None = None,
) -> list[TileCrossGemmRegion]:
    """Match non-overlapping 2-GEMM + arbitrary scalar pointwise Tile-IR regions.

    General and model-agnostic: matches forward MLPs (optionally saving ``Z``
    and/or ``H`` for backward/weight-gradient GEMMs), backward MLPs
    (``dY @ W2^T -> * act'(Z) -> @ W1^T``), and linear / residual 2-GEMM chains
    on any dynamic leading axis (``E`` or ``N``), bounded by hardware limits
    derived from ``target`` (:class:`CudaTargetInfo`).
    """
    hw_budget = budget if budget is not None else TileGemmBudget.from_target(target)
    if not simt_fp32 and not hw_budget.supported:
        return []
    _sel_tile_m = hw_budget.select_tile_m_simt if simt_fp32 else hw_budget.select_tile_m
    n_steps = len(plan.steps)
    # Build direct consumer graph (preserving virtual steps so every intermediate is checked).
    consumers: dict[int, set[int]] = {i: set() for i in range(n_steps)}
    for i, st in enumerate(plan.steps):
        if i in excluded_steps or i in uniform_constants:
            continue
        for ch in st.inputs:
            consumers[ch].add(i)
    for out_s in output_step_set:
        consumers[out_s].add(-1)

    parsed_gemms: dict[int, tuple[str, int, TileGemmOp]] = {}
    for g in sorted(unbatched_gemm_steps):
        if g in excluded_steps:
            continue
        p = _parse_unbatched_2d_gemm(plan, g, sym_shapes, is_dynamic_step)
        if p is not None:
            parsed_gemms[g] = p

    if len(parsed_gemms) < 2:
        return []

    def _unwrap_nonvirt_chain(s_raw: int) -> tuple[int | None, tuple[int, ...]]:
        cur = s_raw
        chain = [cur]
        while plan.steps[cur].virtual:
            nd = plan.steps[cur].node
            if (
                nd.op in ("reshape", "stop_gradient")
                and len(plan.steps[cur].inputs) == 1
            ):
                cur = plan.steps[cur].inputs[0]
                chain.append(cur)
            else:
                return None, ()
        return cur, tuple(chain)

    def _nonvirt_consumers(
        root_cons: typing.Iterable[int], exclude: typing.AbstractSet[int]
    ) -> set[int]:
        """Resolve virtual consumers forward to the non-virtual steps where they execute."""
        out: set[int] = set()
        seen: set[int] = set()
        stk_c = list(root_cons)
        while stk_c:
            c = stk_c.pop()
            if c in seen or c in exclude:
                continue
            seen.add(c)
            if c == -1 or not plan.steps[c].virtual:
                out.add(c)
            else:
                stk_c.extend(consumers[c])
        return out

    def _match_contiguous_inner_slice(
        s_idx: int, sym_name: str, expected_w: int, sym_factor: int = 1
    ) -> tuple[int, int, int] | None:
        """If ``s_idx`` is a contiguous inner slice of width ``expected_w`` along
        the static inner axes of a dynamic tensor on ``(sym_name, sym_factor)``,
        return ``(src_mat, src_w, col_lo)``."""
        st_sl = plan.steps[s_idx]
        if st_sl.node.op != "slice" or len(st_sl.inputs) != 1:
            return None
        ranges_s = st_sl.node.attrs["ranges"]
        src = st_sl.inputs[0]
        src_sym = sym_shapes[src]
        out_sym = sym_shapes[s_idx]
        src_nd_shape = plan.steps[src].node.spec.shape
        sym_ax_s = _leading_sym_axis(src_sym, sym_name)
        if (
            sym_ax_s is None
            or _leading_sym_axis(out_sym, sym_name) != sym_ax_s
            or len(ranges_s) <= sym_ax_s + 1
            or len(src_sym) != len(ranges_s)
            or src_sym[sym_ax_s] != SymDim(sym_name, sym_factor)
            or out_sym[sym_ax_s] != SymDim(sym_name, sym_factor)
            or any(ranges_s[k] != (0, src_nd_shape[k]) for k in range(sym_ax_s + 1))
            or any(not d.is_static for d in src_sym[sym_ax_s + 1 :])
            or any(not d.is_static for d in out_sym[sym_ax_s + 1 :])
            or _sym_product(out_sym) != SymDim(sym_name, sym_factor * expected_w)
        ):
            return None
        src_mat, _ = _unwrap_nonvirt_chain(src)
        if src_mat is None or plan.steps[src_mat].node.spec.dtype != "float32":
            return None
        src_tot = int(_sym_product(src_sym).factor)
        if (src_tot % sym_factor) != 0:
            return None
        src_w = src_tot // sym_factor
        if _sym_product(sym_shapes[src_mat]) != SymDim(sym_name, src_tot):
            return None
        strides = [1] * len(src_sym)
        for ax_i in range(len(src_sym) - 2, sym_ax_s, -1):
            strides[ax_i] = strides[ax_i + 1] * int(src_sym[ax_i + 1].factor)
        col_lo = 0
        saw_partial = False
        for ax_i in range(sym_ax_s + 1, len(ranges_s)):
            lo_i, hi_i = int(ranges_s[ax_i][0]), int(ranges_s[ax_i][1])
            dim_i = int(src_sym[ax_i].factor)
            if not saw_partial:
                if lo_i == 0 and hi_i == dim_i:
                    if any(
                        int(ranges_s[k][0]) != 0
                        or int(ranges_s[k][1]) != int(src_sym[k].factor)
                        for k in range(ax_i + 1, len(ranges_s))
                    ):
                        return None
                    break
                col_lo += lo_i * strides[ax_i]
                if (hi_i - lo_i) > 1:
                    saw_partial = True
            else:
                if lo_i != 0 or hi_i != dim_i:
                    return None
        if col_lo < 0 or (col_lo + expected_w) > src_w:
            return None
        return src_mat, src_w, col_lo

    def _match_half_concat(
        s_idx: int, sym_name: str, full_w: int, sym_factor: int = 1
    ) -> tuple[int, int, int] | None:
        """If ``s_idx`` concatenates two equal-width ``H`` (``2*H == full_w``,
        ``H >= 16``, ``H % 16 == 0``) branches along an inner axis, return
        ``(b0, b1, H)``."""
        st_c = plan.steps[s_idx]
        if (
            st_c.node.op != "concat"
            or len(st_c.inputs) != 2
            or (full_w % 32) != 0
            or full_w < 32
        ):
            return None
        half_w = full_w // 2
        ax_c = int(st_c.node.attrs.get("axis", -1))
        sh_c = sym_shapes[s_idx]
        if ax_c < 0:
            ax_c += len(sh_c)
        sym_ax_c = _leading_sym_axis(sh_c, sym_name)
        if sym_ax_c is None or ax_c <= sym_ax_c:
            return None
        if any(int(sh_c[a].factor) != 1 for a in range(sym_ax_c + 1, ax_c)):
            return None
        b0, b1 = st_c.inputs[0], st_c.inputs[1]
        if _sym_product(sym_shapes[b0]) != SymDim(
            sym_name, sym_factor * half_w
        ) or _sym_product(sym_shapes[b1]) != SymDim(sym_name, sym_factor * half_w):
            return None
        return b0, b1, half_w

    def _sel_tile_m_any(
        k1_s: int,
        h1_s: int,
        d2_s: int,
        *,
        h2_s: int | None = None,
        sym_s: str | None = None,
        gate_mode_s: str = "standard",
    ) -> tuple[tuple[int, int], bool] | None:
        if simt_fp32:
            pair = hw_budget.select_tile_m_simt(
                k1_s, h1_s, d2_s, h2=h2_s, gate_mode=gate_mode_s
            )
            if pair is not None:
                return pair, False
            return None
        pair = _sel_tile_m(k1_s, h1_s, d2_s, h2=h2_s)
        if pair is not None:
            return pair, False
        if nk_allowed_syms is None or sym_s is None or sym_s in nk_allowed_syms:
            pair_nk = hw_budget.select_tile_m_nk_tiled(k1_s, h1_s, d2_s, h2=h2_s)
            if pair_nk is not None:
                return pair_nk, True
        return None

    used_steps: set[int] = set()
    hbm_kept_used: set[int] = set()
    regions: list[TileCrossGemmRegion] = []

    for g2 in sorted(parsed_gemms):
        if g2 in used_steps:
            continue
        sym2, sf2, op2 = parsed_gemms[g2]
        if allowed_syms is not None and sym2 not in allowed_syms:
            continue
        h2_dim = op2.k_dim
        d_out = op2.n_dim
        if op2.weight_step not in static_offsets:
            continue

        # Detect whether op2.in_step is a 2-branch equal-width concat (concat_gate:
        # G1[K1->H] -> Phi(Z) -> concat(H0, H1)[2H] -> G2[2H->D2]) or standard/split_gate.
        h_root = op2.in_step
        h_mat, h_chain = _unwrap_nonvirt_chain(h_root)
        h_chain_set = set(h_chain)
        concat_info = (
            _match_half_concat(h_mat, sym2, h2_dim, sym_factor=sf2)
            if (
                h_mat is not None
                and h_mat not in excluded_steps
                and h_mat not in used_steps
            )
            else None
        )
        if concat_info is not None:
            cb0, cb1, phi_w = concat_info
            is_concat_cand = True
            stk: list[int] = [cb0, cb1]
            phi_steps: set[int] = set(h_chain)
            visited: set[int] = set(h_chain)
            if (
                _sel_tile_m_any(
                    16, phi_w, d_out, h2_s=h2_dim, sym_s=sym2, gate_mode_s="concat_gate"
                )
                is None
            ):
                continue
        else:
            cb0, cb1, phi_w = -1, -1, h2_dim
            is_concat_cand = False
            stk = [h_root]
            phi_steps = set()
            visited = set()
            if _sel_tile_m_any(16, phi_w, d_out, sym_s=sym2) is None:
                continue

        found_g1s: set[int] = set()
        found_split_g1s: dict[int, list[tuple[int, int]]] = {}
        ext_ins: set[int] = set()
        ok_walk = True

        while stk:
            cur = stk.pop()
            if cur in visited:
                continue
            visited.add(cur)
            if len(phi_steps) > hw_budget.max_phi_steps:
                ok_walk = False
                break
            if cur in excluded_steps:
                ok_walk = False
                break
            if cur in used_steps:
                # A step saved to HBM by an earlier fused TileCrossGemmRegion
                # (e.g. forward Z_saved or H_saved consumed by backward/next layer)
                # is a valid external tensor input!
                if (
                    cur in hbm_kept_used
                    and plan.steps[cur].node.spec.dtype == "float32"
                    and _sym_product(sym_shapes[cur])
                    in (SymDim(sym2, sf2 * phi_w), SymDim(sym2, sf2))
                ):
                    ext_ins.add(cur)
                    continue
                ok_walk = False
                break
            if cur in parsed_gemms and cur != g2:
                g1_sym, g1_sf, g1_op = parsed_gemms[cur]
                if g1_sym == sym2 and g1_sf == sf2 and g1_op.n_dim == phi_w:
                    found_g1s.add(cur)
                    continue
                # Otherwise treat as an external dynamic input tensor (width phi_w or 1).
                if plan.steps[cur].node.spec.dtype == "float32" and _sym_product(
                    sym_shapes[cur]
                ) in (SymDim(sym2, sf2 * phi_w), SymDim(sym2, sf2)):
                    ext_ins.add(cur)
                    continue
                ok_walk = False
                break
            st_c = plan.steps[cur]
            op_c = st_c.node.op
            if cur in uniform_constants:
                continue
            if not is_dynamic_step[cur]:
                # Static scalar or 1D broadcast/bias vector of width phi_w.
                if cur in static_offsets and int(
                    _sym_product(sym_shapes[cur]).factor
                ) in (1, phi_w):
                    ext_ins.add(cur)
                    continue
                if (
                    op_c in ("broadcast", "reshape", "stop_gradient")
                    and len(st_c.inputs) == 1
                ):
                    phi_steps.add(cur)
                    stk.append(st_c.inputs[0])
                    continue
                ok_walk = False
                break
            # Dynamic node: must be either an eligible lane-private pointwise op,
            # a contiguous inner slice (for split_gate or reading saved 2H buffers),
            # or an external pre-computed input of matching (sym2, sf2 * phi_w) or (sym2, sf2).
            sh_c = sym_shapes[cur]
            prod_c = _sym_product(sh_c)
            if prod_c not in (SymDim(sym2, sf2 * phi_w), SymDim(sym2, sf2)):
                ok_walk = False
                break
            sym_ax_c = _leading_sym_axis(sh_c, sym2)
            if sym_ax_c is None:
                ok_walk = False
                break
            # Allow both flattened `(sym2 * sf2, phi_w)` and unflattened
            # `(sym2, ..., sf2_sub, phi_w)` layouts as long as the leading
            # dynamic product equals `(sym2, sf2 * w_per_row)` cleanly.
            if sh_c[sym_ax_c].factor > sf2 or (sf2 % int(sh_c[sym_ax_c].factor)) != 0:
                ok_walk = False
                break
            if op_c == "slice" and prod_c == SymDim(sym2, sf2 * phi_w):
                sl_info = _match_contiguous_inner_slice(
                    cur, sym2, phi_w, sym_factor=sf2
                )
                if sl_info is None:
                    ok_walk = False
                    break
                src_mat, src_w, col_lo = sl_info
                if src_mat in excluded_steps:
                    ok_walk = False
                    break
                if (
                    not is_concat_cand
                    and ((simt_fp32 and phi_w >= 8) or (phi_w % 16) == 0)
                    and src_w == 2 * phi_w
                    and col_lo in (0, phi_w)
                    and src_mat in parsed_gemms
                    and src_mat != g2
                    and src_mat not in used_steps
                    and parsed_gemms[src_mat][0] == sym2
                    and parsed_gemms[src_mat][1] == sf2
                    and parsed_gemms[src_mat][2].n_dim == 2 * phi_w
                ):
                    # Candidate split-gate producer G1 (2*H -> H via half slices).
                    phi_steps.add(cur)
                    found_split_g1s.setdefault(src_mat, []).append((cur, col_lo))
                    continue
                # External sliced dynamic tensor (e.g. backward reading saved forward Z[2*H]).
                if sf2 > 1:
                    ok_walk = False
                    break
                if src_mat in used_steps and src_mat not in hbm_kept_used:
                    ok_walk = False
                    break
                phi_steps.add(cur)
                ext_ins.add(src_mat)
                continue
            if op_c in _TILE_PHI_OPS and not st_c.node.spec.symmetries:
                # Allow h_root / h_mat (via save_h) and up to 1 escaping Phi
                # intermediate (via phi_save_step) to be in output_step_set;
                # additional escapes are rejected or demoted below.
                phi_steps.add(cur)
                for ch in st_c.inputs:
                    stk.append(ch)
            else:
                # External runtime tensor (e.g. input, gather, reduce, earlier op).
                if st_c.virtual:
                    ok_walk = False
                    break
                ext_ins.add(cur)

        if not ok_walk:
            continue

        # Select gate_mode and producer GEMM g1.
        gate_mode: typing.Literal["standard", "split_gate", "concat_gate"]
        g1_slice_lo: tuple[int, ...] = ()
        g1_slice_hi: tuple[int, ...] = ()
        if is_concat_cand:
            if not found_g1s:
                continue
            gate_mode = "concat_gate"
            g1 = max(found_g1s)
            for earlier_g in found_g1s:
                if earlier_g != g1:
                    ext_ins.add(earlier_g)
        elif found_g1s:
            gate_mode = "standard"
            g1 = max(found_g1s)
            for earlier_g in found_g1s:
                if earlier_g != g1:
                    ext_ins.add(earlier_g)
            for sp_g in found_split_g1s:
                ext_ins.add(sp_g)
        elif found_split_g1s:
            gate_mode = "split_gate"
            g1 = max(found_split_g1s)
            for sp_g in found_split_g1s:
                if sp_g != g1:
                    ext_ins.add(sp_g)
            sl_pairs = found_split_g1s[g1]
            g1_slice_lo = tuple(sorted(s for s, lo in sl_pairs if lo == 0))
            g1_slice_hi = tuple(sorted(s for s, lo in sl_pairs if lo == phi_w))
            if not g1_slice_lo and not g1_slice_hi:
                continue
        else:
            continue

        _, _, op1 = parsed_gemms[g1]
        k_in = op1.k_dim
        h1_dim = op1.n_dim
        tile_m_res = _sel_tile_m_any(
            k_in, h1_dim, d_out, h2_s=h2_dim, sym_s=sym2, gate_mode_s=gate_mode
        )
        if tile_m_res is None or op1.weight_step not in static_offsets:
            continue
        (bm_small, bm_large), use_nk_tiled = tile_m_res
        x_unw, _ = _unwrap_nonvirt_chain(op1.in_step)
        if x_unw is None or plan.steps[x_unw].node.spec.dtype != "float32":
            continue
        if x_unw in excluded_steps:
            continue

        # Check whether the final Phi output (h_mat / virtual reshape wrapper
        # h_chain) has external consumers (e.g. dW2 = H^T @ dY in training or
        # residual skip connections). If so, keep it inside Phi and materialize
        # val_h to HBM via save_h=True!
        h_ext_cons: set[int] = set()
        h_virt_keep: set[int] = set()
        if h_mat is not None and h_mat != g1 and h_mat in phi_steps:
            for hc in h_chain:
                if hc not in phi_steps:
                    continue
                ext_c = {c for c in consumers[hc] if c not in phi_steps and c != g2}
                if hc in output_step_set:
                    ext_c.add(-1)
                if ext_c:
                    h_ext_cons.update(ext_c)
                    if plan.steps[hc].virtual:
                        h_virt_keep.add(hc)
        save_h = False
        h_save_step = -1
        h_ext_nonvirt: set[int] = set()
        if h_ext_cons:
            h_ext_nonvirt = _nonvirt_consumers(h_ext_cons, phi_steps | {g2})
            if h_mat is None or h_mat in excluded_steps:
                continue
            save_h = True
            h_save_step = h_mat

        # Refine phi_steps: any non-virtual step outside h_chain (or h_chain when
        # save_h is False) with a consumer outside (phi_steps | {g2}) cannot be
        # absorbed -> demote it to ext_ins (aborting if it depends on g1!).
        # Virtual steps that do NOT depend on g1 (e.g. shared clamp/sigmoid/slice
        # expressions in 2nd-order AD) can be freely inlined in registers without
        # demotion; simply keep externally-referenced virtual steps out of
        # absorbed_steps so other kernels still inline them cleanly.
        protected_h_outputs = h_chain_set if save_h else frozenset()
        g1_slice_set = frozenset(g1_slice_lo) | frozenset(g1_slice_hi)

        def _is_virt_g1_view(u_s: int) -> bool:
            cur_v = u_s
            while plan.steps[cur_v].virtual:
                if cur_v in g1_slice_set:
                    return True
                op_v = plan.steps[cur_v].node.op
                if (
                    op_v in ("reshape", "stop_gradient")
                    and len(plan.steps[cur_v].inputs) == 1
                ):
                    cur_v = plan.steps[cur_v].inputs[0]
                    continue
                return False
            return False

        dep_on_g1: dict[int, bool] = {g1: True}
        for u in sorted(phi_steps):
            dep_on_g1[u] = any(dep_on_g1.get(ch, False) for ch in plan.steps[u].inputs)

        # Allow saving up to 1 escaping non-virtual Phi intermediate (e.g.
        # biased pre-activation ``Z_b = Z + b`` needed by backward activation
        # derivatives) directly to HBM from registers instead of aborting the
        # entire 2-GEMM fusion.
        phi_save_step = -1
        phi_virt_keep: set[int] = set()
        direct_g1_escapes: list[int] = []
        for u in sorted(phi_steps):
            if u in protected_h_outputs or not dep_on_g1.get(u, False):
                continue
            has_direct_ext = u in output_step_set or any(
                c not in phi_steps and c != g2 for c in consumers[u]
            )
            if has_direct_ext and not (plan.steps[u].virtual and _is_virt_g1_view(u)):
                direct_g1_escapes.append(u)
        if direct_g1_escapes:
            esc_mats: set[int] = set()
            esc_virts: set[int] = set()
            esc_ok = True
            for u_e in direct_g1_escapes:
                u_m, u_chain = _unwrap_nonvirt_chain(u_e)
                if (
                    u_m is None
                    or u_m not in phi_steps
                    or u_m == g1
                    or u_m == h_save_step
                    or u_m in excluded_steps
                    or plan.steps[u_m].node.spec.dtype != "float32"
                    or _sym_product(sym_shapes[u_m]) != SymDim(sym2, sf2 * phi_w)
                ):
                    esc_ok = False
                    break
                esc_mats.add(u_m)
                for uc in u_chain:
                    if uc != u_m and plan.steps[uc].virtual:
                        esc_virts.add(uc)
            if esc_ok and len(esc_mats) == 1:
                phi_save_step = next(iter(esc_mats))
                phi_virt_keep = esc_virts
                protected_h_outputs = protected_h_outputs | {phi_save_step} | esc_virts

        demoted: set[int] = set()
        shared_virt_keep: set[int] = set()
        changed_d = True
        while changed_d:
            changed_d = False
            for u in list(phi_steps):
                if u in demoted or u in protected_h_outputs or u in shared_virt_keep:
                    continue
                has_ext_c = u in output_step_set or any(
                    (c not in phi_steps or c in demoted or c in shared_virt_keep)
                    and c != g2
                    for c in consumers[u]
                )
                if not has_ext_c:
                    continue
                if plan.steps[u].virtual and (
                    not dep_on_g1.get(u, False) or _is_virt_g1_view(u)
                ):
                    shared_virt_keep.add(u)
                    changed_d = True
                    continue
                demoted.add(u)
                changed_d = True
        # Check if any demoted step transitively depends on g1 -> if so, abort this chain
        # (an intermediate of Phi escapes to an external consumer!).
        if any(dep_on_g1.get(u, False) for u in demoted):
            continue
        # Remove demoted steps (and any non-g1-dependent steps only feeding demoted)
        # from phi_steps and record non-virtual demoted boundary steps in ext_ins.
        if demoted:
            phi_steps -= demoted
            new_phi: set[int] = set()
            new_ext: set[int] = set()
            if is_concat_cand:
                new_phi.update(h_chain)
                stk2: list[int] = [cb0, cb1]
                vis2: set[int] = set(h_chain)
            else:
                stk2 = [h_root]
                vis2 = set()
            ok2 = True
            while stk2:
                cur = stk2.pop()
                if cur in vis2 or cur == g1 or cur in uniform_constants:
                    continue
                vis2.add(cur)
                if cur in demoted or cur in ext_ins:
                    if plan.steps[cur].virtual:
                        ok2 = False
                        break
                    new_ext.add(cur)
                    continue
                if cur in phi_steps:
                    new_phi.add(cur)
                    if plan.steps[cur].node.op == "slice":
                        sl_info2 = _match_contiguous_inner_slice(
                            cur, sym2, phi_w, sym_factor=sf2
                        )
                        if sl_info2 is None:
                            ok2 = False
                            break
                        if sl_info2[0] != g1:
                            new_ext.add(sl_info2[0])
                        continue
                    for ch in plan.steps[cur].inputs:
                        stk2.append(ch)
                else:
                    if plan.steps[cur].virtual:
                        ok2 = False
                        break
                    new_ext.add(cur)
            if not ok2:
                continue
            phi_steps = new_phi
            ext_ins = new_ext
            if gate_mode == "split_gate":
                g1_slice_lo = tuple(s for s in g1_slice_lo if s in phi_steps)
                g1_slice_hi = tuple(s for s in g1_slice_hi if s in phi_steps)
                if not g1_slice_lo and not g1_slice_hi:
                    continue

        # Require all external consumers of g1, h_mat, phi_save_step, and g2 to
        # execute strictly after anchor_step so topological order is preserved.
        g1_ext_cons = _nonvirt_consumers(
            consumers[g1], (phi_steps - shared_virt_keep) | {g2}
        )
        phi_save_ext_nonvirt: set[int] = set()
        if phi_save_step >= 0:
            ps_raw = set(consumers[phi_save_step])
            for pv in phi_virt_keep:
                ps_raw.update(consumers[pv])
            if phi_save_step in output_step_set or any(
                pv in output_step_set for pv in phi_virt_keep
            ):
                ps_raw.add(-1)
            phi_save_ext_nonvirt = _nonvirt_consumers(
                ps_raw, (phi_steps - shared_virt_keep - phi_virt_keep) | {g2}
            )
        g2_ext_cons = _nonvirt_consumers(consumers[g2], phi_steps | {g2})
        all_ext_cons = g1_ext_cons | h_ext_nonvirt | phi_save_ext_nonvirt | g2_ext_cons
        dyn_ext_ins = [e for e in sorted(ext_ins) if is_dynamic_step[e]]
        all_kernel_ins = (
            x_unw,
            op1.weight_step,
            op2.weight_step,
            *ext_ins,
        )
        max_in_step = max(all_kernel_ins)

        absorbed_cand = (
            ({g1, g2} | phi_steps) - h_virt_keep - phi_virt_keep - shared_virt_keep
        )
        min_ext_cons = min((c for c in all_ext_cons if c != -1), default=10**9)
        if g2 < min_ext_cons:
            anchor_step = g2
        else:
            # When an external consumer (e.g. a sibling weight-gradient GEMM)
            # reads H before G2 in the original topological order, anchor the
            # fused kernel at the latest absorbed step strictly between
            # max_in_step and min_ext_cons so both H and G2 are produced before
            # any consumer reads them while preserving topological order.
            # Never pick a virtual or excluded step as anchor_step: the main
            # emission loop skips virtual/elided steps before dispatching
            # tile_gemm_by_anchor, which would otherwise drop the fused kernel.
            valid_anchors = [
                s
                for s in absorbed_cand
                if max_in_step < s < min_ext_cons
                and not plan.steps[s].virtual
                and s not in excluded_steps
            ]
            if not valid_anchors:
                continue
            anchor_step = max(valid_anchors)

        # Every external input to phi must be produced strictly before anchor_step.
        if len(dyn_ext_ins) > 6:
            continue
        if any(
            e >= anchor_step
            or e in excluded_steps
            or (e in used_steps and e not in hbm_kept_used)
            or plan.steps[e].virtual
            or plan.steps[e].node.spec.dtype != "float32"
            for e in dyn_ext_ins
        ):
            continue
        if max_in_step >= anchor_step:
            continue
        # Allow expanded register-budget phi chains only when there are zero
        # dynamic external inputs; otherwise each dynamic external read inside
        # the MMA register layout incurs 4x uncoalesced L2 sector amplification
        # and amplifies register pressure across the 32x-unrolled pointwise loop.
        eff_max_phi = (
            hw_budget.max_phi_steps
            if not dyn_ext_ins
            else min(40, hw_budget.max_phi_steps)
        )
        if len(phi_steps) > eff_max_phi:
            continue
        save_z = bool(g1_ext_cons)
        # Never bridge across a forward-output -> backward-input boundary
        # (saving an intermediate Phi value while also consuming external
        # dynamic inputs); leave such pairs for FusedStaticChain forward and
        # backward structural bridges.
        if phi_save_step >= 0 and dyn_ext_ins:
            continue
        # Joint dual-save fusion: when BOTH pre-activation Z and post-activation
        # H escape to external consumers (common in forward and backward
        # second-order E+F training), allow up to 2 dynamic external inputs
        # (e.g. backward `dZ = dH * phi'(Z)` reading forward `Z`) and cap total
        # intermediate HBM saves at 2 so register/bandwidth overhead stays bounded.
        if (
            save_z
            and save_h
            and (
                not phi_steps
                or h_save_step == g1
                or len(dyn_ext_ins) > 2
                or (use_nk_tiled and bool(dyn_ext_ins))
            )
        ):
            continue
        if phi_save_step >= 0 and (
            (int(save_z) + int(save_h) + 1) > 2 or len(dyn_ext_ins) > 2
        ):
            continue
        # Keep externally-referenced virtual wrappers / shared virtual ops out
        # of absorbed_steps so downstream consumers still alias/inline them cleanly.
        absorbed = frozenset(
            ({g1, g2} | phi_steps) - h_virt_keep - phi_virt_keep - shared_virt_keep
        )
        if anchor_step not in absorbed:
            continue
        if absorbed & used_steps:
            continue
        if op1.in_step in absorbed or op2.weight_step in absorbed:
            continue
        # Require all steps inside phi_steps to be float32 or bool (for where masks).
        if any(
            plan.steps[u].node.spec.dtype not in ("float32", "bool") for u in phi_steps
        ):
            continue
        # Check that g1 -> phi -> g2 actually saves HBM or launches:
        # Either save_z is False (eliminates Z) or H >= 32 (eliminates H read + launch).
        if save_z and max(h1_dim, h2_dim) < 32 and not phi_steps:
            continue
        if x_unw >= g1:
            continue

        ordered_phi = tuple(sorted(phi_steps))
        reg = TileCrossGemmRegion(
            region_id=len(regions),
            sym_name=sym2,
            gemm1=TileGemmOp(
                gemm_step=op1.gemm_step,
                in_step=x_unw,
                weight_step=op1.weight_step,
                k_dim=op1.k_dim,
                n_dim=op1.n_dim,
                weight_transposed=op1.weight_transposed,
                coeff=op1.coeff,
            ),
            pointwise=TilePointwiseStage(
                steps=ordered_phi,
                in_step=g1,
                out_step=h_root,
                ext_inputs=tuple(sorted(ext_ins)),
                width=phi_w,
                gate_mode=gate_mode,
                g1_slice_lo_steps=g1_slice_lo,
                g1_slice_hi_steps=g1_slice_hi,
                concat_branches=(cb0, cb1),
            ),
            gemm2=op2,
            save_z=save_z,
            save_h=save_h,
            h_save_step=h_save_step,
            bm_small=bm_small,
            bm_large=bm_large,
            absorbed_steps=absorbed,
            first_step=g1,
            anchor_step=anchor_step,
            sym_factor=sf2,
            nk_tiled=use_nk_tiled,
            phi_save_step=phi_save_step,
        )
        regions.append(reg)
        used_steps.update(absorbed)
        hbm_kept_used.update(reg.hbm_output_steps)

    return regions


def emit_tile_cross_gemm_helpers(*, prefix: str, use_bf16: bool) -> str:
    """Emit shared sm_80+ ldmatrix + mma.sync.aligned.m16n8k16 PTX helpers."""
    mma_inst = (
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
        if use_bf16
        else "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
    )
    return f"""
__device__ __forceinline__ void {prefix}tile_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%0, %1, %2, %3}}, [%4];\\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
#else
  r0 = r1 = r2 = r3 = 0u;
#endif
}}
__device__ __forceinline__ void {prefix}tile_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%0, %1, %2, %3}}, [%4];\\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
#else
  r0 = r1 = r2 = r3 = 0u;
#endif
}}
__device__ __forceinline__ void {prefix}tile_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "{mma_inst} "
      "{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}}
"""


def emit_tile_cross_gemm_kernel(
    reg: TileCrossGemmRegion,
    *,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_ids: typing.Mapping[str, int],
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    table_offsets: typing.Mapping[int, int],
    mutable_static_steps: frozenset[int],
    dyn_slot_id: typing.Mapping[int, int],
    fp16_dyn_steps: frozenset[int],
    fp16_weight_map: typing.Mapping[int, tuple[int, int]],
    node_invariant_widths: typing.Mapping[int, int],
    use_bf16: bool,
    prefix: str,
) -> tuple[str, str, tuple[typing.Any, ...], tuple[typing.Any, ...]]:
    """Emit one fused 2-GEMM BF16/FP16 Tensor Core kernel + launch statement.

    Returns ``(kernel_def, launch_stmt, write_keys, read_keys)``.
    """
    el_ty = "__nv_bfloat16" if use_bf16 else "__half"
    f_to_el = "__float2bfloat16" if use_bf16 else "__float2half_rn"
    el_to_f = "__bfloat162float" if use_bf16 else "__half2float"

    g1 = reg.gemm1
    g2 = reg.gemm2
    pw = reg.pointwise
    k1 = g1.k_dim
    h1 = g1.n_dim
    h2 = g2.k_dim
    phi_w = pw.width
    d2 = g2.n_dim
    gate_mode = pw.gate_mode

    k1_pad = ((k1 + 15) // 16) * 16
    h1_pad = ((h1 + 15) // 16) * 16
    h2_pad = ((h2 + 15) // 16) * 16
    d2_pad = ((d2 + 15) // 16) * 16
    z_is_lp = reg.save_z and (g1.gemm_step in fp16_dyn_steps)
    h_is_lp = reg.save_h and (reg.h_save_step in fp16_dyn_steps)
    y_is_lp = g2.gemm_step in fp16_dyn_steps
    act_stride = (
        max(
            k1_pad,
            h1_pad if z_is_lp else 0,
            h2_pad,
            d2_pad if y_is_lp else 0,
        )
        + 8
    )
    w1_stride = h1_pad + 8
    w2_stride = d2_pad + 8
    sm_w_elems = max(k1_pad * w1_stride, h2_pad * w2_stride)
    h1_tiles8 = h1_pad // 8
    h1_pairs16 = h1_pad // 16
    phi_tiles8 = phi_w // 8 if gate_mode != "standard" else h1_tiles8
    d2_tiles8 = d2_pad // 8
    d2_pairs16 = d2_pad // 16

    # Collect all dynamic slots read/written by this TileCrossGemmRegion.
    x_step = g1.in_step
    z_step = g1.gemm_step
    y_step = g2.gemm_step
    x_sl = dyn_slot_id[x_step]
    y_sl = dyn_slot_id[y_step]
    z_sl = dyn_slot_id[z_step] if reg.save_z else -1
    h_sl = dyn_slot_id[reg.h_save_step] if reg.save_h else -1
    phi_save_s = reg.phi_save_step
    phi_sl = dyn_slot_id[phi_save_s] if phi_save_s >= 0 else -1
    phi_is_lp = (phi_save_s >= 0) and (phi_save_s in fp16_dyn_steps)

    ext_dyn_slots: set[int] = {x_sl, y_sl}
    read_keys: set[typing.Any] = {x_sl}
    write_keys: set[typing.Any] = {y_sl}
    if reg.save_z:
        ext_dyn_slots.add(z_sl)
        write_keys.add(z_sl)
    if reg.save_h:
        ext_dyn_slots.add(h_sl)
        write_keys.add(h_sl)
    if phi_save_s >= 0:
        ext_dyn_slots.add(phi_sl)
        write_keys.add(phi_sl)
    for w_s in (g1.weight_step, g2.weight_step):
        if w_s in mutable_static_steps:
            sz_w = int(_sym_product(sym_shapes[w_s]).factor) * int(
                plan.steps[w_s].node.spec.itemsize
            )
            read_keys.add(("static", static_offsets[w_s], static_offsets[w_s] + sz_w))
    for e_s in pw.ext_inputs:
        if e_s in dyn_slot_id:
            sl_e = dyn_slot_id[e_s]
            ext_dyn_slots.add(sl_e)
            read_keys.add(sl_e)
        elif e_s in mutable_static_steps:
            sz_e = int(_sym_product(sym_shapes[e_s]).factor) * int(
                plan.steps[e_s].node.spec.itemsize
            )
            read_keys.add(("static", static_offsets[e_s], static_offsets[e_s] + sz_e))

    sorted_slots = sorted(ext_dyn_slots)
    slot_params = "".join(f", size_t dyn_off_{sl}" for sl in sorted_slots)
    slot_args = "".join(f", ctx->dyn_offsets[{sl}]" for sl in sorted_slots)
    has_fp16_wt = (g1.weight_step in fp16_weight_map) or (
        g2.weight_step in fp16_weight_map
    )
    wt16_param = (
        ", const uint8_t* __restrict__ fp16_weights_arena" if has_fp16_wt else ""
    )
    wt16_arg = ", ctx->fp16_weights_arena" if has_fp16_wt else ""

    # Weight cooperative loader generator: loads op(W) of logical shape [K_real, N_real]
    # into sm_w[K_pad, W_STRIDE] with zero-padding on out-of-bounds K/N entries.
    def _emit_w_load(
        w_step: int,
        k_real: int,
        n_real: int,
        k_p: int,
        n_p: int,
        w_str: int,
        transposed: bool,
    ) -> str:
        use_w16 = w_step in fp16_weight_map
        if use_w16:
            w_off = fp16_weight_map[w_step][0]
            ptr_expr = (
                f"reinterpret_cast<const {el_ty}*>(fp16_weights_arena + {w_off}ULL)"
            )
        else:
            w_off = static_offsets[w_step]
            ptr_expr = f"reinterpret_cast<const float*>(static_arena + {w_off}ULL)"
        src_idx = f"c * {k_real} + r" if transposed else f"r * {n_real} + c"
        is_mut_w = w_step in mutable_static_steps
        if use_w16:
            ld_val = f"__ldg(w_ptr + ({src_idx}))"
        elif is_mut_w:
            ld_val = f"{f_to_el}(w_ptr[{src_idx}])"
        else:
            ld_val = f"{f_to_el}(__ldg(w_ptr + ({src_idx})))"
        return (
            f"  {{\n"
            f"    const auto* __restrict__ w_ptr = {ptr_expr};\n"
            f"    for (int idx = tid; idx < {k_p * n_p}; idx += THREADS) {{\n"
            f"      const int r = idx / {n_p};\n"
            f"      const int c = idx - r * {n_p};\n"
            f"      sm_w[r * {w_str} + c] = (r < {k_real} && c < {n_real}) ? {ld_val} : {f_to_el}(0.0f);\n"
            f"    }}\n"
            f"  }}"
        )

    w1_load_code = _emit_w_load(
        g1.weight_step, k1, h1, k1_pad, h1_pad, w1_stride, g1.weight_transposed
    )
    w2_load_code = _emit_w_load(
        g2.weight_step, h2, d2, h2_pad, d2_pad, w2_stride, g2.weight_transposed
    )

    # Cooperative input X loader: loads [valid_m, K_in] -> sm_act[BM, ACT_STRIDE].
    # Uses vectorized 64-bit (4 x BF16/FP16) coalesced loads whenever K_in % 4 == 0.
    x_is_lp = x_step in fp16_dyn_steps
    if x_is_lp and (k1 % 4) == 0 and k1 == k1_pad:
        k1_v4 = k1 // 4
        x_load_code = (
            f"  {{\n"
            f"    const uint2* __restrict__ x_v4 = reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{x_sl});\n"
            f"    const uint2 z_v4 = make_uint2(0u, 0u);\n"
            f"    for (int idx = tid; idx < BM * {k1_v4}; idx += THREADS) {{\n"
            f"      const int r = idx / {k1_v4};\n"
            f"      const int c4 = idx - r * {k1_v4};\n"
            f"      *reinterpret_cast<uint2*>(&sm_act[r * {act_stride} + c4 * 4]) = "
            f"(r < valid_m) ? __ldg(x_v4 + static_cast<size_t>(blk_m0 + r) * {k1_v4}ULL + c4) : z_v4;\n"
            f"    }}\n"
            f"  }}"
        )
    else:
        x_ptr_expr = (
            f"reinterpret_cast<const {el_ty}*>(dyn_arena + dyn_off_{x_sl})"
            if x_is_lp
            else f"reinterpret_cast<const float*>(dyn_arena + dyn_off_{x_sl})"
        )
        x_ld_val = (
            f"__ldg(x_ptr + static_cast<size_t>(blk_m0 + r) * {k1}ULL + c)"
            if x_is_lp
            else f"{f_to_el}(__ldg(x_ptr + static_cast<size_t>(blk_m0 + r) * {k1}ULL + c))"
        )
        x_load_code = (
            f"  {{\n"
            f"    const auto* __restrict__ x_ptr = {x_ptr_expr};\n"
            f"    for (int idx = tid; idx < BM * {k1_pad}; idx += THREADS) {{\n"
            f"      const int r = idx / {k1_pad};\n"
            f"      const int c = idx - r * {k1_pad};\n"
            f"      sm_act[r * {act_stride} + c] = (r < valid_m && c < {k1}) ? {x_ld_val} : {f_to_el}(0.0f);\n"
            f"    }}\n"
            f"  }}"
        )

    # Helper to emit a 100%-coalesced cooperative SMEM -> HBM lowp tile stream.
    def _emit_coalesced_smem_store_lp(dst_slot: int, width: int) -> str:
        if (width % 4) == 0:
            w_v4 = width // 4
            return (
                f"  {{\n"
                f"    uint2* __restrict__ dst_v4 = reinterpret_cast<uint2*>(dyn_arena + dyn_off_{dst_slot});\n"
                f"    for (int idx = tid; idx < valid_m * {w_v4}; idx += THREADS) {{\n"
                f"      const int r = idx / {w_v4};\n"
                f"      const int c4 = idx - r * {w_v4};\n"
                f"      dst_v4[static_cast<size_t>(blk_m0 + r) * {w_v4}ULL + c4] = "
                f"*reinterpret_cast<const uint2*>(&sm_act[r * {act_stride} + c4 * 4]);\n"
                f"    }}\n"
                f"  }}"
            )
        return (
            f"  {{\n"
            f"    {el_ty}* __restrict__ dst_p = reinterpret_cast<{el_ty}*>(dyn_arena + dyn_off_{dst_slot});\n"
            f"    for (int idx = tid; idx < valid_m * {width}; idx += THREADS) {{\n"
            f"      const int r = idx / {width};\n"
            f"      const int c = idx - r * {width};\n"
            f"      dst_p[static_cast<size_t>(blk_m0 + r) * {width}ULL + c] = sm_act[r * {act_stride} + c];\n"
            f"    }}\n"
            f"  }}"
        )

    # Compile arbitrary pointwise DAG Phi(node_i, col_c, ...) -> float(s).
    phi_lines: list[str] = []
    if gate_mode == "split_gate":
        lvars_phi: dict[int, str] = {}
        for s_lo in pw.g1_slice_lo_steps:
            lvars_phi[s_lo] = "val_z0"
        for s_hi in pw.g1_slice_hi_steps:
            lvars_phi[s_hi] = "val_z1"
        skip_phi = set(pw.g1_slice_lo_steps) | set(pw.g1_slice_hi_steps)
    else:
        lvars_phi = {z_step: "val_z"}
        skip_phi = set()
    if gate_mode == "concat_gate":
        cur_c = pw.out_step
        while plan.steps[cur_c].virtual:
            skip_phi.add(cur_c)
            cur_c = plan.steps[cur_c].inputs[0]
        skip_phi.add(cur_c)

    phi_tmp = [0]
    pw_step_set = set(pw.steps)

    def _emit_phi_step(s_p: int) -> str:
        if s_p in lvars_phi:
            return lvars_phi[s_p]
        _sh_sp = sym_shapes[s_p]
        _sf_div = reg.sym_factor if any(not d.is_static for d in _sh_sp) else 1
        w_sp = int(_sym_product(_sh_sp).factor) // max(1, _sf_div)
        loc_v = "0u" if w_sp == 1 else "col_c"
        pre_p, val_p = _emit_step_compute_stmt(
            s_p,
            loc_v,
            plan=plan,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            table_offsets=table_offsets,
            mutable_static_steps=mutable_static_steps,
            dyn_slot_id=dyn_slot_id,
            smem_offsets=None,
            node_var="node_i",
            node_sym=reg.sym_name,
            local_vars=lvars_phi,
            node_invariant_widths=node_invariant_widths,
            fp16_dyn_steps=fp16_dyn_steps,
            lowp_is_bf16=use_bf16,
            force_i32=True,
            tmp_counter=phi_tmp,
        )
        for pl in pre_p:
            phi_lines.append(f"    {pl}")
        v_ty = "bool" if plan.steps[s_p].node.spec.dtype == "bool" else "float"
        v_nm = f"reg_s{s_p}"
        phi_lines.append(f"    const {v_ty} {v_nm} = {val_p};")
        if s_p == phi_save_s:
            if phi_is_lp:
                phi_lines.append(
                    f"    reinterpret_cast<{el_ty}*>(dyn_arena + dyn_off_{phi_sl})"
                    f"[static_cast<size_t>(node_i) * {phi_w}ULL + col_c] = {f_to_el}({v_nm});"
                )
            else:
                phi_lines.append(
                    f"    reinterpret_cast<float*>(dyn_arena + dyn_off_{phi_sl})"
                    f"[static_cast<size_t>(node_i) * {phi_w}ULL + col_c] = {v_nm};"
                )
        lvars_phi[s_p] = v_nm
        return v_nm

    # CSE / hoist external dynamic tensor loads (and virtual slice views of
    # external dynamic tensors) across ALL steps in pw.steps (including virtual
    # fused arithmetic steps) so each unique (slot, col_expr) is loaded once
    # per element instead of repeatedly inside compound AD expressions.
    _seen_ext_loads: dict[tuple[typing.Any, ...], str] = {}
    for s_p in pw.steps:
        if s_p in skip_phi:
            continue
        for inp_s in plan.steps[s_p].inputs:
            if inp_s in lvars_phi:
                continue
            if inp_s in pw_step_set:
                if not plan.steps[inp_s].virtual:
                    continue
                cur_v = inp_s
                slice_sig: list[typing.Any] = []
                peel_ok = True
                while plan.steps[cur_v].virtual:
                    st_v = plan.steps[cur_v]
                    if st_v.node.op == "slice" and len(st_v.inputs) == 1:
                        slice_sig.append(("slice", tuple(st_v.node.attrs["ranges"])))
                        cur_v = st_v.inputs[0]
                    elif (
                        st_v.node.op in ("reshape", "stop_gradient")
                        and len(st_v.inputs) == 1
                    ):
                        cur_v = st_v.inputs[0]
                    else:
                        peel_ok = False
                        break
                if (
                    peel_ok
                    and cur_v not in pw_step_set
                    and cur_v not in lvars_phi
                    and cur_v in dyn_slot_id
                    and plan.steps[inp_s].node.spec.dtype in ("float32", "bool")
                ):
                    w_iv = int(_sym_product(sym_shapes[inp_s]).factor)
                    if w_iv in (1, phi_w):
                        sig_k = ("v", cur_v, w_iv, tuple(slice_sig))
                        if sig_k in _seen_ext_loads:
                            lvars_phi[inp_s] = _seen_ext_loads[sig_k]
                        else:
                            v_nm = _emit_phi_step(inp_s)
                            _seen_ext_loads[sig_k] = v_nm
            elif inp_s in dyn_slot_id and plan.steps[inp_s].node.spec.dtype in (
                "float32",
                "bool",
            ):
                sh_e = sym_shapes[inp_s]
                sym_ax_e = _leading_sym_axis(sh_e, reg.sym_name)
                if (
                    sym_ax_e is not None
                    and sh_e[sym_ax_e].factor <= reg.sym_factor
                    and (reg.sym_factor % int(sh_e[sym_ax_e].factor)) == 0
                    and (int(_sym_product(sh_e).factor) % reg.sym_factor) == 0
                ):
                    w_e = int(_sym_product(sh_e).factor) // reg.sym_factor
                    if w_e in (1, phi_w):
                        sig_k = ("d", inp_s, w_e)
                        if sig_k in _seen_ext_loads:
                            lvars_phi[inp_s] = _seen_ext_loads[sig_k]
                        else:
                            sl_e = dyn_slot_id[inp_s]
                            loc_e = "0u" if w_e == 1 else "col_c"
                            v_ty = (
                                "bool"
                                if plan.steps[inp_s].node.spec.dtype == "bool"
                                else "float"
                            )
                            if inp_s in fp16_dyn_steps:
                                ld_e = (
                                    f"{el_to_f}(__ldg(reinterpret_cast<const {el_ty}*>(dyn_arena + dyn_off_{sl_e})"
                                    f" + static_cast<size_t>(node_i) * {w_e}ULL + ({loc_e})))"
                                )
                            elif v_ty == "bool":
                                ld_e = (
                                    f"(__ldg(reinterpret_cast<const uint8_t*>(dyn_arena + dyn_off_{sl_e})"
                                    f" + static_cast<size_t>(node_i) * {w_e}ULL + ({loc_e})) != 0u)"
                                )
                            else:
                                ld_e = (
                                    f"__ldg(reinterpret_cast<const float*>(dyn_arena + dyn_off_{sl_e})"
                                    f" + static_cast<size_t>(node_i) * {w_e}ULL + ({loc_e}))"
                                )
                            v_nm = f"ext_s{inp_s}"
                            phi_lines.append(f"    const {v_ty} {v_nm} = {ld_e};")
                            lvars_phi[inp_s] = v_nm
                            _seen_ext_loads[sig_k] = v_nm

    for s_p in pw.steps:
        if s_p in skip_phi or plan.steps[s_p].virtual:
            continue
        _emit_phi_step(s_p)

    def _resolve_phi_expr(s_end: int, fallback: str) -> str:
        return _resolve_phi_expr_impl(
            s_end,
            fallback,
            plan=plan,
            lvars_phi=lvars_phi,
            pw_steps=pw.steps,
            emit_phi_step=_emit_phi_step,
        )

    if gate_mode == "concat_gate":
        phi_ret0 = _resolve_phi_expr(pw.concat_branches[0], "val_z")
        phi_ret1 = _resolve_phi_expr(pw.concat_branches[1], "val_z")
        phi_ret_expr = ""
    else:
        phi_ret_expr = _resolve_phi_expr(pw.out_step, "val_z")
        phi_ret0 = phi_ret1 = ""

    def _scale_z(raw_nm: str) -> str:
        return (
            raw_nm
            if g1.coeff == (1, 1)
            else f"({_cuda_lit('float32', g1.coeff)} * {raw_nm})"
        )

    y_scale_expr = (
        "raw_y" if g2.coeff == (1, 1) else f"({_cuda_lit('float32', g2.coeff)} * raw_y)"
    )

    # Coalesced SMEM-staged Phi for non-nk_tiled MMA kernels (standard,
    # split_gate, and concat_gate) whenever Phi accesses dynamic external inputs
    # or writes HBM intermediates directly: eliminates 4x-8x uncoalesced L2
    # sector amplification from MMA's 8-rows/warp register layout and frees
    # acc1 registers before Phi runs by aliasing sm_z with sm_w (disjoint
    # lifetimes between GEMM 1 and W2 load).
    has_dyn_ext_in = any(e_s in dyn_slot_id for e_s in pw.ext_inputs)
    smem_blk_lim = int(getattr(plan.target, "shared_memory_per_block", 49152))
    sm_wz_max_bytes = max(sm_w_elems * 2, reg.bm_large * h1 * 4)
    # Only expand SMEM beyond sm_w when we actually avoid uncoalesced FP32
    # direct stores or escaping Phi saves; when Z and H are already coalesced
    # via lowp sm_act staging, only stage sm_z if it fits inside sm_w with
    # zero occupancy penalty.
    needs_uncoalesced_f32_store = (
        phi_save_s >= 0 or (reg.save_z and not z_is_lp) or (reg.save_h and not h_is_lp)
    )
    fits_in_sm_w = reg.bm_large * h1 * 4 <= sm_w_elems * 2
    use_coalesced_phi = (
        (not reg.nk_tiled)
        and (gate_mode in ("standard", "split_gate", "concat_gate"))
        and (needs_uncoalesced_f32_store or (has_dyn_ext_in and fits_in_sm_w))
        and (reg.bm_large * act_stride * 2 + sm_wz_max_bytes <= smem_blk_lim)
    )

    if use_coalesced_phi:

        def _coal_z_emit(col_e: str, val_e: str) -> str:
            if z_is_lp:
                return (
                    f"reinterpret_cast<{el_ty}*>(dyn_arena + dyn_off_{z_sl})"
                    f"[static_cast<size_t>(node_i) * {h1}ULL + ({col_e})] = {f_to_el}({val_e});"
                )
            return (
                f"reinterpret_cast<float*>(dyn_arena + dyn_off_{z_sl})"
                f"[static_cast<size_t>(node_i) * {h1}ULL + ({col_e})] = {val_e};"
            )

        if reg.save_z and gate_mode == "split_gate":
            coal_z_store = (
                _coal_z_emit("col_c", "val_z0")
                + "\n    "
                + _coal_z_emit(f"col_c + {phi_w}u", "val_z1")
            )
        elif reg.save_z:
            coal_z_store = _coal_z_emit("col_c", "val_z")
        else:
            coal_z_store = ""

        if reg.save_h and h_is_lp:
            coal_h_store = ""
            h_post_sync_store = _emit_coalesced_smem_store_lp(h_sl, h2)
        elif reg.save_h and gate_mode == "concat_gate":
            coal_h_store = (
                f"reinterpret_cast<float*>(dyn_arena + dyn_off_{h_sl})"
                f"[static_cast<size_t>(node_i) * {h2}ULL + col_c] = val_h0;\n    "
                f"reinterpret_cast<float*>(dyn_arena + dyn_off_{h_sl})"
                f"[static_cast<size_t>(node_i) * {h2}ULL + col_c + {phi_w}u] = val_h1;"
            )
            h_post_sync_store = ""
        elif reg.save_h:
            coal_h_store = (
                f"reinterpret_cast<float*>(dyn_arena + dyn_off_{h_sl})"
                f"[static_cast<size_t>(node_i) * {h2}ULL + col_c] = val_h;"
            )
            h_post_sync_store = ""
        else:
            coal_h_store = ""
            h_post_sync_store = ""
        z_stage_code = ""
        z_store_stmt = ""
        h_store_stmt = ""
        if gate_mode == "split_gate":
            coal_phi_loop = f"""  for (int idx = tid; idx < valid_m * {phi_w}; idx += THREADS) {{
    const int r_loc = idx / {phi_w};
    const int c_loc = idx - r_loc * {phi_w};
    const int64_t node_i = blk_m0 + r_loc;
    const unsigned int col_c = static_cast<unsigned int>(c_loc);
    const float val_z0 = sm_z[r_loc * {h1} + c_loc];
    const float val_z1 = sm_z[r_loc * {h1} + {phi_w} + c_loc];
    {coal_z_store}
{chr(10).join(phi_lines)}
    const float val_h = {phi_ret_expr};
    {coal_h_store}
    sm_act[r_loc * {act_stride} + c_loc] = {f_to_el}(val_h);
  }}"""
        elif gate_mode == "concat_gate":
            coal_phi_loop = f"""  for (int idx = tid; idx < valid_m * {phi_w}; idx += THREADS) {{
    const int r_loc = idx / {phi_w};
    const int c_loc = idx - r_loc * {phi_w};
    const int64_t node_i = blk_m0 + r_loc;
    const unsigned int col_c = static_cast<unsigned int>(c_loc);
    const float val_z = sm_z[idx];
    {coal_z_store}
{chr(10).join(phi_lines)}
    const float val_h0 = {phi_ret0};
    const float val_h1 = {phi_ret1};
    {coal_h_store}
    sm_act[r_loc * {act_stride} + c_loc] = {f_to_el}(val_h0);
    sm_act[r_loc * {act_stride} + c_loc + {phi_w}] = {f_to_el}(val_h1);
  }}"""
        else:
            coal_phi_loop = f"""  for (int idx = tid; idx < valid_m * {h1}; idx += THREADS) {{
    const int r_loc = idx / {h1};
    const int c_loc = idx - r_loc * {h1};
    const int64_t node_i = blk_m0 + r_loc;
    const unsigned int col_c = static_cast<unsigned int>(c_loc);
    const float val_z = sm_z[idx];
    {coal_z_store}
{chr(10).join(phi_lines)}
    const float val_h = {phi_ret_expr};
    {coal_h_store}
    sm_act[r_loc * {act_stride} + c_loc] = {f_to_el}(val_h);
  }}"""
        stage2_phi_code = f"""  const int g = lane >> 2;
  const int t = lane & 3;
  const int row0 = wm0 + g;
  const int row1 = wm0 + g + 8;
#pragma unroll
  for (int nt = 0; nt < {h1_tiles8}; ++nt) {{
    const int zc0 = nt * 8 + t * 2;
    if (row0 < valid_m && zc0 < {h1}) {{
      sm_z[row0 * {h1} + zc0] = {_scale_z("acc1[nt][0]")};
      if (zc0 + 1 < {h1}) sm_z[row0 * {h1} + zc0 + 1] = {_scale_z("acc1[nt][1]")};
    }}
    if (row1 < valid_m && zc0 < {h1}) {{
      sm_z[row1 * {h1} + zc0] = {_scale_z("acc1[nt][2]")};
      if (zc0 + 1 < {h1}) sm_z[row1 * {h1} + zc0 + 1] = {_scale_z("acc1[nt][3]")};
    }}
  }}
  __syncthreads();
{coal_phi_loop}
  if (valid_m < BM || {h2} < {h2_pad}) {{
    for (int idx = tid; idx < BM * {h2_pad}; idx += THREADS) {{
      const int r_loc = idx / {h2_pad};
      const int c_loc = idx - r_loc * {h2_pad};
      if (r_loc >= valid_m || c_loc >= {h2}) {{
        sm_act[r_loc * {act_stride} + c_loc] = {f_to_el}(0.0f);
      }}
    }}
  }}"""
    else:
        # Coalesced save_z:
        # - When Z is stored in BF16/FP16 (z_is_lp), stage acc1 -> sm_act -> HBM via
        #   vectorized 64-bit (4 x BF16) coalesced writes right after GEMM 1 while
        #   sm_act is dead, eliminating 8x uncoalesced 2-byte STG.U16 amplification!
        # - When Z is stored in FP32, write directly from registers in apply_phi_store.
        if reg.save_z and z_is_lp:
            z_stage_code = f"""  {{
    const int zg = lane >> 2;
    const int zt = lane & 3;
    const int zr0 = wm0 + zg;
    const int zr1 = wm0 + zg + 8;
#pragma unroll
    for (int nt = 0; nt < {h1_tiles8}; ++nt) {{
      const int zc0 = nt * 8 + zt * 2;
      if (zr0 < valid_m && zc0 < {h1}) {{
        sm_act[zr0 * {act_stride} + zc0] = {f_to_el}({_scale_z("acc1[nt][0]")});
        if (zc0 + 1 < {h1}) sm_act[zr0 * {act_stride} + zc0 + 1] = {f_to_el}({_scale_z("acc1[nt][1]")});
      }}
      if (zr1 < valid_m && zc0 < {h1}) {{
        sm_act[zr1 * {act_stride} + zc0] = {f_to_el}({_scale_z("acc1[nt][2]")});
        if (zc0 + 1 < {h1}) sm_act[zr1 * {act_stride} + zc0 + 1] = {f_to_el}({_scale_z("acc1[nt][3]")});
      }}
    }}
  }}
  __syncthreads();
{_emit_coalesced_smem_store_lp(z_sl, h1)}
  __syncthreads();"""
            z_store_stmt = ""
        elif reg.save_z:
            z_stage_code = ""

            def _z_store(col_e: str, val_e: str) -> str:
                return (
                    f"reinterpret_cast<float*>(dyn_arena + dyn_off_{z_sl})"
                    f"[static_cast<size_t>(node_i) * {h1}ULL + ({col_e})] = {val_e};"
                )

            if gate_mode == "split_gate":
                z_store_stmt = (
                    _z_store("col_c", "val_z0")
                    + "\n      "
                    + _z_store(f"col_c + {phi_w}u", "val_z1")
                )
            else:
                z_store_stmt = _z_store("col_c", "val_z")
        else:
            z_stage_code = ""
            z_store_stmt = ""

        # Coalesced save_h:
        # - When H is stored in BF16/FP16 (h_is_lp), H_act is ALREADY resident in
        #   sm_act right after Stage 2's __syncthreads()! Stream it out coalesced
        #   with ZERO extra barriers and ZERO extra SMEM!
        if reg.save_h and h_is_lp:
            h_store_stmt = ""
            h_post_sync_store = _emit_coalesced_smem_store_lp(h_sl, h2)
        elif reg.save_h:
            h_post_sync_store = ""

            def _h_store(col_e: str, val_e: str) -> str:
                return (
                    f"reinterpret_cast<float*>(dyn_arena + dyn_off_{h_sl})"
                    f"[static_cast<size_t>(node_i) * {h2}ULL + ({col_e})] = {val_e};"
                )

            if gate_mode == "concat_gate":
                h_store_stmt = (
                    _h_store("col_c", "val_h0")
                    + "\n      "
                    + _h_store(f"col_c + {phi_w}u", "val_h1")
                )
            else:
                h_store_stmt = _h_store("col_c", "val_h")
        else:
            h_store_stmt = ""
            h_post_sync_store = ""

        if gate_mode == "split_gate":
            stage2_phi_code = f"""  auto apply_phi_store = [&](int r_loc, int c_loc, float raw_z0, float raw_z1) {{
    if (c_loc < {phi_w} && r_loc < valid_m) {{
      const int64_t node_i = blk_m0 + r_loc;
      const unsigned int col_c = static_cast<unsigned int>(c_loc);
      const float val_z0 = {_scale_z("raw_z0")};
      const float val_z1 = {_scale_z("raw_z1")};
      {z_store_stmt}
{chr(10).join(phi_lines)}
      const float val_h = {phi_ret_expr};
      {h_store_stmt}
      sm_act[r_loc * {act_stride} + c_loc] = {f_to_el}(val_h);
    }} else if (c_loc < {h2_pad}) {{
      sm_act[r_loc * {act_stride} + c_loc] = {f_to_el}(0.0f);
    }}
  }};
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row0 = wm0 + g;
  const int row1 = wm0 + g + 8;
#pragma unroll
  for (int nt = 0; nt < {phi_tiles8}; ++nt) {{
    const int col0 = nt * 8 + t * 2;
    apply_phi_store(row0, col0, acc1[nt][0], acc1[nt + {phi_tiles8}][0]);
    apply_phi_store(row0, col0 + 1, acc1[nt][1], acc1[nt + {phi_tiles8}][1]);
    apply_phi_store(row1, col0, acc1[nt][2], acc1[nt + {phi_tiles8}][2]);
    apply_phi_store(row1, col0 + 1, acc1[nt][3], acc1[nt + {phi_tiles8}][3]);
  }}"""
        elif gate_mode == "concat_gate":
            stage2_phi_code = f"""  auto apply_phi_store = [&](int r_loc, int c_loc, float raw_z) {{
    if (c_loc < {phi_w} && r_loc < valid_m) {{
      const int64_t node_i = blk_m0 + r_loc;
      const unsigned int col_c = static_cast<unsigned int>(c_loc);
      const float val_z = {_scale_z("raw_z")};
      {z_store_stmt}
{chr(10).join(phi_lines)}
      const float val_h0 = {phi_ret0};
      const float val_h1 = {phi_ret1};
      {h_store_stmt}
      sm_act[r_loc * {act_stride} + c_loc] = {f_to_el}(val_h0);
      sm_act[r_loc * {act_stride} + c_loc + {phi_w}] = {f_to_el}(val_h1);
    }} else if (c_loc < {phi_w}) {{
      sm_act[r_loc * {act_stride} + c_loc] = {f_to_el}(0.0f);
      sm_act[r_loc * {act_stride} + c_loc + {phi_w}] = {f_to_el}(0.0f);
    }}
  }};
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row0 = wm0 + g;
  const int row1 = wm0 + g + 8;
#pragma unroll
  for (int nt = 0; nt < {phi_tiles8}; ++nt) {{
    const int col0 = nt * 8 + t * 2;
    apply_phi_store(row0, col0, acc1[nt][0]);
    apply_phi_store(row0, col0 + 1, acc1[nt][1]);
    apply_phi_store(row1, col0, acc1[nt][2]);
    apply_phi_store(row1, col0 + 1, acc1[nt][3]);
  }}"""
        else:
            stage2_phi_code = f"""  auto apply_phi_store = [&](int r_loc, int c_loc, float raw_z) {{
    if (c_loc < {h1} && r_loc < valid_m) {{
      const int64_t node_i = blk_m0 + r_loc;
      const unsigned int col_c = static_cast<unsigned int>(c_loc);
      const float val_z = {_scale_z("raw_z")};
      {z_store_stmt}
{chr(10).join(phi_lines)}
      const float val_h = {phi_ret_expr};
      {h_store_stmt}
      sm_act[r_loc * {act_stride} + c_loc] = {f_to_el}(val_h);
    }} else if (c_loc < {h2_pad}) {{
      sm_act[r_loc * {act_stride} + c_loc] = {f_to_el}(0.0f);
    }}
  }};
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row0 = wm0 + g;
  const int row1 = wm0 + g + 8;
#pragma unroll
  for (int nt = 0; nt < {h1_tiles8}; ++nt) {{
    const int col0 = nt * 8 + t * 2;
    apply_phi_store(row0, col0, acc1[nt][0]);
    apply_phi_store(row0, col0 + 1, acc1[nt][1]);
    apply_phi_store(row1, col0, acc1[nt][2]);
    apply_phi_store(row1, col0 + 1, acc1[nt][3]);
  }}"""

    # Coalesced Y epilogue:
    # - When Y is stored in BF16/FP16 (y_is_lp), stage acc2 -> sm_act (dead
    #   after GEMM 2) and stream out with 100%-coalesced uint2 (4 x BF16) stores!
    # - When Y is FP32 and d2 % 2 == 0, emit paired float2 (64-bit) stores!
    if y_is_lp:
        y_epilogue_code = f"""  __syncthreads();
#pragma unroll
  for (int nt = 0; nt < {d2_tiles8}; ++nt) {{
    const int col0 = nt * 8 + t * 2;
    if (row0 < valid_m && col0 < {d2}) {{
      sm_act[row0 * {act_stride} + col0] = {f_to_el}({y_scale_expr.replace("raw_y", "acc2[nt][0]")});
      if (col0 + 1 < {d2}) sm_act[row0 * {act_stride} + col0 + 1] = {f_to_el}({y_scale_expr.replace("raw_y", "acc2[nt][1]")});
    }}
    if (row1 < valid_m && col0 < {d2}) {{
      sm_act[row1 * {act_stride} + col0] = {f_to_el}({y_scale_expr.replace("raw_y", "acc2[nt][2]")});
      if (col0 + 1 < {d2}) sm_act[row1 * {act_stride} + col0 + 1] = {f_to_el}({y_scale_expr.replace("raw_y", "acc2[nt][3]")});
    }}
  }}
  __syncthreads();
{_emit_coalesced_smem_store_lp(y_sl, d2)}"""
    elif (d2 % 2) == 0:
        y_epilogue_code = f"""  {{
    float* __restrict__ y_out = reinterpret_cast<float*>(dyn_arena + dyn_off_{y_sl});
#pragma unroll
    for (int nt = 0; nt < {d2_tiles8}; ++nt) {{
      const int col0 = nt * 8 + t * 2;
      if (col0 < {d2}) {{
        if (row0 < valid_m) {{
          *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(blk_m0 + row0) * {d2}ULL + col0]) =
              make_float2({y_scale_expr.replace("raw_y", "acc2[nt][0]")}, {y_scale_expr.replace("raw_y", "acc2[nt][1]")});
        }}
        if (row1 < valid_m) {{
          *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(blk_m0 + row1) * {d2}ULL + col0]) =
              make_float2({y_scale_expr.replace("raw_y", "acc2[nt][2]")}, {y_scale_expr.replace("raw_y", "acc2[nt][3]")});
        }}
      }}
    }}
  }}"""
    else:
        y_epilogue_code = f"""  auto store_y = [&](int r_loc, int c_loc, float raw_y) {{
    if (c_loc < {d2} && r_loc < valid_m) {{
      const int64_t node_i = blk_m0 + r_loc;
      const float val_y = {y_scale_expr};
      reinterpret_cast<float*>(dyn_arena + dyn_off_{y_sl})[static_cast<size_t>(node_i) * {d2}ULL + c_loc] = val_y;
    }}
  }};
#pragma unroll
  for (int nt = 0; nt < {d2_tiles8}; ++nt) {{
    const int col0 = nt * 8 + t * 2;
    store_y(row0, col0, acc2[nt][0]);
    store_y(row0, col0 + 1, acc2[nt][1]);
    store_y(row1, col0, acc2[nt][2]);
    store_y(row1, col0 + 1, acc2[nt][3]);
  }}"""

    kname = f"{prefix}tile_gemm2_r{reg.region_id}"
    reg_sid = sym_ids[reg.sym_name]
    n_nodes_expr = (
        f"ctx->sym_extents[{reg_sid}]"
        if reg.sym_factor == 1
        else f"(ctx->sym_extents[{reg_sid}] * {reg.sym_factor}LL)"
    )

    if reg.nk_tiled:
        bn_pass = 64
        bk_tile = 64
        w_nk_stride = bn_pass + 8
        sm_w_nk_elems = bk_tile * w_nk_stride
        x_nk_stride = k1_pad + 8
        h_nk_stride = h2_pad + 8

        # Cooperative X loader into sm_x[BM * x_nk_stride].
        if x_is_lp and (k1 % 4) == 0 and k1 == k1_pad:
            k1_v4 = k1 // 4
            nk_x_load = (
                f"  {{\n"
                f"    const uint2* __restrict__ x_v4 = reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{x_sl});\n"
                f"    const uint2 z_v4 = make_uint2(0u, 0u);\n"
                f"    for (int idx = tid; idx < BM * {k1_v4}; idx += THREADS) {{\n"
                f"      const int r = idx / {k1_v4};\n"
                f"      const int c4 = idx - r * {k1_v4};\n"
                f"      *reinterpret_cast<uint2*>(&sm_x[r * {x_nk_stride} + c4 * 4]) = "
                f"(r < valid_m) ? __ldg(x_v4 + static_cast<size_t>(blk_m0 + r) * {k1_v4}ULL + c4) : z_v4;\n"
                f"    }}\n"
                f"  }}"
            )
        else:
            x_ptr_e = (
                f"reinterpret_cast<const {el_ty}*>(dyn_arena + dyn_off_{x_sl})"
                if x_is_lp
                else f"reinterpret_cast<const float*>(dyn_arena + dyn_off_{x_sl})"
            )
            x_ld_e = (
                f"__ldg(x_ptr + static_cast<size_t>(blk_m0 + r) * {k1}ULL + c)"
                if x_is_lp
                else f"{f_to_el}(__ldg(x_ptr + static_cast<size_t>(blk_m0 + r) * {k1}ULL + c))"
            )
            nk_x_load = (
                f"  {{\n"
                f"    const auto* __restrict__ x_ptr = {x_ptr_e};\n"
                f"    for (int idx = tid; idx < BM * {k1_pad}; idx += THREADS) {{\n"
                f"      const int r = idx / {k1_pad};\n"
                f"      const int c = idx - r * {k1_pad};\n"
                f"      sm_x[r * {x_nk_stride} + c] = (r < valid_m && c < {k1}) ? {x_ld_e} : {f_to_el}(0.0f);\n"
                f"    }}\n"
                f"  }}"
            )

        def _nk_w_ptr_and_ld(
            w_step: int, k_real: int, n_real: int, transposed: bool
        ) -> tuple[str, str]:
            use_w16 = w_step in fp16_weight_map
            if use_w16:
                w_off = fp16_weight_map[w_step][0]
                p_e = (
                    f"reinterpret_cast<const {el_ty}*>(fp16_weights_arena + {w_off}ULL)"
                )
            else:
                w_off = static_offsets[w_step]
                p_e = f"reinterpret_cast<const float*>(static_arena + {w_off}ULL)"
            src_i = f"gc * {k_real} + gr" if transposed else f"gr * {n_real} + gc"
            if use_w16:
                lv = f"__ldg(w_ptr + ({src_i}))"
            elif w_step in mutable_static_steps:
                lv = f"{f_to_el}(w_ptr[{src_i}])"
            else:
                lv = f"{f_to_el}(__ldg(w_ptr + ({src_i})))"
            return p_e, lv

        def _emit_nk_w_tile(
            w_step: int,
            k_real: int,
            n_real: int,
            bk_cur: int,
            bn_cur: int,
            k0_expr: str,
            n0_val: int,
            transposed: bool,
        ) -> str:
            p_e, lv = _nk_w_ptr_and_ld(w_step, k_real, n_real, transposed)
            return (
                f"    {{\n"
                f"      const auto* __restrict__ w_ptr = {p_e};\n"
                f"      for (int idx = tid; idx < {bk_cur * bn_cur}; idx += THREADS) {{\n"
                f"        const int lr = idx / {bn_cur};\n"
                f"        const int lc = idx - lr * {bn_cur};\n"
                f"        const int gr = ({k0_expr}) + lr;\n"
                f"        const int gc = {n0_val} + lc;\n"
                f"        sm_w[lr * {w_nk_stride} + lc] = (gr < {k_real} && gc < {n_real}) ? {lv} : {f_to_el}(0.0f);\n"
                f"      }}\n"
                f"    }}"
            )

        # Direct Z store for nk_tiled (handles both lowp and fp32 cleanly for all gate modes).
        if reg.save_z:

            def _nk_z_store(col_e: str, val_e: str) -> str:
                if z_is_lp:
                    return (
                        f"reinterpret_cast<{el_ty}*>(dyn_arena + dyn_off_{z_sl})"
                        f"[static_cast<size_t>(node_i) * {h1}ULL + ({col_e})] = {f_to_el}({val_e});"
                    )
                return (
                    f"reinterpret_cast<float*>(dyn_arena + dyn_off_{z_sl})"
                    f"[static_cast<size_t>(node_i) * {h1}ULL + ({col_e})] = {val_e};"
                )

            if gate_mode == "split_gate":
                nk_z_stmt = (
                    _nk_z_store("col_c", "val_z0")
                    + "\n      "
                    + _nk_z_store(f"col_c + {phi_w}u", "val_z1")
                )
            else:
                nk_z_stmt = _nk_z_store("col_c", "val_z")
        else:
            nk_z_stmt = ""

        # Coalesced save_h from sm_h[BM * h_nk_stride] after Stage 1.
        if reg.save_h and h_is_lp:
            nk_h_stmt = ""
            if (h2 % 4) == 0:
                h2_v4 = h2 // 4
                nk_h_post = (
                    f"  {{\n"
                    f"    uint2* __restrict__ dst_v4 = reinterpret_cast<uint2*>(dyn_arena + dyn_off_{h_sl});\n"
                    f"    for (int idx = tid; idx < valid_m * {h2_v4}; idx += THREADS) {{\n"
                    f"      const int r = idx / {h2_v4};\n"
                    f"      const int c4 = idx - r * {h2_v4};\n"
                    f"      dst_v4[static_cast<size_t>(blk_m0 + r) * {h2_v4}ULL + c4] = "
                    f"*reinterpret_cast<const uint2*>(&sm_h[r * {h_nk_stride} + c4 * 4]);\n"
                    f"    }}\n"
                    f"  }}"
                )
            else:
                nk_h_post = (
                    f"  {{\n"
                    f"    {el_ty}* __restrict__ dst_p = reinterpret_cast<{el_ty}*>(dyn_arena + dyn_off_{h_sl});\n"
                    f"    for (int idx = tid; idx < valid_m * {h2}; idx += THREADS) {{\n"
                    f"      const int r = idx / {h2};\n"
                    f"      const int c = idx - r * {h2};\n"
                    f"      dst_p[static_cast<size_t>(blk_m0 + r) * {h2}ULL + c] = sm_h[r * {h_nk_stride} + c];\n"
                    f"    }}\n"
                    f"  }}"
                )
        else:
            nk_h_stmt = h_store_stmt
            nk_h_post = ""

        # Build Stage 1 (GEMM 1 + Phi -> sm_h) across N-passes of <= 64 columns.
        if gate_mode == "split_gate":
            nk_phi_lambda = f"""  auto apply_phi_store = [&](int r_loc, int c_loc, float raw_z0, float raw_z1) {{
    if (c_loc < {phi_w} && r_loc < valid_m) {{
      const int64_t node_i = blk_m0 + r_loc;
      const unsigned int col_c = static_cast<unsigned int>(c_loc);
      const float val_z0 = {_scale_z("raw_z0")};
      const float val_z1 = {_scale_z("raw_z1")};
      {nk_z_stmt}
{chr(10).join(phi_lines)}
      const float val_h = {phi_ret_expr};
      {nk_h_stmt}
      sm_h[r_loc * {h_nk_stride} + c_loc] = {f_to_el}(val_h);
    }} else if (c_loc < {h2_pad}) {{
      sm_h[r_loc * {h_nk_stride} + c_loc] = {f_to_el}(0.0f);
    }}
  }};"""
            stage1_passes: list[str] = []
            phi_w_pad = ((phi_w + 15) // 16) * 16
            p_w1, lv_w1 = _nk_w_ptr_and_ld(g1.weight_step, k1, h1, g1.weight_transposed)
            for c0 in range(0, phi_w_pad, 32):
                c_cur = min(32, phi_w_pad - c0)
                c_t8 = c_cur // 8
                tot_t8 = c_t8 * 2
                tot_p16 = c_cur // 8
                k_chunks_1: list[str] = []
                for k0 in range(0, k1_pad, bk_tile):
                    bk_cur = min(bk_tile, k1_pad - k0)
                    k_chunks_1.append(
                        f"    {{\n"
                        f"      const auto* __restrict__ w_ptr = {p_w1};\n"
                        f"      for (int idx = tid; idx < {bk_cur * (2 * c_cur)}; idx += THREADS) {{\n"
                        f"        const int lr = idx / {2 * c_cur};\n"
                        f"        const int lc = idx - lr * {2 * c_cur};\n"
                        f"        const int gr = {k0} + lr;\n"
                        f"        const int gc = (lc < {c_cur}) ? ({c0} + lc) : ({phi_w + c0} + (lc - {c_cur}));\n"
                        f"        sm_w[lr * {w_nk_stride} + lc] = (gr < {k1} && gc < {h1}) ? {lv_w1} : {f_to_el}(0.0f);\n"
                        f"      }}\n"
                        f"    }}\n"
                        f"    __syncthreads();\n"
                        f"#pragma unroll\n"
                        f"    for (int kk = 0; kk < {bk_cur}; kk += 16) {{\n"
                        f"      uint32_t a0, a1, a2, a3;\n"
                        f"      {prefix}tile_ldmatrix_x4(a0, a1, a2, a3, &sm_x[a_r * {x_nk_stride} + ({k0} + kk) + a_c_off]);\n"
                        f"#pragma unroll\n"
                        f"      for (int np = 0; np < {tot_p16}; ++np) {{\n"
                        f"        uint32_t b0, b1, b2, b3;\n"
                        f"        {prefix}tile_ldmatrix_x4_trans(\n"
                        f"            b0, b1, b2, b3, &sm_w[(kk + b_k_off) * {w_nk_stride} + np * 16 + b_n_off]);\n"
                        f"        {prefix}tile_mma_m16n8k16(\n"
                        f"            acc1[np * 2][0], acc1[np * 2][1], acc1[np * 2][2], acc1[np * 2][3],\n"
                        f"            a0, a1, a2, a3, b0, b1);\n"
                        f"        {prefix}tile_mma_m16n8k16(\n"
                        f"            acc1[np * 2 + 1][0], acc1[np * 2 + 1][1], acc1[np * 2 + 1][2], acc1[np * 2 + 1][3],\n"
                        f"            a0, a1, a2, a3, b2, b3);\n"
                        f"      }}\n"
                        f"    }}\n"
                        f"    __syncthreads();"
                    )
                stage1_passes.append(
                    f"  {{\n"
                    f"    float acc1[{tot_t8}][4];\n"
                    f"#pragma unroll\n"
                    f"    for (int nt = 0; nt < {tot_t8}; ++nt) {{\n"
                    f"      acc1[nt][0] = 0.0f; acc1[nt][1] = 0.0f; acc1[nt][2] = 0.0f; acc1[nt][3] = 0.0f;\n"
                    f"    }}\n" + "\n".join(k_chunks_1) + f"\n#pragma unroll\n"
                    f"    for (int nt = 0; nt < {c_t8}; ++nt) {{\n"
                    f"      const int col0 = {c0} + nt * 8 + t * 2;\n"
                    f"      apply_phi_store(row0, col0, acc1[nt][0], acc1[nt + {c_t8}][0]);\n"
                    f"      apply_phi_store(row0, col0 + 1, acc1[nt][1], acc1[nt + {c_t8}][1]);\n"
                    f"      apply_phi_store(row1, col0, acc1[nt][2], acc1[nt + {c_t8}][2]);\n"
                    f"      apply_phi_store(row1, col0 + 1, acc1[nt][3], acc1[nt + {c_t8}][3]);\n"
                    f"    }}\n"
                    f"  }}"
                )
        elif gate_mode == "concat_gate":
            nk_phi_lambda = f"""  auto apply_phi_store = [&](int r_loc, int c_loc, float raw_z) {{
    if (c_loc < {phi_w} && r_loc < valid_m) {{
      const int64_t node_i = blk_m0 + r_loc;
      const unsigned int col_c = static_cast<unsigned int>(c_loc);
      const float val_z = {_scale_z("raw_z")};
      {nk_z_stmt}
{chr(10).join(phi_lines)}
      const float val_h0 = {phi_ret0};
      const float val_h1 = {phi_ret1};
      {nk_h_stmt}
      sm_h[r_loc * {h_nk_stride} + c_loc] = {f_to_el}(val_h0);
      sm_h[r_loc * {h_nk_stride} + c_loc + {phi_w}] = {f_to_el}(val_h1);
    }} else if (c_loc < {phi_w}) {{
      sm_h[r_loc * {h_nk_stride} + c_loc] = {f_to_el}(0.0f);
      sm_h[r_loc * {h_nk_stride} + c_loc + {phi_w}] = {f_to_el}(0.0f);
    }}
  }};"""
            stage1_passes = []
            for n0 in range(0, h1_pad, bn_pass):
                bn_cur = min(bn_pass, h1_pad - n0)
                p_t8 = bn_cur // 8
                p_p16 = bn_cur // 16
                k_chunks_1 = []
                for k0 in range(0, k1_pad, bk_tile):
                    bk_cur = min(bk_tile, k1_pad - k0)
                    k_chunks_1.append(
                        _emit_nk_w_tile(
                            g1.weight_step,
                            k1,
                            h1,
                            bk_cur,
                            bn_cur,
                            str(k0),
                            n0,
                            g1.weight_transposed,
                        )
                        + f"\n    __syncthreads();\n"
                        f"#pragma unroll\n"
                        f"    for (int kk = 0; kk < {bk_cur}; kk += 16) {{\n"
                        f"      uint32_t a0, a1, a2, a3;\n"
                        f"      {prefix}tile_ldmatrix_x4(a0, a1, a2, a3, &sm_x[a_r * {x_nk_stride} + ({k0} + kk) + a_c_off]);\n"
                        f"#pragma unroll\n"
                        f"      for (int np = 0; np < {p_p16}; ++np) {{\n"
                        f"        uint32_t b0, b1, b2, b3;\n"
                        f"        {prefix}tile_ldmatrix_x4_trans(\n"
                        f"            b0, b1, b2, b3, &sm_w[(kk + b_k_off) * {w_nk_stride} + np * 16 + b_n_off]);\n"
                        f"        {prefix}tile_mma_m16n8k16(\n"
                        f"            acc1[np * 2][0], acc1[np * 2][1], acc1[np * 2][2], acc1[np * 2][3],\n"
                        f"            a0, a1, a2, a3, b0, b1);\n"
                        f"        {prefix}tile_mma_m16n8k16(\n"
                        f"            acc1[np * 2 + 1][0], acc1[np * 2 + 1][1], acc1[np * 2 + 1][2], acc1[np * 2 + 1][3],\n"
                        f"            a0, a1, a2, a3, b2, b3);\n"
                        f"      }}\n"
                        f"    }}\n"
                        f"    __syncthreads();"
                    )
                stage1_passes.append(
                    f"  {{\n"
                    f"    float acc1[{p_t8}][4];\n"
                    f"#pragma unroll\n"
                    f"    for (int nt = 0; nt < {p_t8}; ++nt) {{\n"
                    f"      acc1[nt][0] = 0.0f; acc1[nt][1] = 0.0f; acc1[nt][2] = 0.0f; acc1[nt][3] = 0.0f;\n"
                    f"    }}\n" + "\n".join(k_chunks_1) + f"\n#pragma unroll\n"
                    f"    for (int nt = 0; nt < {p_t8}; ++nt) {{\n"
                    f"      const int col0 = {n0} + nt * 8 + t * 2;\n"
                    f"      apply_phi_store(row0, col0, acc1[nt][0]);\n"
                    f"      apply_phi_store(row0, col0 + 1, acc1[nt][1]);\n"
                    f"      apply_phi_store(row1, col0, acc1[nt][2]);\n"
                    f"      apply_phi_store(row1, col0 + 1, acc1[nt][3]);\n"
                    f"    }}\n"
                    f"  }}"
                )
        else:
            nk_phi_lambda = f"""  auto apply_phi_store = [&](int r_loc, int c_loc, float raw_z) {{
    if (c_loc < {h1} && r_loc < valid_m) {{
      const int64_t node_i = blk_m0 + r_loc;
      const unsigned int col_c = static_cast<unsigned int>(c_loc);
      const float val_z = {_scale_z("raw_z")};
      {nk_z_stmt}
{chr(10).join(phi_lines)}
      const float val_h = {phi_ret_expr};
      {nk_h_stmt}
      sm_h[r_loc * {h_nk_stride} + c_loc] = {f_to_el}(val_h);
    }} else if (c_loc < {h2_pad}) {{
      sm_h[r_loc * {h_nk_stride} + c_loc] = {f_to_el}(0.0f);
    }}
  }};"""
            stage1_passes = []
            for n0 in range(0, h1_pad, bn_pass):
                bn_cur = min(bn_pass, h1_pad - n0)
                p_t8 = bn_cur // 8
                p_p16 = bn_cur // 16
                k_chunks_1 = []
                for k0 in range(0, k1_pad, bk_tile):
                    bk_cur = min(bk_tile, k1_pad - k0)
                    k_chunks_1.append(
                        _emit_nk_w_tile(
                            g1.weight_step,
                            k1,
                            h1,
                            bk_cur,
                            bn_cur,
                            str(k0),
                            n0,
                            g1.weight_transposed,
                        )
                        + f"\n    __syncthreads();\n"
                        f"#pragma unroll\n"
                        f"    for (int kk = 0; kk < {bk_cur}; kk += 16) {{\n"
                        f"      uint32_t a0, a1, a2, a3;\n"
                        f"      {prefix}tile_ldmatrix_x4(a0, a1, a2, a3, &sm_x[a_r * {x_nk_stride} + ({k0} + kk) + a_c_off]);\n"
                        f"#pragma unroll\n"
                        f"      for (int np = 0; np < {p_p16}; ++np) {{\n"
                        f"        uint32_t b0, b1, b2, b3;\n"
                        f"        {prefix}tile_ldmatrix_x4_trans(\n"
                        f"            b0, b1, b2, b3, &sm_w[(kk + b_k_off) * {w_nk_stride} + np * 16 + b_n_off]);\n"
                        f"        {prefix}tile_mma_m16n8k16(\n"
                        f"            acc1[np * 2][0], acc1[np * 2][1], acc1[np * 2][2], acc1[np * 2][3],\n"
                        f"            a0, a1, a2, a3, b0, b1);\n"
                        f"        {prefix}tile_mma_m16n8k16(\n"
                        f"            acc1[np * 2 + 1][0], acc1[np * 2 + 1][1], acc1[np * 2 + 1][2], acc1[np * 2 + 1][3],\n"
                        f"            a0, a1, a2, a3, b2, b3);\n"
                        f"      }}\n"
                        f"    }}\n"
                        f"    __syncthreads();"
                    )
                stage1_passes.append(
                    f"  {{\n"
                    f"    float acc1[{p_t8}][4];\n"
                    f"#pragma unroll\n"
                    f"    for (int nt = 0; nt < {p_t8}; ++nt) {{\n"
                    f"      acc1[nt][0] = 0.0f; acc1[nt][1] = 0.0f; acc1[nt][2] = 0.0f; acc1[nt][3] = 0.0f;\n"
                    f"    }}\n" + "\n".join(k_chunks_1) + f"\n#pragma unroll\n"
                    f"    for (int nt = 0; nt < {p_t8}; ++nt) {{\n"
                    f"      const int col0 = {n0} + nt * 8 + t * 2;\n"
                    f"      apply_phi_store(row0, col0, acc1[nt][0]);\n"
                    f"      apply_phi_store(row0, col0 + 1, acc1[nt][1]);\n"
                    f"      apply_phi_store(row1, col0, acc1[nt][2]);\n"
                    f"      apply_phi_store(row1, col0 + 1, acc1[nt][3]);\n"
                    f"    }}\n"
                    f"  }}"
                )

        # Build Stage 2 (GEMM 2 + Y Epilogue) across N-passes of <= 64 columns.
        stage2_passes: list[str] = []
        d2_n0_list = list(range(0, d2_pad, bn_pass))
        for pass_idx, n0 in enumerate(d2_n0_list):
            bn_cur = min(bn_pass, d2_pad - n0)
            bn_real = max(0, min(bn_cur, d2 - n0))
            p_t8 = bn_cur // 8
            p_p16 = bn_cur // 16
            k_chunks_2: list[str] = []
            for k0 in range(0, h2_pad, bk_tile):
                bk_cur = min(bk_tile, h2_pad - k0)
                k_chunks_2.append(
                    _emit_nk_w_tile(
                        g2.weight_step,
                        h2,
                        d2,
                        bk_cur,
                        bn_cur,
                        str(k0),
                        n0,
                        g2.weight_transposed,
                    )
                    + f"\n    __syncthreads();\n"
                    f"#pragma unroll\n"
                    f"    for (int kk = 0; kk < {bk_cur}; kk += 16) {{\n"
                    f"      uint32_t a0, a1, a2, a3;\n"
                    f"      {prefix}tile_ldmatrix_x4(a0, a1, a2, a3, &sm_h[a_r * {h_nk_stride} + ({k0} + kk) + a_c_off]);\n"
                    f"#pragma unroll\n"
                    f"      for (int np = 0; np < {p_p16}; ++np) {{\n"
                    f"        uint32_t b0, b1, b2, b3;\n"
                    f"        {prefix}tile_ldmatrix_x4_trans(\n"
                    f"            b0, b1, b2, b3, &sm_w[(kk + b_k_off) * {w_nk_stride} + np * 16 + b_n_off]);\n"
                    f"        {prefix}tile_mma_m16n8k16(\n"
                    f"            acc2[np * 2][0], acc2[np * 2][1], acc2[np * 2][2], acc2[np * 2][3],\n"
                    f"            a0, a1, a2, a3, b0, b1);\n"
                    f"        {prefix}tile_mma_m16n8k16(\n"
                    f"            acc2[np * 2 + 1][0], acc2[np * 2 + 1][1], acc2[np * 2 + 1][2], acc2[np * 2 + 1][3],\n"
                    f"            a0, a1, a2, a3, b2, b3);\n"
                    f"      }}\n"
                    f"    }}\n"
                    f"    __syncthreads();"
                )
            need_tail_sync = pass_idx + 1 < len(d2_n0_list)
            if y_is_lp:
                if (d2 % 4) == 0 and (bn_real % 4) == 0:
                    d2_v4 = d2 // 4
                    bn_v4 = bn_real // 4
                    n0_v4 = n0 // 4
                    store_pass = (
                        f"    {{\n"
                        f"      uint2* __restrict__ dst_v4 = reinterpret_cast<uint2*>(dyn_arena + dyn_off_{y_sl});\n"
                        f"      for (int idx = tid; idx < valid_m * {bn_v4}; idx += THREADS) {{\n"
                        f"        const int r = idx / {bn_v4};\n"
                        f"        const int c4 = idx - r * {bn_v4};\n"
                        f"        dst_v4[static_cast<size_t>(blk_m0 + r) * {d2_v4}ULL + {n0_v4} + c4] = "
                        f"*reinterpret_cast<const uint2*>(&sm_w[r * {w_nk_stride} + c4 * 4]);\n"
                        f"      }}\n"
                        f"    }}"
                    )
                else:
                    store_pass = (
                        f"    {{\n"
                        f"      {el_ty}* __restrict__ dst_p = reinterpret_cast<{el_ty}*>(dyn_arena + dyn_off_{y_sl});\n"
                        f"      for (int idx = tid; idx < valid_m * {bn_real}; idx += THREADS) {{\n"
                        f"        const int r = idx / {bn_real};\n"
                        f"        const int c = idx - r * {bn_real};\n"
                        f"        dst_p[static_cast<size_t>(blk_m0 + r) * {d2}ULL + {n0} + c] = sm_w[r * {w_nk_stride} + c];\n"
                        f"      }}\n"
                        f"    }}"
                    )
                ep_pass = (
                    f"#pragma unroll\n"
                    f"    for (int nt = 0; nt < {p_t8}; ++nt) {{\n"
                    f"      const int col_rel = nt * 8 + t * 2;\n"
                    f"      if (row0 < valid_m && col_rel < {bn_real}) {{\n"
                    f"        sm_w[row0 * {w_nk_stride} + col_rel] = {f_to_el}({y_scale_expr.replace('raw_y', 'acc2[nt][0]')});\n"
                    f"        if (col_rel + 1 < {bn_real}) sm_w[row0 * {w_nk_stride} + col_rel + 1] = {f_to_el}({y_scale_expr.replace('raw_y', 'acc2[nt][1]')});\n"
                    f"      }}\n"
                    f"      if (row1 < valid_m && col_rel < {bn_real}) {{\n"
                    f"        sm_w[row1 * {w_nk_stride} + col_rel] = {f_to_el}({y_scale_expr.replace('raw_y', 'acc2[nt][2]')});\n"
                    f"        if (col_rel + 1 < {bn_real}) sm_w[row1 * {w_nk_stride} + col_rel + 1] = {f_to_el}({y_scale_expr.replace('raw_y', 'acc2[nt][3]')});\n"
                    f"      }}\n"
                    f"    }}\n"
                    f"    __syncthreads();\n"
                    f"{store_pass}"
                    + ("\n    __syncthreads();" if need_tail_sync else "")
                )
            elif (d2 % 2) == 0:
                ep_pass = (
                    f"    {{\n"
                    f"      float* __restrict__ y_out = reinterpret_cast<float*>(dyn_arena + dyn_off_{y_sl});\n"
                    f"#pragma unroll\n"
                    f"      for (int nt = 0; nt < {p_t8}; ++nt) {{\n"
                    f"        const int col0 = {n0} + nt * 8 + t * 2;\n"
                    f"        if (col0 < {d2}) {{\n"
                    f"          if (row0 < valid_m) {{\n"
                    f"            *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(blk_m0 + row0) * {d2}ULL + col0]) =\n"
                    f"                make_float2({y_scale_expr.replace('raw_y', 'acc2[nt][0]')}, {y_scale_expr.replace('raw_y', 'acc2[nt][1]')});\n"
                    f"          }}\n"
                    f"          if (row1 < valid_m) {{\n"
                    f"            *reinterpret_cast<float2*>(&y_out[static_cast<size_t>(blk_m0 + row1) * {d2}ULL + col0]) =\n"
                    f"                make_float2({y_scale_expr.replace('raw_y', 'acc2[nt][2]')}, {y_scale_expr.replace('raw_y', 'acc2[nt][3]')});\n"
                    f"          }}\n"
                    f"        }}\n"
                    f"      }}\n"
                    f"    }}"
                )
            else:
                ep_pass = (
                    f"    {{\n"
                    f"      float* __restrict__ y_out = reinterpret_cast<float*>(dyn_arena + dyn_off_{y_sl});\n"
                    f"#pragma unroll\n"
                    f"      for (int nt = 0; nt < {p_t8}; ++nt) {{\n"
                    f"        const int col0 = {n0} + nt * 8 + t * 2;\n"
                    f"        if (row0 < valid_m && col0 < {d2}) {{\n"
                    f"          y_out[static_cast<size_t>(blk_m0 + row0) * {d2}ULL + col0] = {y_scale_expr.replace('raw_y', 'acc2[nt][0]')};\n"
                    f"          if (col0 + 1 < {d2}) y_out[static_cast<size_t>(blk_m0 + row0) * {d2}ULL + col0 + 1] = {y_scale_expr.replace('raw_y', 'acc2[nt][1]')};\n"
                    f"        }}\n"
                    f"        if (row1 < valid_m && col0 < {d2}) {{\n"
                    f"          y_out[static_cast<size_t>(blk_m0 + row1) * {d2}ULL + col0] = {y_scale_expr.replace('raw_y', 'acc2[nt][2]')};\n"
                    f"          if (col0 + 1 < {d2}) y_out[static_cast<size_t>(blk_m0 + row1) * {d2}ULL + col0 + 1] = {y_scale_expr.replace('raw_y', 'acc2[nt][3]')};\n"
                    f"        }}\n"
                    f"      }}\n"
                    f"    }}"
                )
            stage2_passes.append(
                f"  {{\n"
                f"    float acc2[{p_t8}][4];\n"
                f"#pragma unroll\n"
                f"    for (int nt = 0; nt < {p_t8}; ++nt) {{\n"
                f"      acc2[nt][0] = 0.0f; acc2[nt][1] = 0.0f; acc2[nt][2] = 0.0f; acc2[nt][3] = 0.0f;\n"
                f"    }}\n" + "\n".join(k_chunks_2) + "\n" + ep_pass + "\n  }"
            )

        ksrc = f"""
template <int BM>
__global__ void __launch_bounds__((BM / 16) * 32) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena{wt16_param},
    uint8_t* __restrict__ dyn_arena{slot_params}) {{
  constexpr int THREADS = (BM / 16) * 32;
  __shared__ {el_ty} sm_x[BM * {x_nk_stride}];
  __shared__ {el_ty} sm_h[BM * {h_nk_stride}];
  __shared__ {el_ty} sm_w[{sm_w_nk_elems}];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm0 = warp * 16;
  const int64_t blk_m0 = static_cast<int64_t>(blockIdx.x) * BM;
  const int valid_m = static_cast<int>(min(static_cast<int64_t>(BM), n_nodes - blk_m0));
  if (valid_m <= 0) return;

  // Stage 1: Load X tile [BM, K1] into sm_x once.
{nk_x_load}
  __syncthreads();

  const int a_r = wm0 + (lane & 15);
  const int a_c_off = (lane >> 4) << 3;
  const int b_m_idx = lane >> 3;
  const int b_k_off = ((b_m_idx & 1) << 3) + (lane & 7);
  const int b_n_off = (b_m_idx >> 1) << 3;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row0 = wm0 + g;
  const int row1 = wm0 + g + 8;

  // GEMM 1 + Phi (N/K-tiled, <= 64 output cols per pass -> <= 32 acc regs).
{nk_phi_lambda}
{chr(10).join(stage1_passes)}
  __syncthreads();
{nk_h_post}

  // Stage 2: GEMM 2 + Y Epilogue (N/K-tiled, <= 64 output cols per pass).
{chr(10).join(stage2_passes)}
}}
"""
    else:
        if use_coalesced_phi:
            sm_w_decl = (
                f"  constexpr size_t kSmWZBytes = (static_cast<size_t>({sm_w_elems}) * sizeof({el_ty}) > "
                f"static_cast<size_t>(BM) * {h1}ULL * sizeof(float))\n"
                f"      ? (static_cast<size_t>({sm_w_elems}) * sizeof({el_ty}))\n"
                f"      : (static_cast<size_t>(BM) * {h1}ULL * sizeof(float));\n"
                f"  alignas(16) __shared__ uint4 sm_wz_buf[(kSmWZBytes + 15) / 16];\n"
                f"  {el_ty}* sm_w = reinterpret_cast<{el_ty}*>(sm_wz_buf);\n"
                f"  float* sm_z = reinterpret_cast<float*>(sm_wz_buf);"
            )
            stage2_block = f"""  // Stage 2: Coalesced SMEM-staged Phi(Z) -> sm_act, then load W2 [H2, D2] into aliased sm_w!
{stage2_phi_code}
  __syncthreads();
{h_post_sync_store}
{w2_load_code}
  __syncthreads();"""
        else:
            sm_w_decl = f"  __shared__ {el_ty} sm_w[{sm_w_elems}];"
            stage2_block = f"""  // Stage 2: Optionally stream Z -> HBM coalesced, load W2 [H2, D2], apply Phi(Z) -> sm_act!
{w2_load_code}
{z_stage_code}
{stage2_phi_code}
  __syncthreads();
{h_post_sync_store}"""
        ksrc = f"""
template <int BM>
__global__ void __launch_bounds__((BM / 16) * 32) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena{wt16_param},
    uint8_t* __restrict__ dyn_arena{slot_params}) {{
  constexpr int THREADS = (BM / 16) * 32;
  __shared__ {el_ty} sm_act[BM * {act_stride}];
{sm_w_decl}

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm0 = warp * 16;
  const int64_t blk_m0 = static_cast<int64_t>(blockIdx.x) * BM;
  const int valid_m = static_cast<int>(min(static_cast<int64_t>(BM), n_nodes - blk_m0));
  if (valid_m <= 0) return;

  // Stage 1: Load X tile [BM, K1] and W1 [K1, H1] into shared memory.
{x_load_code}
{w1_load_code}
  __syncthreads();

  const int a_r = wm0 + (lane & 15);
  const int a_c_off = (lane >> 4) << 3;
  const int b_m_idx = lane >> 3;
  const int b_k_off = ((b_m_idx & 1) << 3) + (lane & 7);
  const int b_n_off = (b_m_idx >> 1) << 3;

  // GEMM 1: Z = X @ op(W1) [16 x H1_pad per warp in FP32 registers]
  float acc1[{h1_tiles8}][4];
#pragma unroll
  for (int nt = 0; nt < {h1_tiles8}; ++nt) {{
    acc1[nt][0] = 0.0f; acc1[nt][1] = 0.0f; acc1[nt][2] = 0.0f; acc1[nt][3] = 0.0f;
  }}
#pragma unroll
  for (int kk = 0; kk < {k1_pad}; kk += 16) {{
    uint32_t a0, a1, a2, a3;
    {prefix}tile_ldmatrix_x4(a0, a1, a2, a3, &sm_act[a_r * {act_stride} + kk + a_c_off]);
#pragma unroll
    for (int np = 0; np < {h1_pairs16}; ++np) {{
      uint32_t b0, b1, b2, b3;
      {prefix}tile_ldmatrix_x4_trans(
          b0, b1, b2, b3, &sm_w[(kk + b_k_off) * {w1_stride} + np * 16 + b_n_off]);
      {prefix}tile_mma_m16n8k16(
          acc1[np * 2][0], acc1[np * 2][1], acc1[np * 2][2], acc1[np * 2][3],
          a0, a1, a2, a3, b0, b1);
      {prefix}tile_mma_m16n8k16(
          acc1[np * 2 + 1][0], acc1[np * 2 + 1][1], acc1[np * 2 + 1][2], acc1[np * 2 + 1][3],
          a0, a1, a2, a3, b2, b3);
    }}
  }}
  __syncthreads();

{stage2_block}

  // Stage 3: GEMM 2: Y = H_act @ op(W2) [16 x D2_pad per warp]
  float acc2[{d2_tiles8}][4];
#pragma unroll
  for (int nt = 0; nt < {d2_tiles8}; ++nt) {{
    acc2[nt][0] = 0.0f; acc2[nt][1] = 0.0f; acc2[nt][2] = 0.0f; acc2[nt][3] = 0.0f;
  }}
#pragma unroll
  for (int kk = 0; kk < {h2_pad}; kk += 16) {{
    uint32_t a0, a1, a2, a3;
    {prefix}tile_ldmatrix_x4(a0, a1, a2, a3, &sm_act[a_r * {act_stride} + kk + a_c_off]);
#pragma unroll
    for (int np = 0; np < {d2_pairs16}; ++np) {{
      uint32_t b0, b1, b2, b3;
      {prefix}tile_ldmatrix_x4_trans(
          b0, b1, b2, b3, &sm_w[(kk + b_k_off) * {w2_stride} + np * 16 + b_n_off]);
      {prefix}tile_mma_m16n8k16(
          acc2[np * 2][0], acc2[np * 2][1], acc2[np * 2][2], acc2[np * 2][3],
          a0, a1, a2, a3, b0, b1);
      {prefix}tile_mma_m16n8k16(
          acc2[np * 2 + 1][0], acc2[np * 2 + 1][1], acc2[np * 2 + 1][2], acc2[np * 2 + 1][3],
          a0, a1, a2, a3, b2, b3);
    }}
  }}

{y_epilogue_code}
}}
"""

    bm_s = reg.bm_small
    bm_l = reg.bm_large
    thr_s = (bm_s // 16) * 32
    thr_l = (bm_l // 16) * 32
    if bm_s == bm_l:
        launch = f"""  {{
    const int64_t n_nodes = {n_nodes_expr};
    if (n_nodes > 0) {{
      const int blocks = static_cast<int>((n_nodes + {bm_l - 1}LL) / {bm_l}LL);
      {kname}<{bm_l}><<<blocks, {thr_l}, 0, stream>>>(n_nodes, ctx->static_arena{wt16_arg}, ctx->dynamic_arena{slot_args});
    }}
  }}"""
    else:
        # Derive small-vs-large tile threshold from runtime SM count (>= 2 waves of bm_large).
        launch = f"""  {{
    const int64_t n_nodes = {n_nodes_expr};
    if (n_nodes > 0) {{
      const int64_t tile_thr = static_cast<int64_t>(ctx->sm_count) * {bm_l * 2}LL;
      if (n_nodes <= tile_thr) {{
        const int blocks = static_cast<int>((n_nodes + {bm_s - 1}LL) / {bm_s}LL);
        {kname}<{bm_s}><<<blocks, {thr_s}, 0, stream>>>(n_nodes, ctx->static_arena{wt16_arg}, ctx->dynamic_arena{slot_args});
      }} else {{
        const int blocks = static_cast<int>((n_nodes + {bm_l - 1}LL) / {bm_l}LL);
        {kname}<{bm_l}><<<blocks, {thr_l}, 0, stream>>>(n_nodes, ctx->static_arena{wt16_arg}, ctx->dynamic_arena{slot_args});
      }}
    }}
  }}"""

    del el_to_f  # Used implicitly via _emit_step_compute_stmt when reading lowp inputs.
    return ksrc, launch, tuple(write_keys), tuple(read_keys)


def emit_tile_cross_gemm_simt_kernel(
    reg: TileCrossGemmRegion,
    *,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_ids: typing.Mapping[str, int],
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    table_offsets: typing.Mapping[int, int],
    mutable_static_steps: frozenset[int],
    dyn_slot_id: typing.Mapping[int, int],
    node_invariant_widths: typing.Mapping[int, int],
    prefix: str,
    bk: int = 16,
) -> tuple[str, str, tuple[typing.Any, ...], tuple[typing.Any, ...]]:
    """Emit one strict IEEE FP32 N-tiled ``cp.async.cg`` SIMT fused 2-GEMM kernel.

    Uses a 2-stage ``cp.async.cg`` weight ring (``sm_w[2][BK][BN + 4]``) and
    transposed bank-conflict-free activation tiles (``sm_act[cols][BM + 4]``)
    with ``float4`` ``LDS.128`` 4x4 outer-product ``fmaf`` arithmetic (8 FMA/LDS,
    bounded ``<= 16`` accumulator registers per thread, zero TF32 rounding) and
    coalesced ``float4`` ``STG.128`` stores.

    Supports ``standard``, ``concat_gate``, and 2-pass zero-extra-SMEM
    ``split_gate`` (where Pass 1 stores ``z0`` into ``sm_act1[H]`` and Pass 2
    evaluates ``Phi(z0, z1)`` in registers and overwrites ``sm_act1[H]``
    in-place) up to width 512.

    Returns ``(kernel_def, launch_stmt, write_keys, read_keys)``.
    """
    g1 = reg.gemm1
    g2 = reg.gemm2
    pw = reg.pointwise
    k1 = g1.k_dim
    h1 = g1.n_dim
    h2 = g2.k_dim
    phi_w = pw.width
    d2 = g2.n_dim
    gate_mode = pw.gate_mode

    bn = 32 if max(h1, d2) <= 32 else 64
    w_stride = bn + 4
    needs_pingpong = (gate_mode == "split_gate") or (h1 > bn)
    act0_cols = k1 if needs_pingpong else max(k1, h2)
    act1_cols = h2 if needs_pingpong else 0
    act_cols_tot = act0_cols + act1_cols
    h_buf = "sm_act1" if needs_pingpong else "sm_act0"

    x_step = g1.in_step
    z_step = g1.gemm_step
    y_step = g2.gemm_step
    x_sl = dyn_slot_id[x_step]
    y_sl = dyn_slot_id[y_step]
    z_sl = dyn_slot_id[z_step] if reg.save_z else -1
    h_sl = dyn_slot_id[reg.h_save_step] if reg.save_h else -1
    phi_save_s = reg.phi_save_step
    phi_sl = dyn_slot_id[phi_save_s] if phi_save_s >= 0 else -1

    ext_dyn_slots: set[int] = {x_sl, y_sl}
    read_keys: set[typing.Any] = {x_sl}
    write_keys: set[typing.Any] = {y_sl}
    if reg.save_z:
        ext_dyn_slots.add(z_sl)
        write_keys.add(z_sl)
    if reg.save_h:
        ext_dyn_slots.add(h_sl)
        write_keys.add(h_sl)
    if phi_save_s >= 0:
        ext_dyn_slots.add(phi_sl)
        write_keys.add(phi_sl)
    for w_s in (g1.weight_step, g2.weight_step):
        if w_s in mutable_static_steps:
            sz_w = int(_sym_product(sym_shapes[w_s]).factor) * int(
                plan.steps[w_s].node.spec.itemsize
            )
            read_keys.add(("static", static_offsets[w_s], static_offsets[w_s] + sz_w))
    for e_s in pw.ext_inputs:
        if e_s in dyn_slot_id:
            sl_e = dyn_slot_id[e_s]
            ext_dyn_slots.add(sl_e)
            read_keys.add(sl_e)
        elif e_s in mutable_static_steps:
            sz_e = int(_sym_product(sym_shapes[e_s]).factor) * int(
                plan.steps[e_s].node.spec.itemsize
            )
            read_keys.add(("static", static_offsets[e_s], static_offsets[e_s] + sz_e))

    sorted_slots = sorted(ext_dyn_slots)
    slot_params = "".join(f", size_t dyn_off_{sl}" for sl in sorted_slots)
    slot_args = "".join(f", ctx->dyn_offsets[{sl}]" for sl in sorted_slots)

    def _emit_w_ring_loader(
        fn_name: str,
        w_ptr_var: str,
        w_step: int,
        k_real: int,
        n_stride: int,
        n_limit: int,
        col_base: int,
        transposed: bool,
    ) -> tuple[str, str]:
        """Emit 2-stage double-buffered weight-tile loader lambda and wait stmt."""
        w_off = static_offsets[w_step]
        is_mut_w = w_step in mutable_static_steps
        use_cp_async = (
            (not transposed)
            and ((w_off % 16) == 0)
            and ((n_stride % 4) == 0)
            and ((n_limit % 4) == 0)
            and ((col_base % 4) == 0)
            and (not is_mut_w)
        )
        n4_tile = bn // 4
        w_chunks = bk * n4_tile
        w_shift = 3 if bn == 32 else 4
        w_mask = (1 << w_shift) - 1
        col_off_expr = f"{col_base} + n0" if col_base > 0 else "n0"

        if use_cp_async:
            loader = f"""      auto {fn_name} = [&](int st_i, int k0_i) {{
        for (int idx = tid; idx < {w_chunks}; idx += THREADS) {{
          const int rk = idx >> {w_shift};
          const int cn = (idx & {w_mask}) << 2;
          if ((k0_i + rk) < {k_real} && (n0 + cn) < {n_limit}) {{
            {prefix}fsc_cp_async_16(
                &sm_w[st_i][rk][cn],
                {w_ptr_var} + static_cast<int64_t>(k0_i + rk) * {n_stride}LL + ({col_off_expr} + cn));
          }} else {{
            *reinterpret_cast<float4*>(&sm_w[st_i][rk][cn]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          }}
        }}
        {prefix}fsc_cp_async_commit();
      }};"""
            return loader, f"{prefix}fsc_cp_async_wait0();"

        if transposed and ((w_off % 16) == 0) and ((k_real % 4) == 0):
            k4 = k_real // 4
            w_chunks_t = bn * (bk // 4)
            row_idx = f"static_cast<int64_t>({col_off_expr} + rn) * {k4}LL + ((k0_i + ck) >> 2)"
            ld_v4 = f"w_v4[{row_idx}]" if is_mut_w else f"__ldg(w_v4 + {row_idx})"
            loader = f"""      auto {fn_name} = [&](int st_i, int k0_i) {{
        const float4* __restrict__ w_v4 = reinterpret_cast<const float4*>({w_ptr_var});
        for (int idx = tid; idx < {w_chunks_t}; idx += THREADS) {{
          const int rn = idx >> 2;
          const int ck = (idx & 3) << 2;
          const float4 fv = ((n0 + rn) < {n_limit} && (k0_i + ck) < {k_real})
              ? {ld_v4}
              : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          sm_w[st_i][ck + 0][rn] = fv.x;
          sm_w[st_i][ck + 1][rn] = fv.y;
          sm_w[st_i][ck + 2][rn] = fv.z;
          sm_w[st_i][ck + 3][rn] = fv.w;
        }}
      }};"""
            return loader, ""

        ld_el = (
            (lambda e: f"{w_ptr_var}[{e}]")
            if is_mut_w
            else (lambda e: f"__ldg({w_ptr_var} + ({e}))")
        )
        src_i = (
            f"static_cast<int64_t>({col_off_expr} + cn) * {k_real}LL + (k0_i + rk)"
            if transposed
            else f"static_cast<int64_t>(k0_i + rk) * {n_stride}LL + ({col_off_expr} + cn)"
        )
        loader = f"""      auto {fn_name} = [&](int st_i, int k0_i) {{
        for (int idx = tid; idx < {bk * bn}; idx += THREADS) {{
          const int rk = idx / {bn};
          const int cn = idx - rk * {bn};
          sm_w[st_i][rk][cn] = ((k0_i + rk) < {k_real} && (n0 + cn) < {n_limit})
              ? {ld_el(src_i)}
              : 0.0f;
        }}
      }};"""
        return loader, ""

    def _emit_fma_loop(act_buf: str, k_real: int) -> str:
        inner_body = f"""          if constexpr (kTM == 4) {{
            const float4 ra = *reinterpret_cast<const float4*>(&{act_buf}[(k0 + kk) * kAStride + ty * 4]);
            const float4 rb = *reinterpret_cast<const float4*>(&sm_w[st_w][kk][tx * 4]);
            acc[0][0] = fmaf(ra.x, rb.x, acc[0][0]); acc[0][1] = fmaf(ra.x, rb.y, acc[0][1]);
            acc[0][2] = fmaf(ra.x, rb.z, acc[0][2]); acc[0][3] = fmaf(ra.x, rb.w, acc[0][3]);
            acc[1][0] = fmaf(ra.y, rb.x, acc[1][0]); acc[1][1] = fmaf(ra.y, rb.y, acc[1][1]);
            acc[1][2] = fmaf(ra.y, rb.z, acc[1][2]); acc[1][3] = fmaf(ra.y, rb.w, acc[1][3]);
            acc[2][0] = fmaf(ra.z, rb.x, acc[2][0]); acc[2][1] = fmaf(ra.z, rb.y, acc[2][1]);
            acc[2][2] = fmaf(ra.z, rb.z, acc[2][2]); acc[2][3] = fmaf(ra.z, rb.w, acc[2][3]);
            acc[3][0] = fmaf(ra.w, rb.x, acc[3][0]); acc[3][1] = fmaf(ra.w, rb.y, acc[3][1]);
            acc[3][2] = fmaf(ra.w, rb.z, acc[3][2]); acc[3][3] = fmaf(ra.w, rb.w, acc[3][3]);
          }} else {{
            const float2 ra = *reinterpret_cast<const float2*>(&{act_buf}[(k0 + kk) * kAStride + ty * 2]);
            const float4 rb = *reinterpret_cast<const float4*>(&sm_w[st_w][kk][tx * 4]);
            acc[0][0] = fmaf(ra.x, rb.x, acc[0][0]); acc[0][1] = fmaf(ra.x, rb.y, acc[0][1]);
            acc[0][2] = fmaf(ra.x, rb.z, acc[0][2]); acc[0][3] = fmaf(ra.x, rb.w, acc[0][3]);
            acc[1][0] = fmaf(ra.y, rb.x, acc[1][0]); acc[1][1] = fmaf(ra.y, rb.y, acc[1][1]);
            acc[1][2] = fmaf(ra.y, rb.z, acc[1][2]); acc[1][3] = fmaf(ra.y, rb.w, acc[1][3]);
          }}"""
        if (k_real % bk) == 0:
            return f"""#pragma unroll
        for (int kk = 0; kk < {bk}; ++kk) {{
{inner_body}
        }}"""
        return f"""        const int kk_lim = ({k_real} - k0 < {bk}) ? ({k_real} - k0) : {bk};
#pragma unroll
        for (int kk = 0; kk < {bk}; ++kk) {{
          if (kk >= kk_lim) break;
{inner_body}
        }}"""

    if (k1 % 4) == 0:
        k1_v4 = k1 // 4
        x_load_code = (
            f"  {{\n"
            f"    const float4* __restrict__ x_v4 = reinterpret_cast<const float4*>(dyn_arena + dyn_off_{x_sl});\n"
            f"    for (int idx = tid; idx < BM * {k1_v4}; idx += THREADS) {{\n"
            f"      const int r = idx / {k1_v4};\n"
            f"      const int c4 = idx - r * {k1_v4};\n"
            f"      const float4 fv = (r < valid_m) ? __ldg(x_v4 + static_cast<size_t>(blk_m0 + r) * {k1_v4}ULL + c4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
            f"      sm_act0[(c4 * 4 + 0) * kAStride + r] = fv.x;\n"
            f"      sm_act0[(c4 * 4 + 1) * kAStride + r] = fv.y;\n"
            f"      sm_act0[(c4 * 4 + 2) * kAStride + r] = fv.z;\n"
            f"      sm_act0[(c4 * 4 + 3) * kAStride + r] = fv.w;\n"
            f"    }}\n"
            f"  }}"
        )
    else:
        x_load_code = (
            f"  {{\n"
            f"    const float* __restrict__ x_p = reinterpret_cast<const float*>(dyn_arena + dyn_off_{x_sl});\n"
            f"    for (int idx = tid; idx < BM * {k1}; idx += THREADS) {{\n"
            f"      const int r = idx / {k1};\n"
            f"      const int c = idx - r * {k1};\n"
            f"      sm_act0[c * kAStride + r] = (r < valid_m) ? __ldg(x_p + static_cast<size_t>(blk_m0 + r) * {k1}ULL + c) : 0.0f;\n"
            f"    }}\n"
            f"  }}"
        )

    phi_lines: list[str] = []
    if gate_mode == "split_gate":
        lvars_phi: dict[int, str] = {}
        for s_lo in pw.g1_slice_lo_steps:
            lvars_phi[s_lo] = "val_z0"
        for s_hi in pw.g1_slice_hi_steps:
            lvars_phi[s_hi] = "val_z1"
        skip_phi = set(pw.g1_slice_lo_steps) | set(pw.g1_slice_hi_steps)
    else:
        lvars_phi = {z_step: "val_z"}
        skip_phi = set()
    if gate_mode == "concat_gate":
        cur_c = pw.out_step
        while plan.steps[cur_c].virtual:
            skip_phi.add(cur_c)
            cur_c = plan.steps[cur_c].inputs[0]
        skip_phi.add(cur_c)

    phi_tmp = [0]
    pw_step_set_s = set(pw.steps)

    def _emit_phi_step(s_p: int) -> str:
        if s_p in lvars_phi:
            return lvars_phi[s_p]
        _sh_sp = sym_shapes[s_p]
        _sf_div = reg.sym_factor if any(not d.is_static for d in _sh_sp) else 1
        w_sp = int(_sym_product(_sh_sp).factor) // max(1, _sf_div)
        loc_v = "0u" if w_sp == 1 else "col_c"
        pre_p, val_p = _emit_step_compute_stmt(
            s_p,
            loc_v,
            plan=plan,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            table_offsets=table_offsets,
            mutable_static_steps=mutable_static_steps,
            dyn_slot_id=dyn_slot_id,
            smem_offsets=None,
            node_var="node_i",
            node_sym=reg.sym_name,
            local_vars=lvars_phi,
            node_invariant_widths=node_invariant_widths,
            fp16_dyn_steps=frozenset(),
            lowp_is_bf16=False,
            force_i32=True,
            tmp_counter=phi_tmp,
        )
        for pl in pre_p:
            phi_lines.append(f"              {pl}")
        v_ty = "bool" if plan.steps[s_p].node.spec.dtype == "bool" else "float"
        v_nm = f"reg_s{s_p}"
        phi_lines.append(f"              const {v_ty} {v_nm} = {val_p};")
        if s_p == phi_save_s:
            phi_lines.append(
                f"              reinterpret_cast<float*>(dyn_arena + dyn_off_{phi_sl})"
                f"[static_cast<size_t>(node_i) * {phi_w}ULL + col_c] = {v_nm};"
            )
        lvars_phi[s_p] = v_nm
        return v_nm

    # CSE / hoist external dynamic loads in strict FP32 SIMT Phi (including
    # inputs of virtual fused arithmetic steps).
    _seen_ext_loads_s: dict[tuple[typing.Any, ...], str] = {}
    for s_p in pw.steps:
        if s_p in skip_phi:
            continue
        for inp_s in plan.steps[s_p].inputs:
            if inp_s in lvars_phi:
                continue
            if inp_s in pw_step_set_s:
                if not plan.steps[inp_s].virtual:
                    continue
                cur_v = inp_s
                slice_sig: list[typing.Any] = []
                peel_ok = True
                while plan.steps[cur_v].virtual:
                    st_v = plan.steps[cur_v]
                    if st_v.node.op == "slice" and len(st_v.inputs) == 1:
                        slice_sig.append(("slice", tuple(st_v.node.attrs["ranges"])))
                        cur_v = st_v.inputs[0]
                    elif (
                        st_v.node.op in ("reshape", "stop_gradient")
                        and len(st_v.inputs) == 1
                    ):
                        cur_v = st_v.inputs[0]
                    else:
                        peel_ok = False
                        break
                if (
                    peel_ok
                    and cur_v not in pw_step_set_s
                    and cur_v not in lvars_phi
                    and cur_v in dyn_slot_id
                    and plan.steps[inp_s].node.spec.dtype in ("float32", "bool")
                ):
                    w_iv = int(_sym_product(sym_shapes[inp_s]).factor)
                    if w_iv in (1, phi_w):
                        sig_k = ("v", cur_v, w_iv, tuple(slice_sig))
                        if sig_k in _seen_ext_loads_s:
                            lvars_phi[inp_s] = _seen_ext_loads_s[sig_k]
                        else:
                            v_nm = _emit_phi_step(inp_s)
                            _seen_ext_loads_s[sig_k] = v_nm
            elif inp_s in dyn_slot_id and plan.steps[inp_s].node.spec.dtype in (
                "float32",
                "bool",
            ):
                sh_e = sym_shapes[inp_s]
                sym_ax_e = _leading_sym_axis(sh_e, reg.sym_name)
                if (
                    sym_ax_e is not None
                    and sh_e[sym_ax_e].factor <= reg.sym_factor
                    and (reg.sym_factor % int(sh_e[sym_ax_e].factor)) == 0
                    and (int(_sym_product(sh_e).factor) % reg.sym_factor) == 0
                ):
                    w_e = int(_sym_product(sh_e).factor) // reg.sym_factor
                    if w_e in (1, phi_w):
                        sig_k = ("d", inp_s, w_e)
                        if sig_k in _seen_ext_loads_s:
                            lvars_phi[inp_s] = _seen_ext_loads_s[sig_k]
                        else:
                            sl_e = dyn_slot_id[inp_s]
                            loc_e = "0u" if w_e == 1 else "col_c"
                            v_ty = (
                                "bool"
                                if plan.steps[inp_s].node.spec.dtype == "bool"
                                else "float"
                            )
                            if v_ty == "bool":
                                ld_e = (
                                    f"(__ldg(reinterpret_cast<const uint8_t*>(dyn_arena + dyn_off_{sl_e})"
                                    f" + static_cast<size_t>(node_i) * {w_e}ULL + ({loc_e})) != 0u)"
                                )
                            else:
                                ld_e = (
                                    f"__ldg(reinterpret_cast<const float*>(dyn_arena + dyn_off_{sl_e})"
                                    f" + static_cast<size_t>(node_i) * {w_e}ULL + ({loc_e}))"
                                )
                            v_nm = f"ext_s{inp_s}"
                            phi_lines.append(
                                f"              const {v_ty} {v_nm} = {ld_e};"
                            )
                            lvars_phi[inp_s] = v_nm
                            _seen_ext_loads_s[sig_k] = v_nm

    for s_p in pw.steps:
        if s_p in skip_phi or plan.steps[s_p].virtual:
            continue
        _emit_phi_step(s_p)

    def _resolve_phi_expr(s_end: int, fallback: str) -> str:
        return _resolve_phi_expr_impl(
            s_end,
            fallback,
            plan=plan,
            lvars_phi=lvars_phi,
            pw_steps=pw.steps,
            emit_phi_step=_emit_phi_step,
        )

    if gate_mode == "concat_gate":
        phi_ret0 = _resolve_phi_expr(pw.concat_branches[0], "val_z")
        phi_ret1 = _resolve_phi_expr(pw.concat_branches[1], "val_z")
        phi_ret_expr = ""
    else:
        phi_ret_expr = _resolve_phi_expr(pw.out_step, "val_z")
        phi_ret0 = phi_ret1 = ""

    def _scale_z(raw_nm: str) -> str:
        return (
            raw_nm
            if g1.coeff == (1, 1)
            else f"({_cuda_lit('float32', g1.coeff)} * {raw_nm})"
        )

    w1_off = static_offsets[g1.weight_step]
    w2_off = static_offsets[g2.weight_step]
    fma1_loop = _emit_fma_loop("sm_act0", k1)
    fma2_loop = _emit_fma_loop(h_buf, h2)
    phi_body_s = "\n".join(phi_lines)
    pre_inplace_sync = "      __syncthreads();\n" if not needs_pingpong else ""

    # ---- GEMM 1 + Stage 2 (Phi) ----
    if gate_mode == "split_gate":
        w1a_load, w1a_wait = _emit_w_ring_loader(
            "load_w1a", "w1_p", g1.weight_step, k1, h1, phi_w, 0, g1.weight_transposed
        )
        w1b_load, w1b_wait = _emit_w_ring_loader(
            "load_w1b",
            "w1_p",
            g1.weight_step,
            k1,
            h1,
            phi_w,
            phi_w,
            g1.weight_transposed,
        )
        if reg.save_z and (phi_w % 4) == 0:
            z0_save_code = f"""          float* __restrict__ z_out = reinterpret_cast<float*>(dyn_arena + dyn_off_{z_sl});
          const int c0_v4 = n0 + tx * 4;
          if (c0_v4 < {phi_w}) {{
#pragma unroll
            for (int ii = 0; ii < kTM; ++ii) {{
              const int rr = ty * kTM + ii;
              if (rr < valid_m) {{
                const int64_t node_i = blk_m0 + rr;
                const float z0_0 = {_scale_z("acc[ii][0]")};
                const float z0_1 = {_scale_z("acc[ii][1]")};
                const float z0_2 = {_scale_z("acc[ii][2]")};
                const float z0_3 = {_scale_z("acc[ii][3]")};
                *reinterpret_cast<float4*>(z_out + static_cast<size_t>(node_i) * {h1}ULL + c0_v4) = make_float4(z0_0, z0_1, z0_2, z0_3);
                sm_act1[(c0_v4 + 0) * kAStride + rr] = z0_0;
                sm_act1[(c0_v4 + 1) * kAStride + rr] = z0_1;
                sm_act1[(c0_v4 + 2) * kAStride + rr] = z0_2;
                sm_act1[(c0_v4 + 3) * kAStride + rr] = z0_3;
              }}
            }}
          }}"""
        else:
            z0_hbm = (
                f"                reinterpret_cast<float*>(dyn_arena + dyn_off_{z_sl})[static_cast<size_t>(blk_m0 + rr) * {h1}ULL + c] = val_z0;\n"
                if reg.save_z
                else ""
            )
            z0_save_code = f"""#pragma unroll
          for (int ii = 0; ii < kTM; ++ii) {{
            const int rr = ty * kTM + ii;
            if (rr < valid_m) {{
#pragma unroll
              for (int jj = 0; jj < 4; ++jj) {{
                const int c = n0 + tx * 4 + jj;
                if (c < {phi_w}) {{
                  const float val_z0 = {_scale_z("acc[ii][jj]")};
{z0_hbm}                  sm_act1[c * kAStride + rr] = val_z0;
                }}
              }}
            }}
          }}"""

        z1_hbm = (
            f"              reinterpret_cast<float*>(dyn_arena + dyn_off_{z_sl})[static_cast<size_t>(node_i) * {h1}ULL + ({phi_w} + c)] = val_z1;\n"
            if reg.save_z
            else ""
        )
        h_hbm = (
            f"              reinterpret_cast<float*>(dyn_arena + dyn_off_{h_sl})[static_cast<size_t>(node_i) * {h2}ULL + c] = val_h;\n"
            if reg.save_h
            else ""
        )
        if (phi_w % 4) == 0 and (reg.save_z or reg.save_h):
            sg_v4_decls: list[str] = []
            sg_v4_assigns: list[str] = []
            sg_v4_stores: list[str] = []
            if reg.save_z:
                sg_v4_decls.append("            float z1_v4[4];")
                sg_v4_assigns.append("              z1_v4[jj] = val_z1;")
                sg_v4_stores.append(
                    f"            *reinterpret_cast<float4*>(reinterpret_cast<float*>(dyn_arena + dyn_off_{z_sl})"
                    f" + static_cast<size_t>(node_i) * {h1}ULL + ({phi_w} + c0_v4)) = "
                    f"make_float4(z1_v4[0], z1_v4[1], z1_v4[2], z1_v4[3]);"
                )
            if reg.save_h:
                sg_v4_decls.append("            float h_v4[4];")
                sg_v4_assigns.append("              h_v4[jj] = val_h;")
                sg_v4_stores.append(
                    f"            *reinterpret_cast<float4*>(reinterpret_cast<float*>(dyn_arena + dyn_off_{h_sl})"
                    f" + static_cast<size_t>(node_i) * {h2}ULL + c0_v4) = "
                    f"make_float4(h_v4[0], h_v4[1], h_v4[2], h_v4[3]);"
                )
            sg_phi_block = f"""          const int c0_v4 = n0 + tx * 4;
          if (c0_v4 < {phi_w}) {{
#pragma unroll
            for (int ii = 0; ii < kTM; ++ii) {{
              const int rr = ty * kTM + ii;
              if (rr < valid_m) {{
                const int64_t node_i = blk_m0 + rr;
{chr(10).join(sg_v4_decls)}
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {{
                  const int c = c0_v4 + jj;
                  const unsigned int col_c = static_cast<unsigned int>(c);
                  const float val_z0 = sm_act1[c * kAStride + rr];
                  const float val_z1 = {_scale_z("acc[ii][jj]")};
{phi_body_s}
                  const float val_h = {phi_ret_expr};
{chr(10).join(sg_v4_assigns)}
                  sm_act1[c * kAStride + rr] = val_h;
                }}
{chr(10).join(sg_v4_stores)}
              }}
            }}
          }}"""
        else:
            sg_phi_block = f"""#pragma unroll
          for (int ii = 0; ii < kTM; ++ii) {{
            const int rr = ty * kTM + ii;
            if (rr < valid_m) {{
              const int64_t node_i = blk_m0 + rr;
#pragma unroll
              for (int jj = 0; jj < 4; ++jj) {{
                const int c = n0 + tx * 4 + jj;
                if (c < {phi_w}) {{
                  const unsigned int col_c = static_cast<unsigned int>(c);
                  const float val_z0 = sm_act1[c * kAStride + rr];
                  const float val_z1 = {_scale_z("acc[ii][jj]")};
{z1_hbm}{phi_body_s}
                  const float val_h = {phi_ret_expr};
{h_hbm}                  sm_act1[c * kAStride + rr] = val_h;
                }}
              }}
            }}
          }}"""

        gemm1_and_stage2 = f"""  // GEMM 1 (split_gate Pass 1: Z0 = X @ W1[:, :H]) in strict IEEE FP32.
  {{
    const float* __restrict__ w1_p = reinterpret_cast<const float*>(static_arena + {w1_off}ULL);
    for (int n0 = 0; n0 < {phi_w}; n0 += kBN) {{
{w1a_load}
      float acc[kTM][4];
#pragma unroll
      for (int ii = 0; ii < kTM; ++ii)
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) acc[ii][jj] = 0.0f;
      load_w1a(0, 0);
      {w1a_wait}
      __syncthreads();
      int st_w = 0;
      for (int k0 = 0; k0 < {k1}; k0 += {bk}) {{
        const int nxt_w = st_w ^ 1;
        const bool has_nxt = (k0 + {bk} < {k1});
        if (has_nxt) {{
          load_w1a(nxt_w, k0 + {bk});
        }}
{fma1_loop}
        if (has_nxt) {{
          {w1a_wait}
          __syncthreads();
        }}
        st_w = nxt_w;
      }}
{z0_save_code}
      if (n0 + kBN < {phi_w}) __syncthreads();
    }}
    __syncthreads();

    // GEMM 1 (split_gate Pass 2: Z1 = X @ W1[:, H:]) + Stage 2: Apply Phi(Z0, Z1) -> sm_act1.
    for (int n0 = 0; n0 < {phi_w}; n0 += kBN) {{
{w1b_load}
      float acc[kTM][4];
#pragma unroll
      for (int ii = 0; ii < kTM; ++ii)
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) acc[ii][jj] = 0.0f;
      load_w1b(0, 0);
      {w1b_wait}
      __syncthreads();
      int st_w = 0;
      for (int k0 = 0; k0 < {k1}; k0 += {bk}) {{
        const int nxt_w = st_w ^ 1;
        const bool has_nxt = (k0 + {bk} < {k1});
        if (has_nxt) {{
          load_w1b(nxt_w, k0 + {bk});
        }}
{fma1_loop}
        if (has_nxt) {{
          {w1b_wait}
          __syncthreads();
        }}
        st_w = nxt_w;
      }}
      // Stage 2: Apply Phi(Z0, Z1) -> sm_act1[H2] (optionally saving Z1 and/or H to HBM).
{sg_phi_block}
      if (n0 + kBN < {phi_w}) __syncthreads();
    }}
  }}"""
    else:
        w1_load, w1_wait = _emit_w_ring_loader(
            "load_w1", "w1_p", g1.weight_step, k1, h1, phi_w, 0, g1.weight_transposed
        )
        if gate_mode == "concat_gate":
            if (phi_w % 4) == 0 and (reg.save_z or reg.save_h):
                cg_v4_decls: list[str] = []
                cg_v4_assigns: list[str] = []
                cg_v4_stores: list[str] = []
                if reg.save_z:
                    cg_v4_decls.append("            float z_v4[4];")
                    cg_v4_assigns.append("              z_v4[jj] = val_z;")
                    cg_v4_stores.append(
                        f"            *reinterpret_cast<float4*>(reinterpret_cast<float*>(dyn_arena + dyn_off_{z_sl})"
                        f" + static_cast<size_t>(node_i) * {h1}ULL + c0_v4) = "
                        f"make_float4(z_v4[0], z_v4[1], z_v4[2], z_v4[3]);"
                    )
                if reg.save_h:
                    cg_v4_decls.append("            float h0_v4[4]; float h1_v4[4];")
                    cg_v4_assigns.append(
                        "              h0_v4[jj] = val_h0; h1_v4[jj] = val_h1;"
                    )
                    cg_v4_stores.append(
                        f"            *reinterpret_cast<float4*>(reinterpret_cast<float*>(dyn_arena + dyn_off_{h_sl})"
                        f" + static_cast<size_t>(node_i) * {h2}ULL + c0_v4) = "
                        f"make_float4(h0_v4[0], h0_v4[1], h0_v4[2], h0_v4[3]);\n"
                        f"            *reinterpret_cast<float4*>(reinterpret_cast<float*>(dyn_arena + dyn_off_{h_sl})"
                        f" + static_cast<size_t>(node_i) * {h2}ULL + ({phi_w} + c0_v4)) = "
                        f"make_float4(h1_v4[0], h1_v4[1], h1_v4[2], h1_v4[3]);"
                    )
                std_phi_block = f"""          const int c0_v4 = n0 + tx * 4;
          if (c0_v4 < {phi_w}) {{
#pragma unroll
            for (int ii = 0; ii < kTM; ++ii) {{
              const int rr = ty * kTM + ii;
              if (rr < valid_m) {{
                const int64_t node_i = blk_m0 + rr;
{chr(10).join(cg_v4_decls)}
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {{
                  const int c = c0_v4 + jj;
                  const unsigned int col_c = static_cast<unsigned int>(c);
                  const float val_z = {_scale_z("acc[ii][jj]")};
{phi_body_s}
                  const float val_h0 = {phi_ret0};
                  const float val_h1 = {phi_ret1};
{chr(10).join(cg_v4_assigns)}
                  {h_buf}[c * kAStride + rr] = val_h0;
                  {h_buf}[(c + {phi_w}) * kAStride + rr] = val_h1;
                }}
{chr(10).join(cg_v4_stores)}
              }}
            }}
          }}"""
            else:
                z_hbm_c = (
                    f"                  reinterpret_cast<float*>(dyn_arena + dyn_off_{z_sl})[static_cast<size_t>(node_i) * {h1}ULL + c] = val_z;\n"
                    if reg.save_z
                    else ""
                )
                h_hbm_c = (
                    f"                  reinterpret_cast<float*>(dyn_arena + dyn_off_{h_sl})[static_cast<size_t>(node_i) * {h2}ULL + c] = val_h0;\n"
                    f"                  reinterpret_cast<float*>(dyn_arena + dyn_off_{h_sl})[static_cast<size_t>(node_i) * {h2}ULL + ({phi_w} + c)] = val_h1;\n"
                    if reg.save_h
                    else ""
                )
                std_phi_block = f"""#pragma unroll
          for (int ii = 0; ii < kTM; ++ii) {{
            const int rr = ty * kTM + ii;
            if (rr < valid_m) {{
              const int64_t node_i = blk_m0 + rr;
#pragma unroll
              for (int jj = 0; jj < 4; ++jj) {{
                const int c = n0 + tx * 4 + jj;
                if (c < {phi_w}) {{
                  const unsigned int col_c = static_cast<unsigned int>(c);
                  const float val_z = {_scale_z("acc[ii][jj]")};
{z_hbm_c}{phi_body_s}
                  const float val_h0 = {phi_ret0};
                  const float val_h1 = {phi_ret1};
{h_hbm_c}                  {h_buf}[c * kAStride + rr] = val_h0;
                  {h_buf}[(c + {phi_w}) * kAStride + rr] = val_h1;
                }}
              }}
            }}
          }}"""
        else:
            if (phi_w % 4) == 0 and (reg.save_z or reg.save_h):
                st_v4_decls: list[str] = []
                st_v4_assigns: list[str] = []
                st_v4_stores: list[str] = []
                if reg.save_z:
                    st_v4_decls.append("            float z_v4[4];")
                    st_v4_assigns.append("              z_v4[jj] = val_z;")
                    st_v4_stores.append(
                        f"            *reinterpret_cast<float4*>(reinterpret_cast<float*>(dyn_arena + dyn_off_{z_sl})"
                        f" + static_cast<size_t>(node_i) * {h1}ULL + c0_v4) = "
                        f"make_float4(z_v4[0], z_v4[1], z_v4[2], z_v4[3]);"
                    )
                if reg.save_h:
                    st_v4_decls.append("            float h_v4[4];")
                    st_v4_assigns.append("              h_v4[jj] = val_h;")
                    st_v4_stores.append(
                        f"            *reinterpret_cast<float4*>(reinterpret_cast<float*>(dyn_arena + dyn_off_{h_sl})"
                        f" + static_cast<size_t>(node_i) * {h2}ULL + c0_v4) = "
                        f"make_float4(h_v4[0], h_v4[1], h_v4[2], h_v4[3]);"
                    )
                std_phi_block = f"""          const int c0_v4 = n0 + tx * 4;
          if (c0_v4 < {phi_w}) {{
#pragma unroll
            for (int ii = 0; ii < kTM; ++ii) {{
              const int rr = ty * kTM + ii;
              if (rr < valid_m) {{
                const int64_t node_i = blk_m0 + rr;
{chr(10).join(st_v4_decls)}
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {{
                  const int c = c0_v4 + jj;
                  const unsigned int col_c = static_cast<unsigned int>(c);
                  const float val_z = {_scale_z("acc[ii][jj]")};
{phi_body_s}
                  const float val_h = {phi_ret_expr};
{chr(10).join(st_v4_assigns)}
                  {h_buf}[c * kAStride + rr] = val_h;
                }}
{chr(10).join(st_v4_stores)}
              }}
            }}
          }}"""
            else:
                z_hbm_s = (
                    f"                  reinterpret_cast<float*>(dyn_arena + dyn_off_{z_sl})[static_cast<size_t>(node_i) * {h1}ULL + c] = val_z;\n"
                    if reg.save_z
                    else ""
                )
                h_hbm_s = (
                    f"                  reinterpret_cast<float*>(dyn_arena + dyn_off_{h_sl})[static_cast<size_t>(node_i) * {h2}ULL + c] = val_h;\n"
                    if reg.save_h
                    else ""
                )
                std_phi_block = f"""#pragma unroll
          for (int ii = 0; ii < kTM; ++ii) {{
            const int rr = ty * kTM + ii;
            if (rr < valid_m) {{
              const int64_t node_i = blk_m0 + rr;
#pragma unroll
              for (int jj = 0; jj < 4; ++jj) {{
                const int c = n0 + tx * 4 + jj;
                if (c < {phi_w}) {{
                  const unsigned int col_c = static_cast<unsigned int>(c);
                  const float val_z = {_scale_z("acc[ii][jj]")};
{z_hbm_s}{phi_body_s}
                  const float val_h = {phi_ret_expr};
{h_hbm_s}                  {h_buf}[c * kAStride + rr] = val_h;
                }}
              }}
            }}
          }}"""

        gemm1_and_stage2 = f"""  // GEMM 1: Z = X @ op(W1) in strict IEEE FP32 with 2-stage cp.async weight ring.
  {{
    const float* __restrict__ w1_p = reinterpret_cast<const float*>(static_arena + {w1_off}ULL);
    for (int n0 = 0; n0 < {phi_w}; n0 += kBN) {{
{w1_load}
      float acc[kTM][4];
#pragma unroll
      for (int ii = 0; ii < kTM; ++ii)
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) acc[ii][jj] = 0.0f;
      load_w1(0, 0);
      {w1_wait}
      __syncthreads();
      int st_w = 0;
      for (int k0 = 0; k0 < {k1}; k0 += {bk}) {{
        const int nxt_w = st_w ^ 1;
        const bool has_nxt = (k0 + {bk} < {k1});
        if (has_nxt) {{
          load_w1(nxt_w, k0 + {bk});
        }}
{fma1_loop}
        if (has_nxt) {{
          {w1_wait}
          __syncthreads();
        }}
        st_w = nxt_w;
      }}
{pre_inplace_sync}      // Stage 2: Apply Phi(Z) -> {h_buf}[H2] (optionally saving Z and/or H to HBM).
{std_phi_block}
      if (n0 + kBN < {phi_w}) __syncthreads();
    }}
  }}"""

    # ---- Stage 3: GEMM 2: Y = H_act @ op(W2) ----
    w2_load, w2_wait = _emit_w_ring_loader(
        "load_w2", "w2_p", g2.weight_step, h2, d2, d2, 0, g2.weight_transposed
    )
    if (d2 % 4) == 0:
        if g2.coeff == (1, 1):
            y_v4_expr = "make_float4(acc[ii][0], acc[ii][1], acc[ii][2], acc[ii][3])"
        else:
            c2_lit = _cuda_lit("float32", g2.coeff)
            y_v4_expr = (
                f"make_float4(({c2_lit} * acc[ii][0]), ({c2_lit} * acc[ii][1]), "
                f"({c2_lit} * acc[ii][2]), ({c2_lit} * acc[ii][3]))"
            )
        y_store_code = f"""      {{
        const int c0_v4 = n0 + tx * 4;
        if (c0_v4 < {d2}) {{
#pragma unroll
          for (int ii = 0; ii < kTM; ++ii) {{
            const int rr = ty * kTM + ii;
            if (rr < valid_m) {{
              *reinterpret_cast<float4*>(y_out + static_cast<size_t>(blk_m0 + rr) * {d2}ULL + c0_v4) = {y_v4_expr};
            }}
          }}
        }}
      }}"""
    else:
        y_scale_expr = (
            "raw_y"
            if g2.coeff == (1, 1)
            else f"({_cuda_lit('float32', g2.coeff)} * raw_y)"
        )
        y_store_code = f"""      {{
#pragma unroll
        for (int ii = 0; ii < kTM; ++ii) {{
          const int rr = ty * kTM + ii;
          if (rr < valid_m) {{
            const int64_t node_i = blk_m0 + rr;
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {{
              const int c = n0 + tx * 4 + jj;
              if (c < {d2}) {{
                const float raw_y = acc[ii][jj];
                y_out[static_cast<size_t>(node_i) * {d2}ULL + c] = {y_scale_expr};
              }}
            }}
          }}
        }}
      }}"""

    sm_act1_decl = (
        f"  alignas(16) __shared__ float sm_act1[{act1_cols} * kAStride];\n"
        if needs_pingpong
        else ""
    )

    kname = f"{prefix}tile_gemm2_simt_r{reg.region_id}"
    reg_sid = sym_ids[reg.sym_name]
    n_nodes_expr_s = (
        f"ctx->sym_extents[{reg_sid}]"
        if reg.sym_factor == 1
        else f"(ctx->sym_extents[{reg_sid}] * {reg.sym_factor}LL)"
    )

    tgt = plan.target
    smem_per_sm = max(1, int(getattr(tgt, "shared_memory_per_sm", 102400)))
    regs_per_sm = max(1, int(getattr(tgt, "registers_per_sm", 65536)))
    max_bpsm = max(1, int(getattr(tgt, "maximum_blocks_per_sm", 16)))
    max_tpsm = max(256, int(getattr(tgt, "maximum_threads_per_sm", 1536)))

    def _simt_launch_params(bm_v: int) -> tuple[int, int]:
        threads_v = (
            (64 if bm_v == 16 else 128) if bn == 32 else (256 if bm_v == 64 else 128)
        )
        smem_v = (2 * bk * w_stride + act_cols_tot * (bm_v + 4)) * 4
        est_regs_v = 72 if (bn == 64 and bm_v >= 32) else 64
        ctas_v = min(
            4,
            max_bpsm,
            smem_per_sm // max(1, smem_v),
            regs_per_sm // (est_regs_v * threads_v),
            max_tpsm // threads_v,
        )
        return threads_v, max(1, ctas_v)

    ksrc = f"""
template <int BM, int THREADS, int MIN_CTAS>
__global__ void __launch_bounds__(THREADS, MIN_CTAS) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{slot_params}) {{
  constexpr int kBN = {bn};
  constexpr int kAStride = BM + 4;
  constexpr int kNTx = kBN / 4;
  constexpr int kXShift = (kBN == 32) ? 3 : 4;
  constexpr int kXMask = kNTx - 1;
  constexpr int kNTy = THREADS / kNTx;
  constexpr int kTM = BM / kNTy;

  alignas(16) __shared__ float sm_act0[{act0_cols} * kAStride];
{sm_act1_decl}  alignas(16) __shared__ float sm_w[2][{bk}][{w_stride}];

  const int tid = static_cast<int>(threadIdx.x);
  const int ty = tid >> kXShift;
  const int tx = tid & kXMask;
  const int64_t blk_m0 = static_cast<int64_t>(blockIdx.x) * BM;
  const int valid_m = static_cast<int>(min(static_cast<int64_t>(BM), n_nodes - blk_m0));
  if (valid_m <= 0) return;

  // Stage 1: Load X tile [BM, K1] transposed into bank-conflict-free shared memory.
{x_load_code}
  __syncthreads();

{gemm1_and_stage2}
  __syncthreads();

  // Stage 3: GEMM 2: Y = H_act @ op(W2) in strict IEEE FP32 with 2-stage cp.async weight ring.
  {{
    const float* __restrict__ w2_p = reinterpret_cast<const float*>(static_arena + {w2_off}ULL);
    float* __restrict__ y_out = reinterpret_cast<float*>(dyn_arena + dyn_off_{y_sl});
    for (int n0 = 0; n0 < {d2}; n0 += kBN) {{
{w2_load}
      float acc[kTM][4];
#pragma unroll
      for (int ii = 0; ii < kTM; ++ii)
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) acc[ii][jj] = 0.0f;
      load_w2(0, 0);
      {w2_wait}
      __syncthreads();
      int st_w = 0;
      for (int k0 = 0; k0 < {h2}; k0 += {bk}) {{
        const int nxt_w = st_w ^ 1;
        const bool has_nxt = (k0 + {bk} < {h2});
        if (has_nxt) {{
          load_w2(nxt_w, k0 + {bk});
        }}
{fma2_loop}
        if (has_nxt) {{
          {w2_wait}
          __syncthreads();
        }}
        st_w = nxt_w;
      }}
{y_store_code}
      if (n0 + kBN < {d2}) __syncthreads();
    }}
  }}
}}
"""

    bm_s = reg.bm_small
    bm_l = reg.bm_large
    thr_s, ctas_s = _simt_launch_params(bm_s)
    thr_l, ctas_l = _simt_launch_params(bm_l)
    if bm_s == bm_l:
        launch = f"""  {{
    const int64_t n_nodes = {n_nodes_expr_s};
    if (n_nodes > 0) {{
      const int blocks = static_cast<int>((n_nodes + {bm_l - 1}LL) / {bm_l}LL);
      {kname}<{bm_l}, {thr_l}, {ctas_l}><<<blocks, {thr_l}, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{slot_args});
    }}
  }}"""
    else:
        launch = f"""  {{
    const int64_t n_nodes = {n_nodes_expr_s};
    if (n_nodes > 0) {{
      const int64_t tile_thr = static_cast<int64_t>(ctx->sm_count) * {bm_l * 2}LL;
      if (n_nodes <= tile_thr) {{
        const int blocks = static_cast<int>((n_nodes + {bm_s - 1}LL) / {bm_s}LL);
        {kname}<{bm_s}, {thr_s}, {ctas_s}><<<blocks, {thr_s}, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{slot_args});
      }} else {{
        const int blocks = static_cast<int>((n_nodes + {bm_l - 1}LL) / {bm_l}LL);
        {kname}<{bm_l}, {thr_l}, {ctas_l}><<<blocks, {thr_l}, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{slot_args});
      }}
    }}
  }}"""

    return ksrc, launch, tuple(write_keys), tuple(read_keys)
