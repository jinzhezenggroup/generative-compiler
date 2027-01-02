"""Persistent ``cp.async`` weight-ring ``FusedStaticChain`` CUDA kernel pass.

Matches arbitrary single-dynamic-axis (``S``) static-weight contraction chains
of length ``1..4`` (with optional static sub-row factor ``r in {1, 2}`` and
dimensions ``K, N <= 192``) bounded by hardware limits derived strictly from
:class:`CudaTargetInfo`:

.. code-block:: text

    [Optional Prologue: lane-private pointwise / residual / gather / slice / concat]
      -> Stage 0: Static-Weight Contraction G_0 (K_0 -> N_0, trans_b in {F, T})
      -> [Optional Stage 0 Epilogue / Bridge: bias / gate / act / VJP / slice / concat / scatter_add]
      -> ...
      -> Stage m: Static-Weight Contraction G_m (K_m -> N_m, trans_b in {F, T})
      -> [Optional Stage m Epilogue: bias / gate / act / VJP / residual]

This uniformly covers both forward projection/MLP/gated chains and symmetric
reverse-mode VJP chains (including in-register backward recomputation chains
``Z = X @ W -> Phi_VJP(dY, Z) -> dX = dZ @ W^T`` produced when
``allow_einsum="fused_only"`` is enabled).

Lowering targets two micro-kernels calibrated strictly from ``CudaTargetInfo``:

1. **Strict IEEE FP32 (``allow_tf32=False``)**: ``float4`` (``LDS.128``) SIMT
   register-tiled micro-kernel with transposed bank-conflict-free SMEM
   activation tiles ``sm_act[K][BM + 4]`` and a 2-stage double-buffered
   ``cp.async.cg`` SMEM weight ring ``sm_w[2][16][BN + 4]``. Strip-mines wide
   ``N in (64, 192]`` inside the same CTA so ``A`` is read/computed only once.
2. **BF16 / FP16 (``sm_80+``)**: ``mma.sync.aligned.m16n8k16`` Tensor Core
   micro-kernel with ``ldmatrix`` over ``sm_act[BM][K_pad + 8]`` and a 2-stage
   double-buffered ``cp.async.cg`` SMEM weight ring ``sm_w[2][32][BN + 8]``,
   executing epilogues directly on warp register fragments with
   ``uses_cublas=False`` for full multi-stream overlap.

Every emitted kernel enforces ``<= 128`` registers/thread and zero local stack
spilling (``STACK: 0``) via explicit ``CudaTargetInfo`` tile calibration and
``__launch_bounds__``.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from ....ir.dynamic_symbolic import SymDim, _sym_product
from ..cuda_resident_dynamic_expr import _emit_step_compute_stmt
from ..cuda_resident_dynamic_plan import _cuda_lit, _leading_sym_axis

# Pure lane-private scalar/pointwise ops legal inside prologue / epilogue DAGs.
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
    """Hardware resource budget for ``FusedStaticChain`` derived from ``CudaTargetInfo``."""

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
        max_dim: int = 256,
        max_stages: int = 4,
    ) -> FusedStaticChainBudget:
        """Derive SMEM, register, occupancy, and tile budgets from ``CudaTargetInfo``."""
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
        """Select ``(bm, bn, bk, threads, smem_bytes, min_ctas)`` for strict FP32 SIMT.

        All candidates enforce ``<= 128`` regs/thread (``acc[4][4]`` = 16 regs,
        ~56–72 total regs) and fit within both ``smem_per_block_bytes`` and
        multi-CTA SMEM residency derived from ``CudaTargetInfo``.
        """
        if not self.supported_simt or not stage_dims:
            return None
        max_n = max(n for _, n in stage_dims)
        max_k = max(k for k, _ in stage_dims)
        if max(max_k, max_n) > self.max_dim or min(max_k, max_n) < 4:
            return None
        bk = 16
        bn = 32 if max_n <= 32 else 64
        w_ring_bytes = 2 * bk * (bn + 4) * 4

        # Prefer BM=64 (higher arithmetic intensity & weight reuse) when >= 2 CTAs/SM
        # fit in SMEM (or >= 3 CTAs/SM on single-stage wide chains), falling back to
        # BM=32 and BM=16 for very wide multi-stage ping-pong chains.
        candidates: list[tuple[int, int, int]] = []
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
            # Require >= 3 CTAs/SM for BM=64 when a smaller BM=32 gives >= 3 CTAs/SM
            # and has much lower SMEM pressure on multi-stage wide graphs.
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
        """Select ``(bm, bn, bk, threads, smem_bytes, min_ctas)`` for ``sm_80+`` BF16/FP16 MMA.

        Uses ``BK = 32`` (two ``m16n8k16`` steps per ``cp.async`` ring stage) and
        row-major ``+8`` padded BF16/FP16 SMEM activation tiles.
        """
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

        # (bm, threads, est_regs)
        # - BM=64, BN=64: 4 warps (4Mx1N), 8 m16n8 tiles/warp -> ~64 regs/thr
        # - BM=32, BN=64: 4 warps (2Mx2N), 4 m16n8 tiles/warp -> ~48 regs/thr
        # - BM=64, BN=32: 4 warps (4Mx1N), 4 m16n8 tiles/warp -> ~48 regs/thr
        # - BM=32, BN=32: 2 warps (2Mx1N), 4 m16n8 tiles/warp -> ~48 regs/thr
        # - BM=16, BN=64: 2 warps (1Mx2N), 4 m16n8 tiles/warp -> ~48 regs/thr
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


@dataclass(frozen=True)
class ChainPrologue:
    """Optional lane-private prologue computing Stage 0's input directly into SMEM."""

    mode: typing.Literal["direct", "pointwise", "inner_concat"]
    steps: tuple[int, ...] = ()
    out_step: int = -1
    ext_inputs: tuple[int, ...] = ()
    # For direct / strided-slice load: base HBM tensor + inner offset/strides.
    base_step: int = -1
    col_lo: int = 0
    src_w: int = 0
    sub_stride: int = 0
    # For inner_concat prologue: tuple of (branch_base_step, branch_col_lo, branch_src_w, branch_w)
    concat_branches: tuple[tuple[int, int, int, int], ...] = ()


@dataclass(frozen=True)
class ChainBridge:
    """Bridge connecting Stage ``s`` output to Stage ``s+1`` input inside SMEM."""

    kind: typing.Literal[
        "none", "direct", "inner_slice", "inner_concat", "static_scatter_add"
    ]
    # For inner_slice: slice [col_lo : col_lo + next_k] from Stage s output.
    col_lo: int = 0
    # For inner_concat / static_scatter_add: offset where Stage s lands in Stage s+1 input.
    insert_lo: int = 0
    # External dynamic/static steps consumed by the bridge (concat peers or scatter base).
    ext_inputs: tuple[int, ...] = ()
    # Steps absorbed by this bridge (slice / concat / scatter_add / add / virtual views).
    steps: tuple[int, ...] = ()
    # For inner_concat: list of (branch_step_or_-1_for_prev_stage, col_lo, src_w, width)
    concat_specs: tuple[tuple[int, int, int, int], ...] = ()
    # For static_scatter_add: list of (src_step, col_lo_in_src, src_w, insert_lo_in_next_k, width)
    # representing full-width base tensors or non-overlapping static scatter_add slices summed into next_k.
    scatter_terms: tuple[tuple[int, int, int, int, int], ...] = ()


@dataclass(frozen=True)
class ChainStage:
    """One static-weight contraction + optional in-register epilogue + bridge."""

    gemm_step: int
    in_step: int
    weight_step: int
    k_dim: int
    n_dim: int
    weight_transposed: bool
    alpha: float
    epilogue_steps: tuple[int, ...] = ()
    epilogue_out_step: int = -1  # equals gemm_step when epilogue_steps is empty
    epilogue_ext_inputs: tuple[int, ...] = ()
    save_gemm_out: bool = False
    hbm_save_steps: tuple[int, ...] = ()  # epilogue outputs materialized to HBM
    bridge: ChainBridge = ChainBridge(kind="none")


@dataclass(frozen=True)
class FusedStaticChainRegion:
    """Matched 1..4-stage persistent weight-ring static contraction chain."""

    region_id: int
    sym_name: str
    sym_factor: int
    prologue: ChainPrologue
    stages: tuple[ChainStage, ...]
    use_mma: bool
    bm: int
    bn: int
    bk: int
    threads: int
    smem_bytes: int
    min_ctas: int
    needs_pingpong: bool
    max_act_primary: int
    max_act_secondary: int
    absorbed_steps: frozenset[int]
    hbm_output_steps: tuple[int, ...]
    ext_dyn_inputs: tuple[int, ...]
    ext_static_inputs: tuple[int, ...]
    first_step: int
    anchor_step: int


@dataclass(frozen=True)
class _ParsedStaticGemm:
    step: int
    sym_name: str
    r_sub: int
    in_step: int
    weight_step: int
    k_dim: int
    n_dim: int
    trans_b: bool
    alpha: float


def _parse_static_weight_gemm(
    plan: typing.Any,
    g_step: int,
    sym_shapes: list[tuple[SymDim, ...]],
    is_dynamic_step: list[bool],
    static_offsets: typing.Mapping[int, int],
    *,
    max_dim: int,
    max_r: int,
) -> _ParsedStaticGemm | None:
    """Parse an unbatched/r-subrow single-dynamic-axis static-weight float32 GEMM."""
    st = plan.steps[g_step]
    if (
        st.virtual
        or st.node.op != "einsum"
        or len(st.inputs) != 2
        or st.node.spec.dtype != "float32"
        or not st.gemm
    ):
        return None
    in0, in1 = st.inputs
    if is_dynamic_step[in0] == is_dynamic_step[in1]:
        return None
    dyn_pos = 0 if is_dynamic_step[in0] else 1
    wt_pos = 1 - dyn_pos
    a_step = st.inputs[dyn_pos]
    b_step = st.inputs[wt_pos]
    if b_step not in static_offsets:
        return None
    lbls = st.node.attrs["labels"]
    dyn_lbls = tuple(lbls[dyn_pos])
    wt_lbls = tuple(lbls[wt_pos])
    out_lbls = tuple(st.node.attrs["output"])
    sh_a = sym_shapes[a_step]
    sh_b = sym_shapes[b_step]
    sh_o = sym_shapes[g_step]

    # Peel optional leading unit-1 batch axis `(1, M, K) @ (1, K, N) -> (1, M, N)`.
    if len(dyn_lbls) == 3 and len(wt_lbls) == 3 and len(out_lbls) == 3:
        if not (
            dyn_lbls[0] == wt_lbls[0] == out_lbls[0]
            and sh_a[0].is_static
            and int(sh_a[0].factor) == 1
            and sh_b[0].is_static
            and int(sh_b[0].factor) == 1
            and sh_o[0].is_static
            and int(sh_o[0].factor) == 1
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
        trans_b = False
    elif wt_lbls == (n_lbl, k_lbl):
        trans_b = True
    else:
        return None

    lead_a = sh_a[:-1]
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
    r_sub = int(_sym_product(lead_a).factor)
    k_dim = int(sh_a[-1].factor)
    n_dim = int(sh_o[-1].factor)
    if r_sub < 1 or r_sub > max_r:
        return None
    if k_dim < 4 or n_dim < 4 or k_dim > max_dim or n_dim > max_dim:
        return None
    exp_b = (n_dim, k_dim) if trans_b else (k_dim, n_dim)
    if (int(sh_b[0].factor), int(sh_b[1].factor)) != exp_b:
        return None
    num, den = (int(x) for x in st.node.attrs.get("coefficient", (1, 1)))
    alpha = float(num) / float(den)
    return _ParsedStaticGemm(
        step=g_step,
        sym_name=sym_nm,
        r_sub=r_sub,
        in_step=a_step,
        weight_step=b_step,
        k_dim=k_dim,
        n_dim=n_dim,
        trans_b=trans_b,
        alpha=alpha,
    )


def _unwrap_strided_slice_a(
    plan: typing.Any,
    a_step: int,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_name: str,
    r_sub: int,
    k_dim: int,
    *,
    excluded_steps: frozenset[int],
    used_steps: set[int],
    hbm_kept_used: set[int],
) -> tuple[int, int, int, int, tuple[int, ...]] | None:
    """Unwrap pure views and contiguous/subrow inner slices to ``(base, col_lo, src_w, sub_stride, view_chain)``.

    Handles both virtual and non-virtual pure ``reshape``/``stop_gradient``/``slice``
    chains (e.g. ``slice(1, E, 4, 32) -> reshape(1, 2*E, 64)``), returning the
    underlying materialized float32 tensor and any pure-view steps traversed.
    """
    cur = a_step
    col_lo = 0
    sub_stride = k_dim
    strided_sliced = False
    traversed: list[int] = []

    while True:
        if cur in excluded_steps:
            return None
        if cur in used_steps and cur not in hbm_kept_used:
            return None
        st = plan.steps[cur]
        op = st.node.op
        if not st.virtual:
            # Allow unwrapping a non-virtual single-input inner slice or reshape
            # ONLY when we haven't already passed another slice and its source
            # is a clean dynamic float32 tensor.
            if (
                op in ("reshape", "stop_gradient")
                and len(st.inputs) == 1
                and not strided_sliced
            ):
                src = st.inputs[0]
                if (
                    plan.steps[src].node.spec.dtype == "float32"
                    and _sym_product(sym_shapes[src]).sym == sym_name
                    and int(_sym_product(sym_shapes[src]).factor)
                    == int(_sym_product(sym_shapes[cur]).factor)
                ):
                    traversed.append(cur)
                    cur = src
                    continue
            if op == "slice" and len(st.inputs) == 1 and not strided_sliced:
                sl = _parse_inner_slice_step(
                    plan, cur, sym_shapes, sym_name, r_sub, k_dim
                )
                if sl is not None:
                    src, add_lo, s_stride, is_str = sl
                    if col_lo == 0 or not is_str:
                        col_lo += add_lo
                        if is_str:
                            sub_stride = s_stride
                            strided_sliced = True
                        traversed.append(cur)
                        cur = src
                        continue
            break

        # Virtual step
        if op in ("reshape", "stop_gradient") and len(st.inputs) == 1:
            if strided_sliced and op == "reshape":
                return None
            traversed.append(cur)
            cur = st.inputs[0]
            continue
        if op == "transpose" and len(st.inputs) == 1:
            src_sh = sym_shapes[st.inputs[0]]
            axes = tuple(st.node.attrs["axes"])
            non_unit_in = [
                ax
                for ax, d in enumerate(src_sh)
                if not (d.is_static and int(d.factor) == 1)
            ]
            non_unit_out = [
                ax
                for ax in axes
                if not (src_sh[ax].is_static and int(src_sh[ax].factor) == 1)
            ]
            if non_unit_in == non_unit_out:
                traversed.append(cur)
                cur = st.inputs[0]
                continue
            return None
        if op == "slice" and len(st.inputs) == 1 and not strided_sliced:
            sl = _parse_inner_slice_step(plan, cur, sym_shapes, sym_name, r_sub, k_dim)
            if sl is None:
                return None
            src, add_lo, s_stride, is_str = sl
            if col_lo != 0 and is_str:
                return None
            col_lo += add_lo
            if is_str:
                sub_stride = s_stride
                strided_sliced = True
            traversed.append(cur)
            cur = src
            continue
        return None

    base_st = plan.steps[cur]
    if base_st.virtual or base_st.node.spec.dtype != "float32":
        return None
    sp_base = _sym_product(sym_shapes[cur])
    if sp_base.sym != sym_name:
        return None
    src_w = int(sp_base.factor)
    if col_lo < 0 or col_lo + (r_sub - 1) * sub_stride + k_dim > src_w:
        return None
    return cur, col_lo, src_w, sub_stride, tuple(traversed)


def _parse_inner_slice_step(
    plan: typing.Any,
    s_idx: int,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_name: str,
    r_sub: int,
    expected_k: int,
) -> tuple[int, int, int, bool] | None:
    """Parse an inner-axis slice on ``sym_name`` -> ``(src, col_lo, sub_stride, is_strided)``."""
    st = plan.steps[s_idx]
    if st.node.op != "slice" or len(st.inputs) != 1:
        return None
    src = st.inputs[0]
    src_sh = sym_shapes[src]
    ranges = tuple(st.node.attrs["ranges"])
    if len(ranges) != len(src_sh):
        return None
    dyn_ax = -1
    for ax, d in enumerate(src_sh):
        if d.sym == sym_name and int(d.factor) == 1:
            dyn_ax = ax
            break
        if not (d.is_static and int(d.factor) == 1):
            return None
    if dyn_ax < 0:
        return None
    if int(ranges[dyn_ax][0]) != 0 or int(ranges[dyn_ax][1]) != int(
        plan.steps[src].node.spec.shape[dyn_ax]
    ):
        return None
    sl_ax = -1
    for ax in range(dyn_ax + 1, len(src_sh)):
        lo, hi = int(ranges[ax][0]), int(ranges[ax][1])
        ext = int(plan.steps[src].node.spec.shape[ax])
        if lo != 0 or hi != ext:
            if sl_ax >= 0:
                return None
            sl_ax = ax
    if sl_ax < 0:
        return src, 0, expected_k, False
    outer_prod = 1
    for ax in range(dyn_ax + 1, sl_ax):
        outer_prod *= int(plan.steps[src].node.spec.shape[ax])
    trailing_w = 1
    for ax in range(sl_ax + 1, len(src_sh)):
        trailing_w *= int(plan.steps[src].node.spec.shape[ax])
    lo_s, hi_s = int(ranges[sl_ax][0]), int(ranges[sl_ax][1])
    ext_s = int(plan.steps[src].node.spec.shape[sl_ax])
    slice_w = (hi_s - lo_s) * trailing_w
    if outer_prod == 1 and slice_w == r_sub * expected_k:
        return src, lo_s * trailing_w, expected_k, False
    if r_sub > 1 and outer_prod == r_sub and slice_w == expected_k:
        return src, lo_s * trailing_w, ext_s * trailing_w, True
    return None


def _parse_static_gather_slice(
    plan: typing.Any,
    s_idx: int,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_name: str,
    expected_w: int,
    *,
    uniform_constants: typing.Mapping[int, typing.Any],
) -> tuple[int, int] | None:
    """If ``s_idx`` is a static-axis contiguous ``gather`` (e.g. ``gather(x, axis=2, pos=(2,))``),
    return ``(src_step, col_lo)``."""
    st = plan.steps[s_idx]
    if st.node.op != "gather" or len(st.inputs) != 1:
        return None
    src = st.inputs[0]
    src_sh = sym_shapes[src]
    out_sh = sym_shapes[s_idx]
    sym_ax = _leading_sym_axis(src_sh, sym_name)
    if sym_ax is None or _leading_sym_axis(out_sh, sym_name) != sym_ax:
        return None
    if int(src_sh[sym_ax].factor) != 1 or int(out_sh[sym_ax].factor) != 1:
        return None
    ax = int(st.node.attrs.get("axis", -1))
    if ax < 0:
        ax += len(src_sh)
    if ax <= sym_ax:
        return None
    if any(int(src_sh[a].factor) != 1 for a in range(sym_ax + 1, ax)):
        return None
    positions = st.node.attrs.get("positions")
    if not isinstance(positions, (tuple, list)) or not positions:
        return None
    pos_ints = [int(p) for p in positions]
    # Require contiguous ascending indices (e.g. (2,) or (1, 2)).
    if any(pos_ints[j] != pos_ints[0] + j for j in range(1, len(pos_ints))):
        return None
    trailing = 1
    for a in range(ax + 1, len(src_sh)):
        trailing *= int(src_sh[a].factor)
    if len(pos_ints) * trailing != expected_w:
        return None
    if pos_ints[0] < 0 or pos_ints[-1] >= int(src_sh[ax].factor):
        return None
    if s_idx in uniform_constants:
        return None
    return src, pos_ints[0] * trailing


def _parse_inner_concat_step(
    plan: typing.Any,
    s_idx: int,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_name: str,
    expected_w: int,
) -> tuple[tuple[int, int], ...] | None:
    """If ``s_idx`` concatenates dynamic tensors along an inner static axis on ``sym_name``,
    return ``tuple((branch_step, branch_width), ...)``."""
    st = plan.steps[s_idx]
    if st.node.op != "concat" or len(st.inputs) < 2 or len(st.inputs) > 8:
        return None
    sh_c = sym_shapes[s_idx]
    sym_ax = _leading_sym_axis(sh_c, sym_name)
    if sym_ax is None or int(sh_c[sym_ax].factor) != 1:
        return None
    ax_c = int(st.node.attrs.get("axis", -1))
    if ax_c < 0:
        ax_c += len(sh_c)
    if ax_c <= sym_ax:
        return None
    if any(int(sh_c[a].factor) != 1 for a in range(sym_ax + 1, ax_c)):
        return None
    tot = 0
    branches: list[tuple[int, int]] = []
    for ch in st.inputs:
        sp = _sym_product(sym_shapes[ch])
        if sp.sym != sym_name or plan.steps[ch].node.spec.dtype != "float32":
            return None
        w_ch = int(sp.factor)
        if w_ch < 1:
            return None
        branches.append((ch, w_ch))
        tot += w_ch
    if tot != expected_w:
        return None
    return tuple(branches)


def _match_epilogue_dag(
    plan: typing.Any,
    root_step: int,
    sym_name: str,
    sym_factor: int,
    width: int,
    consumers: dict[int, set[int]],
    is_dynamic_step: list[bool],
    sym_shapes: list[tuple[SymDim, ...]],
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    output_step_set: typing.AbstractSet[int],
    excluded_steps: frozenset[int],
    used_steps: set[int],
    hbm_kept_used: set[int],
    *,
    max_ops: int,
    max_step_bound: int,
) -> tuple[tuple[int, ...], int, tuple[int, ...], bool, tuple[int, ...]]:
    """Greedily absorb a forward lane-private pointwise epilogue DAG after ``root_step``.

    Absorbs pure elementwise / bias / activation / gate chains of width ``width``
    on ``(sym_name, sym_factor)`` (e.g., ``+ bias -> clamp -> SiLU`` or
    ``* gate + residual``) as long as all external inputs are available before
    the chain and all absorbed steps have width ``width`` or ``1``.

    Returns ``(epi_steps, epi_out_step, ext_inputs, save_root, hbm_save_steps)``.
    """

    def _virtual_static_view_base(ch: int) -> int | None:
        st_v = plan.steps[ch]
        if (
            st_v.virtual
            and st_v.node.op in ("broadcast", "reshape", "stop_gradient")
            and len(st_v.inputs) == 1
        ):
            src_v = st_v.inputs[0]
            if src_v in uniform_constants:
                return src_v
            if (
                not is_dynamic_step[src_v]
                and src_v in static_offsets
                and int(_sym_product(sym_shapes[src_v]).factor) in (1, width)
            ):
                return src_v
        return None

    epi_set: set[int] = set()
    ext_ins: set[int] = set()
    # Breadth-first forward expansion from root_step across single-width pointwise ops.
    frontier = sorted(c for c in consumers[root_step] if c >= 0 and c < max_step_bound)
    while frontier and len(epi_set) < max_ops:
        next_frontier: list[int] = []
        progressed = False
        for c in frontier:
            if (
                c in epi_set
                or c in excluded_steps
                or c in used_steps
                or c in uniform_constants
            ):
                continue
            st_c = plan.steps[c]
            op_c = st_c.node.op
            if (
                op_c not in CHAIN_POINTWISE_OPS
                or st_c.node.spec.symmetries
                or st_c.node.spec.dtype not in ("float32", "bool")
            ):
                continue
            if not is_dynamic_step[c]:
                continue
            sp_c = _sym_product(sym_shapes[c])
            if sp_c != SymDim(sym_name, sym_factor * width):
                continue
            # All inputs of `c` must be either:
            # - root_step or already in epi_set
            # - uniform constant
            # - static scalar / width-1 / width-`width` vector in static_offsets
            # - dynamic float32/bool tensor of matching width or width 1 produced before root_step
            ok_in = True
            cand_ext: list[int] = []
            for ch in st_c.inputs:
                if ch == root_step or ch in epi_set or ch in uniform_constants:
                    continue
                vs_base = _virtual_static_view_base(ch)
                if vs_base is not None:
                    if vs_base in static_offsets:
                        cand_ext.append(vs_base)
                    continue
                if not is_dynamic_step[ch]:
                    if ch in static_offsets and int(
                        _sym_product(sym_shapes[ch]).factor
                    ) in (1, width):
                        cand_ext.append(ch)
                        continue
                    ok_in = False
                    break
                # Dynamic external input: must be non-virtual, float32/bool, produced before root_step
                # (so anchoring at the epilogue end never creates a dependency cycle), and width in {1, width}.
                if (
                    ch >= root_step
                    or plan.steps[ch].virtual
                    or ch in excluded_steps
                    or (ch in used_steps and ch not in hbm_kept_used)
                    or plan.steps[ch].node.spec.dtype not in ("float32", "bool")
                    or _sym_product(sym_shapes[ch])
                    not in (
                        SymDim(sym_name, sym_factor * width),
                        SymDim(sym_name, sym_factor),
                    )
                ):
                    ok_in = False
                    break
                cand_ext.append(ch)
            if not ok_in:
                continue
            # Ensure we don't explode dynamic external inputs.
            new_dyn_ext = sum(
                1 for e in (ext_ins | set(cand_ext)) if is_dynamic_step[e]
            )
            if new_dyn_ext > 4:
                continue
            # Only absorb a step if ALL its inputs that depend on root_step are already in epi_set
            # (or wait until a later iteration in the frontier).
            epi_set.add(c)
            ext_ins.update(cand_ext)
            progressed = True
            for cc in sorted(consumers[c]):
                if cc >= 0 and cc < max_step_bound and cc not in epi_set:
                    next_frontier.append(cc)
        if not progressed:
            break
        frontier = sorted(set(next_frontier))

    if not epi_set:
        return (), root_step, (), True, ()

    # Trim any dead-end virtual steps or non-useful trailing steps that only add
    # extra HBM saves without eliminating any consumer launch.
    # Determine which steps in epi_set have external consumers outside epi_set.
    def _has_ext_cons(s: int) -> bool:
        if s in output_step_set:
            return True
        return any(c not in epi_set for c in consumers[s])

    # Trim pure zero-copy view leaves (reshape / stop_gradient / broadcast) that
    # escape to external consumers: absorbing bare reshapes forces duplicate HBM
    # writes and blocks downstream zero-copy aliasing and bridge discovery.
    trimmed_v = True
    while trimmed_v and epi_set:
        trimmed_v = False
        for s in sorted(epi_set, reverse=True):
            op_s = plan.steps[s].node.op
            if op_s in ("reshape", "stop_gradient", "broadcast") and not any(
                c in epi_set for c in consumers[s]
            ):
                epi_set.remove(s)
                trimmed_v = True
                break

    if not epi_set:
        return (), root_step, (), True, ()

    # Keep only non-virtual HBM saves; virtual steps with external consumers are
    # kept OUT of absorbed_steps (or trimmed if they are leaves).
    trimmed = True
    while trimmed and epi_set:
        trimmed = False
        for s in sorted(epi_set, reverse=True):
            # A virtual step that escapes to an external consumer cannot be absorbed
            # as an HBM output; remove it (and anything depending only on it).
            if plan.steps[s].virtual and _has_ext_cons(s):
                epi_set.remove(s)
                trimmed = True
                break
            # Any step whose inputs were removed must also be removed.
            if any(
                ch != root_step
                and ch not in epi_set
                and ch not in ext_ins
                and ch not in uniform_constants
                and _virtual_static_view_base(ch) is None
                for ch in plan.steps[s].inputs
            ):
                epi_set.remove(s)
                trimmed = True
                break

    if not epi_set:
        return (), root_step, (), True, ()

    # Also require that non-virtual HBM outputs of the epilogue are float32
    # (never write bool mask buffers from the fused kernel; trim bool leaves).
    trimmed_b = True
    while trimmed_b and epi_set:
        trimmed_b = False
        for s in sorted(epi_set, reverse=True):
            if _has_ext_cons(s) and plan.steps[s].node.spec.dtype != "float32":
                epi_set.remove(s)
                trimmed_b = True
                break
            # Drop steps whose inputs disappeared
            if any(
                ch != root_step
                and ch not in epi_set
                and ch not in ext_ins
                and ch not in uniform_constants
                and _virtual_static_view_base(ch) is None
                for ch in plan.steps[s].inputs
            ):
                epi_set.remove(s)
                trimmed_b = True
                break

    if not epi_set:
        return (), root_step, (), True, ()

    # Recompute ext_ins accurately for the surviving epi_set.
    final_ext: set[int] = set()
    for s in epi_set:
        for ch in plan.steps[s].inputs:
            if ch == root_step or ch in epi_set or ch in uniform_constants:
                continue
            vs_base = _virtual_static_view_base(ch)
            if vs_base is not None:
                if vs_base in static_offsets:
                    final_ext.add(vs_base)
            elif is_dynamic_step[ch] or ch in static_offsets:
                final_ext.add(ch)

    hbm_saves = tuple(
        sorted(s for s in epi_set if not plan.steps[s].virtual and _has_ext_cons(s))
    )
    # Limit to at most 2 HBM outputs per stage epilogue so register pressure stays minimal.
    if len(hbm_saves) > 2:
        return (), root_step, (), True, ()
    save_root = root_step in output_step_set or any(
        c not in epi_set for c in consumers[root_step]
    )
    epi_out = hbm_saves[-1] if hbm_saves else max(epi_set)
    return (
        tuple(sorted(epi_set)),
        epi_out,
        tuple(sorted(final_ext)),
        save_root,
        hbm_saves,
    )


def _match_prologue_dag(
    plan: typing.Any,
    g0: _ParsedStaticGemm,
    consumers: dict[int, set[int]],
    is_dynamic_step: list[bool],
    sym_shapes: list[tuple[SymDim, ...]],
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    output_step_set: typing.AbstractSet[int],
    excluded_steps: frozenset[int],
    used_steps: set[int],
    hbm_kept_used: set[int],
    *,
    max_ops: int,
) -> tuple[ChainPrologue, set[int]] | None:
    """Match an optional lane-private prologue feeding Stage 0 directly into SMEM.

    Supports three clean modes:
    1. ``pointwise``: lane-private pointwise / activation-VJP DAG of width ``K_0``
       whose intermediate steps are exclusively consumed by ``g0`` (e.g.
       ``where / mul / add`` SiLU VJP feeding ``dX = dZ @ W^T``).
    2. ``inner_concat``: inner-axis concatenation of 2..8 tensors feeding ``g0``
       exclusively (eliminating the concat copy kernel + HBM buffer).
    3. ``direct``: direct HBM load (with optional contiguous or ``r=2`` strided
       inner slice unwrapping, eliminating standalone slice/reshape copies).
    """
    sym_name = g0.sym_name
    r_sub = g0.r_sub
    k0 = g0.k_dim

    # First check if a_step is a single-consumer inner concat (r_sub == 1).
    a_root = g0.in_step
    if (
        r_sub == 1
        and a_root not in excluded_steps
        and a_root not in used_steps
        and a_root not in output_step_set
    ):
        st_a = plan.steps[a_root]
        if st_a.node.op == "concat" and consumers[a_root] == {g0.step}:
            cb = _parse_inner_concat_step(plan, a_root, sym_shapes, sym_name, k0)
            if cb is not None:
                specs: list[tuple[int, int, int, int]] = []
                ext_c: set[int] = set()
                abs_c: set[int] = {a_root}
                ok_c = True
                for b_s, b_w in cb:
                    unw = _unwrap_strided_slice_a(
                        plan,
                        b_s,
                        sym_shapes,
                        sym_name,
                        1,
                        b_w,
                        excluded_steps=excluded_steps,
                        used_steps=used_steps,
                        hbm_kept_used=hbm_kept_used,
                    )
                    if unw is None:
                        ok_c = False
                        break
                    base_b, lo_b, sw_b, _, trav_b = unw
                    if base_b >= g0.step:
                        ok_c = False
                        break
                    specs.append((base_b, lo_b, sw_b, b_w))
                    ext_c.add(base_b)
                    for tv in trav_b:
                        if consumers[tv] <= ({a_root} | set(trav_b)):
                            abs_c.add(tv)
                if ok_c and len(ext_c) <= 8:
                    return (
                        ChainPrologue(
                            mode="inner_concat",
                            out_step=a_root,
                            ext_inputs=tuple(sorted(ext_c)),
                            concat_branches=tuple(specs),
                        ),
                        abs_c,
                    )

    # Next try backward lane-private pointwise prologue (e.g. SiLU VJP / gate VJP / residual add)
    # when a_root is a single-consumer pointwise op of matching width (sym_name, r_sub * k0).
    if (
        a_root not in excluded_steps
        and a_root not in used_steps
        and a_root not in output_step_set
        and not plan.steps[a_root].virtual
        and plan.steps[a_root].node.op in CHAIN_POINTWISE_OPS
        and plan.steps[a_root].node.op not in ("reshape", "broadcast", "stop_gradient")
        and consumers[a_root] == {g0.step}
    ):
        pro_set: set[int] = set()
        ext_ins: set[int] = set()
        stk: list[int] = [a_root]
        ok_pro = True
        while stk:
            cur = stk.pop()
            if cur in pro_set or cur in uniform_constants:
                continue
            if len(pro_set) >= max_ops:
                ok_pro = False
                break
            if cur in excluded_steps:
                ok_pro = False
                break
            if cur in used_steps:
                if (
                    cur in hbm_kept_used
                    and is_dynamic_step[cur]
                    and plan.steps[cur].node.spec.dtype in ("float32", "bool")
                    and _sym_product(sym_shapes[cur])
                    in (SymDim(sym_name, r_sub * k0), SymDim(sym_name, r_sub))
                ):
                    ext_ins.add(cur)
                    continue
                ok_pro = False
                break
            st_c = plan.steps[cur]
            op_c = st_c.node.op
            if not is_dynamic_step[cur]:
                if cur in static_offsets and int(
                    _sym_product(sym_shapes[cur]).factor
                ) in (1, k0):
                    ext_ins.add(cur)
                    continue
                if (
                    st_c.virtual
                    and op_c in ("broadcast", "reshape", "stop_gradient")
                    and len(st_c.inputs) == 1
                ):
                    pro_set.add(cur)
                    stk.append(st_c.inputs[0])
                    continue
                ok_pro = False
                break
            sp_c = _sym_product(sym_shapes[cur])
            if sp_c not in (SymDim(sym_name, r_sub * k0), SymDim(sym_name, r_sub)):
                ok_pro = False
                break
            # Can absorb `cur` into prologue if it is pointwise, not an output,
            # and all its consumers are inside (pro_set | {g0.step}) (or wait to verify after walk).
            if (
                op_c in CHAIN_POINTWISE_OPS
                and not st_c.node.spec.symmetries
                and st_c.node.spec.dtype in ("float32", "bool")
                and cur not in output_step_set
            ):
                # Check if `cur` has external consumers outside our candidate cone;
                # if so, stop walking and treat `cur` as an external HBM input (if non-virtual).
                ext_c = {u for u in consumers[cur] if u != g0.step and u not in pro_set}
                if cur != a_root and ext_c:
                    if st_c.virtual:
                        ok_pro = False
                        break
                    ext_ins.add(cur)
                    continue
                pro_set.add(cur)
                stk.extend(st_c.inputs)
            else:
                if st_c.virtual:
                    ok_pro = False
                    break
                ext_ins.add(cur)

        if ok_pro and pro_set:
            # Verify no absorbed non-virtual prologue step escapes outside pro_set | {g0.step}.
            # Demote escaping steps cleanly to ext_ins.
            changed = True
            while changed:
                changed = False
                for u in list(pro_set):
                    if u == a_root:
                        continue
                    if any(c != g0.step and c not in pro_set for c in consumers[u]):
                        if plan.steps[u].virtual:
                            ok_pro = False
                            break
                        pro_set.remove(u)
                        ext_ins.add(u)
                        changed = True
                        break
            # Prune any absorbed step that became unreachable from a_root after demotion.
            if ok_pro and a_root in pro_set:
                reach: set[int] = set()
                new_ext: set[int] = set()
                st2 = [a_root]
                while st2:
                    cur = st2.pop()
                    if cur in reach or cur in uniform_constants:
                        continue
                    if cur in pro_set:
                        reach.add(cur)
                        st2.extend(plan.steps[cur].inputs)
                    else:
                        if is_dynamic_step[cur] or cur in static_offsets:
                            new_ext.add(cur)
                dyn_ext = [e for e in new_ext if is_dynamic_step[e]]
                if (
                    reach
                    and len(dyn_ext) <= 6
                    and all(
                        not plan.steps[e].virtual
                        and e < g0.step
                        and plan.steps[e].node.spec.dtype in ("float32", "bool")
                        for e in dyn_ext
                    )
                ):
                    return (
                        ChainPrologue(
                            mode="pointwise",
                            steps=tuple(sorted(reach)),
                            out_step=a_root,
                            ext_inputs=tuple(sorted(new_ext)),
                        ),
                        reach,
                    )

    # Fallback: direct HBM load (with strided/contiguous slice & reshape unwrapping).
    unw = _unwrap_strided_slice_a(
        plan,
        a_root,
        sym_shapes,
        sym_name,
        r_sub,
        k0,
        excluded_steps=excluded_steps,
        used_steps=used_steps,
        hbm_kept_used=hbm_kept_used,
    )
    if unw is None:
        return None
    base_s, col_lo, src_w, sub_stride, trav = unw
    if base_s >= g0.step:
        return None
    # Absorb traversed single-consumer pure views/slices (e.g. non-virtual slice before GEMM)
    # so their standalone copy kernels are completely eliminated!
    abs_views: set[int] = set()
    for tv in trav:
        if (
            tv not in output_step_set
            and tv not in excluded_steps
            and tv not in used_steps
            and consumers[tv] <= ({g0.step} | set(trav))
        ):
            abs_views.add(tv)
    return (
        ChainPrologue(
            mode="direct",
            base_step=base_s,
            col_lo=col_lo,
            src_w=src_w,
            sub_stride=sub_stride,
            ext_inputs=(base_s,),
        ),
        abs_views,
    )


def _find_next_stage_bridge(
    plan: typing.Any,
    prev_out: int,
    prev_w: int,
    sym_name: str,
    r_sub: int,
    parsed_gemms: dict[int, _ParsedStaticGemm],
    consumers: dict[int, set[int]],
    sym_shapes: list[tuple[SymDim, ...]],
    uniform_constants: typing.Mapping[int, typing.Any],
    output_step_set: typing.AbstractSet[int],
    excluded_steps: frozenset[int],
    used_steps: set[int],
    hbm_kept_used: set[int],
    chain_absorbed: set[int],
    *,
    max_dim: int = 256,
) -> tuple[_ParsedStaticGemm, ChainBridge, bool] | None:
    """Find a downstream static-weight contraction connected to ``prev_out`` via a clean SMEM bridge.

    Supports:
    - ``direct``: ``prev_out`` (possibly via pure reshapes) directly feeds ``g_next``.
    - ``inner_slice``: contiguous inner slice/gather of ``prev_out`` feeds ``g_next``
      (e.g., ``96->96 -> gather(slice 2, width 32) -> 32->64``).
    - ``inner_concat``: inner-axis concat containing ``prev_out`` feeds ``g_next``
      (e.g., ``32->32 -> concat(prev_out, ext)[48] -> 48->64``).
    - ``static_scatter_add``: static-axis ``scatter_add(prev_out) + ext_base`` feeds ``g_next``
      (symmetric backward counterpart of ``inner_slice``, e.g. ``64->32 -> scatter_add + ext(96) -> 96->96``).

    Returns ``(next_gemm, bridge, prev_has_other_consumers)`` or ``None``.
    """

    def _follow_views_to_gemm(
        start: int, expected_w: int
    ) -> tuple[_ParsedStaticGemm, list[int]] | None:
        """Follow pure reshape/stop_gradient wrappers forward to a parsed static GEMM."""
        cur = start
        v_steps: list[int] = []
        for _ in range(4):
            for c in sorted(consumers[cur]):
                if (
                    c in parsed_gemms
                    and c not in used_steps
                    and c not in chain_absorbed
                ):
                    gp = parsed_gemms[c]
                    if (
                        gp.sym_name == sym_name
                        and gp.r_sub == r_sub
                        and gp.k_dim == expected_w
                        and gp.in_step == cur
                    ):
                        return gp, v_steps
            # Single-consumer pure reshape/stop_gradient
            nxt_views = [
                c
                for c in consumers[cur]
                if c >= 0
                and c not in excluded_steps
                and c not in used_steps
                and c not in chain_absorbed
                and plan.steps[c].node.op in ("reshape", "stop_gradient")
                and len(plan.steps[c].inputs) == 1
                and _sym_product(sym_shapes[c]) == SymDim(sym_name, r_sub * expected_w)
            ]
            if len(nxt_views) == 1:
                v_steps.append(nxt_views[0])
                cur = nxt_views[0]
            else:
                break
        return None

    # 1. Direct bridge
    direct_res = _follow_views_to_gemm(prev_out, prev_w)
    if direct_res is not None:
        gp, v_steps = direct_res
        b_steps = tuple(
            v
            for v in v_steps
            if consumers[v] <= (set(v_steps) | {gp.step}) and v not in output_step_set
        )
        other_cons = prev_out in output_step_set or any(
            c not in (set(b_steps) | {gp.step}) for c in consumers[prev_out]
        )
        return gp, ChainBridge(kind="direct", steps=b_steps), other_cons

    if r_sub != 1:
        return None

    # 2. Inner-slice or static-gather bridge (e.g. 96 -> slice/gather(32) -> 32->64)
    # Walk through optional reshape wrappers on prev_out to inspect slice/gather consumers.
    slice_roots: list[tuple[int, list[int]]] = [(prev_out, [])]
    for c in sorted(consumers[prev_out]):
        if (
            c >= 0
            and c not in excluded_steps
            and c not in used_steps
            and c not in chain_absorbed
            and plan.steps[c].node.op in ("reshape", "stop_gradient")
            and _sym_product(sym_shapes[c]) == SymDim(sym_name, prev_w)
        ):
            slice_roots.append((c, [c]))
    for sr, sr_views in slice_roots:
        for c in sorted(consumers[sr]):
            if c < 0 or c in excluded_steps or c in used_steps or c in chain_absorbed:
                continue
            op_c = plan.steps[c].node.op
            if op_c not in ("slice", "gather"):
                continue
            cw = int(_sym_product(sym_shapes[c]).factor)
            if cw < 4 or cw >= prev_w:
                continue
            col_lo: int | None = None
            if op_c == "slice":
                sl_p = _parse_inner_slice_step(plan, c, sym_shapes, sym_name, 1, cw)
                if sl_p is not None and sl_p[0] == sr and not sl_p[3]:
                    col_lo = sl_p[1]
            else:
                gt_p = _parse_static_gather_slice(
                    plan,
                    c,
                    sym_shapes,
                    sym_name,
                    cw,
                    uniform_constants=uniform_constants,
                )
                if gt_p is not None and gt_p[0] == sr:
                    col_lo = gt_p[1]
            if col_lo is None:
                continue
            res_g = _follow_views_to_gemm(c, cw)
            if res_g is None:
                continue
            gp, post_v = res_g
            cand_b = set(sr_views) | {c} | set(post_v)
            b_steps = tuple(
                sorted(
                    s
                    for s in cand_b
                    if s not in output_step_set and consumers[s] <= (cand_b | {gp.step})
                )
            )
            # Only require `c` itself to be exclusively consumed by gp (so slice copy disappears)
            if c not in b_steps:
                continue
            other_cons = prev_out in output_step_set or any(
                u not in (set(b_steps) | {gp.step}) for u in consumers[prev_out]
            )
            return (
                gp,
                ChainBridge(kind="inner_slice", col_lo=col_lo, steps=b_steps),
                other_cons,
            )

    # 3. Inner-concat bridge (e.g. 32->32 -> concat(prev_out, ext)[48] -> 48->64)
    for c in sorted(consumers[prev_out]):
        if (
            c < 0
            or c in excluded_steps
            or c in used_steps
            or c in chain_absorbed
            or c in output_step_set
            or plan.steps[c].node.op != "concat"
        ):
            continue
        cw = int(_sym_product(sym_shapes[c]).factor)
        if cw <= prev_w or cw > max_dim:
            continue
        cb = _parse_inner_concat_step(plan, c, sym_shapes, sym_name, cw)
        if cb is None:
            continue
        res_g = _follow_views_to_gemm(c, cw)
        if res_g is None:
            continue
        gp, post_v = res_g
        if consumers[c] > (set(post_v) | {gp.step}):
            continue
        # Ensure prev_out appears exactly once in concat branches, and all other branches
        # are clean external dynamic float32 tensors available before gp.
        specs: list[tuple[int, int, int, int]] = []
        ext_c: set[int] = set()
        insert_lo = -1
        cur_off = 0
        ok_cb = True
        for b_s, b_w in cb:
            if b_s == prev_out:
                if insert_lo >= 0:
                    ok_cb = False
                    break
                insert_lo = cur_off
                specs.append((-1, 0, prev_w, prev_w))
            else:
                unw = _unwrap_strided_slice_a(
                    plan,
                    b_s,
                    sym_shapes,
                    sym_name,
                    1,
                    b_w,
                    excluded_steps=excluded_steps,
                    used_steps=used_steps,
                    hbm_kept_used=hbm_kept_used,
                )
                if unw is None or unw[0] >= gp.step or unw[0] in chain_absorbed:
                    ok_cb = False
                    break
                specs.append((unw[0], unw[1], unw[2], b_w))
                ext_c.add(unw[0])
            cur_off += b_w
        if not ok_cb or insert_lo < 0 or len(ext_c) > 4:
            continue
        b_steps = tuple(
            sorted(
                {c}
                | {
                    v
                    for v in post_v
                    if v not in output_step_set
                    and consumers[v] <= (set(post_v) | {gp.step})
                }
            )
        )
        other_cons = prev_out in output_step_set or any(
            u not in (set(b_steps) | {gp.step}) for u in consumers[prev_out]
        )
        return (
            gp,
            ChainBridge(
                kind="inner_concat",
                insert_lo=insert_lo,
                ext_inputs=tuple(sorted(ext_c)),
                steps=b_steps,
                concat_specs=tuple(specs),
            ),
            other_cons,
        )

    # 4. Static-axis scatter_add + N-input add bridge (backward adjoint of inner_slice:
    #    prev_out -> [reshape] -> scatter_add(axis=inner, pos=(p,)) -> add(sc, other_1, ...) -> [reshape] -> gp)
    def _parse_static_scatter_slice(
        sc_idx: int, expected_out_w: int
    ) -> tuple[int, int, int] | None:
        """If ``sc_idx`` is a contiguous static-axis ``scatter_add`` of width ``expected_out_w``,
        return ``(in_step, insert_lo, in_w)``."""
        st_s = plan.steps[sc_idx]
        if st_s.node.op != "scatter_add" or len(st_s.inputs) != 1:
            return None
        out_sh_s = sym_shapes[sc_idx]
        if int(_sym_product(out_sh_s).factor) != expected_out_w:
            return None
        sym_ax_s = _leading_sym_axis(out_sh_s, sym_name)
        if sym_ax_s is None or int(out_sh_s[sym_ax_s].factor) != 1:
            return None
        ax_s = int(st_s.node.attrs.get("axis", -1))
        if ax_s < 0:
            ax_s += len(out_sh_s)
        if ax_s <= sym_ax_s or any(
            int(out_sh_s[a].factor) != 1 for a in range(sym_ax_s + 1, ax_s)
        ):
            return None
        pos_s = st_s.node.attrs.get("positions")
        if not isinstance(pos_s, (tuple, list)) or not pos_s:
            return None
        pos_i = [int(p) for p in pos_s]
        if any(pos_i[j] != pos_i[0] + j for j in range(1, len(pos_i))):
            return None
        trail_s = 1
        for a in range(ax_s + 1, len(out_sh_s)):
            trail_s *= int(out_sh_s[a].factor)
        in_w_s = len(pos_i) * trail_s
        in_step_s = st_s.inputs[0]
        if _sym_product(sym_shapes[in_step_s]) != SymDim(sym_name, in_w_s):
            return None
        return in_step_s, pos_i[0] * trail_s, in_w_s

    for sr, sr_views in slice_roots:
        for sc in sorted(consumers[sr]):
            if (
                sc < 0
                or sc in excluded_steps
                or sc in used_steps
                or sc in chain_absorbed
                or sc in output_step_set
                or plan.steps[sc].node.op != "scatter_add"
                or len(plan.steps[sc].inputs) != 1
            ):
                continue
            sc_w = int(_sym_product(sym_shapes[sc]).factor)
            if sc_w <= prev_w or sc_w > max_dim:
                continue
            parsed_sc = _parse_static_scatter_slice(sc, sc_w)
            if parsed_sc is None or parsed_sc[0] != sr or parsed_sc[2] != prev_w:
                continue
            insert_lo = parsed_sc[1]
            # Check single consumer `add` combining `sc` with 1..5 other terms
            # (each either a full-width tensor or a static-axis scatter_add slice).
            if len(consumers[sc]) != 1:
                continue
            add_s = next(iter(consumers[sc]))
            if (
                add_s < 0
                or add_s in excluded_steps
                or add_s in used_steps
                or add_s in chain_absorbed
                or add_s in output_step_set
                or plan.steps[add_s].node.op != "add"
                or not (2 <= len(plan.steps[add_s].inputs) <= 6)
            ):
                continue
            coeffs = plan.steps[add_s].node.attrs.get("coefficients", ())
            if coeffs and any(
                (
                    tuple(c_v) != (1, 1)
                    if isinstance(c_v, (tuple, list))
                    else int(c_v) != 1
                )
                for c_v in coeffs
            ):
                continue
            res_g = _follow_views_to_gemm(add_s, sc_w)
            if res_g is None:
                continue
            gp, post_v = res_g
            if consumers[add_s] > (set(post_v) | {gp.step}):
                continue
            terms_list: list[tuple[int, int, int, int, int]] = []
            ext_sc: set[int] = set()
            extra_abs_sc: set[int] = set()
            ok_terms = True
            for other_in in plan.steps[add_s].inputs:
                if other_in == sc:
                    continue
                # Check if `other_in` is itself a single-consumer static scatter_add slice!
                oth_sc = (
                    _parse_static_scatter_slice(other_in, sc_w)
                    if (
                        other_in not in excluded_steps
                        and other_in not in used_steps
                        and other_in not in chain_absorbed
                        and other_in not in output_step_set
                    )
                    else None
                )
                if oth_sc is not None:
                    o_in_step, o_ins_lo, o_in_w = oth_sc
                    unw_o = _unwrap_strided_slice_a(
                        plan,
                        o_in_step,
                        sym_shapes,
                        sym_name,
                        1,
                        o_in_w,
                        excluded_steps=excluded_steps,
                        used_steps=used_steps,
                        hbm_kept_used=hbm_kept_used,
                    )
                    if (
                        unw_o is None
                        or unw_o[0] >= gp.step
                        or unw_o[0] in chain_absorbed
                    ):
                        ok_terms = False
                        break
                    terms_list.append((unw_o[0], unw_o[1], unw_o[2], o_ins_lo, o_in_w))
                    ext_sc.add(unw_o[0])
                    if consumers[other_in] <= {add_s}:
                        extra_abs_sc.add(other_in)
                        for tv_o in unw_o[4]:
                            if consumers[tv_o] <= ({other_in} | set(unw_o[4])):
                                extra_abs_sc.add(tv_o)
                else:
                    unw_o = _unwrap_strided_slice_a(
                        plan,
                        other_in,
                        sym_shapes,
                        sym_name,
                        1,
                        sc_w,
                        excluded_steps=excluded_steps,
                        used_steps=used_steps,
                        hbm_kept_used=hbm_kept_used,
                    )
                    if (
                        unw_o is None
                        or unw_o[0] >= gp.step
                        or unw_o[0] in chain_absorbed
                    ):
                        ok_terms = False
                        break
                    terms_list.append((unw_o[0], unw_o[1], unw_o[2], 0, sc_w))
                    ext_sc.add(unw_o[0])
            if not ok_terms or not terms_list or len(ext_sc) > 5:
                continue
            cand_b = set(sr_views) | {sc, add_s} | extra_abs_sc | set(post_v)
            b_steps = tuple(
                sorted(
                    s
                    for s in cand_b
                    if s not in output_step_set and consumers[s] <= (cand_b | {gp.step})
                )
            )
            if sc not in b_steps or add_s not in b_steps:
                continue
            other_cons = prev_out in output_step_set or any(
                u not in (set(b_steps) | {gp.step}) for u in consumers[prev_out]
            )
            return (
                gp,
                ChainBridge(
                    kind="static_scatter_add",
                    insert_lo=insert_lo,
                    ext_inputs=tuple(sorted(ext_sc)),
                    steps=b_steps,
                    scatter_terms=tuple(terms_list),
                ),
                other_cons,
            )

    return None


def match_fused_static_chains(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    is_dynamic_step: list[bool],
    unbatched_gemm_steps: frozenset[int] | set[int],
    *,
    target: typing.Any,
    excluded_steps: frozenset[int],
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    mutable_static_steps: frozenset[int] | set[int],
    output_step_set: typing.AbstractSet[int],
    sym_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None = None,
    use_mma: bool = False,
    budget: FusedStaticChainBudget | None = None,
) -> list[FusedStaticChainRegion]:
    """Match non-overlapping 1..4-stage persistent weight-ring static contraction chains.

    100% model-agnostic and target-calibrated from ``CudaTargetInfo``:
    - Absorbs multi-GEMM chains (2..4 stages, including partial-slice, inner-concat,
      and backward scatter_add+add bridges as well as backward remat replay chains).
    - Absorbs single-GEMM chains with non-empty prologues or epilogues (eliminating
      pre/post pointwise/VJP/concat/slice kernels and their intermediate HBM round-trips).
    - Absorbs standalone wide high-cardinality FP32 projections (``N in (64, 192]``)
      that would otherwise fall back to serialized cuBLAS SGEMM, and standalone
      BF16/FP16 static-weight projections (``K, N <= 192``) that would otherwise
      dispatch to serialized cuBLAS WMMA kernels.
    """
    hw_budget = (
        budget if budget is not None else FusedStaticChainBudget.from_target(target)
    )
    if use_mma and not hw_budget.supported_mma:
        return []
    if not use_mma and not hw_budget.supported_simt:
        return []

    n_steps = len(plan.steps)
    consumers: dict[int, set[int]] = {i: set() for i in range(n_steps)}
    for i, st in enumerate(plan.steps):
        if i in uniform_constants:
            continue
        for ch in st.inputs:
            consumers[ch].add(i)
    for out_s in output_step_set:
        consumers[out_s].add(-1)

    parsed_gemms: dict[int, _ParsedStaticGemm] = {}
    for g in sorted(unbatched_gemm_steps):
        if g in excluded_steps:
            continue
        p = _parse_static_weight_gemm(
            plan,
            g,
            sym_shapes,
            is_dynamic_step,
            static_offsets,
            max_dim=hw_budget.max_dim,
            max_r=hw_budget.max_r,
        )
        if p is not None:
            parsed_gemms[g] = p

    if not parsed_gemms:
        return []

    idx_targets = frozenset((index_target_symbols or {}).values())
    high_card_syms = (
        frozenset(s for s in sym_order if s not in idx_targets)
        if (len(sym_order) > 1 and idx_targets)
        else frozenset(sym_order)
    )

    def _nonvirt_consumers(
        root_cons: typing.Iterable[int], exclude: typing.AbstractSet[int]
    ) -> set[int]:
        out: set[int] = set()
        seen: set[int] = set()
        stk = list(root_cons)
        while stk:
            c = stk.pop()
            if c in seen or c in exclude:
                continue
            seen.add(c)
            if c == -1 or not plan.steps[c].virtual:
                out.add(c)
            else:
                stk.extend(consumers[c])
        return out

    used_steps: set[int] = set()
    hbm_kept_used: set[int] = set()
    regions: list[FusedStaticChainRegion] = []

    for g0_step in sorted(parsed_gemms):
        if g0_step in used_steps:
            continue
        g0 = parsed_gemms[g0_step]

        # Match optional prologue feeding Stage 0.
        pro_res = _match_prologue_dag(
            plan,
            g0,
            consumers,
            is_dynamic_step,
            sym_shapes,
            uniform_constants,
            static_offsets,
            output_step_set,
            excluded_steps,
            used_steps,
            hbm_kept_used,
            max_ops=hw_budget.max_pointwise_ops,
        )
        if pro_res is None:
            continue
        prologue, pro_absorbed = pro_res

        # Build chain of 1..max_stages contractions greedily forward.
        stages: list[ChainStage] = []
        chain_absorbed: set[int] = set(pro_absorbed)
        cur_g = g0

        for stage_idx in range(hw_budget.max_stages):
            chain_absorbed.add(cur_g.step)
            # Determine upper step bound so epilogue does not jump past unrelated constraints.
            epi_steps, epi_out, epi_ext, save_g, hbm_saves = _match_epilogue_dag(
                plan,
                cur_g.step,
                cur_g.sym_name,
                cur_g.r_sub,
                cur_g.n_dim,
                consumers,
                is_dynamic_step,
                sym_shapes,
                uniform_constants,
                static_offsets,
                output_step_set,
                excluded_steps,
                used_steps | chain_absorbed,
                hbm_kept_used,
                max_ops=hw_budget.max_pointwise_ops,
                max_step_bound=n_steps,
            )

            # Check if `epi_out` (or `cur_g.step`) connects via a clean bridge to a next GEMM.
            next_info: tuple[_ParsedStaticGemm, ChainBridge, bool] | None = None
            if stage_idx + 1 < hw_budget.max_stages:
                next_info = _find_next_stage_bridge(
                    plan,
                    epi_out,
                    cur_g.n_dim,
                    cur_g.sym_name,
                    cur_g.r_sub,
                    parsed_gemms,
                    consumers,
                    sym_shapes,
                    uniform_constants,
                    output_step_set,
                    excluded_steps,
                    used_steps,
                    hbm_kept_used,
                    chain_absorbed | set(epi_steps),
                    max_dim=hw_budget.max_dim,
                )

            if next_info is not None:
                next_g, bridge, prev_other_cons = next_info
                # If `epi_out` has NO external consumers other than the bridge + next_g,
                # drop it from HBM saves so it stays 100% in registers/SMEM!
                eff_hbm_saves = (
                    hbm_saves
                    if prev_other_cons
                    else tuple(s for s in hbm_saves if s != epi_out)
                )
                eff_save_g = save_g if (epi_steps or prev_other_cons) else False
                # Double-check whether cur_g.step itself has external consumers outside
                # (epi_steps | bridge.steps | {next_g.step}).
                if not epi_steps:
                    eff_save_g = prev_other_cons
                else:
                    eff_save_g = cur_g.step in output_step_set or any(
                        c not in (set(epi_steps) | set(bridge.steps) | {next_g.step})
                        for c in consumers[cur_g.step]
                    )

                # Test if adding next_g stays within hardware SMEM/register budgets.
                cand_stage = ChainStage(
                    gemm_step=cur_g.step,
                    in_step=cur_g.in_step,
                    weight_step=cur_g.weight_step,
                    k_dim=cur_g.k_dim,
                    n_dim=cur_g.n_dim,
                    weight_transposed=cur_g.trans_b,
                    alpha=cur_g.alpha,
                    epilogue_steps=epi_steps,
                    epilogue_out_step=epi_out,
                    epilogue_ext_inputs=epi_ext,
                    save_gemm_out=eff_save_g,
                    hbm_save_steps=eff_hbm_saves,
                    bridge=bridge,
                )
                cand_next_stub = ChainStage(
                    gemm_step=next_g.step,
                    in_step=next_g.in_step,
                    weight_step=next_g.weight_step,
                    k_dim=next_g.k_dim,
                    n_dim=next_g.n_dim,
                    weight_transposed=next_g.trans_b,
                    alpha=next_g.alpha,
                    epilogue_out_step=next_g.step,
                    save_gemm_out=True,
                )
                cand_stages = (*stages, cand_stage, cand_next_stub)
                if (
                    _select_chain_hw_config(hw_budget, cand_stages, use_mma=use_mma)
                    is not None
                ):
                    stages.append(cand_stage)
                    chain_absorbed.update(epi_steps)
                    chain_absorbed.update(bridge.steps)
                    cur_g = next_g
                    continue

            # Terminate chain at cur_g.
            stages.append(
                ChainStage(
                    gemm_step=cur_g.step,
                    in_step=cur_g.in_step,
                    weight_step=cur_g.weight_step,
                    k_dim=cur_g.k_dim,
                    n_dim=cur_g.n_dim,
                    weight_transposed=cur_g.trans_b,
                    alpha=cur_g.alpha,
                    epilogue_steps=epi_steps,
                    epilogue_out_step=epi_out,
                    epilogue_ext_inputs=epi_ext,
                    save_gemm_out=save_g,
                    hbm_save_steps=hbm_saves,
                    bridge=ChainBridge(kind="none"),
                )
            )
            chain_absorbed.update(epi_steps)
            break

        # Decide whether this chain should be fused vs left to standalone kernels:
        # 1. Any multi-stage chain (2..4 GEMMs): ALWAYS fuse!
        # 2. Any 1-stage chain with a non-empty pointwise/concat prologue or epilogue,
        #    or absorbed slice/view copy: ALWAYS fuse!
        # 3. Bare 1-stage GEMM:
        #    - In FP32: fuse wide high-cardinality contractions (`N > 64`, `K, N <= 192`)
        #      that otherwise fall back to serialized cuBLAS SGEMM, keeping bare narrow
        #      `N <= 64` GEMMs on `static_simt_fp32` (128x64).
        #    - In BF16/FP16: fuse immutable static-weight contractions (`K, N >= 8`,
        #      `<= 192`) on ANY dynamic axis (`E` or `N`) so serialized cuBLAS WMMA
        #      launches are absorbed into `uses_cublas=False` persistent MMA kernels!
        has_structural_prologue = (
            prologue.mode == "inner_concat"
            and stages[0].weight_step not in mutable_static_steps
        ) or (
            prologue.col_lo != 0
            and max(stages[0].k_dim, stages[0].n_dim) <= 64
            and (g0.r_sub * stages[0].k_dim * stages[0].n_dim > 2048)
        )
        # Preserve algebraic `concat @ W` splitting when W is a mutable runtime input
        # and there is no epilogue or multi-stage chain to fuse.
        if (
            len(stages) == 1
            and prologue.mode == "inner_concat"
            and not any(bool(s.epilogue_steps) for s in stages)
            and stages[0].weight_step in mutable_static_steps
        ):
            continue
        is_multi = len(stages) >= 2
        # 3. Require genuine structural fusion (multi-stage chain, immutable
        #    inner_concat prologue, narrow strided-slice col_lo != 0 prologue
        #    strictly above inline-SIMT r*K*N <= 2048, or high-cardinality
        #    multi-symbol wide strict-FP32 N > 64 projection with a pointwise
        #    epilogue/prologue that would otherwise fall back to serialized
        #    cuBLAS SGEMM + separate NodeLocal HBM round-trip).
        #    Single-symbol / narrow single-stage GEMMs stay on inline_simt /
        #    inline_mma / static_simt_fp32 (128x64) so we never steal register-
        #    resident or 128x64 single-GEMM workloads. In strict FP32, restrict
        #    chains to high-cardinality axes so low-cardinality scatter-target
        #    axes keep Split-K / cuBLAS occupancy.
        is_multi_sym_high_card = (
            len(sym_order) > 1 and bool(idx_targets) and g0.sym_name in high_card_syms
        )
        has_wide_high_card_fusion = (
            (not use_mma)
            and is_multi_sym_high_card
            and len(stages) == 1
            and stages[0].n_dim > 64
            and (
                (bool(stages[0].epilogue_steps) and not stages[0].save_gemm_out)
                or prologue.mode == "pointwise"
            )
        )
        if not (is_multi or has_structural_prologue or has_wide_high_card_fusion):
            continue
        if not use_mma and (not is_multi) and g0.sym_name not in high_card_syms:
            continue

        # Select final hardware tile config from CudaTargetInfo.
        hw_cfg = _select_chain_hw_config(hw_budget, stages, use_mma=use_mma)
        if hw_cfg is None:
            continue
        # In strict IEEE FP32 SIMT, single-stage chains require BM >= 64 for
        # high weight reuse, whereas multi-stage chains (>= 2 GEMMs) allow
        # BM >= 32 (still TM=4 x TN=4 float4 LDS.128 = 8 FMA/LDS at BN=64) so
        # wide ping-pong chains (e.g. 96->96, 128->128) stay fused in SMEM
        # instead of spilling intermediate activations through HBM.
        min_simt_bm = 32 if is_multi else 64
        if not use_mma and hw_cfg[0] < min_simt_bm:
            continue
        bm, bn, bk, threads, smem_bytes, min_ctas, needs_pp, max_p1, max_p2 = hw_cfg

        # Collect all external inputs, HBM outputs, and verify topological soundness.
        ext_dyn: set[int] = set()
        ext_stat: set[int] = set()
        for e in prologue.ext_inputs:
            if e in chain_absorbed:
                continue
            if is_dynamic_step[e]:
                ext_dyn.add(e)
            elif e in static_offsets:
                ext_stat.add(e)
        for stg in stages:
            ext_stat.add(stg.weight_step)
            for e in (*stg.epilogue_ext_inputs, *stg.bridge.ext_inputs):
                if e in chain_absorbed:
                    continue
                if is_dynamic_step[e]:
                    ext_dyn.add(e)
                elif e in static_offsets:
                    ext_stat.add(e)

        if len(ext_dyn) > 8:
            continue
        if any(
            e in excluded_steps
            or (e in used_steps and e not in hbm_kept_used)
            or plan.steps[e].virtual
            or plan.steps[e].node.spec.dtype not in ("float32", "bool")
            for e in ext_dyn
        ):
            continue

        hbm_outs_list: list[int] = []
        for stg in stages:
            if stg.save_gemm_out and stg.gemm_step not in hbm_outs_list:
                hbm_outs_list.append(stg.gemm_step)
            for hs in stg.hbm_save_steps:
                if hs not in hbm_outs_list:
                    hbm_outs_list.append(hs)
        if not hbm_outs_list:
            continue

        # Keep externally-referenced virtual steps out of absorbed_steps (transitively,
        # to a fixed point) BEFORE checking non-virtual escapes so a shared virtual view
        # never retains an unmaterialized internal producer inside absorbed_final.
        absorbed_mut = set(chain_absorbed)
        changed_virt = True
        while changed_virt:
            changed_virt = False
            for a_s in list(absorbed_mut):
                if not plan.steps[a_s].virtual:
                    continue
                if a_s in output_step_set or any(
                    c not in absorbed_mut for c in consumers[a_s]
                ):
                    absorbed_mut.remove(a_s)
                    changed_virt = True
        absorbed_final = frozenset(absorbed_mut)

        # Verify no absorbed non-virtual step outside hbm_outs_list escapes to external consumers.
        hbm_out_set = set(hbm_outs_list)
        bad_escape = False
        for a_s in absorbed_final:
            if a_s in hbm_out_set or plan.steps[a_s].virtual:
                continue
            if a_s in output_step_set or any(
                c not in absorbed_final for c in consumers[a_s]
            ):
                bad_escape = True
                break
        if bad_escape:
            continue
        if absorbed_final & used_steps:
            continue

        all_ext_ins = ext_dyn | ext_stat
        max_in_step = max(all_ext_ins, default=-1)
        all_ext_cons: set[int] = set()
        for ho in hbm_outs_list:
            all_ext_cons.update(_nonvirt_consumers(consumers[ho], absorbed_final))
        min_ext_cons = min((c for c in all_ext_cons if c >= 0), default=10**9)

        # Pick a non-virtual, non-excluded anchor strictly in (max_in_step, min_ext_cons)
        # so emitting the fused kernel at anchor_step guarantees zero topological cycles.
        valid_anchors = [
            s
            for s in absorbed_final
            if max_in_step < s < min_ext_cons
            and not plan.steps[s].virtual
            and s not in excluded_steps
        ]
        if not valid_anchors:
            continue
        anchor_step = max(valid_anchors)
        first_step = min(absorbed_final)

        reg = FusedStaticChainRegion(
            region_id=len(regions),
            sym_name=g0.sym_name,
            sym_factor=g0.r_sub,
            prologue=prologue,
            stages=tuple(stages),
            use_mma=use_mma,
            bm=bm,
            bn=bn,
            bk=bk,
            threads=threads,
            smem_bytes=smem_bytes,
            min_ctas=min_ctas,
            needs_pingpong=needs_pp,
            max_act_primary=max_p1,
            max_act_secondary=max_p2,
            absorbed_steps=absorbed_final,
            hbm_output_steps=tuple(hbm_outs_list),
            ext_dyn_inputs=tuple(sorted(ext_dyn)),
            ext_static_inputs=tuple(sorted(ext_stat)),
            first_step=first_step,
            anchor_step=anchor_step,
        )
        regions.append(reg)
        used_steps.update(absorbed_final)
        hbm_kept_used.update(hbm_outs_list)

    return regions


def _select_chain_hw_config(
    budget: FusedStaticChainBudget,
    stages: typing.Sequence[ChainStage],
    *,
    use_mma: bool,
) -> tuple[int, int, int, int, int, int, bool, int, int] | None:
    """Compute activation buffer plan and select target-calibrated tile config."""
    dims = [(s.k_dim, s.n_dim) for s in stages]
    bn_est = 32 if max(n for _, n in dims) <= 32 else 64

    # Determine whether any intermediate stage needs a ping-pong activation buffer.
    # A stage can overwrite sm_act in-place iff all its output columns fit in a single
    # BN pass (`n_dim <= bn_est`), because all `acc` values reside in registers simultaneously
    # until the K-loop completes and `__syncthreads()` synchronizes all readers!
    # For `static_scatter_add` or `inner_concat`, we also need `n_dim <= bn_est` for in-place.
    needs_pingpong = False
    for idx in range(len(stages) - 1):
        stg = stages[idx]
        if stg.n_dim > bn_est:
            needs_pingpong = True
            break

    if not needs_pingpong:
        max_p1 = max(s.k_dim for s in stages)
        max_p2 = 0
    else:
        # Even stages (0, 2) read primary & write secondary; odd stages (1, 3) read secondary & write primary.
        even_ks = [stages[i].k_dim for i in range(0, len(stages), 2)]
        odd_ks = [stages[i].k_dim for i in range(1, len(stages), 2)]
        max_p1 = max(even_ks, default=16)
        max_p2 = max(odd_ks, default=16)

    cfg = (
        budget.select_mma_config(
            dims,
            needs_pingpong=needs_pingpong,
            max_act_primary=max_p1,
            max_act_secondary=max_p2,
        )
        if use_mma
        else budget.select_simt_config(
            dims,
            needs_pingpong=needs_pingpong,
            max_act_primary=max_p1,
            max_act_secondary=max_p2,
        )
    )
    if cfg is None:
        return None
    bm, bn, bk, threads, smem_bytes, min_ctas = cfg
    return bm, bn, bk, threads, smem_bytes, min_ctas, needs_pingpong, max_p1, max_p2


def emit_fused_static_chain_helpers(*, prefix: str) -> str:
    """Emit shared ``cp.async`` weight-ring PTX intrinsics for ``FusedStaticChain``."""
    return f"""
__device__ __forceinline__ void {prefix}fsc_cp_async_16(void* smem_ptr, const void* gmem_ptr) {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" :: "r"(addr), "l"(gmem_ptr));
#else
  *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}}

__device__ __forceinline__ void {prefix}fsc_cp_async_commit() {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\\n" ::);
#endif
}}

__device__ __forceinline__ void {prefix}fsc_cp_async_wait0() {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group 0;\\n" ::);
#endif
}}
"""


def _collect_chain_slots_and_keys(
    reg: FusedStaticChainRegion,
    *,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    static_offsets: typing.Mapping[int, int],
    mutable_static_steps: frozenset[int],
    dyn_slot_id: typing.Mapping[int, int],
) -> tuple[list[int], tuple[typing.Any, ...], tuple[typing.Any, ...]]:
    """Collect dynamic arena slot IDs and DAG scheduler read/write keys."""
    slots: set[int] = set()
    read_keys: set[typing.Any] = set()
    write_keys: set[typing.Any] = set()

    for s_in in reg.ext_dyn_inputs:
        sl = dyn_slot_id[s_in]
        slots.add(sl)
        read_keys.add(sl)
    for s_out in reg.hbm_output_steps:
        sl = dyn_slot_id[s_out]
        slots.add(sl)
        write_keys.add(sl)
    for s_st in reg.ext_static_inputs:
        if s_st in mutable_static_steps and s_st in static_offsets:
            sz = int(_sym_product(sym_shapes[s_st]).factor) * int(
                plan.steps[s_st].node.spec.itemsize
            )
            read_keys.add(("static", static_offsets[s_st], static_offsets[s_st] + sz))
    return (
        sorted(slots),
        tuple(sorted(write_keys, key=str)),
        tuple(sorted(read_keys, key=str)),
    )


def _emit_inline_pointwise_block(
    steps: typing.Sequence[int],
    *,
    seed_vars: dict[int, str],
    out_step: int,
    sym_name: str,
    sym_factor: int,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_ids: typing.Mapping[str, int],
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    table_offsets: typing.Mapping[int, int],
    mutable_static_steps: frozenset[int],
    dyn_slot_id: typing.Mapping[int, int],
    node_invariant_widths: typing.Mapping[int, int],
    fp16_dyn_steps: frozenset[int],
    use_bf16: bool,
    var_prefix: str,
) -> tuple[list[str], str, dict[int, str]]:
    """Compile a lane-private scalar DAG to inline CUDA statements."""
    el_ty = "__nv_bfloat16" if use_bf16 else "__half"
    el_to_f = "__bfloat162float" if use_bf16 else "__half2float"
    lvars = dict(seed_vars)
    lines: list[str] = []
    tmp_cnt = [0]
    step_set = set(steps)

    # Hoist external dynamic & static-vector inputs into `lvars` so `sym_factor > 1`,
    # `fp16_dyn_steps`, and repeated CSE references all emit single coalesced `__ldg` loads.
    for s_p in steps:
        for inp_s in plan.steps[s_p].inputs:
            if inp_s in lvars or inp_s in step_set or inp_s in uniform_constants:
                continue
            if inp_s in dyn_slot_id and plan.steps[inp_s].node.spec.dtype in (
                "float32",
                "bool",
            ):
                sh_e = sym_shapes[inp_s]
                sp_e = _sym_product(sh_e)
                if sp_e.sym == sym_name and (int(sp_e.factor) % sym_factor) == 0:
                    w_e = int(sp_e.factor) // sym_factor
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
                    v_nm = f"{var_prefix}_ext_{inp_s}"
                    lines.append(f"      const {v_ty} {v_nm} = {ld_e};")
                    lvars[inp_s] = v_nm
            elif inp_s in static_offsets and inp_s not in dyn_slot_id:
                w_st = int(_sym_product(sym_shapes[inp_s]).factor)
                loc_st = "0u" if w_st == 1 else "col_c"
                st_off = static_offsets[inp_s]
                v_ty = (
                    "bool" if plan.steps[inp_s].node.spec.dtype == "bool" else "float"
                )
                if v_ty == "bool":
                    ld_st = f"(__ldg(reinterpret_cast<const uint8_t*>(static_arena + {st_off}ULL) + ({loc_st})) != 0u)"
                elif inp_s in mutable_static_steps:
                    ld_st = f"reinterpret_cast<const float*>(static_arena + {st_off}ULL)[{loc_st}]"
                else:
                    ld_st = f"__ldg(reinterpret_cast<const float*>(static_arena + {st_off}ULL) + ({loc_st}))"
                v_nm = f"{var_prefix}_st_{inp_s}"
                lines.append(f"      const {v_ty} {v_nm} = {ld_st};")
                lvars[inp_s] = v_nm

    def _emit_step(s_p: int) -> str:
        if s_p in lvars:
            return lvars[s_p]
        sh_sp = sym_shapes[s_p]
        sf_div = sym_factor if any(not d.is_static for d in sh_sp) else 1
        w_sp = int(_sym_product(sh_sp).factor) // max(1, sf_div)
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
            node_sym=sym_name,
            local_vars=lvars,
            node_invariant_widths=node_invariant_widths,
            fp16_dyn_steps=fp16_dyn_steps,
            lowp_is_bf16=use_bf16,
            force_i32=True,
            tmp_counter=tmp_cnt,
        )
        for pl in pre_p:
            lines.append(f"      {pl}")
        v_ty = "bool" if plan.steps[s_p].node.spec.dtype == "bool" else "float"
        v_nm = f"{var_prefix}_{s_p}"
        lines.append(f"      const {v_ty} {v_nm} = {val_p};")
        lvars[s_p] = v_nm
        return v_nm

    for s_p in steps:
        _emit_step(s_p)
    ret_var = _emit_step(out_step)
    return lines, ret_var, lvars


def emit_fused_static_chain_simt_kernel(
    reg: FusedStaticChainRegion,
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
) -> tuple[str, str, tuple[typing.Any, ...], tuple[typing.Any, ...]]:
    """Emit one strict IEEE FP32 (``allow_tf32=False``) ``cp.async`` weight-ring SIMT chain kernel."""
    bm = reg.bm
    bn = reg.bn
    bk = reg.bk
    threads = reg.threads
    a_stride = bm + 4
    w_stride = bn + 4
    n_tx = bn // 4  # 8 (BN=32) or 16 (BN=64)
    n_ty = threads // n_tx  # 8 or 16
    tm = bm // n_ty  # 2 or 4
    x_shift = 3 if n_tx == 8 else 4
    x_mask = n_tx - 1

    sorted_slots, write_keys, read_keys = _collect_chain_slots_and_keys(
        reg,
        plan=plan,
        sym_shapes=sym_shapes,
        static_offsets=static_offsets,
        mutable_static_steps=mutable_static_steps,
        dyn_slot_id=dyn_slot_id,
    )
    slot_params = "".join(f", size_t dyn_off_{sl}" for sl in sorted_slots)
    slot_args = "".join(f", ctx->dyn_offsets[{sl}]" for sl in sorted_slots)

    k0 = reg.stages[0].k_dim
    r_sub = reg.sym_factor

    # ---- Prologue code: populate sm_act0[0..k0-1][0..bm-1] ----
    pro = reg.prologue
    if pro.mode == "direct":
        base_sl = dyn_slot_id[pro.base_step]
        if (
            r_sub == 1
            and (k0 % 4) == 0
            and (pro.src_w % 4) == 0
            and (pro.col_lo % 4) == 0
        ):
            k0_v4 = k0 // 4
            sw4 = pro.src_w // 4
            lo4 = pro.col_lo // 4
            pro_code = f"""  {{
    const float4* __restrict__ a_v4 = reinterpret_cast<const float4*>(dyn_arena + dyn_off_{base_sl});
    for (int idx = tid; idx < {bm * k0_v4}; idx += {threads}) {{
      const int r = idx / {k0_v4};
      const int c4 = idx - r * {k0_v4};
      const float4 fv = (r < valid_m)
          ? __ldg(a_v4 + static_cast<size_t>(blk_m0 + r) * {sw4}ULL + {lo4} + c4)
          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      sm_act0[(c4 * 4 + 0) * {a_stride} + r] = fv.x;
      sm_act0[(c4 * 4 + 1) * {a_stride} + r] = fv.y;
      sm_act0[(c4 * 4 + 2) * {a_stride} + r] = fv.z;
      sm_act0[(c4 * 4 + 3) * {a_stride} + r] = fv.w;
    }}
  }}"""
        elif (
            r_sub > 1
            and (k0 % 4) == 0
            and (pro.src_w % 4) == 0
            and (pro.col_lo % 4) == 0
            and (pro.sub_stride % 4) == 0
        ):
            k0_v4 = k0 // 4
            sw4 = pro.src_w // 4
            lo4 = pro.col_lo // 4
            ss4 = pro.sub_stride // 4
            pro_code = f"""  {{
    const float4* __restrict__ a_v4 = reinterpret_cast<const float4*>(dyn_arena + dyn_off_{base_sl});
    for (int idx = tid; idx < {bm * k0_v4}; idx += {threads}) {{
      const int r = idx / {k0_v4};
      const int c4 = idx - r * {k0_v4};
      float4 fv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (r < valid_m) {{
        const uint64_t ugr = static_cast<uint64_t>(blk_m0 + r);
        const size_t e_i = static_cast<size_t>(ugr / {r_sub}u);
        const size_t sb_i = static_cast<size_t>(ugr % {r_sub}u);
        fv = __ldg(a_v4 + e_i * {sw4}ULL + {lo4}ULL + sb_i * {ss4}ULL + c4);
      }}
      sm_act0[(c4 * 4 + 0) * {a_stride} + r] = fv.x;
      sm_act0[(c4 * 4 + 1) * {a_stride} + r] = fv.y;
      sm_act0[(c4 * 4 + 2) * {a_stride} + r] = fv.z;
      sm_act0[(c4 * 4 + 3) * {a_stride} + r] = fv.w;
    }}
  }}"""
        else:
            if r_sub == 1:
                idx_expr = f"static_cast<size_t>(blk_m0 + r) * {pro.src_w}ULL + {pro.col_lo}ULL + c"
            else:
                idx_expr = f"(static_cast<size_t>((blk_m0 + r) / {r_sub}) * {pro.src_w}ULL + {pro.col_lo}ULL + static_cast<size_t>((blk_m0 + r) % {r_sub}) * {pro.sub_stride}ULL + c)"
            pro_code = f"""  {{
    const float* __restrict__ a_p = reinterpret_cast<const float*>(dyn_arena + dyn_off_{base_sl});
    for (int idx = tid; idx < {bm * k0}; idx += {threads}) {{
      const int r = idx / {k0};
      const int c = idx - r * {k0};
      sm_act0[c * {a_stride} + r] = (r < valid_m) ? __ldg(a_p + {idx_expr}) : 0.0f;
    }}
  }}"""
    elif pro.mode == "inner_concat":
        branch_blocks: list[str] = []
        col_cur = 0
        for b_base, b_lo, b_sw, b_w in pro.concat_branches:
            b_sl = dyn_slot_id[b_base]
            branch_blocks.append(
                f"""    {{
      const float* __restrict__ bp = reinterpret_cast<const float*>(dyn_arena + dyn_off_{b_sl});
      for (int idx = tid; idx < {bm * b_w}; idx += {threads}) {{
        const int r = idx / {b_w};
        const int c = idx - r * {b_w};
        sm_act0[({col_cur} + c) * {a_stride} + r] = (r < valid_m)
            ? __ldg(bp + static_cast<size_t>(blk_m0 + r) * {b_sw}ULL + {b_lo}ULL + c)
            : 0.0f;
      }}
    }}"""
            )
            col_cur += b_w
        pro_code = "  {\n" + "\n".join(branch_blocks) + "\n  }"
    else:
        # Lane-private pointwise prologue DAG (e.g. SiLU VJP / gate VJP / add).
        pro_lines, pro_ret, _ = _emit_inline_pointwise_block(
            pro.steps,
            seed_vars={},
            out_step=pro.out_step,
            sym_name=reg.sym_name,
            sym_factor=r_sub,
            plan=plan,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            table_offsets=table_offsets,
            mutable_static_steps=mutable_static_steps,
            dyn_slot_id=dyn_slot_id,
            node_invariant_widths=node_invariant_widths,
            fp16_dyn_steps=frozenset(),
            use_bf16=False,
            var_prefix="pro",
        )
        pro_body = "\n".join(pro_lines)
        pro_code = f"""  {{
    for (int idx = tid; idx < {bm * k0}; idx += {threads}) {{
      const int r = idx / {k0};
      const int c = idx - r * {k0};
      float pv = 0.0f;
      if (r < valid_m) {{
        const int64_t node_i = blk_m0 + r;
        const unsigned int col_c = static_cast<unsigned int>(c);
{pro_body}
        pv = {pro_ret};
      }}
      sm_act0[c * {a_stride} + r] = pv;
    }}
  }}"""

    # 2D grid (m_tiles, n_tiles) for bare 1-stage direct-prologue wide-N kernels
    # saturates SMs on both axes. For epilogue-fused wide-N chains on high-
    # cardinality axes, keep a 1D M-grid so each CTA loads X into sm_act0 ONCE
    # and reuses it across all N-tiles (cutting input HBM reads by ceil(N/BN)).
    use_2d_grid_simt = (
        len(reg.stages) == 1
        and pro.mode == "direct"
        and not reg.stages[0].epilogue_steps
        and reg.stages[0].n_dim > bn
    )
    n_tiles_2d_simt = (reg.stages[0].n_dim + bn - 1) // bn if use_2d_grid_simt else 1

    # ---- Emit each GEMM stage with 2-stage cp.async weight ring ----
    stage_blocks: list[str] = []
    for s_idx, stg in enumerate(reg.stages):
        k_s = stg.k_dim
        n_s = stg.n_dim
        w_off = static_offsets[stg.weight_step]
        is_mut_w = stg.weight_step in mutable_static_steps
        is_last = s_idx == len(reg.stages) - 1
        cur_buf = (
            "sm_act0" if (not reg.needs_pingpong or (s_idx % 2) == 0) else "sm_act1"
        )
        nxt_buf = (
            cur_buf
            if not reg.needs_pingpong
            else ("sm_act1" if cur_buf == "sm_act0" else "sm_act0")
        )

        # Weight-tile loader for the double-buffered cp.async ring sm_w[2][16][BN+4].
        # For !trans_b and (n_s % 4) == 0 and !is_mut_w: direct 16B cp.async.cg!
        use_cp_async_w = (
            (not stg.weight_transposed)
            and ((w_off % 16) == 0)
            and ((n_s % 4) == 0)
            and (not is_mut_w)
        )
        n4_tile = bn // 4  # 8 or 16
        w_chunks = bk * n4_tile  # 128 (BN=32) or 256 (BN=64)
        w_iters = (w_chunks + threads - 1) // threads
        w_shift = 3 if bn == 32 else 4
        w_mask = (1 << w_shift) - 1

        if use_cp_async_w:
            w_load_async = f"""      auto load_w_{s_idx} = [&](int st_i, int k0_i) {{
#pragma unroll
        for (int it = 0; it < {w_iters}; ++it) {{
          const int idx = tid + it * {threads};
          if (idx < {w_chunks}) {{
            const int rk = idx >> {w_shift};
            const int cn = (idx & {w_mask}) << 2;
            if ((k0_i + rk) < {k_s} && (n0 + cn) < {n_s}) {{
              {prefix}fsc_cp_async_16(
                  &sm_w[st_i][rk][cn],
                  w_s{s_idx} + static_cast<int64_t>(k0_i + rk) * {n_s}LL + (n0 + cn));
            }} else {{
              *reinterpret_cast<float4*>(&sm_w[st_i][rk][cn]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }}
          }}
        }}
        {prefix}fsc_cp_async_commit();
      }};"""
            w_wait_stmt = f"{prefix}fsc_cp_async_wait0();"
        elif stg.weight_transposed and (k_s % 4) == 0:
            ld_v4 = (
                "w_v4[static_cast<int64_t>(n0 + rn) * "
                + f"{k_s // 4}LL + ((k0_i + ck) >> 2)]"
                if is_mut_w
                else "__ldg(w_v4 + static_cast<int64_t>(n0 + rn) * "
                + f"{k_s // 4}LL + ((k0_i + ck) >> 2))"
            )
            w_chunks_t = bn * (bk // 4)
            w_iters_t = (w_chunks_t + threads - 1) // threads
            w_load_async = f"""      auto load_w_{s_idx} = [&](int st_i, int k0_i) {{
        const float4* __restrict__ w_v4 = reinterpret_cast<const float4*>(w_s{s_idx});
#pragma unroll
        for (int it = 0; it < {w_iters_t}; ++it) {{
          const int idx = tid + it * {threads};
          if (idx < {w_chunks_t}) {{
            const int rn = idx >> 2;
            const int ck = (idx & 3) << 2;
            const float4 fv = ((n0 + rn) < {n_s} && (k0_i + ck) < {k_s}) ? {ld_v4} : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            sm_w[st_i][ck + 0][rn] = fv.x;
            sm_w[st_i][ck + 1][rn] = fv.y;
            sm_w[st_i][ck + 2][rn] = fv.z;
            sm_w[st_i][ck + 3][rn] = fv.w;
          }}
        }}
      }};"""
            w_wait_stmt = ""
        else:
            ld_el = (
                (lambda e: f"w_s{s_idx}[{e}]")
                if is_mut_w
                else (lambda e: f"__ldg(w_s{s_idx} + ({e}))")
            )
            src_i = (
                f"static_cast<int64_t>(n0 + cn) * {k_s}LL + (k0_i + rk)"
                if stg.weight_transposed
                else f"static_cast<int64_t>(k0_i + rk) * {n_s}LL + (n0 + cn)"
            )
            w_load_async = f"""      auto load_w_{s_idx} = [&](int st_i, int k0_i) {{
        for (int idx = tid; idx < {bk * bn}; idx += {threads}) {{
          const int rk = idx / {bn};
          const int cn = idx - rk * {bn};
          sm_w[st_i][rk][cn] = ((k0_i + rk) < {k_s} && (n0 + cn) < {n_s}) ? {ld_el(src_i)} : 0.0f;
        }}
      }};"""
            w_wait_stmt = ""

        # Inner FMA body: float4 LDS.128 on both sm_act and sm_w!
        if tm == 4:
            fma_body = f"""          const float4 ra = *reinterpret_cast<const float4*>(&{cur_buf}[(k0 + kk) * {a_stride} + ty * 4]);
          const float4 rb = *reinterpret_cast<const float4*>(&sm_w[st_w][kk][tx * 4]);
          acc[0][0] = fmaf(ra.x, rb.x, acc[0][0]); acc[0][1] = fmaf(ra.x, rb.y, acc[0][1]);
          acc[0][2] = fmaf(ra.x, rb.z, acc[0][2]); acc[0][3] = fmaf(ra.x, rb.w, acc[0][3]);
          acc[1][0] = fmaf(ra.y, rb.x, acc[1][0]); acc[1][1] = fmaf(ra.y, rb.y, acc[1][1]);
          acc[1][2] = fmaf(ra.y, rb.z, acc[1][2]); acc[1][3] = fmaf(ra.y, rb.w, acc[1][3]);
          acc[2][0] = fmaf(ra.z, rb.x, acc[2][0]); acc[2][1] = fmaf(ra.z, rb.y, acc[2][1]);
          acc[2][2] = fmaf(ra.z, rb.z, acc[2][2]); acc[2][3] = fmaf(ra.z, rb.w, acc[2][3]);
          acc[3][0] = fmaf(ra.w, rb.x, acc[3][0]); acc[3][1] = fmaf(ra.w, rb.y, acc[3][1]);
          acc[3][2] = fmaf(ra.w, rb.z, acc[3][2]); acc[3][3] = fmaf(ra.w, rb.w, acc[3][3]);"""
        else:
            fma_body = f"""          const float2 ra = *reinterpret_cast<const float2*>(&{cur_buf}[(k0 + kk) * {a_stride} + ty * 2]);
          const float4 rb = *reinterpret_cast<const float4*>(&sm_w[st_w][kk][tx * 4]);
          acc[0][0] = fmaf(ra.x, rb.x, acc[0][0]); acc[0][1] = fmaf(ra.x, rb.y, acc[0][1]);
          acc[0][2] = fmaf(ra.x, rb.z, acc[0][2]); acc[0][3] = fmaf(ra.x, rb.w, acc[0][3]);
          acc[1][0] = fmaf(ra.y, rb.x, acc[1][0]); acc[1][1] = fmaf(ra.y, rb.y, acc[1][1]);
          acc[1][2] = fmaf(ra.y, rb.z, acc[1][2]); acc[1][3] = fmaf(ra.y, rb.w, acc[1][3]);"""

        # Build epilogue + store / bridge action on `acc[i][j]`.
        scale_expr = (
            f"raw_v * {_cuda_lit('float32', stg.alpha)}"
            if stg.alpha != 1.0
            else "raw_v"
        )
        has_epi = bool(stg.epilogue_steps)
        if has_epi:
            epi_lines, epi_ret, epi_lvars = _emit_inline_pointwise_block(
                stg.epilogue_steps,
                seed_vars={stg.gemm_step: "val_z"},
                out_step=stg.epilogue_out_step,
                sym_name=reg.sym_name,
                sym_factor=r_sub,
                plan=plan,
                sym_shapes=sym_shapes,
                sym_ids=sym_ids,
                uniform_constants=uniform_constants,
                static_offsets=static_offsets,
                table_offsets=table_offsets,
                mutable_static_steps=mutable_static_steps,
                dyn_slot_id=dyn_slot_id,
                node_invariant_widths=node_invariant_widths,
                fp16_dyn_steps=frozenset(),
                use_bf16=False,
                var_prefix=f"e{s_idx}",
            )
        else:
            epi_lines, epi_ret, epi_lvars = [], "val_z", {stg.gemm_step: "val_z"}

        # Fast-path coalesced float4 HBM store when final stage has no epilogue and N % 4 == 0.
        if is_last and not has_epi and stg.save_gemm_out and (n_s % 4) == 0:
            y_sl = dyn_slot_id[stg.gemm_step]
            if stg.alpha != 1.0:
                a_lit = _cuda_lit("float32", stg.alpha)
                v4_val = (
                    f"make_float4(acc[ii][0] * {a_lit}, acc[ii][1] * {a_lit}, "
                    f"acc[ii][2] * {a_lit}, acc[ii][3] * {a_lit})"
                )
            else:
                v4_val = "make_float4(acc[ii][0], acc[ii][1], acc[ii][2], acc[ii][3])"
            epi_emit = f"""      {{
        float* __restrict__ y_out = reinterpret_cast<float*>(dyn_arena + dyn_off_{y_sl});
        const int c0 = n0 + tx * 4;
        if (c0 < {n_s}) {{
#pragma unroll
          for (int ii = 0; ii < {tm}; ++ii) {{
            const int rr = ty * {tm} + ii;
            if (rr < valid_m) {{
              *reinterpret_cast<float4*>(y_out + static_cast<size_t>(blk_m0 + rr) * {n_s}ULL + c0) = {v4_val};
            }}
          }}
        }}
      }}"""
        else:
            hbm_store_stmts: list[str] = []
            if stg.save_gemm_out:
                g_sl = dyn_slot_id[stg.gemm_step]
                hbm_store_stmts.append(
                    f"            reinterpret_cast<float*>(dyn_arena + dyn_off_{g_sl})"
                    f"[static_cast<size_t>(node_i) * {n_s}ULL + c] = val_z;"
                )
            for hs in stg.hbm_save_steps:
                h_sl = dyn_slot_id[hs]
                hv = epi_lvars[hs]
                hbm_store_stmts.append(
                    f"            reinterpret_cast<float*>(dyn_arena + dyn_off_{h_sl})"
                    f"[static_cast<size_t>(node_i) * {n_s}ULL + c] = {hv};"
                )
            smem_bridge_stmt = ""
            if not is_last:
                br = stg.bridge
                if br.kind == "direct":
                    smem_bridge_stmt = (
                        f"            {nxt_buf}[c * {a_stride} + rr] = val_y;"
                    )
                elif br.kind == "inner_slice":
                    nxt_k = reg.stages[s_idx + 1].k_dim
                    smem_bridge_stmt = (
                        f"            if (c >= {br.col_lo} && c < {br.col_lo + nxt_k}) "
                        f"{nxt_buf}[(c - {br.col_lo}) * {a_stride} + rr] = val_y;"
                    )
                elif br.kind == "inner_concat":
                    smem_bridge_stmt = f"            {nxt_buf}[({br.insert_lo} + c) * {a_stride} + rr] = val_y;"
                elif br.kind == "static_scatter_add":
                    smem_bridge_stmt = f"            {nxt_buf}[({br.insert_lo} + c) * {a_stride} + rr] += val_y;"

            # When overwriting `cur_buf` in-place (not pingpong) or adding into `static_scatter_add`
            # base, ensure all threads finished reading `cur_buf` before writing `nxt_buf`.
            pre_write_sync = ""
            if not is_last and not reg.needs_pingpong:
                pre_write_sync = "      __syncthreads();\n"
                if stg.bridge.kind == "static_scatter_add":
                    br = stg.bridge
                    nxt_k = reg.stages[s_idx + 1].k_dim
                    term_inits = [
                        f"""      for (int idx = tid; idx < {bm * nxt_k}; idx += {threads}) {{
        const int r_b = idx / {nxt_k};
        const int c_b = idx - r_b * {nxt_k};
        {nxt_buf}[c_b * {a_stride} + r_b] = 0.0f;
      }}
      __syncthreads();"""
                    ]
                    for t_step, t_col_lo, t_src_w, t_ins_lo, t_w in br.scatter_terms:
                        t_sl = dyn_slot_id[t_step]
                        term_inits.append(
                            f"""      {{
        const float* __restrict__ tp = reinterpret_cast<const float*>(dyn_arena + dyn_off_{t_sl});
        for (int idx = tid; idx < {bm * t_w}; idx += {threads}) {{
          const int r_b = idx / {t_w};
          const int c_b = idx - r_b * {t_w};
          if (r_b < valid_m) {{
            {nxt_buf}[({t_ins_lo} + c_b) * {a_stride} + r_b] +=
                __ldg(tp + static_cast<size_t>(blk_m0 + r_b) * {t_src_w}ULL + {t_col_lo}ULL + c_b);
          }}
        }}
      }}
      __syncthreads();"""
                        )
                    pre_write_sync += "\n".join(term_inits) + "\n"

            epi_body_s = "\n".join(epi_lines)
            if (n_s % 4) == 0 and (stg.save_gemm_out or stg.hbm_save_steps):
                # Vectorized float4 STG.128 epilogue stores!
                v4_decls: list[str] = []
                v4_assigns: list[str] = []
                v4_stores: list[str] = []
                if stg.save_gemm_out:
                    g_sl = dyn_slot_id[stg.gemm_step]
                    v4_decls.append("            float out_g_v4[4];")
                    v4_assigns.append("                out_g_v4[jj] = val_z;")
                    v4_stores.append(
                        f"            *reinterpret_cast<float4*>(reinterpret_cast<float*>(dyn_arena + dyn_off_{g_sl})"
                        f" + static_cast<size_t>(node_i) * {n_s}ULL + (n0 + tx * 4)) = "
                        f"make_float4(out_g_v4[0], out_g_v4[1], out_g_v4[2], out_g_v4[3]);"
                    )
                for hs in stg.hbm_save_steps:
                    h_sl = dyn_slot_id[hs]
                    hv = epi_lvars[hs]
                    v4_decls.append(f"            float out_h{hs}_v4[4];")
                    v4_assigns.append(f"                out_h{hs}_v4[jj] = {hv};")
                    v4_stores.append(
                        f"            *reinterpret_cast<float4*>(reinterpret_cast<float*>(dyn_arena + dyn_off_{h_sl})"
                        f" + static_cast<size_t>(node_i) * {n_s}ULL + (n0 + tx * 4)) = "
                        f"make_float4(out_h{hs}_v4[0], out_h{hs}_v4[1], out_h{hs}_v4[2], out_h{hs}_v4[3]);"
                    )
                epi_emit = f"""{pre_write_sync}      {{
        const int c0_v4 = n0 + tx * 4;
        if (c0_v4 < {n_s}) {{
#pragma unroll
          for (int ii = 0; ii < {tm}; ++ii) {{
            const int rr = ty * {tm} + ii;
            if (rr < valid_m) {{
              const int64_t node_i = blk_m0 + rr;
{chr(10).join(v4_decls)}
#pragma unroll
              for (int jj = 0; jj < 4; ++jj) {{
                const int c = c0_v4 + jj;
                const unsigned int col_c = static_cast<unsigned int>(c);
                const float raw_v = acc[ii][jj];
                const float val_z = {scale_expr};
{epi_body_s}
                const float val_y = {epi_ret};
{chr(10).join(v4_assigns)}
{smem_bridge_stmt}
              }}
{chr(10).join(v4_stores)}
            }}
          }}
        }}
      }}"""
            else:
                hbm_stores_s = "\n".join(hbm_store_stmts)
                epi_emit = f"""{pre_write_sync}      {{
#pragma unroll
        for (int ii = 0; ii < {tm}; ++ii) {{
          const int rr = ty * {tm} + ii;
          if (rr < valid_m) {{
            const int64_t node_i = blk_m0 + rr;
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {{
              const int c = n0 + tx * 4 + jj;
              if (c < {n_s}) {{
                const unsigned int col_c = static_cast<unsigned int>(c);
                const float raw_v = acc[ii][jj];
                const float val_z = {scale_expr};
{epi_body_s}
                const float val_y = {epi_ret};
{hbm_stores_s}
{smem_bridge_stmt}
              }}
            }}
          }}
        }}
      }}"""

        # Post-stage bridge completion (e.g. external concat branches or scatter base for pingpong)
        post_bridge = ""
        if not is_last:
            br = stg.bridge
            if br.kind == "inner_concat":
                c_off = 0
                br_fills: list[str] = []
                for b_step, b_lo, b_sw, b_w in br.concat_specs:
                    if b_step >= 0:
                        b_sl = dyn_slot_id[b_step]
                        br_fills.append(
                            f"""    {{
      const float* __restrict__ bp = reinterpret_cast<const float*>(dyn_arena + dyn_off_{b_sl});
      for (int idx = tid; idx < {bm * b_w}; idx += {threads}) {{
        const int r_b = idx / {b_w};
        const int c_b = idx - r_b * {b_w};
        {nxt_buf}[({c_off} + c_b) * {a_stride} + r_b] = (r_b < valid_m)
            ? __ldg(bp + static_cast<size_t>(blk_m0 + r_b) * {b_sw}ULL + {b_lo}ULL + c_b)
            : 0.0f;
      }}
    }}"""
                        )
                    c_off += b_w
                post_bridge = "\n".join(br_fills) + "\n  __syncthreads();"
            else:
                post_bridge = "  __syncthreads();"

        # Pre-stage scatter_base init when pingpong=True and bridge == static_scatter_add
        pre_stage_init = ""
        if (
            not is_last
            and reg.needs_pingpong
            and stg.bridge.kind == "static_scatter_add"
        ):
            br = stg.bridge
            nxt_k = reg.stages[s_idx + 1].k_dim
            term_inits = [
                f"""  for (int idx = tid; idx < {bm * nxt_k}; idx += {threads}) {{
    const int r_b = idx / {nxt_k};
    const int c_b = idx - r_b * {nxt_k};
    {nxt_buf}[c_b * {a_stride} + r_b] = 0.0f;
  }}
  __syncthreads();"""
            ]
            for t_step, t_col_lo, t_src_w, t_ins_lo, t_w in br.scatter_terms:
                t_sl = dyn_slot_id[t_step]
                term_inits.append(
                    f"""  {{
    const float* __restrict__ tp = reinterpret_cast<const float*>(dyn_arena + dyn_off_{t_sl});
    for (int idx = tid; idx < {bm * t_w}; idx += {threads}) {{
      const int r_b = idx / {t_w};
      const int c_b = idx - r_b * {t_w};
      if (r_b < valid_m) {{
        {nxt_buf}[({t_ins_lo} + c_b) * {a_stride} + r_b] +=
            __ldg(tp + static_cast<size_t>(blk_m0 + r_b) * {t_src_w}ULL + {t_col_lo}ULL + c_b);
      }}
    }}
  }}
  __syncthreads();"""
                )
            pre_stage_init = "\n".join(term_inits)

        if (k_s % bk) == 0:
            kk_loop_s = f"""#pragma unroll
        for (int kk = 0; kk < {bk}; ++kk) {{
{fma_body}
        }}"""
        else:
            kk_loop_s = f"""        const int kk_lim = ({k_s} - k0 < {bk}) ? ({k_s} - k0) : {bk};
#pragma unroll
        for (int kk = 0; kk < {bk}; ++kk) {{
          if (kk >= kk_lim) break;
{fma_body}
        }}"""

        if use_2d_grid_simt:
            n0_open = f"    const int n0 = static_cast<int>(blockIdx.y) * {bn};\n    {{"
            n0_close = "    }"
        else:
            n0_open = f"    for (int n0 = 0; n0 < {n_s}; n0 += {bn}) {{"
            n0_close = f"      if (n0 + {bn} < {n_s}) __syncthreads();\n    }}"

        stage_blocks.append(f"""  // Stage {s_idx}: ({k_s} -> {n_s}, trans_b={int(stg.weight_transposed)})
  {{
    const float* __restrict__ w_s{s_idx} = reinterpret_cast<const float*>(static_arena + {w_off}ULL);
{pre_stage_init}
{n0_open}
{w_load_async}
      float acc[{tm}][4];
#pragma unroll
      for (int ii = 0; ii < {tm}; ++ii)
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) acc[ii][jj] = 0.0f;
      load_w_{s_idx}(0, 0);
      {w_wait_stmt}
      __syncthreads();
      int st_w = 0;
      for (int k0 = 0; k0 < {k_s}; k0 += {bk}) {{
        const int nxt_w = st_w ^ 1;
        const bool has_nxt = (k0 + {bk} < {k_s});
        if (has_nxt) {{
          load_w_{s_idx}(nxt_w, k0 + {bk});
        }}
{kk_loop_s}
        if (has_nxt) {{
          {w_wait_stmt}
          __syncthreads();
        }}
        st_w = nxt_w;
      }}
{epi_emit}
{n0_close}
  }}
{post_bridge}""")

    sm_act1_decl = (
        f"  alignas(16) __shared__ float sm_act1[{reg.max_act_secondary} * {a_stride}];\n"
        if reg.needs_pingpong
        else ""
    )

    kname = f"{prefix}fused_chain_simt_r{reg.region_id}"
    reg_sid = sym_ids[reg.sym_name]
    n_rows_expr = (
        f"ctx->sym_extents[{reg_sid}]"
        if r_sub == 1
        else f"(ctx->sym_extents[{reg_sid}] * {r_sub}LL)"
    )

    ksrc = f"""__global__ void __launch_bounds__({threads}, {reg.min_ctas}) {kname}(
    int64_t n_rows,
    const unsigned char* __restrict__ static_arena,
    unsigned char* __restrict__ dyn_arena{slot_params}) {{
  const int64_t blk_m0 = static_cast<int64_t>(blockIdx.x) * {bm}LL;
  const int valid_m = static_cast<int>(min(static_cast<int64_t>({bm}), n_rows - blk_m0));
  if (valid_m <= 0) return;

  alignas(16) __shared__ float sm_act0[{reg.max_act_primary} * {a_stride}];
{sm_act1_decl}  alignas(16) __shared__ float sm_w[2][{bk}][{w_stride}];

  const int tid = static_cast<int>(threadIdx.x);
  const int ty = tid >> {x_shift};
  const int tx = tid & {x_mask};

{pro_code}
  __syncthreads();

{chr(10).join(stage_blocks)}
}}
"""

    if use_2d_grid_simt:
        launch = f"""  {{
    const int64_t fsc_n = {n_rows_expr};
    if (fsc_n > 0) {{
      const int fsc_m = static_cast<int>((fsc_n + {bm - 1}LL) / {bm}LL);
      dim3 fsc_grid(fsc_m, {n_tiles_2d_simt});
      {kname}<<<fsc_grid, {threads}, 0, stream>>>(
          fsc_n, ctx->static_arena, ctx->dynamic_arena{slot_args});
    }}
  }}"""
    else:
        launch = f"""  {{
    const int64_t fsc_n = {n_rows_expr};
    if (fsc_n > 0) {{
      const int fsc_grid = static_cast<int>((fsc_n + {bm - 1}LL) / {bm}LL);
      {kname}<<<fsc_grid, {threads}, 0, stream>>>(
          fsc_n, ctx->static_arena, ctx->dynamic_arena{slot_args});
    }}
  }}"""

    return ksrc, launch, write_keys, read_keys


def emit_fused_static_chain_mma_kernel(
    reg: FusedStaticChainRegion,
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
    """Emit one ``sm_80+`` BF16/FP16 ``mma.sync.aligned.m16n8k16`` ``cp.async`` weight-ring chain kernel."""
    el_ty = "__nv_bfloat16" if use_bf16 else "__half"
    el2_ty = "__nv_bfloat162" if use_bf16 else "__half2"
    f_to_el = "__float2bfloat16" if use_bf16 else "__float2half_rn"
    f2_to_el2 = "__float22bfloat162_rn" if use_bf16 else "__float22half2_rn"

    bm = reg.bm
    bn = reg.bn
    bk = reg.bk  # 32
    threads = reg.threads
    warps = threads // 32
    warp_m_cnt = bm // 16
    warp_n_cnt = warps // warp_m_cnt
    warp_bn = bn // warp_n_cnt  # 32 or 64
    n_tiles8 = warp_bn // 8  # 4 or 8
    n_pairs16 = warp_bn // 16  # 2 or 4

    p1_pad = ((max(16, reg.max_act_primary) + 15) // 16) * 16
    p2_pad = (
        ((max(16, reg.max_act_secondary) + 15) // 16) * 16 if reg.needs_pingpong else 0
    )
    a0_stride = p1_pad + 8
    a1_stride = p2_pad + 8
    w_stride = bn + 8

    sorted_slots, write_keys, read_keys = _collect_chain_slots_and_keys(
        reg,
        plan=plan,
        sym_shapes=sym_shapes,
        static_offsets=static_offsets,
        mutable_static_steps=mutable_static_steps,
        dyn_slot_id=dyn_slot_id,
    )
    slot_params = "".join(f", size_t dyn_off_{sl}" for sl in sorted_slots)
    slot_args = "".join(f", ctx->dyn_offsets[{sl}]" for sl in sorted_slots)

    k0 = reg.stages[0].k_dim
    k0_pad = ((k0 + 15) // 16) * 16
    r_sub = reg.sym_factor

    # ---- Prologue: populate sm_act0[0..bm-1][0..k0_pad-1] ----
    pro = reg.prologue
    if pro.mode == "direct":
        base_sl = dyn_slot_id[pro.base_step]
        base_is_lp = pro.base_step in fp16_dyn_steps
        if (
            base_is_lp
            and r_sub == 1
            and (k0 % 4) == 0
            and k0 == k0_pad
            and (pro.src_w % 4) == 0
            and (pro.col_lo % 4) == 0
        ):
            k0_v4 = k0 // 4
            sw4 = pro.src_w // 4
            lo4 = pro.col_lo // 4
            pro_code = f"""  {{
    const uint2* __restrict__ a_v4 = reinterpret_cast<const uint2*>(dyn_arena + dyn_off_{base_sl});
    const uint2 z_v4 = make_uint2(0u, 0u);
    for (int idx = tid; idx < {bm * k0_v4}; idx += {threads}) {{
      const int r = idx / {k0_v4};
      const int c4 = idx - r * {k0_v4};
      *reinterpret_cast<uint2*>(&sm_act0[r * {a0_stride} + c4 * 4]) = (r < valid_m)
          ? __ldg(a_v4 + static_cast<size_t>(blk_m0 + r) * {sw4}ULL + {lo4} + c4)
          : z_v4;
    }}
  }}"""
        elif (
            not base_is_lp
            and r_sub == 1
            and (k0 % 4) == 0
            and (pro.src_w % 4) == 0
            and (pro.col_lo % 4) == 0
        ):
            k0_v4 = k0 // 4
            sw4 = pro.src_w // 4
            lo4 = pro.col_lo // 4
            pad_zero_d = (
                f"""    for (int idx = tid; idx < {bm * (k0_pad - k0)}; idx += {threads}) {{
      const int r = idx / {k0_pad - k0};
      const int c = {k0} + (idx - r * {k0_pad - k0});
      sm_act0[r * {a0_stride} + c] = {f_to_el}(0.0f);
    }}"""
                if k0_pad > k0
                else ""
            )
            pro_code = f"""  {{
    const float4* __restrict__ a_v4 = reinterpret_cast<const float4*>(dyn_arena + dyn_off_{base_sl});
    for (int idx = tid; idx < {bm * k0_v4}; idx += {threads}) {{
      const int r = idx / {k0_v4};
      const int c4 = idx - r * {k0_v4};
      const float4 fv = (r < valid_m)
          ? __ldg(a_v4 + static_cast<size_t>(blk_m0 + r) * {sw4}ULL + {lo4} + c4)
          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      *reinterpret_cast<{el2_ty}*>(&sm_act0[r * {a0_stride} + c4 * 4 + 0]) = {f2_to_el2}(make_float2(fv.x, fv.y));
      *reinterpret_cast<{el2_ty}*>(&sm_act0[r * {a0_stride} + c4 * 4 + 2]) = {f2_to_el2}(make_float2(fv.z, fv.w));
    }}
{pad_zero_d}
  }}"""
        else:
            ptr_ty = f"const {el_ty}*" if base_is_lp else "const float*"
            if r_sub == 1:
                idx_e = f"static_cast<size_t>(blk_m0 + r) * {pro.src_w}ULL + {pro.col_lo}ULL + c"
            else:
                idx_e = f"(static_cast<size_t>((blk_m0 + r) / {r_sub}) * {pro.src_w}ULL + {pro.col_lo}ULL + static_cast<size_t>((blk_m0 + r) % {r_sub}) * {pro.sub_stride}ULL + c)"
            ld_e = (
                f"__ldg(a_p + {idx_e})"
                if base_is_lp
                else f"{f_to_el}(__ldg(a_p + {idx_e}))"
            )
            pro_code = f"""  {{
    {ptr_ty} __restrict__ a_p = reinterpret_cast<{ptr_ty}>(dyn_arena + dyn_off_{base_sl});
    for (int idx = tid; idx < {bm * k0_pad}; idx += {threads}) {{
      const int r = idx / {k0_pad};
      const int c = idx - r * {k0_pad};
      sm_act0[r * {a0_stride} + c] = (r < valid_m && c < {k0}) ? {ld_e} : {f_to_el}(0.0f);
    }}
  }}"""
    elif pro.mode == "inner_concat":
        br_blocks: list[str] = []
        col_cur = 0
        for b_base, b_lo, b_sw, b_w in pro.concat_branches:
            b_sl = dyn_slot_id[b_base]
            b_lp = b_base in fp16_dyn_steps
            p_ty = f"const {el_ty}*" if b_lp else "const float*"
            ld_b = (
                f"__ldg(bp + static_cast<size_t>(blk_m0 + r) * {b_sw}ULL + {b_lo}ULL + c)"
                if b_lp
                else f"{f_to_el}(__ldg(bp + static_cast<size_t>(blk_m0 + r) * {b_sw}ULL + {b_lo}ULL + c))"
            )
            br_blocks.append(
                f"""    {{
      {p_ty} __restrict__ bp = reinterpret_cast<{p_ty}>(dyn_arena + dyn_off_{b_sl});
      for (int idx = tid; idx < {bm * b_w}; idx += {threads}) {{
        const int r = idx / {b_w};
        const int c = idx - r * {b_w};
        sm_act0[r * {a0_stride} + {col_cur} + c] = (r < valid_m) ? {ld_b} : {f_to_el}(0.0f);
      }}
    }}"""
            )
            col_cur += b_w
        pad_zero = (
            f"""    for (int idx = tid; idx < {bm * (k0_pad - k0)}; idx += {threads}) {{
      const int r = idx / {k0_pad - k0};
      const int c = {k0} + (idx - r * {k0_pad - k0});
      sm_act0[r * {a0_stride} + c] = {f_to_el}(0.0f);
    }}"""
            if k0_pad > k0
            else ""
        )
        pro_code = "  {\n" + "\n".join(br_blocks) + "\n" + pad_zero + "\n  }"
    else:
        pro_lines, pro_ret, _ = _emit_inline_pointwise_block(
            pro.steps,
            seed_vars={},
            out_step=pro.out_step,
            sym_name=reg.sym_name,
            sym_factor=r_sub,
            plan=plan,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            table_offsets=table_offsets,
            mutable_static_steps=mutable_static_steps,
            dyn_slot_id=dyn_slot_id,
            node_invariant_widths=node_invariant_widths,
            fp16_dyn_steps=fp16_dyn_steps,
            use_bf16=use_bf16,
            var_prefix="pro",
        )
        pro_body = "\n".join(pro_lines)
        pro_code = f"""  {{
    for (int idx = tid; idx < {bm * k0_pad}; idx += {threads}) {{
      const int r = idx / {k0_pad};
      const int c = idx - r * {k0_pad};
      float pv = 0.0f;
      if (r < valid_m && c < {k0}) {{
        const int64_t node_i = blk_m0 + r;
        const unsigned int col_c = static_cast<unsigned int>(c);
{pro_body}
        pv = {pro_ret};
      }}
      sm_act0[r * {a0_stride} + c] = {f_to_el}(pv);
    }}
  }}"""

    use_2d_grid_mma = (
        len(reg.stages) == 1 and pro.mode == "direct" and reg.stages[0].n_dim > bn
    )
    n_tiles_2d_mma = (reg.stages[0].n_dim + bn - 1) // bn if use_2d_grid_mma else 1

    # ---- Emit each MMA stage with 2-stage cp.async weight ring ----
    stage_blocks: list[str] = []
    for s_idx, stg in enumerate(reg.stages):
        k_s = stg.k_dim
        n_s = stg.n_dim
        k_s_pad = ((k_s + 15) // 16) * 16
        is_last = s_idx == len(reg.stages) - 1
        cur_buf, cur_str = (
            ("sm_act0", a0_stride)
            if (not reg.needs_pingpong or (s_idx % 2) == 0)
            else ("sm_act1", a1_stride)
        )
        nxt_buf, nxt_str = (
            (cur_buf, cur_str)
            if not reg.needs_pingpong
            else (
                ("sm_act1", a1_stride)
                if cur_buf == "sm_act0"
                else ("sm_act0", a0_stride)
            )
        )

        use_w16 = stg.weight_step in fp16_weight_map
        is_mut_w = stg.weight_step in mutable_static_steps
        use_cp_async_w = (
            use_w16
            and (not stg.weight_transposed)
            and ((n_s % 8) == 0)
            and (not is_mut_w)
        )

        if use_w16:
            w_off16 = fp16_weight_map[stg.weight_step][0]
            w_ptr_decl = f"const {el_ty}* __restrict__ w_s{s_idx} = reinterpret_cast<const {el_ty}*>(fp16_weights_arena + {w_off16}ULL);"
        else:
            w_off32 = static_offsets[stg.weight_step]
            w_ptr_decl = f"const float* __restrict__ w_s{s_idx} = reinterpret_cast<const float*>(static_arena + {w_off32}ULL);"

        if use_cp_async_w:
            n8_tile = bn // 8  # 4 (BN=32) or 8 (BN=64)
            w_chunks = bk * n8_tile  # 128 or 256
            w_iters = (w_chunks + threads - 1) // threads
            w_shift = 2 if bn == 32 else 3
            w_mask = (1 << w_shift) - 1
            w_load_fn = f"""      auto load_w_{s_idx} = [&](int st_i, int k0_i) {{
#pragma unroll
        for (int it = 0; it < {w_iters}; ++it) {{
          const int idx = tid + it * {threads};
          if (idx < {w_chunks}) {{
            const int rk = idx >> {w_shift};
            const int cn = (idx & {w_mask}) << 3;
            if ((k0_i + rk) < {k_s} && (n0 + cn) < {n_s}) {{
              {prefix}fsc_cp_async_16(
                  &sm_w[st_i][rk][cn],
                  w_s{s_idx} + static_cast<int64_t>(k0_i + rk) * {n_s}LL + (n0 + cn));
            }} else {{
              *reinterpret_cast<uint4*>(&sm_w[st_i][rk][cn]) = make_uint4(0u, 0u, 0u, 0u);
            }}
          }}
        }}
        {prefix}fsc_cp_async_commit();
      }};"""
            w_wait_stmt = f"{prefix}fsc_cp_async_wait0();"
        elif use_w16 and stg.weight_transposed and (k_s % 8) == 0 and (not is_mut_w):
            # Vectorized 16B (8 x BF16/FP16) LDG.128 transpose load for backward W^T!
            k8_s = k_s // 8
            w_chunks_t = bn * (bk // 8)  # 128 (BN=32) or 256 (BN=64)
            w_iters_t = (w_chunks_t + threads - 1) // threads
            w_load_fn = f"""      auto load_w_{s_idx} = [&](int st_i, int k0_i) {{
        const uint4* __restrict__ w_v8 = reinterpret_cast<const uint4*>(w_s{s_idx});
#pragma unroll
        for (int it = 0; it < {w_iters_t}; ++it) {{
          const int idx = tid + it * {threads};
          if (idx < {w_chunks_t}) {{
            const int cn = idx >> 2;
            const int rk8 = (idx & 3) << 3;
            const uint4 raw = ((n0 + cn) < {n_s} && (k0_i + rk8) < {k_s})
                ? __ldg(w_v8 + static_cast<int64_t>(n0 + cn) * {k8_s}LL + ((k0_i + rk8) >> 3))
                : make_uint4(0u, 0u, 0u, 0u);
            const {el_ty}* pv = reinterpret_cast<const {el_ty}*>(&raw);
#pragma unroll
            for (int u = 0; u < 8; ++u) sm_w[st_i][rk8 + u][cn] = pv[u];
          }}
        }}
      }};"""
            w_wait_stmt = ""
        else:
            src_i = (
                f"static_cast<int64_t>(n0 + cn) * {k_s}LL + (k0_i + rk)"
                if stg.weight_transposed
                else f"static_cast<int64_t>(k0_i + rk) * {n_s}LL + (n0 + cn)"
            )
            if use_w16:
                ld_v = f"__ldg(w_s{s_idx} + ({src_i}))"
            elif is_mut_w:
                ld_v = f"{f_to_el}(w_s{s_idx}[{src_i}])"
            else:
                ld_v = f"{f_to_el}(__ldg(w_s{s_idx} + ({src_i})))"
            w_load_fn = f"""      auto load_w_{s_idx} = [&](int st_i, int k0_i) {{
        for (int idx = tid; idx < {bk * bn}; idx += {threads}) {{
          const int rk = idx / {bn};
          const int cn = idx - rk * {bn};
          sm_w[st_i][rk][cn] = ((k0_i + rk) < {k_s} && (n0 + cn) < {n_s}) ? {ld_v} : {f_to_el}(0.0f);
        }}
      }};"""
            w_wait_stmt = ""

        # Epilogue + store / bridge on warp fragments
        scale_expr = (
            f"raw_v * {_cuda_lit('float32', stg.alpha)}"
            if stg.alpha != 1.0
            else "raw_v"
        )
        has_epi = bool(stg.epilogue_steps)
        if has_epi:
            epi_lines, epi_ret, epi_lvars = _emit_inline_pointwise_block(
                stg.epilogue_steps,
                seed_vars={stg.gemm_step: "val_z"},
                out_step=stg.epilogue_out_step,
                sym_name=reg.sym_name,
                sym_factor=r_sub,
                plan=plan,
                sym_shapes=sym_shapes,
                sym_ids=sym_ids,
                uniform_constants=uniform_constants,
                static_offsets=static_offsets,
                table_offsets=table_offsets,
                mutable_static_steps=mutable_static_steps,
                dyn_slot_id=dyn_slot_id,
                node_invariant_widths=node_invariant_widths,
                fp16_dyn_steps=fp16_dyn_steps,
                use_bf16=use_bf16,
                var_prefix=f"e{s_idx}",
            )
        else:
            epi_lines, epi_ret, epi_lvars = [], "val_z", {stg.gemm_step: "val_z"}

        # Fast-path paired store for bare final stage when N % 2 == 0
        if is_last and not has_epi and stg.save_gemm_out and (n_s % 2) == 0:
            y_sl = dyn_slot_id[stg.gemm_step]
            y_is_lp = stg.gemm_step in fp16_dyn_steps
            a_mul = f" * {_cuda_lit('float32', stg.alpha)}" if stg.alpha != 1.0 else ""
            if y_is_lp:
                st_r0 = f"*reinterpret_cast<{el2_ty}*>(&y_out[static_cast<size_t>(blk_m0 + row0) * {n_s}ULL + c0]) = {f2_to_el2}(make_float2(acc[nt][0]{a_mul}, acc[nt][1]{a_mul}));"
                st_r1 = f"*reinterpret_cast<{el2_ty}*>(&y_out[static_cast<size_t>(blk_m0 + row1) * {n_s}ULL + c0]) = {f2_to_el2}(make_float2(acc[nt][2]{a_mul}, acc[nt][3]{a_mul}));"
                y_ptr_ty = f"{el_ty}*"
            else:
                st_r0 = f"*reinterpret_cast<float2*>(&y_out[static_cast<size_t>(blk_m0 + row0) * {n_s}ULL + c0]) = make_float2(acc[nt][0]{a_mul}, acc[nt][1]{a_mul});"
                st_r1 = f"*reinterpret_cast<float2*>(&y_out[static_cast<size_t>(blk_m0 + row1) * {n_s}ULL + c0]) = make_float2(acc[nt][2]{a_mul}, acc[nt][3]{a_mul});"
                y_ptr_ty = "float*"
            epi_emit = f"""      {{
        {y_ptr_ty} __restrict__ y_out = reinterpret_cast<{y_ptr_ty}>(dyn_arena + dyn_off_{y_sl});
#pragma unroll
        for (int nt = 0; nt < {n_tiles8}; ++nt) {{
          const int c0 = n0 + wn * {warp_bn} + nt * 8 + t * 2;
          if (c0 < {n_s}) {{
            if (row0 < valid_m) {{ {st_r0} }}
            if (row1 < valid_m) {{ {st_r1} }}
          }}
        }}
      }}"""
        else:
            hbm_store_stmts: list[str] = []
            if stg.save_gemm_out:
                g_sl = dyn_slot_id[stg.gemm_step]
                if stg.gemm_step in fp16_dyn_steps:
                    hbm_store_stmts.append(
                        f"        reinterpret_cast<{el_ty}*>(dyn_arena + dyn_off_{g_sl})"
                        f"[static_cast<size_t>(node_i) * {n_s}ULL + c_loc] = {f_to_el}(val_z);"
                    )
                else:
                    hbm_store_stmts.append(
                        f"        reinterpret_cast<float*>(dyn_arena + dyn_off_{g_sl})"
                        f"[static_cast<size_t>(node_i) * {n_s}ULL + c_loc] = val_z;"
                    )
            for hs in stg.hbm_save_steps:
                h_sl = dyn_slot_id[hs]
                hv = epi_lvars[hs]
                if hs in fp16_dyn_steps:
                    hbm_store_stmts.append(
                        f"        reinterpret_cast<{el_ty}*>(dyn_arena + dyn_off_{h_sl})"
                        f"[static_cast<size_t>(node_i) * {n_s}ULL + c_loc] = {f_to_el}({hv});"
                    )
                else:
                    hbm_store_stmts.append(
                        f"        reinterpret_cast<float*>(dyn_arena + dyn_off_{h_sl})"
                        f"[static_cast<size_t>(node_i) * {n_s}ULL + c_loc] = {hv};"
                    )

            smem_bridge_stmt = ""
            pad_zero_stmt = ""
            if not is_last:
                br = stg.bridge
                nxt_k = reg.stages[s_idx + 1].k_dim
                nxt_k_pad = ((nxt_k + 15) // 16) * 16
                if br.kind == "direct":
                    smem_bridge_stmt = f"        {nxt_buf}[r_loc * {nxt_str} + c_loc] = {f_to_el}(val_y);"
                    pad_zero_stmt = f"      else if (c_loc < {nxt_k_pad}) {{ {nxt_buf}[r_loc * {nxt_str} + c_loc] = {f_to_el}(0.0f); }}"
                elif br.kind == "inner_slice":
                    smem_bridge_stmt = (
                        f"        if (c_loc >= {br.col_lo} && c_loc < {br.col_lo + nxt_k}) "
                        f"{nxt_buf}[r_loc * {nxt_str} + (c_loc - {br.col_lo})] = {f_to_el}(val_y);"
                    )
                    pad_zero_stmt = (
                        f"      else if (c_loc >= {br.col_lo} && c_loc < {br.col_lo + nxt_k}) "
                        f"{{ {nxt_buf}[r_loc * {nxt_str} + (c_loc - {br.col_lo})] = {f_to_el}(0.0f); }}"
                    )
                elif br.kind == "inner_concat":
                    smem_bridge_stmt = f"        {nxt_buf}[r_loc * {nxt_str} + ({br.insert_lo} + c_loc)] = {f_to_el}(val_y);"
                    pad_zero_stmt = (
                        f"      else if (c_loc < {n_s}) "
                        f"{{ {nxt_buf}[r_loc * {nxt_str} + ({br.insert_lo} + c_loc)] = {f_to_el}(0.0f); }}"
                    )
                elif br.kind == "static_scatter_add":
                    el_to_f = "__bfloat162float" if use_bf16 else "__half2float"
                    smem_bridge_stmt = (
                        f"        const float prev_sb = {el_to_f}({nxt_buf}[r_loc * {nxt_str} + ({br.insert_lo} + c_loc)]);\n"
                        f"        {nxt_buf}[r_loc * {nxt_str} + ({br.insert_lo} + c_loc)] = {f_to_el}(prev_sb + val_y);"
                    )

            pre_write_sync = ""
            if not is_last and not reg.needs_pingpong:
                pre_write_sync = "      __syncthreads();\n"
                if stg.bridge.kind == "static_scatter_add":
                    br = stg.bridge
                    nxt_k = reg.stages[s_idx + 1].k_dim
                    nxt_k_pad = ((nxt_k + 15) // 16) * 16
                    el_to_f = "__bfloat162float" if use_bf16 else "__half2float"
                    term_inits_m = [
                        f"""      for (int idx = tid; idx < {bm * nxt_k_pad}; idx += {threads}) {{
        const int r_b = idx / {nxt_k_pad};
        const int c_b = idx - r_b * {nxt_k_pad};
        {nxt_buf}[r_b * {nxt_str} + c_b] = {f_to_el}(0.0f);
      }}
      __syncthreads();"""
                    ]
                    for t_step, t_col_lo, t_src_w, t_ins_lo, t_w in br.scatter_terms:
                        t_sl = dyn_slot_id[t_step]
                        t_lp = t_step in fp16_dyn_steps
                        t_pty = f"const {el_ty}*" if t_lp else "const float*"
                        t_ld = (
                            f"{el_to_f}(__ldg(tp + static_cast<size_t>(blk_m0 + r_b) * {t_src_w}ULL + {t_col_lo}ULL + c_b))"
                            if t_lp
                            else f"__ldg(tp + static_cast<size_t>(blk_m0 + r_b) * {t_src_w}ULL + {t_col_lo}ULL + c_b)"
                        )
                        term_inits_m.append(
                            f"""      {{
        {t_pty} __restrict__ tp = reinterpret_cast<{t_pty}>(dyn_arena + dyn_off_{t_sl});
        for (int idx = tid; idx < {bm * t_w}; idx += {threads}) {{
          const int r_b = idx / {t_w};
          const int c_b = idx - r_b * {t_w};
          if (r_b < valid_m) {{
            const float cur_v = {el_to_f}({nxt_buf}[r_b * {nxt_str} + ({t_ins_lo} + c_b)]);
            {nxt_buf}[r_b * {nxt_str} + ({t_ins_lo} + c_b)] = {f_to_el}(cur_v + {t_ld});
          }}
        }}
      }}
      __syncthreads();"""
                        )
                    pre_write_sync += "\n".join(term_inits_m) + "\n"

            epi_body_s = "\n".join(epi_lines)
            if (n_s % 2) == 0:
                # Paired 32-bit bfloat162/half2 or 64-bit float2 HBM stores for
                # adjacent even-aligned m16n8 fragment columns (c0, c0 + 1).
                pair_out_decls: list[str] = []
                pair_out_assigns_0: list[str] = []
                pair_out_assigns_1: list[str] = []
                pair_hbm_stores: list[str] = []
                if stg.save_gemm_out:
                    g_sl = dyn_slot_id[stg.gemm_step]
                    pair_out_decls.append("float out_z0 = 0.0f, out_z1 = 0.0f;")
                    pair_out_assigns_0.append("out_z0 = val_z;")
                    pair_out_assigns_1.append("out_z1 = val_z;")
                    if stg.gemm_step in fp16_dyn_steps:
                        pair_hbm_stores.append(
                            f"          *reinterpret_cast<{el2_ty}*>(&reinterpret_cast<{el_ty}*>(dyn_arena + dyn_off_{g_sl})"
                            f"[static_cast<size_t>(node_i) * {n_s}ULL + c0_loc]) = {f2_to_el2}(make_float2(out_z0, out_z1));"
                        )
                    else:
                        pair_hbm_stores.append(
                            f"          *reinterpret_cast<float2*>(&reinterpret_cast<float*>(dyn_arena + dyn_off_{g_sl})"
                            f"[static_cast<size_t>(node_i) * {n_s}ULL + c0_loc]) = make_float2(out_z0, out_z1);"
                        )
                for h_idx, hs in enumerate(stg.hbm_save_steps):
                    h_sl = dyn_slot_id[hs]
                    hv = epi_lvars[hs]
                    pair_out_decls.append(
                        f"float out_h{h_idx}_0 = 0.0f, out_h{h_idx}_1 = 0.0f;"
                    )
                    pair_out_assigns_0.append(f"out_h{h_idx}_0 = {hv};")
                    pair_out_assigns_1.append(f"out_h{h_idx}_1 = {hv};")
                    if hs in fp16_dyn_steps:
                        pair_hbm_stores.append(
                            f"          *reinterpret_cast<{el2_ty}*>(&reinterpret_cast<{el_ty}*>(dyn_arena + dyn_off_{h_sl})"
                            f"[static_cast<size_t>(node_i) * {n_s}ULL + c0_loc]) = {f2_to_el2}(make_float2(out_h{h_idx}_0, out_h{h_idx}_1));"
                        )
                    else:
                        pair_hbm_stores.append(
                            f"          *reinterpret_cast<float2*>(&reinterpret_cast<float*>(dyn_arena + dyn_off_{h_sl})"
                            f"[static_cast<size_t>(node_i) * {n_s}ULL + c0_loc]) = make_float2(out_h{h_idx}_0, out_h{h_idx}_1);"
                        )
                decls_s = "\n          ".join(pair_out_decls)
                asgn0_s = "\n            ".join(pair_out_assigns_0)
                asgn1_s = "\n            ".join(pair_out_assigns_1)
                pstores_s = "\n".join(pair_hbm_stores)
                pad_block_s = ""
                if pad_zero_stmt:
                    _p_inner = pad_zero_stmt.strip().removeprefix("else ")
                    pad0_s = _p_inner.replace("c_loc", "c0_loc")
                    pad1_s = _p_inner.replace("c_loc", "(c0_loc + 1)")
                    pad_block_s = f"        else {{\n          {pad0_s}\n          {pad1_s}\n        }}"
                epi_emit = f"""{pre_write_sync}      auto apply_epi_pair_{s_idx} = [&](int r_loc, int c0_loc, float raw_v0, float raw_v1) {{
        if (r_loc < valid_m && c0_loc < {n_s}) {{
          const int64_t node_i = blk_m0 + r_loc;
          {decls_s}
          {{
            const int c_loc = c0_loc;
            const unsigned int col_c = static_cast<unsigned int>(c_loc);
            const float raw_v = raw_v0;
            const float val_z = {scale_expr};
{epi_body_s}
            const float val_y = {epi_ret};
            {asgn0_s}
{smem_bridge_stmt}
          }}
          {{
            const int c_loc = c0_loc + 1;
            const unsigned int col_c = static_cast<unsigned int>(c_loc);
            const float raw_v = raw_v1;
            const float val_z = {scale_expr};
{epi_body_s}
            const float val_y = {epi_ret};
            {asgn1_s}
{smem_bridge_stmt}
          }}
{pstores_s}
        }}
{pad_block_s}
      }};
#pragma unroll
      for (int nt = 0; nt < {n_tiles8}; ++nt) {{
        const int c0 = n0 + wn * {warp_bn} + nt * 8 + t * 2;
        apply_epi_pair_{s_idx}(row0, c0, acc[nt][0], acc[nt][1]);
        apply_epi_pair_{s_idx}(row1, c0, acc[nt][2], acc[nt][3]);
      }}"""
            else:
                hbm_stores_s = "\n".join(hbm_store_stmts)
                epi_emit = f"""{pre_write_sync}      auto apply_epi_{s_idx} = [&](int r_loc, int c_loc, float raw_v) {{
        if (r_loc < valid_m && c_loc < {n_s}) {{
          const int64_t node_i = blk_m0 + r_loc;
          const unsigned int col_c = static_cast<unsigned int>(c_loc);
          const float val_z = {scale_expr};
{epi_body_s}
          const float val_y = {epi_ret};
{hbm_stores_s}
{smem_bridge_stmt}
        }}
{pad_zero_stmt}
      }};
#pragma unroll
      for (int nt = 0; nt < {n_tiles8}; ++nt) {{
        const int c0 = n0 + wn * {warp_bn} + nt * 8 + t * 2;
        apply_epi_{s_idx}(row0, c0, acc[nt][0]);
        apply_epi_{s_idx}(row0, c0 + 1, acc[nt][1]);
        apply_epi_{s_idx}(row1, c0, acc[nt][2]);
        apply_epi_{s_idx}(row1, c0 + 1, acc[nt][3]);
      }}"""

        post_bridge = ""
        if not is_last:
            br = stg.bridge
            nxt_k = reg.stages[s_idx + 1].k_dim
            nxt_k_pad = ((nxt_k + 15) // 16) * 16
            pad_tail = (
                f"""  for (int idx = tid; idx < {bm * (nxt_k_pad - nxt_k)}; idx += {threads}) {{
    const int r_b = idx / {nxt_k_pad - nxt_k};
    const int c_b = {nxt_k} + (idx - r_b * {nxt_k_pad - nxt_k});
    {nxt_buf}[r_b * {nxt_str} + c_b] = {f_to_el}(0.0f);
  }}"""
                if nxt_k_pad > nxt_k
                else ""
            )
            if br.kind == "inner_concat":
                c_off = 0
                br_fills: list[str] = []
                for b_step, b_lo, b_sw, b_w in br.concat_specs:
                    if b_step >= 0:
                        b_sl = dyn_slot_id[b_step]
                        b_lp = b_step in fp16_dyn_steps
                        p_ty = f"const {el_ty}*" if b_lp else "const float*"
                        ld_b = (
                            f"__ldg(bp + static_cast<size_t>(blk_m0 + r_b) * {b_sw}ULL + {b_lo}ULL + c_b)"
                            if b_lp
                            else f"{f_to_el}(__ldg(bp + static_cast<size_t>(blk_m0 + r_b) * {b_sw}ULL + {b_lo}ULL + c_b))"
                        )
                        br_fills.append(
                            f"""  {{
    {p_ty} __restrict__ bp = reinterpret_cast<{p_ty}>(dyn_arena + dyn_off_{b_sl});
    for (int idx = tid; idx < {bm * b_w}; idx += {threads}) {{
      const int r_b = idx / {b_w};
      const int c_b = idx - r_b * {b_w};
      {nxt_buf}[r_b * {nxt_str} + {c_off} + c_b] = (r_b < valid_m) ? {ld_b} : {f_to_el}(0.0f);
    }}
  }}"""
                        )
                    c_off += b_w
                post_bridge = (
                    "\n".join(br_fills) + "\n" + pad_tail + "\n  __syncthreads();"
                )
            else:
                post_bridge = pad_tail + "\n  __syncthreads();"

        pre_stage_init = ""
        if (
            not is_last
            and reg.needs_pingpong
            and stg.bridge.kind == "static_scatter_add"
        ):
            br = stg.bridge
            nxt_k = reg.stages[s_idx + 1].k_dim
            nxt_k_pad = ((nxt_k + 15) // 16) * 16
            el_to_f = "__bfloat162float" if use_bf16 else "__half2float"
            term_inits_m = [
                f"""  for (int idx = tid; idx < {bm * nxt_k_pad}; idx += {threads}) {{
    const int r_b = idx / {nxt_k_pad};
    const int c_b = idx - r_b * {nxt_k_pad};
    {nxt_buf}[r_b * {nxt_str} + c_b] = {f_to_el}(0.0f);
  }}
  __syncthreads();"""
            ]
            for t_step, t_col_lo, t_src_w, t_ins_lo, t_w in br.scatter_terms:
                t_sl = dyn_slot_id[t_step]
                t_lp = t_step in fp16_dyn_steps
                t_pty = f"const {el_ty}*" if t_lp else "const float*"
                t_ld = (
                    f"{el_to_f}(__ldg(tp + static_cast<size_t>(blk_m0 + r_b) * {t_src_w}ULL + {t_col_lo}ULL + c_b))"
                    if t_lp
                    else f"__ldg(tp + static_cast<size_t>(blk_m0 + r_b) * {t_src_w}ULL + {t_col_lo}ULL + c_b)"
                )
                term_inits_m.append(
                    f"""  {{
    {t_pty} __restrict__ tp = reinterpret_cast<{t_pty}>(dyn_arena + dyn_off_{t_sl});
    for (int idx = tid; idx < {bm * t_w}; idx += {threads}) {{
      const int r_b = idx / {t_w};
      const int c_b = idx - r_b * {t_w};
      if (r_b < valid_m) {{
        const float cur_v = {el_to_f}({nxt_buf}[r_b * {nxt_str} + ({t_ins_lo} + c_b)]);
        {nxt_buf}[r_b * {nxt_str} + ({t_ins_lo} + c_b)] = {f_to_el}(cur_v + {t_ld});
      }}
    }}
  }}
  __syncthreads();"""
                )
            pre_stage_init = "\n".join(term_inits_m)

        if use_2d_grid_mma:
            n0_open_m = (
                f"    const int n0 = static_cast<int>(blockIdx.y) * {bn};\n    {{"
            )
            n0_close_m = "    }"
        else:
            n0_open_m = f"    for (int n0 = 0; n0 < {n_s}; n0 += {bn}) {{"
            n0_close_m = f"      if (n0 + {bn} < {n_s}) __syncthreads();\n    }}"

        stage_blocks.append(f"""  // Stage {s_idx}: ({k_s} -> {n_s}, trans_b={int(stg.weight_transposed)})
  {{
    {w_ptr_decl}
{pre_stage_init}
{n0_open_m}
{w_load_fn}
      float acc[{n_tiles8}][4];
#pragma unroll
      for (int nt = 0; nt < {n_tiles8}; ++nt)
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
      load_w_{s_idx}(0, 0);
      {w_wait_stmt}
      __syncthreads();
      int st_w = 0;
      for (int k0 = 0; k0 < {k_s_pad}; k0 += {bk}) {{
        const int nxt_w = st_w ^ 1;
        const bool has_nxt = (k0 + {bk} < {k_s_pad});
        if (has_nxt) {{
          load_w_{s_idx}(nxt_w, k0 + {bk});
        }}
#pragma unroll
        for (int kk = 0; kk < {bk}; kk += 16) {{
          if (k0 + kk >= {k_s_pad}) break;
          uint32_t a0, a1, a2, a3;
          {prefix}tile_ldmatrix_x4(
              a0, a1, a2, a3,
              &{cur_buf}[(wm * 16 + (lane & 15)) * {cur_str} + (k0 + kk) + ((lane >> 4) << 3)]);
#pragma unroll
          for (int p16 = 0; p16 < {n_pairs16}; ++p16) {{
            uint32_t b0, b1, b2, b3;
            {prefix}tile_ldmatrix_x4_trans(
                b0, b1, b2, b3,
                &sm_w[st_w][kk + (lane & 15)][wn * {warp_bn} + p16 * 16 + ((lane >> 4) << 3)]);
            {prefix}tile_mma_m16n8k16(
                acc[p16 * 2 + 0][0], acc[p16 * 2 + 0][1], acc[p16 * 2 + 0][2], acc[p16 * 2 + 0][3],
                a0, a1, a2, a3, b0, b1);
            {prefix}tile_mma_m16n8k16(
                acc[p16 * 2 + 1][0], acc[p16 * 2 + 1][1], acc[p16 * 2 + 1][2], acc[p16 * 2 + 1][3],
                a0, a1, a2, a3, b2, b3);
          }}
        }}
        if (has_nxt) {{
          {w_wait_stmt}
          __syncthreads();
        }}
        st_w = nxt_w;
      }}
{epi_emit}
{n0_close_m}
  }}
{post_bridge}""")

    sm_act1_decl = (
        f"  alignas(16) __shared__ {el_ty} sm_act1[{bm * a1_stride}];\n"
        if reg.needs_pingpong
        else ""
    )

    kname = f"{prefix}fused_chain_mma_r{reg.region_id}"
    reg_sid = sym_ids[reg.sym_name]
    n_rows_expr = (
        f"ctx->sym_extents[{reg_sid}]"
        if r_sub == 1
        else f"(ctx->sym_extents[{reg_sid}] * {r_sub}LL)"
    )

    ksrc = f"""__global__ void __launch_bounds__({threads}, {reg.min_ctas}) {kname}(
    int64_t n_rows,
    const unsigned char* __restrict__ static_arena,
    const unsigned char* __restrict__ fp16_weights_arena,
    unsigned char* __restrict__ dyn_arena{slot_params}) {{
  const int64_t blk_m0 = static_cast<int64_t>(blockIdx.x) * {bm}LL;
  const int valid_m = static_cast<int>(min(static_cast<int64_t>({bm}), n_rows - blk_m0));
  if (valid_m <= 0) return;

  alignas(16) __shared__ {el_ty} sm_act0[{bm * a0_stride}];
{sm_act1_decl}  alignas(16) __shared__ {el_ty} sm_w[2][{bk}][{w_stride}];

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int wm = wid / {warp_n_cnt};
  const int wn = wid % {warp_n_cnt};
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row0 = wm * 16 + g;
  const int row1 = row0 + 8;

{pro_code}
  __syncthreads();

{chr(10).join(stage_blocks)}
}}
"""

    if use_2d_grid_mma:
        launch = f"""  {{
    const int64_t fsc_n = {n_rows_expr};
    if (fsc_n > 0) {{
      const int fsc_m = static_cast<int>((fsc_n + {bm - 1}LL) / {bm}LL);
      dim3 fsc_grid(fsc_m, {n_tiles_2d_mma});
      {kname}<<<fsc_grid, {threads}, 0, stream>>>(
          fsc_n, ctx->static_arena, ctx->fp16_weights_arena, ctx->dynamic_arena{slot_args});
    }}
  }}"""
    else:
        launch = f"""  {{
    const int64_t fsc_n = {n_rows_expr};
    if (fsc_n > 0) {{
      const int fsc_grid = static_cast<int>((fsc_n + {bm - 1}LL) / {bm}LL);
      {kname}<<<fsc_grid, {threads}, 0, stream>>>(
          fsc_n, ctx->static_arena, ctx->fp16_weights_arena, ctx->dynamic_arena{slot_args});
    }}
  }}"""

    return ksrc, launch, write_keys, read_keys
