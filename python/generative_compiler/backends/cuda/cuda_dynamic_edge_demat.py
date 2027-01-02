"""Pass 3: General E-Axis Dematerialization & Symbolic Rematerialization for CUDA CSR Graphs.

Generalizes zero-HBM inline-edge fusion beyond ``BilinearSplineScatter`` to *arbitrary*
edge-update + multi-scatter TensorIR graphs (continuous-filter GNN layers, tabulated
multi-branch radial/angular potentials, analytical pairwise/many-body potentials with
coupled pair-energy and descriptor scatters, etc.):

1. **Dematerialization Discovery** (:func:`match_general_edge_demat_csr`):
   Finds dynamic ``(N, E)`` programs whose forward ``E``-axis DAG feeds one or more
   ``runtime_indexed_scatter_add(payload_e, dst_idx)`` outputs with ``axes == (0,)``
   (supporting both ``float32`` and ``float64`` scatters up to total width ``W <= 512``)
   and whose reverse-AD ``edge_grad (E, 3)`` depends solely on forward ``E``-axis
   intermediates (symbolically rematerialized in registers), one or more ``dOut (N, W_g)``
   adjoints loaded once per atom ``i`` (or uniform constants), and immutable static
   weights/splines/type tables.
2. **Hardware Cost Model** (:func:`evaluate_edge_demat_cost`):
   Compares HBM traffic eliminated across all dematerialized forward & backward
   ``E``-axis slots against per-edge non-view arithmetic/recomputation pressure,
   approving dematerialization only when HBM savings are profitable and register
   pressure stays bounded.
3. **Zero-HBM, Zero-SMEM-Atomic Forward + Reverse-AD CSR Kernel Emitter**
   (:func:`emit_general_edge_demat_kernels`):
   Emits fused CSR forward and backward CUDA kernels (supporting ``kSplit``
   warp-splitting for small/medium ``N``, lockstep sub-warp shuffle reduction into
   SMEM with zero SMEM atomics and zero wide local arrays for ``W > 16``, SMEM-cached
   read-only ``dOut[i]`` in backward, ``__ballot_sync`` skin-edge fast skip,
   conservative forces, 6-component total virial, and 6-component per-atom virial)
   with **zero ``E``-axis HBM slot allocations**.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass
from math import prod

from .cuda_dynamic_bss_inline_edge import (
    _PURE_EDGE_OPS,
    _compute_scalar_live_elements,
    _emit_scalar_edge_subgraph,
    _f32_lit,
    _f64_lit,
    _is_e_step,
    _is_static_step,
    _resolve_static_offset,
    _resolve_static_view_root,
    _tail_shape,
)
from .cuda_resident_dynamic_plan import SymDim

_VIEW_EDGE_OPS = frozenset(
    (
        "input",
        "constant",
        "reshape",
        "broadcast",
        "transpose",
        "slice",
        "concat",
        "gather",
        "indexed_gather",
        "stop_gradient",
    )
)


@dataclass(frozen=True)
class EdgeDematScatterSpec:
    """One ``E -> N`` ``runtime_indexed_scatter_add`` output absorbed by E-demat."""

    fwd_scatter_step: int
    payload_step: int
    width: int
    dtype: str  # "float32" or "float64"


@dataclass(frozen=True)
class EdgeDematBwdGatherSpec:
    """One ``N -> E`` ``runtime_indexed_select(dOut, dst_idx)`` input to reverse AD."""

    gather_step: int
    d_out_step: int | None  # Dynamic (N, W) tensor, or None when uniform constant
    d_out_uniform_const: float | None
    width: int
    dtype: str  # "float32" or "float64"


@dataclass(frozen=True)
class EdgeDematCostDecision:
    """Cost-model decision for E-axis dematerialization & fused edge-GEMM-CSR lowering.

    Tracks both global HBM savings and microarchitectural constraints (shared-memory
    weight footprint, reverse-pass recomputation FLOPs, estimated per-thread register
    pressure, warp occupancy, CSR row-length imbalance, and linear-reassociation
    profitability) so fusion is only enabled when it beats the incumbent path.
    """

    profitable: bool
    saved_e_slots: int
    saved_bytes_per_edge: int
    fwd_edge_ops: int
    bwd_edge_ops: int
    out_width: int
    rationale: str
    rejection_reason: str | None = None
    max_hidden_width: int = 0
    weight_smem_bytes: int = 0
    recompute_flops_per_edge: int = 0
    total_gemm_flops_per_edge: int = 0
    estimated_regs_per_thread: int = 0
    fwd_estimated_regs: int = 0
    bwd_estimated_regs: int = 0
    fwd_acc_smem_bytes: int = 0
    estimated_occupancy: float = 1.0
    csr_imbalance_factor: float = 1.0
    linear_hoist_preferred: bool = False
    net_benefit_score: float = 0.0

    def to_manifest_dict(self) -> dict[str, typing.Any]:
        """Serialize cost accounting fields into JSON-safe manifest metadata."""
        return {
            "profitable": bool(self.profitable),
            "saved_e_slots": int(self.saved_e_slots),
            "saved_bytes_per_edge": int(self.saved_bytes_per_edge),
            "fwd_edge_ops": int(self.fwd_edge_ops),
            "bwd_edge_ops": int(self.bwd_edge_ops),
            "out_width": int(self.out_width),
            "max_hidden_width": int(self.max_hidden_width),
            "weight_smem_bytes": int(self.weight_smem_bytes),
            "recompute_flops_per_edge": int(self.recompute_flops_per_edge),
            "total_gemm_flops_per_edge": int(self.total_gemm_flops_per_edge),
            "estimated_regs_per_thread": int(self.estimated_regs_per_thread),
            "fwd_estimated_regs": int(self.fwd_estimated_regs),
            "bwd_estimated_regs": int(self.bwd_estimated_regs),
            "fwd_acc_smem_bytes": int(self.fwd_acc_smem_bytes),
            "estimated_occupancy": round(float(self.estimated_occupancy), 4),
            "csr_imbalance_factor": round(float(self.csr_imbalance_factor), 4),
            "linear_hoist_preferred": bool(self.linear_hoist_preferred),
            "net_benefit_score": round(float(self.net_benefit_score), 4),
            "rejection_reason": self.rejection_reason,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class GeneralEdgeDematMatch:
    """Verified general E-axis dematerialization + symbolic rematerialization region."""

    edge_vec_step: int
    dst_idx_step: int
    dst_type_e_step: int | None
    src_type_e_step: int | None
    fwd_scatters: tuple[EdgeDematScatterSpec, ...]
    bwd_gathers: tuple[EdgeDematBwdGatherSpec, ...]
    fwd_anchor_step: int
    out_width: int
    edge_grad_step: int
    fwd_edge_steps: tuple[int, ...]
    bwd_edge_steps: tuple[int, ...]
    all_absorbed_e_steps: frozenset[int]
    cost: EdgeDematCostDecision
    mutable_static_deps: tuple[int, ...] = ()
    row_sym: str = "N"
    edge_sym: str = "E"

    @property
    def fwd_scatter_step(self) -> int:
        return self.fwd_anchor_step

    @property
    def fwd_scatter_steps(self) -> tuple[int, ...]:
        return tuple(s.fwd_scatter_step for s in self.fwd_scatters)

    @property
    def payload_step(self) -> int:
        return self.fwd_scatters[0].payload_step

    @property
    def bwd_d_out_steps(self) -> tuple[int, ...]:
        return tuple(g.d_out_step for g in self.bwd_gathers if g.d_out_step is not None)

    @property
    def d_out_step(self) -> int | None:
        for g in self.bwd_gathers:
            if g.d_out_step is not None:
                return g.d_out_step
        return None

    @property
    def d_out_uniform_const(self) -> float | None:
        if len(self.bwd_gathers) == 1:
            return self.bwd_gathers[0].d_out_uniform_const
        return None

    @property
    def bwd_gather_step(self) -> int | None:
        return self.bwd_gathers[0].gather_step if self.bwd_gathers else None


def _is_n_step(sh: tuple[SymDim, ...], row_sym: str = "N") -> bool:
    return (
        bool(sh) and sh[0] == SymDim(row_sym, 1) and all(d.sym is None for d in sh[1:])
    )


def _validate_demat_edge_step(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    s: int,
    *,
    max_width: int,
    dst_type_e_step: int | None,
    src_type_e_step: int | None,
    static_offsets: typing.Mapping[int, int],
    uniform_constants: typing.Mapping[int, typing.Any],
    edge_sym: str = "E",
) -> bool:
    """Verify a per-edge step is supported by the SSA scalar/vector edge emitter."""
    sh = sym_shapes[s]
    if not sh or sh[0] != SymDim(edge_sym, 1) or any(d.sym is not None for d in sh[1:]):
        return False
    width = int(prod(int(d.factor) for d in sh[1:])) if len(sh) > 1 else 1
    if width > max_width:
        return False
    st = plan.steps[s]
    op = st.node.op
    if op not in _PURE_EDGE_OPS:
        return False
    dt = st.node.spec.dtype
    if dt == "float64":
        # Scalar/narrow float64 arithmetic (e.g. pair energy casts & adjoints).
        if width > 4 or op not in (
            "cast",
            "add",
            "multiply",
            "reshape",
            "broadcast",
            "stop_gradient",
            "where",
        ):
            return False
    elif dt != "float32" and not (
        op
        in (
            "compare",
            "less",
            "less_equal",
            "greater",
            "greater_equal",
            "equal",
            "not_equal",
            "logical_and",
            "logical_or",
            "logical_not",
            "where",
            "cast",
            "broadcast",
            "reshape",
        )
        and dt in ("bool", "int64")
    ):
        return False

    if op == "runtime_indexed_select":
        if len(st.inputs) < 2:
            return False
        tab_s = st.inputs[0]
        idx_steps = st.inputs[1:]
        sel_axes = tuple(int(ax) for ax in st.node.attrs.get("axes", ()))
        if sel_axes != tuple(range(len(idx_steps))):
            return False
        if not _is_static_step(sym_shapes[tab_s]):
            return False
        if (
            tab_s not in uniform_constants
            and _resolve_static_view_root(plan, static_offsets, tab_s) is None
        ):
            return False
        allowed_idxs = tuple(
            x for x in (dst_type_e_step, src_type_e_step) if x is not None
        )
        if any(idx_s not in allowed_idxs for idx_s in idx_steps):
            return False

    if op == "cubic_spline_1d":
        if dt != "float32" or len(st.inputs) != 2:
            return False
        deriv = int(st.node.attrs.get("deriv", -1))
        if deriv not in (0, 1):
            return False
        x_s, c_s = st.inputs
        if (
            sym_shapes[x_s] != (SymDim(edge_sym, 1),)
            or plan.steps[x_s].node.spec.dtype != "float32"
        ):
            return False
        c_sh = sym_shapes[c_s]
        if (
            not _is_static_step(c_sh)
            or len(c_sh) != 3
            or int(c_sh[1].factor) != width
            or int(c_sh[2].factor) != 4
            or plan.steps[c_s].node.spec.dtype != "float32"
            or _resolve_static_offset(plan, static_offsets, c_s) is None
        ):
            return False

    if op == "einsum":
        if dt != "float32" or len(st.inputs) != 2:
            return False
        labels = tuple(
            tuple(int(x) for x in lbl) for lbl in st.node.attrs.get("labels", ())
        )
        out_lbl = tuple(int(x) for x in st.node.attrs.get("output", ()))
        if len(labels) != 2 or len(out_lbl) != 2:
            return False
        in0_s, in1_s = st.inputs
        if _is_e_step(sym_shapes[in0_s], edge_sym) and _is_static_step(
            sym_shapes[in1_s]
        ):
            e_s, w_s = in0_s, in1_s
            e_lbl, w_lbl = labels[0], labels[1]
        elif _is_e_step(sym_shapes[in1_s], edge_sym) and _is_static_step(
            sym_shapes[in0_s]
        ):
            e_s, w_s = in1_s, in0_s
            e_lbl, w_lbl = labels[1], labels[0]
        else:
            return False
        if (
            len(e_lbl) != 2
            or len(w_lbl) != 2
            or e_lbl[0] != out_lbl[0]
            or plan.steps[e_s].node.spec.dtype != "float32"
            or plan.steps[w_s].node.spec.dtype != "float32"
        ):
            return False
        if not (
            (w_lbl[0] == e_lbl[1] and w_lbl[1] == out_lbl[1])
            or (w_lbl[0] == out_lbl[1] and w_lbl[1] == e_lbl[1])
        ):
            return False
        w_elems = int(prod(int(d.factor) for d in sym_shapes[w_s]))
        if w_elems > 2048 or _resolve_static_offset(plan, static_offsets, w_s) is None:
            return False

    if op == "reduce":
        if 0 in st.node.attrs.get("axes", ()):
            return False
        if st.node.attrs.get("operation", "sum") != "sum":
            return False
    if (
        op in ("concat", "gather", "indexed_gather", "scatter_add")
        and int(st.node.attrs.get("axis", -1)) == 0
    ):
        return False
    if op == "transpose" and int(st.node.attrs["axes"][0]) != 0:
        return False
    return not (
        op == "slice"
        and st.node.attrs["ranges"][0]
        != (
            0,
            st.inputs and plan.steps[st.inputs[0]].node.spec.shape[0],
        )
    )


def evaluate_edge_demat_cost(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    *,
    fwd_steps: set[int],
    bwd_steps: set[int],
    allowed_inputs: set[int],
    out_width: int,
    max_edge_ops: int = 800,
    max_width: int = 512,
    weight_smem_bytes: int = 0,
    max_weight_smem_bytes: int = 24576,
    recompute_flops_per_edge: int = 0,
    total_gemm_flops_per_edge: int = 0,
    peak_live_floats: int | None = None,
    fwd_peak_live_floats: int | None = None,
    bwd_peak_live_floats: int | None = None,
    max_regs_per_thread: int = 160,
    min_occupancy: float = 0.25,
    block_threads: int = 128,
    sub_warp_width: int = 8,
    fwd_smem_acc_threshold: int = 16,
    bwd_smem_dout_threshold: int = 16,
    avg_degree_hint: float | None = None,
    linear_final_projection: bool = False,
    linear_final_in_width: int = 0,
    ridge_flops_per_byte: float = 24.0,
    edge_sym: str = "E",
) -> EdgeDematCostDecision:
    """Evaluate whether dematerializing forward + backward E-axis slots is profitable.

    Accounts for:
    - Global memory traffic eliminated across forward and backward E-axis slots.
    - Shared-memory footprint of cached static weights and per-subwarp SMEM buffers.
    - Reverse-pass recomputation FLOPs against roofline HBM bandwidth savings.
    - Estimated per-thread register usage, spill risk, and warp occupancy.
    - CSR row-length / degree imbalance penalty.
    - Linear final projection reassociation (hoisting a pure linear final matmul
      after ``scatter_add`` when that eliminates O(degree) redundant per-edge FLOPs).
    """
    demat_steps = (fwd_steps | bwd_steps) - allowed_inputs
    non_virt = [
        s
        for s in demat_steps
        if not plan.steps[s].virtual
        and plan.steps[s].node.op not in ("input", "constant")
    ]
    saved_bytes = 0
    max_hidden_width = out_width
    for s in non_virt:
        sh = sym_shapes[s]
        if _is_e_step(sh, edge_sym):
            elems_per_edge = int(prod(_tail_shape(sh))) if len(sh) > 1 else 1
            max_hidden_width = max(max_hidden_width, elems_per_edge)
            # Each materialized E-axis buffer incurs at least 1 write + 1 read per edge.
            saved_bytes += 2 * elems_per_edge * int(plan.steps[s].node.spec.itemsize)

    # View ops resolve purely at compile time in _emit_scalar_edge_subgraph with 0 instructions.
    fwd_arith = sum(
        1
        for s in fwd_steps - allowed_inputs
        if not plan.steps[s].virtual and plan.steps[s].node.op not in _VIEW_EDGE_OPS
    )
    bwd_arith = sum(
        1
        for s in bwd_steps - allowed_inputs
        if not plan.steps[s].virtual and plan.steps[s].node.op not in _VIEW_EDGE_OPS
    )
    total_ops = fwd_arith + bwd_arith
    has_bwd = bool(bwd_steps - allowed_inputs)

    # Estimate per-thread register usage and warp occupancy conservatively for
    # SM_70..SM_120 (65536 32-bit regs / SM, 256-reg warp granularity, 48 warps/SM).
    sw_per_blk = max(1, block_threads // max(1, sub_warp_width))
    # Forward row accumulators move to SMEM above ``fwd_smem_acc_threshold`` (16 for
    # general edge_demat, 32 for fused edge_gemm_csr), while backward ``dout_w``
    # moves to SMEM above ``bwd_smem_dout_threshold`` (16).
    acc_smem_bytes = (
        sw_per_blk * (out_width + 1) * 4 if out_width > fwd_smem_acc_threshold else 0
    )
    dout_smem_bytes = (
        sw_per_blk * (out_width + 1) * 4
        if (has_bwd and out_width > bwd_smem_dout_threshold)
        else 0
    )
    total_smem_per_block = weight_smem_bytes + max(acc_smem_bytes, dout_smem_bytes)

    fwd_acc_regs = out_width if out_width <= fwd_smem_acc_threshold else 0
    bwd_dout_regs = (
        out_width if (has_bwd and out_width <= bwd_smem_dout_threshold) else 0
    )
    if fwd_peak_live_floats is not None or bwd_peak_live_floats is not None:
        fwd_live = (
            int(fwd_peak_live_floats)
            if fwd_peak_live_floats is not None
            else int(peak_live_floats or max_hidden_width)
        )
        bwd_live = (
            int(bwd_peak_live_floats)
            if bwd_peak_live_floats is not None
            else (int(peak_live_floats or max_hidden_width * 2) if has_bwd else 0)
        )
        # Forward kernel holds register accumulators (W <= fwd_smem_acc_threshold)
        # plus fwd_live; backward kernel holds dout_w (regs for W <= bwd_smem_dout_threshold,
        # SMEM above) plus bwd_live and 3 force accumulators.
        fwd_regs = 28 + fwd_live + fwd_acc_regs
        bwd_regs = (31 + bwd_live + bwd_dout_regs) if has_bwd else 0
        estimated_regs = max(fwd_regs, bwd_regs)
    else:
        if peak_live_floats is None:
            est_live = max_hidden_width * (2 if has_bwd else 1)
        else:
            est_live = int(peak_live_floats)
        fwd_regs = 28 + est_live + fwd_acc_regs
        bwd_regs = (31 + est_live + bwd_dout_regs) if has_bwd else 0
        estimated_regs = max(fwd_regs, bwd_regs)
    regs_per_warp = ((estimated_regs * 32 + 255) // 256) * 256
    max_warps_by_regs = 65536 // max(256, regs_per_warp)
    warps_per_block = max(1, block_threads // 32)
    # Use conservative 48 KB static SMEM/SM budget for occupancy estimation so the
    # kernel maintains portable occupancy across sm_70..sm_120 without opt-in SMEM.
    if total_smem_per_block > 49152:
        max_warps_by_smem = 0
    elif total_smem_per_block > 0:
        max_warps_by_smem = (49152 // total_smem_per_block) * warps_per_block
    else:
        max_warps_by_smem = 48
    active_warps = min(48, max_warps_by_regs, max_warps_by_smem)
    estimated_occupancy = min(1.0, active_warps / 48.0)

    # Account for CSR row-length imbalance / sparse-row overhead:
    # Very low average degree (< sub_warp_width) leaves lanes idle within a sub-warp;
    # moderate-to-high degrees amortize block weight loads and sub-warp shuffles well.
    eff_degree = float(avg_degree_hint) if avg_degree_hint is not None else 16.0
    if eff_degree <= 0.0:
        csr_imbalance_factor = 2.0
    elif eff_degree < float(sub_warp_width):
        csr_imbalance_factor = min(2.0, float(sub_warp_width) / max(1.0, eff_degree))
    else:
        # Mild tail-imbalance penalty for uneven CSR row lengths.
        csr_imbalance_factor = 1.0 + 0.5 * (float(sub_warp_width) / eff_degree)

    # Effective byte-equivalent cost of reverse-pass recomputation + CSR imbalance.
    recompute_byte_equiv = float(recompute_flops_per_edge) / max(
        1.0, float(ridge_flops_per_byte)
    )
    eff_saved_bytes = float(saved_bytes) / max(1.0, csr_imbalance_factor)
    net_benefit_score = eff_saved_bytes - recompute_byte_equiv

    # Linear final projection reassociation check:
    # If there is no outer nonlinearity between the final static projection W_last
    # (K_last -> W_out) and scatter_add, hoisting W_last AFTER scatter_add computes
    # sum(x_e) @ W_last in O(N * K_last * W_out) instead of O(E * K_last * W_out),
    # eliminating (avg_degree - 1)x redundant per-edge GEMM FLOPs.
    linear_hoist_preferred = False
    if linear_final_projection and linear_final_in_width > 0 and out_width > 0:
        mult = 2 if has_bwd else 1
        hoist_saved_flops_per_node = (
            max(0.0, eff_degree - 1.0)
            * 2.0
            * float(linear_final_in_width * out_width * mult)
        )
        node_width_delta_bytes = max(0, linear_final_in_width - out_width) * 4 * mult
        # Strictly prefers hoisting whenever K_last <= W_out (both fewer FLOPs and
        # narrower scatter!), or whenever per-node FLOP savings dominate the tiny
        # N-axis width delta.
        if linear_final_in_width <= out_width or (
            eff_degree >= 2.0
            and hoist_saved_flops_per_node
            > float(node_width_delta_bytes) * ridge_flops_per_byte
        ):
            linear_hoist_preferred = True

    def _reject(reason: str, msg: str) -> EdgeDematCostDecision:
        return EdgeDematCostDecision(
            profitable=False,
            saved_e_slots=len(non_virt),
            saved_bytes_per_edge=saved_bytes,
            fwd_edge_ops=fwd_arith,
            bwd_edge_ops=bwd_arith,
            out_width=out_width,
            rationale=msg,
            rejection_reason=reason,
            max_hidden_width=max_hidden_width,
            weight_smem_bytes=weight_smem_bytes,
            recompute_flops_per_edge=recompute_flops_per_edge,
            total_gemm_flops_per_edge=total_gemm_flops_per_edge,
            estimated_regs_per_thread=estimated_regs,
            fwd_estimated_regs=fwd_regs,
            bwd_estimated_regs=bwd_regs,
            fwd_acc_smem_bytes=acc_smem_bytes,
            estimated_occupancy=estimated_occupancy,
            csr_imbalance_factor=csr_imbalance_factor,
            linear_hoist_preferred=linear_hoist_preferred,
            net_benefit_score=net_benefit_score,
        )

    if out_width < 1 or out_width > max_width or max_hidden_width > max_width:
        return _reject(
            "width_exceeds_cap",
            f"Feature width (out_width={out_width}, max_hidden={max_hidden_width}) "
            f"outside supported [1, {max_width}].",
        )
    if linear_hoist_preferred:
        return _reject(
            "linear_final_projection_hoist_preferred",
            f"Linear final projection ({linear_final_in_width}->{out_width}) with no "
            f"outer nonlinearity is cheaper hoisted after CSR scatter_add "
            f"(avg_deg={eff_degree:.1f}).",
        )
    if weight_smem_bytes > max_weight_smem_bytes or total_smem_per_block > 49152:
        return _reject(
            "weight_smem_exceeds_cap",
            f"Shared-memory footprint (weights={weight_smem_bytes} B, "
            f"block_total={total_smem_per_block} B) exceeds cap "
            f"({max_weight_smem_bytes} B weights / 49152 B block).",
        )
    if total_ops > max_edge_ops:
        return _reject(
            "edge_ops_exceed_cap",
            f"Per-edge op count ({total_ops}) exceeds register-remat cap ({max_edge_ops}).",
        )
    if total_gemm_flops_per_edge > 0 and (
        estimated_regs > max_regs_per_thread or estimated_occupancy < min_occupancy
    ):
        return _reject(
            "register_pressure_exceeds_cap",
            f"Estimated per-thread registers ({estimated_regs} > {max_regs_per_thread}) "
            f"or occupancy ({estimated_occupancy:.2f} < {min_occupancy:.2f}) risks spills.",
        )
    if saved_bytes < 16 or not non_virt:
        return _reject(
            "insufficient_hbm_savings",
            f"Insufficient HBM savings ({saved_bytes} B/edge).",
        )
    if total_gemm_flops_per_edge > 0 and net_benefit_score <= 0.0:
        return _reject(
            "recompute_flops_unprofitable",
            f"Reverse recomputation cost ({recompute_flops_per_edge} FLOPs/edge, "
            f"~{recompute_byte_equiv:.1f} B eq.) exceeds imbalance-adjusted HBM savings "
            f"({eff_saved_bytes:.1f} B/edge).",
        )
    return EdgeDematCostDecision(
        profitable=True,
        saved_e_slots=len(non_virt),
        saved_bytes_per_edge=saved_bytes,
        fwd_edge_ops=fwd_arith,
        bwd_edge_ops=bwd_arith,
        out_width=out_width,
        rationale=(
            f"Dematerializing {len(non_virt)} E-axis slots saves {saved_bytes} B/edge "
            f"({fwd_arith} fwd + {bwd_arith} bwd per-edge arith ops, W={out_width}, "
            f"max_H={max_hidden_width}, smem_w={weight_smem_bytes} B, "
            f"est_regs={estimated_regs}, occ={estimated_occupancy:.2f})."
        ),
        rejection_reason=None,
        max_hidden_width=max_hidden_width,
        weight_smem_bytes=weight_smem_bytes,
        recompute_flops_per_edge=recompute_flops_per_edge,
        total_gemm_flops_per_edge=total_gemm_flops_per_edge,
        estimated_regs_per_thread=estimated_regs,
        fwd_estimated_regs=fwd_regs,
        bwd_estimated_regs=bwd_regs,
        fwd_acc_smem_bytes=acc_smem_bytes,
        estimated_occupancy=estimated_occupancy,
        csr_imbalance_factor=csr_imbalance_factor,
        linear_hoist_preferred=False,
        net_benefit_score=net_benefit_score,
    )


def match_general_edge_demat_csr(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    *,
    excluded_steps: frozenset[int] = frozenset(),
    uniform_constants: typing.Mapping[int, typing.Any] | None = None,
    static_offsets: typing.Mapping[int, int] | None = None,
    mutable_static_steps: frozenset[int] = frozenset(),
    pinned_static_steps: frozenset[int] = frozenset(),
    max_width: int = 512,
    max_edge_ops: int = 800,
    row_sym: str = "N",
    edge_sym: str = "E",
    canonical_dst_idx_step: int | None = None,
) -> GeneralEdgeDematMatch | None:
    """Match an arbitrary non-BSS ``edge_sym->row_sym`` multi-scatter + reverse-AD region for full demat."""
    u_consts = uniform_constants or {}
    s_offs = static_offsets or {}

    # 1. Identify edge-axis runtime inputs (edge_vec, dst_idx, optional dst/src types).
    edge_vec_step: int | None = None
    dst_idx_step: int | None = None
    dst_type_e_step: int | None = None
    src_type_e_step: int | None = None
    allowed_e_inputs: set[int] = set()
    for inp_i in plan.inputs:
        if not _is_e_step(sym_shapes[inp_i], edge_sym):
            continue
        name = plan.steps[inp_i].node.attrs.get("name")
        if name == "edge_vec":
            if (
                sym_shapes[inp_i] != (SymDim(edge_sym, 1), SymDim(None, 3))
                or plan.steps[inp_i].node.spec.dtype != "float32"
            ):
                return None
            edge_vec_step = inp_i
            allowed_e_inputs.add(inp_i)
        elif (
            canonical_dst_idx_step is not None and inp_i == canonical_dst_idx_step
        ) or (canonical_dst_idx_step is None and name == "dst_idx"):
            if (
                sym_shapes[inp_i] != (SymDim(edge_sym, 1),)
                or plan.steps[inp_i].node.spec.dtype != "int64"
            ):
                return None
            dst_idx_step = inp_i
            allowed_e_inputs.add(inp_i)
        elif name == "dst_type_e":
            if (
                sym_shapes[inp_i] != (SymDim(edge_sym, 1),)
                or plan.steps[inp_i].node.spec.dtype != "int64"
            ):
                return None
            dst_type_e_step = inp_i
            allowed_e_inputs.add(inp_i)
        elif name == "src_type_e":
            if (
                sym_shapes[inp_i] != (SymDim(edge_sym, 1),)
                or plan.steps[inp_i].node.spec.dtype != "int64"
            ):
                return None
            src_type_e_step = inp_i
            allowed_e_inputs.add(inp_i)
        else:
            # Unexpected E-axis input (e.g. src_idx, edge_mask, pair_*): bail safely.
            return None

    if edge_vec_step is None or dst_idx_step is None:
        return None

    # 2. Verify edge_grad output exists and is the ONLY edge-axis program output.
    outputs_map = dict(plan.outputs)
    edge_grad_step = outputs_map.get("edge_grad")
    if (
        edge_grad_step is None
        or edge_grad_step in excluded_steps
        or edge_grad_step in u_consts
    ):
        return None
    if (
        sym_shapes[edge_grad_step] != (SymDim(edge_sym, 1), SymDim(None, 3))
        or plan.steps[edge_grad_step].node.spec.dtype != "float32"
    ):
        return None
    for out_name, out_s in outputs_map.items():
        if out_name != "edge_grad" and _is_e_step(sym_shapes[out_s], edge_sym):
            return None

    # 3. Locate all forward runtime_indexed_scatter_add(payload_e, dst_idx) with axes == (0,).
    fwd_scatters_list: list[EdgeDematScatterSpec] = []
    for i, st in enumerate(plan.steps):
        if (
            i in excluded_steps
            or i in u_consts
            or st.node.op != "runtime_indexed_scatter_add"
        ):
            continue
        if len(st.inputs) != 2 or tuple(st.node.attrs.get("axes", ())) != (0,):
            continue
        pay_s, idx_s = st.inputs
        if idx_s != dst_idx_step:
            continue
        if not _is_n_step(sym_shapes[i], row_sym) or not _is_e_step(
            sym_shapes[pay_s], edge_sym
        ):
            continue
        dt = st.node.spec.dtype
        if dt not in ("float32", "float64") or plan.steps[pay_s].node.spec.dtype != dt:
            continue
        out_tail = _tail_shape(sym_shapes[i])
        sc_w = int(prod(out_tail)) if out_tail else 1
        if dt == "float64" and sc_w > 4:
            return None
        fwd_scatters_list.append(
            EdgeDematScatterSpec(
                fwd_scatter_step=i,
                payload_step=pay_s,
                width=sc_w,
                dtype=dt,
            )
        )

    if not fwd_scatters_list:
        return None
    fwd_scatters = tuple(fwd_scatters_list)
    fwd_scatter_step_set = {s.fwd_scatter_step for s in fwd_scatters}
    if max(fwd_scatter_step_set) >= edge_grad_step:
        return None
    out_width = sum(s.width for s in fwd_scatters)
    if out_width < 1 or out_width > max_width:
        return None

    step_max_w = max(64, out_width)

    # 4. Collect and validate all forward E-axis ancestors of every scatter payload.
    fwd_set: set[int] = set()
    stack = [s.payload_step for s in fwd_scatters]
    while stack:
        s = stack.pop()
        if s in fwd_set or s in allowed_e_inputs:
            continue
        if _is_static_step(sym_shapes[s]):
            continue
        if not _is_e_step(sym_shapes[s], edge_sym) or s in excluded_steps:
            return None
        if not _validate_demat_edge_step(
            plan,
            sym_shapes,
            s,
            max_width=step_max_w,
            dst_type_e_step=dst_type_e_step,
            src_type_e_step=src_type_e_step,
            static_offsets=s_offs,
            uniform_constants=u_consts,
            edge_sym=edge_sym,
        ):
            return None
        fwd_set.add(s)
        stack.extend(plan.steps[s].inputs)

    # 5. Collect and validate all backward edge-axis ancestors of edge_grad_step.
    #    May cross from row-axis into edge-axis via any runtime_indexed_select(d_out, dst_idx)
    #    where d_out has shape (row_sym, *tail) in float32/float64 (or uniform constant).
    bwd_set: set[int] = set()
    bwd_gathers_by_step: dict[int, EdgeDematBwdGatherSpec] = {}
    stack = [edge_grad_step]
    while stack:
        s = stack.pop()
        if s in bwd_set or s in fwd_set or s in allowed_e_inputs:
            continue
        if _is_static_step(sym_shapes[s]):
            continue
        if not _is_e_step(sym_shapes[s], edge_sym) or s in excluded_steps:
            return None
        st = plan.steps[s]
        if (
            st.node.op == "runtime_indexed_select"
            and len(st.inputs) == 2
            and tuple(st.node.attrs.get("axes", ())) == (0,)
            and st.inputs[1] == dst_idx_step
            and _is_n_step(sym_shapes[st.inputs[0]], row_sym)
        ):
            cand_dout = st.inputs[0]
            dout_dt = plan.steps[cand_dout].node.spec.dtype
            if dout_dt not in ("float32", "float64"):
                return None
            dout_tail = _tail_shape(sym_shapes[cand_dout])
            dout_w = int(prod(dout_tail)) if dout_tail else 1
            if dout_dt == "float64" and dout_w > 4:
                return None
            if cand_dout in u_consts:
                uval = u_consts[cand_dout]
                cand_uconst: float | None = (
                    float(uval[0]) / float(uval[1])
                    if isinstance(uval, tuple) and len(uval) == 2
                    else float(typing.cast("float", uval))
                )
                cand_dout_slot: int | None = None
            else:
                if not (cand_dout < edge_grad_step):
                    return None
                cand_uconst = None
                cand_dout_slot = cand_dout
            bwd_gathers_by_step[s] = EdgeDematBwdGatherSpec(
                gather_step=s,
                d_out_step=cand_dout_slot,
                d_out_uniform_const=cand_uconst,
                width=dout_w,
                dtype=dout_dt,
            )
            bwd_set.add(s)
            continue
        if not _validate_demat_edge_step(
            plan,
            sym_shapes,
            s,
            max_width=step_max_w,
            dst_type_e_step=dst_type_e_step,
            src_type_e_step=src_type_e_step,
            static_offsets=s_offs,
            uniform_constants=u_consts,
            edge_sym=edge_sym,
        ):
            return None
        bwd_set.add(s)
        for ch in st.inputs:
            stack.append(ch)

    bwd_gathers = tuple(bwd_gathers_by_step[k] for k in sorted(bwd_gathers_by_step))
    total_bwd_w = sum(
        g.width
        for g in bwd_gathers
        if g.d_out_step is not None and g.dtype == "float32"
    )
    if total_bwd_w > max_width:
        return None

    # 6. Verify NO non-absorbed edge-axis steps remain in the entire program!
    absorbed_all = fwd_set | bwd_set
    extra_virt_e: set[int] = set()
    for i, st in enumerate(plan.steps):
        if i in allowed_e_inputs or i in absorbed_all or i in excluded_steps:
            continue
        if _is_e_step(sym_shapes[i], edge_sym):
            if st.virtual and all(
                (
                    ch in allowed_e_inputs
                    or ch in absorbed_all
                    or _is_static_step(sym_shapes[ch])
                )
                for ch in st.inputs
            ):
                extra_virt_e.add(i)
                continue
            return None

    # Verify no external consumer reads any absorbed forward/backward E-axis step
    # (other than the absorbed fwd_scatters reading their payloads, and edge_grad output).
    for i, st in enumerate(plan.steps):
        if i in absorbed_all or i in extra_virt_e or i in fwd_scatter_step_set:
            continue
        for ch in st.inputs:
            if ch in absorbed_all or ch in extra_virt_e:
                return None

    # Verify static inputs referenced by fwd/bwd have resolvable offsets and are not
    # overwritten in static_arena before edge_grad_step completes.
    fwd_static_deps: set[int] = set()
    mut_static_deps: set[int] = set()
    for s in absorbed_all:
        for ch in plan.steps[s].inputs:
            if _is_static_step(sym_shapes[ch]):
                root_s = _resolve_static_view_root(plan, s_offs, ch)
                if (
                    ch not in u_consts
                    and plan.steps[ch].node.op != "constant"
                    and root_s is None
                ):
                    return None
                if (
                    ch not in u_consts
                    and root_s is not None
                    and plan.steps[ch].node.spec.dtype
                    not in ("float32", "float64", "int64", "bool")
                ):
                    return None
                if root_s is not None:
                    cur = root_s
                    if s in fwd_set:
                        fwd_static_deps.add(cur)
                    if cur in mutable_static_steps:
                        if cur >= edge_grad_step:
                            return None
                        # Reject if another later runtime static write overlaps this buffer's bytes.
                        off_c = s_offs[cur]
                        sz_c = int(prod(d.factor for d in sym_shapes[cur])) * int(
                            plan.steps[cur].node.spec.itemsize
                        )
                        for other_m in mutable_static_steps:
                            if other_m == cur or other_m not in s_offs:
                                continue
                            if other_m < cur or other_m > edge_grad_step:
                                continue
                            off_o = s_offs[other_m]
                            sz_o = int(
                                prod(d.factor for d in sym_shapes[other_m])
                            ) * int(plan.steps[other_m].node.spec.itemsize)
                            if off_c < off_o + sz_o and off_o < off_c + sz_c:
                                return None
                        mut_static_deps.add(cur)

    # 7. Select a legal single-kernel forward launch anchor step.
    #    - min(fwd_scatter_steps) is legal when every static dependency of fwd_set is either
    #      computed before min_sc or already materialized at load time (pinned_static_steps).
    #    - max(fwd_scatter_steps) is legal when no non-virtual consumer of any scatter runs <= max_sc.
    min_sc = min(fwd_scatter_step_set)
    max_sc = max(fwd_scatter_step_set)
    min_sc_ok = all(d < min_sc or d in pinned_static_steps for d in fwd_static_deps)
    if min_sc_ok:
        fwd_anchor_step = min_sc
    else:
        max_sc_ok = all(
            not (
                i <= max_sc
                and not st.virtual
                and i not in fwd_scatter_step_set
                and any(ch in fwd_scatter_step_set for ch in st.inputs)
            )
            for i, st in enumerate(plan.steps)
        )
        if not max_sc_ok:
            return None
        fwd_anchor_step = max_sc

    cost = evaluate_edge_demat_cost(
        plan,
        sym_shapes,
        fwd_steps=fwd_set,
        bwd_steps=bwd_set,
        allowed_inputs=allowed_e_inputs,
        out_width=out_width,
        max_edge_ops=max_edge_ops,
        max_width=max_width,
        edge_sym=edge_sym,
    )
    if not cost.profitable:
        return None

    # Non-anchor forward scatter steps are absorbed so the emitter skips them;
    # the anchor step launches the single fused CSR forward kernel writing ALL scatter outputs.
    extra_fwd_scatters = fwd_scatter_step_set - {fwd_anchor_step}
    all_absorbed = frozenset(
        (absorbed_all | extra_virt_e | extra_fwd_scatters) - allowed_e_inputs
    )
    return GeneralEdgeDematMatch(
        edge_vec_step=edge_vec_step,
        dst_idx_step=dst_idx_step,
        dst_type_e_step=dst_type_e_step,
        src_type_e_step=src_type_e_step,
        fwd_scatters=fwd_scatters,
        bwd_gathers=bwd_gathers,
        fwd_anchor_step=fwd_anchor_step,
        out_width=out_width,
        edge_grad_step=edge_grad_step,
        fwd_edge_steps=tuple(sorted(fwd_set)),
        bwd_edge_steps=tuple(sorted(bwd_set)),
        all_absorbed_e_steps=all_absorbed,
        cost=cost,
        mutable_static_deps=tuple(sorted(mut_static_deps)),
        row_sym=row_sym,
        edge_sym=edge_sym,
    )


def emit_general_edge_demat_kernels(
    m: GeneralEdgeDematMatch,
    *,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    prefix: str,
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    fwd_out_dyn_slots: typing.Sequence[int],
    bwd_in_dyn_slots: typing.Sequence[int | None],
    target: typing.Any | None = None,
) -> tuple[str, str, str, str]:
    """Emit zero-HBM forward + symbolic-remat backward CUDA CSR kernels, launch snippets, and init statements.

    Forward accumulates narrow/float64 scatters in per-thread registers, ``W <= 192``
    ``float32`` scatters via zero-shuffle per-lane static SMEM, and ``192 < W <= 384``
    via opt-in dynamic per-lane SMEM (with portable transposed lockstep static-SMEM
    fallback for GPUs whose opt-in SMEM is smaller). Receiver-only (``ti``-only and
    ``dout[i]``-only) expressions are hoisted outside the inner edge loop.
    """
    assert len(fwd_out_dyn_slots) == len(m.fwd_scatters)
    assert len(bwd_in_dyn_slots) == len(m.bwd_gathers)

    from .cuda_dynamic_edge_demat_subwarp import try_emit_subwarp_edge_demat_fwd

    subwarp_fwd_res = try_emit_subwarp_edge_demat_fwd(
        m,
        plan=plan,
        sym_shapes=sym_shapes,
        prefix=prefix,
        uniform_constants=uniform_constants,
        static_offsets=static_offsets,
        fwd_out_dyn_slots=fwd_out_dyn_slots,
        target=target,
    )

    _view_ops = ("reshape", "transpose", "slice", "concat", "stop_gradient")

    def _w(s: int) -> int:
        sh = sym_shapes[s]
        return (
            int(prod(_tail_shape(sh)))
            if _is_e_step(sh, m.edge_sym)
            else int(prod(d.factor for d in sh))
        )

    # Identify single-consumer wide ops whose elements can be streamed inline
    # without holding dozens/hundreds of intermediate floats live in registers.
    def _select_inline_steps(
        topo_steps: tuple[int, ...],
        root_payloads: frozenset[int],
        *,
        allow_mul_mul: bool = True,
        allow_add_mul: bool = False,
        inline_static_max_uses: int = 1,
    ) -> frozenset[int]:
        topo_set = set(topo_steps)
        consumers_in: dict[int, list[int]] = {s: [] for s in topo_steps}
        for s in topo_steps:
            for ch in plan.steps[s].inputs:
                if ch in topo_set:
                    consumers_in[ch].append(s)
        # Mark steps that feed ONLY scatter payloads (through zero or more view ops).
        feeds_only_payload: dict[int, bool] = {}
        for s in reversed(topo_steps):
            cs = consumers_in[s]
            if not cs:
                feeds_only_payload[s] = s in root_payloads
            elif s in root_payloads:
                feeds_only_payload[s] = False
            else:
                feeds_only_payload[s] = all(
                    plan.steps[c].node.op in _view_ops
                    and feeds_only_payload.get(c, False)
                    for c in cs
                )

        def _single_eff_consumer(s: int) -> tuple[int, int] | None:
            """Follow a single-consumer chain of pure view ops to its non-view consumer."""
            cur = s
            while True:
                cs_cur = consumers_in[cur]
                if len(cs_cur) != 1 or cur in root_payloads:
                    return None
                nxt = cs_cur[0]
                if plan.steps[nxt].node.op in _view_ops:
                    cur = nxt
                else:
                    return (nxt, _w(cur))

        chosen: set[int] = set()
        for s in topo_steps:
            op = plan.steps[s].node.op
            w_s = _w(s)
            cs = consumers_in[s]
            if (
                op == "runtime_indexed_select"
                and w_s > 4
                and 1 <= len(cs) <= inline_static_max_uses
                and _is_static_step(sym_shapes[plan.steps[s].inputs[0]])
            ):
                if all(
                    plan.steps[c].node.op not in ("broadcast", "einsum")
                    and _w(c) <= w_s
                    for c in cs
                ):
                    chosen.add(s)
            elif op in ("multiply", "add") and w_s > 8:
                if feeds_only_payload.get(s, False):
                    chosen.add(s)
                else:
                    eff = _single_eff_consumer(s)
                    if eff is not None:
                        c0, last_w = eff
                        c0_op = plan.steps[c0].node.op
                        if c0_op in ("reduce", "scatter_add", "add"):
                            # Direct single consumer reducing/summing each element once.
                            chosen.add(s)
                        elif (
                            (allow_mul_mul or (allow_add_mul and op == "add"))
                            and c0_op == "multiply"
                            and _w(c0) <= last_w
                        ):
                            # Single-consumer non-broadcast elementwise chain (no recompute).
                            chosen.add(s)
        return frozenset(chosen)

    # Partition forward scatters into register-accumulated (f64 or W <= 16) vs SMEM-accumulated (f32, W > 16).
    smem_fwd_offs: dict[int, int] = {}
    total_smem_fwd_w = 0
    for sc_i, sc in enumerate(m.fwd_scatters):
        if sc.dtype == "float32" and sc.width > 16:
            smem_fwd_offs[sc_i] = total_smem_fwd_w
            total_smem_fwd_w += sc.width

    sub_w = 8
    smem_per_sm = int(getattr(target, "shared_memory_per_sm", 102400))
    smem_per_blk = int(getattr(target, "shared_memory_per_block", 49152))
    regs_per_sm = int(getattr(target, "registers_per_sm", 65536))
    max_blk_sm = int(getattr(target, "maximum_blocks_per_sm", 16))
    # Per-lane SMEM[W][kBlk] eliminates ALL per-edge warp shuffles and SMEM
    # atomics while letting inactive skin edges skip 100% of edge math.
    # Use static SMEM for W <= 192 (kBlk=128 when W*128*4 <= smem_per_blk,
    # else kBlk=64). For 192 < W <= 384, emit opt-in dynamic per-lane SMEM
    # plus portable transposed lockstep fallback.
    use_per_lane_smem_fwd = 0 < total_smem_fwd_w <= 192
    use_dyn_per_lane_smem_fwd = 192 < total_smem_fwd_w <= 384
    dyn_smem_fwd_bytes = total_smem_fwd_w * 64 * 4 if use_dyn_per_lane_smem_fwd else 0
    if use_per_lane_smem_fwd:
        fwd_sub_w = 8
        fwd_block_threads = 128 if total_smem_fwd_w * 128 * 4 <= smem_per_blk else 64
    else:
        fwd_sub_w = sub_w
        fwd_block_threads = (
            128 if (total_smem_fwd_w == 0 or 16 * total_smem_fwd_w * 4 <= 24576) else 64
        )
    fwd_sw_per_blk = fwd_block_threads // fwd_sub_w
    # Derive minBlocksPerMultiprocessor launch bound from CudaTargetInfo targeting
    # <= 128 regs/thread (prevents nvcc from greedily inflating to 168-255 regs!).
    fwd_smem_est = (
        total_smem_fwd_w * fwd_block_threads * 4
        if use_per_lane_smem_fwd
        else (total_smem_fwd_w * fwd_sw_per_blk * 4 if total_smem_fwd_w > 0 else 0)
    )
    fwd_max_blks_smem = (
        min(max_blk_sm, smem_per_sm // fwd_smem_est) if fwd_smem_est > 0 else max_blk_sm
    )
    fwd_target_blks = min(
        fwd_max_blks_smem,
        max(1, regs_per_sm // (fwd_block_threads * 128)),
    )
    fwd_lb_arg = (
        f"{fwd_block_threads}, {fwd_target_blks}"
        if fwd_target_blks >= 2 and not use_dyn_per_lane_smem_fwd
        else f"{fwd_block_threads}"
    )

    def _hoist_receiver_invariant_steps(
        topo_steps: tuple[int, ...],
        *,
        live_elems_map: typing.Mapping[int, set[int]],
        var_prefix: str,
        max_hoisted_scalars: int = 8,
    ) -> tuple[list[str], dict[int, list[str]], tuple[int, ...]]:
        """Hoist small center-atom-only (ti-invariant) steps out of the neighbor loop."""
        if m.dst_type_e_step is None:
            return [], {}, topo_steps
        ti_only: set[int] = {m.dst_type_e_step}
        hoist_candidates: list[int] = []
        hoisted_scalars = 0
        for s in topo_steps:
            if s == m.edge_vec_step or s == m.src_type_e_step or s == m.dst_type_e_step:
                continue
            st = plan.steps[s]
            if all(
                (ch in ti_only) or _is_static_step(sym_shapes[ch]) for ch in st.inputs
            ):
                lset = live_elems_map.get(s)
                if not lset:
                    continue
                if st.node.op in _view_ops:
                    ti_only.add(s)
                    hoist_candidates.append(s)
                elif (
                    len(lset) <= 4
                    and hoisted_scalars + len(lset) <= max_hoisted_scalars
                ):
                    ti_only.add(s)
                    hoist_candidates.append(s)
                    hoisted_scalars += len(lset)
        if hoisted_scalars == 0:
            return [], {}, topo_steps
        hoist_set = set(hoist_candidates)
        h_stmts, h_exprs = _emit_scalar_edge_subgraph(
            plan,
            sym_shapes,
            tuple(hoist_candidates),
            edge_vec_step=m.edge_vec_step,
            dst_type_e_step=m.dst_type_e_step,
            src_type_e_step=m.src_type_e_step,
            extra_inputs={},
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            var_prefix=f"{var_prefix}h",
            live_elems_override={
                s: live_elems_map[s] for s in hoist_candidates if s in live_elems_map
            },
        )
        hoisted_extra = {s: h_exprs[s] for s in hoist_candidates if s in h_exprs}
        rem_topo = tuple(s for s in topo_steps if s not in hoist_set)
        return h_stmts, hoisted_extra, rem_topo

    def _select_elem_inlines(
        topo_steps: tuple[int, ...],
        live_elems_map: typing.Mapping[int, set[int]],
        elem_uses_map: typing.Mapping[tuple[int, int], int],
        base_inline: frozenset[int],
        *,
        allow_inline_einsum: bool = True,
        allow_inline_spline_deriv: bool = False,
    ) -> tuple[frozenset[int], dict[int, frozenset[int]]]:
        """Extend step-level inlines with exact single-use elementwise/einsum/spline streaming."""
        step_inlines = set(base_inline)
        elem_inlines: dict[int, frozenset[int]] = {}
        for s in topo_steps:
            lset = live_elems_map.get(s)
            if not lset or len(lset) <= 8:
                continue
            op = plan.steps[s].node.op
            if op == "einsum" and allow_inline_einsum:
                st = plan.steps[s]
                in0_s, in1_s = st.inputs
                e_in_s = in0_s if _is_e_step(sym_shapes[in0_s], m.edge_sym) else in1_s
                k_dim = _w(e_in_s)
                # Only inline expanding einsums (m_dim > 16 >= k_dim) to eliminate
                # wide output arrays/stack frames; shrinking einsums (m_dim <= 16 < k_dim)
                # use the zero-recompute outer-k streaming path instead.
                if (
                    len(lset) > 16
                    and k_dim <= 16
                    and all(elem_uses_map.get((s, k), 0) <= 1 for k in lset)
                ):
                    step_inlines.add(s)
            elif op == "cubic_spline_1d" and allow_inline_spline_deriv:
                if int(plan.steps[s].node.attrs.get("deriv", 0)) == 1 and all(
                    elem_uses_map.get((s, k), 0) <= 1 for k in lset
                ):
                    step_inlines.add(s)
            elif op in ("multiply", "add") and s not in step_inlines:
                single_ks = frozenset(
                    k for k in lset if elem_uses_map.get((s, k), 0) <= 1
                )
                if len(single_ks) == len(lset):
                    step_inlines.add(s)
                elif len(single_ks) >= 8:
                    elem_inlines[s] = single_ks
        return frozenset(step_inlines), elem_inlines

    fwd_payload_list = [sc.payload_step for sc in m.fwd_scatters]
    fwd_payload_set = frozenset(fwd_payload_list)
    fwd_ext_init = frozenset(
        x
        for x in (m.edge_vec_step, m.dst_type_e_step, m.src_type_e_step)
        if x is not None
    )
    fwd_live_elems, fwd_elem_uses = _compute_scalar_live_elements(
        plan, sym_shapes, m.fwd_edge_steps, fwd_payload_list, fwd_ext_init
    )
    fwd_hoist_stmts, fwd_hoist_extra, fwd_inner_topo = _hoist_receiver_invariant_steps(
        m.fwd_edge_steps, live_elems_map=fwd_live_elems, var_prefix="df"
    )
    fwd_base_inline = _select_inline_steps(
        fwd_inner_topo, fwd_payload_set, allow_mul_mul=True
    )
    fwd_inline_steps, fwd_inline_elems = _select_elem_inlines(
        fwd_inner_topo,
        fwd_live_elems,
        fwd_elem_uses,
        fwd_base_inline,
        allow_inline_einsum=True,
        allow_inline_spline_deriv=False,
    )

    # For non-lockstep forward paths (per-lane SMEM or pure-reg), flush each
    # scatter channel into its accumulator immediately once its producers finish
    # so independent subgraphs never stay live simultaneously in registers.
    fwd_inc_sinks: list[tuple[int, int, str]] | None = None
    if use_per_lane_smem_fwd or total_smem_fwd_w == 0:
        fwd_inc_sinks = []
        for sc_i, sc in enumerate(m.fwd_scatters):
            if sc_i in smem_fwd_offs:
                off_s = smem_fwd_offs[sc_i]
                for k in range(sc.width):
                    fwd_inc_sinks.append(
                        (
                            sc.payload_step,
                            k,
                            f"smem_acc[{off_s + k}][tid] += ({{expr}});",
                        )
                    )
            else:
                for k in range(sc.width):
                    fwd_inc_sinks.append(
                        (sc.payload_step, k, f"acc_{sc_i}[{k}] += ({{expr}});")
                    )
    elif not use_dyn_per_lane_smem_fwd:
        # Incremental lockstep subwarp shuffle flush into transposed SMEM[W][kSwPerBlk]:
        # flushes each payload channel immediately on production so wide graphs
        # stay within <= 128 regs/thread with zero local spills and 4x higher occupancy.
        fwd_inc_sinks = []
        for sc_i, sc in enumerate(m.fwd_scatters):
            if sc_i in smem_fwd_offs:
                off_s = smem_fwd_offs[sc_i]
                for k in range(sc.width):
                    fwd_inc_sinks.append(
                        (
                            sc.payload_step,
                            k,
                            (
                                f"{{{{ float vk = active ? ({{expr}}) : 0.0f; "
                                f"vk += __shfl_down_sync(sub_mask, vk, 4, kSubW); "
                                f"vk += __shfl_down_sync(sub_mask, vk, 2, kSubW); "
                                f"vk += __shfl_down_sync(sub_mask, vk, 1, kSubW); "
                                f"if (l_sub == 0) smem_acc[{off_s + k}][sw_id] += vk; }}}}"
                            ),
                        )
                    )
            else:
                for k in range(sc.width):
                    fwd_inc_sinks.append(
                        (
                            sc.payload_step,
                            k,
                            f"if (active) acc_{sc_i}[{k}] += ({{expr}});",
                        )
                    )

    # --- 1. Emit SSA forward subgraph ---
    fwd_stmts, fwd_exprs = _emit_scalar_edge_subgraph(
        plan,
        sym_shapes,
        fwd_inner_topo,
        edge_vec_step=m.edge_vec_step,
        dst_type_e_step=m.dst_type_e_step,
        src_type_e_step=m.src_type_e_step,
        extra_inputs=fwd_hoist_extra,
        uniform_constants=uniform_constants,
        static_offsets=static_offsets,
        var_prefix="df",
        inline_steps=fwd_inline_steps,
        inline_elems=fwd_inline_elems,
        live_elems_override=fwd_live_elems,
        incremental_sinks=fwd_inc_sinks,
    )

    # --- 2. Emit SSA backward subgraph ---
    smem_bwd_offs: dict[int, int] = {}
    total_smem_bwd_w = 0
    bwd_extra: dict[int, list[str]] = {}
    for g_i, g in enumerate(m.bwd_gathers):
        if g.d_out_uniform_const is not None:
            lit = (
                _f64_lit(g.d_out_uniform_const)
                if g.dtype == "float64"
                else _f32_lit(g.d_out_uniform_const)
            )
            bwd_extra[g.gather_step] = [lit for _ in range(g.width)]
        elif g.dtype == "float32" and g.width > 16:
            off_g = total_smem_bwd_w
            smem_bwd_offs[g_i] = off_g
            total_smem_bwd_w += g.width
            bwd_extra[g.gather_step] = [f"dout_sm[{off_g + k}]" for k in range(g.width)]
        else:
            bwd_extra[g.gather_step] = [f"dout_g{g_i}[{k}]" for k in range(g.width)]

    bwd_block_threads = (
        128 if (total_smem_bwd_w == 0 or 16 * total_smem_bwd_w * 4 <= 24576) else 64
    )
    bwd_sw_per_blk = bwd_block_threads // sub_w

    # Restrict backward rematerialization to live ancestors of edge_grad_step.
    bwd_gather_step_set = {g.gather_step for g in m.bwd_gathers}
    live_bwd: set[int] = set()
    stk = [m.edge_grad_step]
    pool = set(m.fwd_edge_steps) | set(m.bwd_edge_steps)
    while stk:
        cur = stk.pop()
        if cur in live_bwd or cur in bwd_gather_step_set or cur not in pool:
            continue
        live_bwd.add(cur)
        stk.extend(plan.steps[cur].inputs)
    bwd_topo = tuple(sorted(live_bwd))
    bwd_ext_init = frozenset(
        x
        for x in (
            m.edge_vec_step,
            m.dst_type_e_step,
            m.src_type_e_step,
            *bwd_extra.keys(),
        )
        if x is not None
    )
    bwd_live_elems, bwd_elem_uses = _compute_scalar_live_elements(
        plan, sym_shapes, bwd_topo, (m.edge_grad_step,), bwd_ext_init
    )
    bwd_hoist_stmts, bwd_hoist_extra, bwd_inner_topo = _hoist_receiver_invariant_steps(
        bwd_topo, live_elems_map=bwd_live_elems, var_prefix="db"
    )
    bwd_all_extra = dict(bwd_extra)
    bwd_all_extra.update(bwd_hoist_extra)
    bwd_base_inline = (
        _select_inline_steps(
            bwd_inner_topo,
            frozenset({m.edge_grad_step}),
            allow_mul_mul=False,
            allow_add_mul=True,
            inline_static_max_uses=2,
        )
        if total_smem_bwd_w > 96
        else frozenset()
    )
    bwd_inline_steps, bwd_inline_elems = (
        _select_elem_inlines(
            bwd_inner_topo,
            bwd_live_elems,
            bwd_elem_uses,
            bwd_base_inline,
            allow_inline_einsum=True,
            allow_inline_spline_deriv=False,
        )
        if total_smem_bwd_w > 96
        else (frozenset(), {})
    )
    bwd_smem_est = total_smem_bwd_w * bwd_sw_per_blk * 4 + 256
    bwd_max_blks_smem = min(max_blk_sm, smem_per_sm // max(1, bwd_smem_est))
    bwd_target_blks = min(
        bwd_max_blks_smem,
        max(1, regs_per_sm // (bwd_block_threads * 128)),
    )
    bwd_lb_arg = (
        f"{bwd_block_threads}, {bwd_target_blks}"
        if bwd_target_blks >= 2 and total_smem_bwd_w > 0
        else f"{bwd_block_threads}"
    )
    bwd_stmts, bwd_exprs = _emit_scalar_edge_subgraph(
        plan,
        sym_shapes,
        bwd_inner_topo,
        edge_vec_step=m.edge_vec_step,
        dst_type_e_step=m.dst_type_e_step,
        src_type_e_step=m.src_type_e_step,
        extra_inputs=bwd_all_extra,
        uniform_constants=uniform_constants,
        static_offsets=static_offsets,
        var_prefix="db",
        inline_steps=bwd_inline_steps,
        inline_elems=bwd_inline_elems,
        live_elems_override=bwd_live_elems,
    )
    eg_exprs = bwd_exprs[m.edge_grad_step]

    # --- 3. Assemble Forward CSR kernel ---
    fwd_out_params = ",\n    ".join(
        f"{'double' if sc.dtype == 'float64' else 'float'}* __restrict__ d_Out_{sc_i}"
        for sc_i, sc in enumerate(m.fwd_scatters)
    )
    fwd_reg_decls: list[str] = []
    for sc_i, sc in enumerate(m.fwd_scatters):
        if sc_i not in smem_fwd_offs:
            ct = "double" if sc.dtype == "float64" else "float"
            zl = "0.0" if sc.dtype == "float64" else "0.0f"
            fwd_reg_decls.append(
                f"  {ct} acc_{sc_i}[{sc.width}];\n"
                f"  #pragma unroll\n"
                f"  for (int k = 0; k < {sc.width}; ++k) acc_{sc_i}[k] = {zl};"
            )

    fwd_smem_decl = ""
    fwd_smem_init = ""
    if use_per_lane_smem_fwd:
        fwd_smem_decl = f"  __shared__ float smem_acc[{total_smem_fwd_w}][kBlk];\n"
        fwd_smem_init = (
            f"  #pragma unroll\n"
            f"  for (int k = 0; k < {total_smem_fwd_w}; ++k) smem_acc[k][tid] = 0.0f;\n"
        )
    elif total_smem_fwd_w > 0:
        # Transposed bank-conflict-free per-atom SMEM[W][kSwPerBlk]: lane-0 of each
        # subwarp accesses distinct sw_id columns -> zero bank conflicts for any W.
        fwd_smem_decl = f"  __shared__ float smem_acc[{total_smem_fwd_w}][kSwPerBlk];\n"
        fwd_smem_init = (
            f"  #pragma unroll\n"
            f"  for (int k = l_sub; k < {total_smem_fwd_w}; k += kSubW) smem_acc[k][sw_id] = 0.0f;\n"
            f"  __syncwarp(sub_mask);\n"
        )

    fwd_body_stmts = "\n".join(f"      {s}" for s in fwd_stmts)
    if use_per_lane_smem_fwd:
        # Per-lane bank-conflict-free SMEM accumulation with active-edge
        # skip-ahead compaction: each lane advances past Verlet-skin edges
        # (r2 >= rcut_sq) before entering the heavy scalar body, eliminating
        # ~50% SIMT warp-divergence waste with zero extra SMEM or warp shuffles.
        fwd_loop_code = (
            f"  int32_t e = beg + s * kSubW + l_sub;\n"
            f"  while (true) {{\n"
            f"    float dx = 0.0f, dy = 0.0f, dz = 0.0f;\n"
            f"    int64_t tj = 0;\n"
            f"    bool found = false;\n"
            f"    while (e < end) {{\n"
            f"      const int32_t j = __ldg(d_col_idx + e);\n"
            f"      const float4 xj4 = __ldg(d_x4 + j);\n"
            f"      dx = xj4.x - xi4.x;\n"
            f"      dy = xj4.y - xi4.y;\n"
            f"      dz = xj4.z - xi4.z;\n"
            f"      const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));\n"
            f"      e += kSplit * kSubW;\n"
            f"      if (r2 > 1e-12f && r2 < rcut_sq) {{\n"
            f"        tj = static_cast<int64_t>(__float_as_int(xj4.w));\n"
            f"        found = true;\n"
            f"        break;\n"
            f"      }}\n"
            f"    }}\n"
            f"    if (!found) break;\n"
            f"    {{\n"
            f"      (void)ti; (void)tj; (void)static_arena;\n"
            f"{fwd_body_stmts}\n    }}\n  }}"
        )
    elif total_smem_fwd_w > 0:
        # Lockstep sub-warp loop with active-edge skip-ahead compaction: each lane
        # advances past Verlet-skin edges so all 8 lanes evaluate active edges in
        # lockstep, then reduces 8->1 via 3 warp shuffles with zero SMEM atomics.
        fwd_accum_lines: list[str] = []
        if fwd_inc_sinks is None:
            for sc_i, sc in enumerate(m.fwd_scatters):
                p_exprs = fwd_exprs[sc.payload_step]
                if sc_i in smem_fwd_offs:
                    off_s = smem_fwd_offs[sc_i]
                    for k in range(sc.width):
                        fwd_accum_lines.append(
                            f"      {{ float vk = active ? ({p_exprs[k]}) : 0.0f; "
                            f"vk += __shfl_down_sync(sub_mask, vk, 4, kSubW); "
                            f"vk += __shfl_down_sync(sub_mask, vk, 2, kSubW); "
                            f"vk += __shfl_down_sync(sub_mask, vk, 1, kSubW); "
                            f"if (l_sub == 0) smem_acc[{off_s + k}][sw_id] += vk; }}"
                        )
                else:
                    for k in range(sc.width):
                        fwd_accum_lines.append(
                            f"      if (active) acc_{sc_i}[{k}] += ({p_exprs[k]});"
                        )
        fwd_accum_tail = ("\n" + "\n".join(fwd_accum_lines)) if fwd_accum_lines else ""
        fwd_loop_code = (
            f"  int32_t e = beg + s * kSubW + l_sub;\n"
            f"  while (true) {{\n"
            f"    bool active = false;\n"
            f"    float dx = 1.0f, dy = 0.0f, dz = 0.0f;\n"
            f"    int64_t tj = 0;\n"
            f"    while (e < end) {{\n"
            f"      const int32_t j = __ldg(d_col_idx + e);\n"
            f"      const float4 xj4 = __ldg(d_x4 + j);\n"
            f"      const float lx = xj4.x - xi4.x;\n"
            f"      const float ly = xj4.y - xi4.y;\n"
            f"      const float lz = xj4.z - xi4.z;\n"
            f"      const float r2 = fmaf(lx, lx, fmaf(ly, ly, lz * lz));\n"
            f"      e += kSplit * kSubW;\n"
            f"      if (r2 > 1e-12f && r2 < rcut_sq) {{\n"
            f"        active = true;\n"
            f"        dx = lx; dy = ly; dz = lz;\n"
            f"        tj = static_cast<int64_t>(__float_as_int(xj4.w));\n"
            f"        break;\n"
            f"      }}\n"
            f"    }}\n"
            f"    if (__ballot_sync(sub_mask, active) == 0u) break;\n"
            f"    {{\n"
            f"      (void)ti; (void)tj; (void)static_arena;\n"
            f"{fwd_body_stmts}{fwd_accum_tail}\n    }}\n  }}"
        )
    else:
        # Pure register accumulation (W <= 16) with active-edge skip-ahead compaction!
        fwd_loop_code = (
            f"  int32_t e = beg + s * kSubW + l_sub;\n"
            f"  while (true) {{\n"
            f"    float dx = 0.0f, dy = 0.0f, dz = 0.0f;\n"
            f"    int64_t tj = 0;\n"
            f"    bool found = false;\n"
            f"    while (e < end) {{\n"
            f"      const int32_t j = __ldg(d_col_idx + e);\n"
            f"      const float4 xj4 = __ldg(d_x4 + j);\n"
            f"      dx = xj4.x - xi4.x;\n"
            f"      dy = xj4.y - xi4.y;\n"
            f"      dz = xj4.z - xi4.z;\n"
            f"      const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));\n"
            f"      e += kSplit * kSubW;\n"
            f"      if (r2 > 1e-12f && r2 < rcut_sq) {{\n"
            f"        tj = static_cast<int64_t>(__float_as_int(xj4.w));\n"
            f"        found = true;\n"
            f"        break;\n"
            f"      }}\n"
            f"    }}\n"
            f"    if (!found) break;\n"
            f"    {{\n"
            f"      (void)ti; (void)tj; (void)static_arena;\n"
            f"{fwd_body_stmts}\n    }}\n  }}"
        )

    fwd_store_lines: list[str] = []
    if total_smem_fwd_w > 0 and not use_per_lane_smem_fwd:
        fwd_store_lines.append("  __syncwarp(sub_mask);")
    for sc_i, sc in enumerate(m.fwd_scatters):
        ct = "double" if sc.dtype == "float64" else "float"
        if sc_i in smem_fwd_offs:
            off_s = smem_fwd_offs[sc_i]
            if use_per_lane_smem_fwd:
                fwd_store_lines.append(
                    f"  {{\n"
                    f"    float* out_i = d_Out_{sc_i} + static_cast<int64_t>(i) * {sc.width}LL;\n"
                    f"    #pragma unroll\n"
                    f"    for (int k = 0; k < {sc.width}; ++k) {{\n"
                    f"      float vk = smem_acc[{off_s} + k][tid];\n"
                    f"      #pragma unroll\n"
                    f"      for (int off = kSubW / 2; off >= 1; off >>= 1) {{\n"
                    f"        vk += __shfl_down_sync(sub_mask, vk, off, kSubW);\n"
                    f"      }}\n"
                    f"      if (l_sub == 0) {{\n"
                    f"        if constexpr (kSplit == 1) out_i[k] = vk;\n"
                    f"        else atomicAdd(out_i + k, vk);\n"
                    f"      }}\n"
                    f"    }}\n"
                    f"  }}"
                )
            else:
                fwd_store_lines.append(
                    f"  {{\n"
                    f"    float* out_i = d_Out_{sc_i} + static_cast<int64_t>(i) * {sc.width}LL;\n"
                    f"    #pragma unroll\n"
                    f"    for (int k = l_sub; k < {sc.width}; k += kSubW) {{\n"
                    f"      if constexpr (kSplit == 1) out_i[k] = smem_acc[{off_s} + k][sw_id];\n"
                    f"      else atomicAdd(out_i + k, smem_acc[{off_s} + k][sw_id]);\n"
                    f"    }}\n"
                    f"  }}"
                )
        else:
            fwd_store_lines.append(
                f"  {{\n"
                f"    #pragma unroll\n"
                f"    for (int k = 0; k < {sc.width}; ++k) {{\n"
                f"      #pragma unroll\n"
                f"      for (int off = kSubW / 2; off >= 1; off >>= 1) {{\n"
                f"        acc_{sc_i}[k] += __shfl_down_sync(sub_mask, acc_{sc_i}[k], off, kSubW);\n"
                f"      }}\n"
                f"    }}\n"
                f"    if (l_sub == 0) {{\n"
                f"      {ct}* out_i = d_Out_{sc_i} + static_cast<int64_t>(i) * {sc.width}LL;\n"
                f"      #pragma unroll\n"
                f"      for (int k = 0; k < {sc.width}; ++k) {{\n"
                f"        if constexpr (kSplit == 1) out_i[k] = acc_{sc_i}[k];\n"
                f"        else atomicAdd(out_i + k, acc_{sc_i}[k]);\n"
                f"      }}\n"
                f"    }}\n"
                f"  }}"
            )

    fwd_hoist_code = (
        "\n".join(f"  {s}" for s in fwd_hoist_stmts) + "\n" if fwd_hoist_stmts else ""
    )
    fwd_kernel = f"""template <int kSplit>
__global__ void __launch_bounds__({fwd_lb_arg}) {prefix}edge_demat_fwd_csr(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const float4* __restrict__ d_x4,
    const uint8_t* __restrict__ static_arena,
    float rcut_sq,
    {fwd_out_params}) {{
  constexpr int kBlk = {fwd_block_threads};
  constexpr int kSubW = {fwd_sub_w};
  constexpr int kSwPerBlk = {fwd_sw_per_blk};

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int sw_id = tid / kSubW;
  const int l_sub = tid & (kSubW - 1);
  const unsigned sub_mask = ((1u << kSubW) - 1u) << ((lane / kSubW) * kSubW);

  const int32_t gid = static_cast<int32_t>(blockIdx.x) * kSwPerBlk + sw_id;
  const int32_t i = gid / kSplit;
  const int s = gid % kSplit;
  if (i >= n_nodes) return;

{fwd_smem_decl}{fwd_smem_init}{chr(10).join(fwd_reg_decls)}
  const int32_t beg = d_row_ptr[i];
  const int32_t end = d_row_ptr[i + 1];
  const float4 xi4 = __ldg(d_x4 + i);
  const int64_t ti = static_cast<int64_t>(__float_as_int(xi4.w));
  (void)ti; (void)static_arena;
{fwd_hoist_code}
{fwd_loop_code}
{chr(10).join(fwd_store_lines)}
}}"""

    fwd_dynsmem_kernel = ""
    fwd_dynsmem_init_fn = ""
    if use_dyn_per_lane_smem_fwd:
        dyn_accum_lines: list[str] = []
        for sc_i, sc in enumerate(m.fwd_scatters):
            p_exprs = fwd_exprs[sc.payload_step]
            if sc_i in smem_fwd_offs:
                off_s = smem_fwd_offs[sc_i]
                for k in range(sc.width):
                    dyn_accum_lines.append(
                        f"      smem_acc[{(off_s + k)} * kBlk + tid] += ({p_exprs[k]});"
                    )
            else:
                for k in range(sc.width):
                    dyn_accum_lines.append(f"      acc_{sc_i}[{k}] += ({p_exprs[k]});")
        dyn_store_lines: list[str] = []
        for sc_i, sc in enumerate(m.fwd_scatters):
            ct = "double" if sc.dtype == "float64" else "float"
            if sc_i in smem_fwd_offs:
                off_s = smem_fwd_offs[sc_i]
                dyn_store_lines.append(
                    f"  {{\n"
                    f"    float* out_i = d_Out_{sc_i} + static_cast<int64_t>(i) * {sc.width}LL;\n"
                    f"    #pragma unroll\n"
                    f"    for (int k = 0; k < {sc.width}; ++k) {{\n"
                    f"      float vk = smem_acc[({off_s} + k) * kBlk + tid];\n"
                    f"      #pragma unroll\n"
                    f"      for (int off = kSubW / 2; off >= 1; off >>= 1) {{\n"
                    f"        vk += __shfl_down_sync(sub_mask, vk, off, kSubW);\n"
                    f"      }}\n"
                    f"      if (l_sub == 0) {{\n"
                    f"        if constexpr (kSplit == 1) out_i[k] = vk;\n"
                    f"        else atomicAdd(out_i + k, vk);\n"
                    f"      }}\n"
                    f"    }}\n"
                    f"  }}"
                )
            else:
                dyn_store_lines.append(
                    f"  {{\n"
                    f"    #pragma unroll\n"
                    f"    for (int k = 0; k < {sc.width}; ++k) {{\n"
                    f"      #pragma unroll\n"
                    f"      for (int off = kSubW / 2; off >= 1; off >>= 1) {{\n"
                    f"        acc_{sc_i}[k] += __shfl_down_sync(sub_mask, acc_{sc_i}[k], off, kSubW);\n"
                    f"      }}\n"
                    f"    }}\n"
                    f"    if (l_sub == 0) {{\n"
                    f"      {ct}* out_i = d_Out_{sc_i} + static_cast<int64_t>(i) * {sc.width}LL;\n"
                    f"      #pragma unroll\n"
                    f"      for (int k = 0; k < {sc.width}; ++k) {{\n"
                    f"        if constexpr (kSplit == 1) out_i[k] = acc_{sc_i}[k];\n"
                    f"        else atomicAdd(out_i + k, acc_{sc_i}[k]);\n"
                    f"      }}\n"
                    f"    }}\n"
                    f"  }}"
                )
        fwd_dynsmem_kernel = f"""
template <int kSplit>
__global__ void __launch_bounds__(64) {prefix}edge_demat_fwd_csr_dynsmem(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const float4* __restrict__ d_x4,
    const uint8_t* __restrict__ static_arena,
    float rcut_sq,
    {fwd_out_params}) {{
  constexpr int kBlk = 64;
  constexpr int kSubW = 8;
  constexpr int kSwPerBlk = 8;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int sw_id = tid / kSubW;
  const int l_sub = tid & (kSubW - 1);
  const unsigned sub_mask = ((1u << kSubW) - 1u) << ((lane / kSubW) * kSubW);

  const int32_t gid = static_cast<int32_t>(blockIdx.x) * kSwPerBlk + sw_id;
  const int32_t i = gid / kSplit;
  const int s = gid % kSplit;
  if (i >= n_nodes) return;

  extern __shared__ float smem_acc[];
  #pragma unroll
  for (int k = 0; k < {total_smem_fwd_w}; ++k) smem_acc[k * kBlk + tid] = 0.0f;
{chr(10).join(fwd_reg_decls)}
  const int32_t beg = d_row_ptr[i];
  const int32_t end = d_row_ptr[i + 1];
  const float4 xi4 = __ldg(d_x4 + i);
  const int64_t ti = static_cast<int64_t>(__float_as_int(xi4.w));
  (void)ti; (void)static_arena;
{fwd_hoist_code}
  for (int32_t e = beg + s * kSubW + l_sub; e < end; e += kSplit * kSubW) {{
    const int32_t j = __ldg(d_col_idx + e);
    const float4 xj4 = __ldg(d_x4 + j);
    const float dx = xj4.x - xi4.x;
    const float dy = xj4.y - xi4.y;
    const float dz = xj4.z - xi4.z;
    const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    if (r2 > 1e-12f && r2 < rcut_sq) {{
      const int64_t tj = static_cast<int64_t>(__float_as_int(xj4.w));
      (void)ti; (void)tj; (void)static_arena;
{fwd_body_stmts}
{chr(10).join(dyn_accum_lines)}
    }}
  }}
{chr(10).join(dyn_store_lines)}
}}"""
        fwd_dynsmem_init_fn = f"""
static bool {prefix}edge_demat_dynsmem_ok = false;
static inline void {prefix}edge_demat_init_dynsmem() {{
  constexpr int kDynSmem = {dyn_smem_fwd_bytes};
  bool ok =
      (cudaFuncSetAttribute({prefix}edge_demat_fwd_csr_dynsmem<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, kDynSmem) == cudaSuccess) &&
      (cudaFuncSetAttribute({prefix}edge_demat_fwd_csr_dynsmem<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, kDynSmem) == cudaSuccess) &&
      (cudaFuncSetAttribute({prefix}edge_demat_fwd_csr_dynsmem<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, kDynSmem) == cudaSuccess) &&
      (cudaFuncSetAttribute({prefix}edge_demat_fwd_csr_dynsmem<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, kDynSmem) == cudaSuccess);
  if (!ok) cudaGetLastError();
  {prefix}edge_demat_dynsmem_ok = ok;
}}"""

    # --- 4. Assemble Backward CSR kernel ---
    dyn_bwd_gathers = [
        (g_i, g) for g_i, g in enumerate(m.bwd_gathers) if g.d_out_step is not None
    ]
    bwd_in_params = "".join(
        f",\n    const {'double' if g.dtype == 'float64' else 'float'}* __restrict__ d_dOut_{g_i}"
        for g_i, g in dyn_bwd_gathers
    )
    bwd_step_params = "".join(
        f", const {'double' if g.dtype == 'float64' else 'float'}* __restrict__ dout_g{g_i}"
        for g_i, g in dyn_bwd_gathers
        if g_i not in smem_bwd_offs
    )
    if total_smem_bwd_w > 0:
        bwd_step_params += ", const float* __restrict__ dout_sm"

    bwd_step_args = "".join(
        f", dout_g{g_i}" for g_i, g in dyn_bwd_gathers if g_i not in smem_bwd_offs
    )
    if total_smem_bwd_w > 0:
        bwd_step_args += ", dout_sm"

    bwd_load_lines: list[str] = []
    if total_smem_bwd_w > 0:
        bwd_load_lines.append(
            f"  __shared__ float smem_dout[kSwPerBlk][{total_smem_bwd_w}];\n"
            f"  float* dout_sm = smem_dout[sw_id];"
        )
    for g_i, g in dyn_bwd_gathers:
        ct = "double" if g.dtype == "float64" else "float"
        if g_i in smem_bwd_offs:
            off_g = smem_bwd_offs[g_i]
            bwd_load_lines.append(
                f"  {{\n"
                f"    const float* in_i = d_dOut_{g_i} + static_cast<int64_t>(i) * {g.width}LL;\n"
                f"    #pragma unroll\n"
                f"    for (int k = l_sub; k < {g.width}; k += kSubW) dout_sm[{off_g} + k] = __ldg(in_i + k);\n"
                f"  }}"
            )
        else:
            bwd_load_lines.append(
                f"  {ct} dout_g{g_i}[{g.width}];\n"
                f"  {{\n"
                f"    const {ct}* in_i = d_dOut_{g_i} + static_cast<int64_t>(i) * {g.width}LL;\n"
                f"    #pragma unroll\n"
                f"    for (int k = 0; k < {g.width}; ++k) dout_g{g_i}[k] = __ldg(in_i + k);\n"
                f"  }}"
            )
    if total_smem_bwd_w > 0:
        bwd_load_lines.append("  __syncwarp(sub_mask);")

    bwd_void_silencers = " ".join(
        f"(void)dout_g{g_i};" for g_i, _ in dyn_bwd_gathers if g_i not in smem_bwd_offs
    )
    if total_smem_bwd_w > 0:
        bwd_void_silencers += " (void)dout_sm;"

    bwd_hoist_code = (
        "\n".join(f"  {s}" for s in bwd_hoist_stmts) + "\n" if bwd_hoist_stmts else ""
    )
    bwd_body_stmts = "\n".join(f"      {s}" for s in bwd_stmts)
    bwd_kernel = f"""template <int kSplit, bool kVirial, bool kAtomVirial>
__global__ void __launch_bounds__({bwd_lb_arg}) {prefix}edge_demat_bwd_csr(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const float4* __restrict__ d_x4,
    const uint8_t* __restrict__ static_arena,
    float rcut_sq{bwd_in_params},
    float* __restrict__ d_f_f32,
    double* __restrict__ d_virial6,
    double* __restrict__ d_atom_virial6) {{
  constexpr int kSubW = {sub_w};
  constexpr int kSwPerBlk = {bwd_sw_per_blk};

  const int lane = threadIdx.x & 31;
  const int sw_id = threadIdx.x / kSubW;
  const int l_sub = threadIdx.x & (kSubW - 1);
  const unsigned sub_mask = 0xFFu << ((lane / kSubW) * kSubW);

  const int32_t gid = static_cast<int32_t>(blockIdx.x) * kSwPerBlk + sw_id;
  const int32_t i = gid / kSplit;
  const int s = gid % kSplit;

  double cv0 = 0.0, cv1 = 0.0, cv2 = 0.0, cv3 = 0.0, cv4 = 0.0, cv5 = 0.0;
  if (i < n_nodes) {{
  const int32_t beg = d_row_ptr[i];
  const int32_t end = d_row_ptr[i + 1];
  const float4 xi4 = __ldg(d_x4 + i);
  const int64_t ti = static_cast<int64_t>(__float_as_int(xi4.w));

{chr(10).join(bwd_load_lines)}
  (void)ti; (void)static_arena; {bwd_void_silencers}
{bwd_hoist_code}
  float fx_i = 0.0f, fy_i = 0.0f, fz_i = 0.0f;
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f;

  int32_t e = beg + s * kSubW + l_sub;
  while (true) {{
    int32_t j = 0;
    float dx = 0.0f, dy = 0.0f, dz = 0.0f;
    int64_t tj = 0;
    bool found = false;
    while (e < end) {{
      j = __ldg(d_col_idx + e);
      const float4 xj4 = __ldg(d_x4 + j);
      dx = xj4.x - xi4.x;
      dy = xj4.y - xi4.y;
      dz = xj4.z - xi4.z;
      const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
      e += kSplit * kSubW;
      if (r2 > 1e-12f && r2 < rcut_sq) {{
        tj = static_cast<int64_t>(__float_as_int(xj4.w));
        found = true;
        break;
      }}
    }}
    if (!found) break;
    {{
      (void)tj;
{bwd_body_stmts}
      const float gx = {eg_exprs[0]};
      const float gy = {eg_exprs[1]};
      const float gz = {eg_exprs[2]};
      fx_i += gx;
      fy_i += gy;
      fz_i += gz;
      atomicAdd(d_f_f32 + static_cast<size_t>(j) * 4ULL + 0ULL, -gx);
      atomicAdd(d_f_f32 + static_cast<size_t>(j) * 4ULL + 1ULL, -gy);
      atomicAdd(d_f_f32 + static_cast<size_t>(j) * 4ULL + 2ULL, -gz);
      if constexpr (kVirial || kAtomVirial) {{
        const float w0 = -dx * gx;
        const float w1 = -dy * gy;
        const float w2 = -dz * gz;
        const float w3 = -0.5f * fmaf(dx, gy, dy * gx);
        const float w4 = -0.5f * fmaf(dx, gz, dz * gx);
        const float w5 = -0.5f * fmaf(dy, gz, dz * gy);
        v0 += w0; v1 += w1; v2 += w2;
        v3 += w3; v4 += w4; v5 += w5;
        if constexpr (kAtomVirial) {{
          atomicAdd(d_atom_virial6 + static_cast<size_t>(j) * 6ULL + 0ULL, 0.5 * static_cast<double>(w0));
          atomicAdd(d_atom_virial6 + static_cast<size_t>(j) * 6ULL + 1ULL, 0.5 * static_cast<double>(w1));
          atomicAdd(d_atom_virial6 + static_cast<size_t>(j) * 6ULL + 2ULL, 0.5 * static_cast<double>(w2));
          atomicAdd(d_atom_virial6 + static_cast<size_t>(j) * 6ULL + 3ULL, 0.5 * static_cast<double>(w3));
          atomicAdd(d_atom_virial6 + static_cast<size_t>(j) * 6ULL + 4ULL, 0.5 * static_cast<double>(w4));
          atomicAdd(d_atom_virial6 + static_cast<size_t>(j) * 6ULL + 5ULL, 0.5 * static_cast<double>(w5));
        }}
      }}
    }}
  }}

  #pragma unroll
  for (int off = kSubW / 2; off >= 1; off >>= 1) {{
    fx_i += __shfl_down_sync(sub_mask, fx_i, off, kSubW);
    fy_i += __shfl_down_sync(sub_mask, fy_i, off, kSubW);
    fz_i += __shfl_down_sync(sub_mask, fz_i, off, kSubW);
  }}
  if constexpr (kVirial || kAtomVirial) {{
    #pragma unroll
    for (int off = kSubW / 2; off >= 1; off >>= 1) {{
      v0 += __shfl_down_sync(sub_mask, v0, off, kSubW);
      v1 += __shfl_down_sync(sub_mask, v1, off, kSubW);
      v2 += __shfl_down_sync(sub_mask, v2, off, kSubW);
      v3 += __shfl_down_sync(sub_mask, v3, off, kSubW);
      v4 += __shfl_down_sync(sub_mask, v4, off, kSubW);
      v5 += __shfl_down_sync(sub_mask, v5, off, kSubW);
    }}
  }}
  if (l_sub == 0) {{
    atomicAdd(d_f_f32 + static_cast<size_t>(i) * 4ULL + 0ULL, fx_i);
    atomicAdd(d_f_f32 + static_cast<size_t>(i) * 4ULL + 1ULL, fy_i);
    atomicAdd(d_f_f32 + static_cast<size_t>(i) * 4ULL + 2ULL, fz_i);
    if constexpr (kVirial) {{
      cv0 = static_cast<double>(v0); cv1 = static_cast<double>(v1); cv2 = static_cast<double>(v2);
      cv3 = static_cast<double>(v3); cv4 = static_cast<double>(v4); cv5 = static_cast<double>(v5);
    }}
    if constexpr (kAtomVirial) {{
      atomicAdd(d_atom_virial6 + static_cast<size_t>(i) * 6ULL + 0ULL, 0.5 * static_cast<double>(v0));
      atomicAdd(d_atom_virial6 + static_cast<size_t>(i) * 6ULL + 1ULL, 0.5 * static_cast<double>(v1));
      atomicAdd(d_atom_virial6 + static_cast<size_t>(i) * 6ULL + 2ULL, 0.5 * static_cast<double>(v2));
      atomicAdd(d_atom_virial6 + static_cast<size_t>(i) * 6ULL + 3ULL, 0.5 * static_cast<double>(v3));
      atomicAdd(d_atom_virial6 + static_cast<size_t>(i) * 6ULL + 4ULL, 0.5 * static_cast<double>(v4));
      atomicAdd(d_atom_virial6 + static_cast<size_t>(i) * 6ULL + 5ULL, 0.5 * static_cast<double>(v5));
    }}
  }}
  }}
  if constexpr (kVirial) {{
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {{
      cv0 += __shfl_down_sync(0xffffffffu, cv0, off);
      cv1 += __shfl_down_sync(0xffffffffu, cv1, off);
      cv2 += __shfl_down_sync(0xffffffffu, cv2, off);
      cv3 += __shfl_down_sync(0xffffffffu, cv3, off);
      cv4 += __shfl_down_sync(0xffffffffu, cv4, off);
      cv5 += __shfl_down_sync(0xffffffffu, cv5, off);
    }}
    constexpr int kNumWarps = ({bwd_block_threads} + 31) / 32;
    __shared__ double s_vir[kNumWarps][6];
    const int wid = threadIdx.x >> 5;
    if (lane == 0) {{
      s_vir[wid][0] = cv0; s_vir[wid][1] = cv1; s_vir[wid][2] = cv2;
      s_vir[wid][3] = cv3; s_vir[wid][4] = cv4; s_vir[wid][5] = cv5;
    }}
    __syncthreads();
    if (threadIdx.x < 6) {{
      double tot = 0.0;
      #pragma unroll
      for (int w = 0; w < kNumWarps; ++w) tot += s_vir[w][threadIdx.x];
      if (tot != 0.0) atomicAdd(d_virial6 + threadIdx.x, tot);
    }}
  }}
}}"""

    if subwarp_fwd_res is not None:
        sw_fwd_kernel, sw_fwd_launch = subwarp_fwd_res
        code = f"""
namespace {prefix}edge_demat {{

{sw_fwd_kernel}
{bwd_kernel}

}} // namespace {prefix}edge_demat
"""
        fwd_launch = sw_fwd_launch
        load_stmts = ""
    else:
        code = f"""
namespace {prefix}edge_demat {{

{fwd_kernel}
{fwd_dynsmem_kernel}
{fwd_dynsmem_init_fn}
{bwd_kernel}

}} // namespace {prefix}edge_demat
"""

    # --- 5. Assemble host launch snippets ---
    fwd_buf_decls = "\n".join(
        f"    {'double' if sc.dtype == 'float64' else 'float'}* out_buf_{sc_i} = "
        f"reinterpret_cast<{'double' if sc.dtype == 'float64' else 'float'}*>(ctx->dynamic_arena + ctx->dyn_offsets[{fwd_out_dyn_slots[sc_i]}]);"
        for sc_i, sc in enumerate(m.fwd_scatters)
    )
    fwd_memsets = "\n".join(
        f"        cudaMemsetAsync(out_buf_{sc_i}, 0, static_cast<size_t>(n_nodes) * {sc.width}ULL * sizeof({'double' if sc.dtype == 'float64' else 'float'}), stream);"
        for sc_i, sc in enumerate(m.fwd_scatters)
    )
    fwd_out_args = ", ".join(f"out_buf_{sc_i}" for sc_i in range(len(m.fwd_scatters)))

    sp_s, sp_m, sp_l = (8, 4, 2)

    def _fwd_call(split_k: int, *, allow_dynsmem: bool = True) -> str:
        args = f"n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, ctx->csr.rcut_sq, {fwd_out_args}"
        n_sw_expr = f"n_nodes * {split_k}" if split_k > 1 else "n_nodes"
        if use_dyn_per_lane_smem_fwd and allow_dynsmem:
            return (
                f"        if ({prefix}edge_demat::{prefix}edge_demat_dynsmem_ok) {{\n"
                f"          const int blocks_dyn = ({n_sw_expr} + 7) / 8;\n"
                f"          {prefix}edge_demat::{prefix}edge_demat_fwd_csr_dynsmem<{split_k}><<<blocks_dyn, 64, {dyn_smem_fwd_bytes}, stream>>>({args});\n"
                f"        }} else {{\n"
                f"          const int blocks = ({n_sw_expr} + {fwd_sw_per_blk - 1}) / {fwd_sw_per_blk};\n"
                f"          {prefix}edge_demat::{prefix}edge_demat_fwd_csr<{split_k}><<<blocks, {fwd_block_threads}, 0, stream>>>({args});\n"
                f"        }}"
            )
        return (
            f"        const int blocks = ({n_sw_expr} + {fwd_sw_per_blk - 1}) / {fwd_sw_per_blk};\n"
            f"        {prefix}edge_demat::{prefix}edge_demat_fwd_csr<{split_k}><<<blocks, {fwd_block_threads}, 0, stream>>>({args});"
        )

    if subwarp_fwd_res is None:
        fwd_launch = f"""  {{
    const int32_t n_nodes = ctx->csr.n_nodes;
{fwd_buf_decls}
    if (n_nodes > 0) {{
      if (ctx->csr.d_x4 == nullptr || ctx->csr.d_row_ptr == nullptr) return -4;
      if (ctx->csr.n_edges > 0 && ctx->csr.d_col_idx == nullptr) return -4;
      if (ctx->csr.n_edges == 0) {{
{fwd_memsets}
      }} else if (n_nodes <= 384) {{
{fwd_memsets}
{_fwd_call(sp_s, allow_dynsmem=True)}
      }} else if (n_nodes <= 1024) {{
{fwd_memsets}
{_fwd_call(sp_m, allow_dynsmem=True)}
      }} else if (n_nodes <= 4096) {{
{fwd_memsets}
{_fwd_call(sp_l, allow_dynsmem=True)}
      }} else {{
{_fwd_call(1, allow_dynsmem=False)}
      }}
    }}
  }}"""

    bwd_in_decls = "\n".join(
        f"    const {'double' if g.dtype == 'float64' else 'float'}* in_dout_{g_i} = "
        f"reinterpret_cast<const {'double' if g.dtype == 'float64' else 'float'}*>(ctx->dynamic_arena + ctx->dyn_offsets[{bwd_in_dyn_slots[g_i]}]);"
        for g_i, g in dyn_bwd_gathers
    )
    bwd_in_args = "".join(f", in_dout_{g_i}" for g_i, _ in dyn_bwd_gathers)

    def _bwd_dispatch(split_k: int) -> str:
        args = f"n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, ctx->csr.rcut_sq{bwd_in_args}, ctx->csr.d_f_f32, ctx->csr.d_virial6, ctx->csr.d_atom_virial6"
        return (
            f"        if (cav) {{\n"
            f"          if (cv) {prefix}edge_demat::{prefix}edge_demat_bwd_csr<{split_k}, true, true><<<blocks, {bwd_block_threads}, 0, stream>>>({args});\n"
            f"          else {prefix}edge_demat::{prefix}edge_demat_bwd_csr<{split_k}, false, true><<<blocks, {bwd_block_threads}, 0, stream>>>({args});\n"
            f"        }} else if (cv) {{\n"
            f"          {prefix}edge_demat::{prefix}edge_demat_bwd_csr<{split_k}, true, false><<<blocks, {bwd_block_threads}, 0, stream>>>({args});\n"
            f"        }} else {{\n"
            f"          {prefix}edge_demat::{prefix}edge_demat_bwd_csr<{split_k}, false, false><<<blocks, {bwd_block_threads}, 0, stream>>>({args});\n"
            f"        }}"
        )

    bwd_launch = f"""  {{
    const int32_t n_nodes = ctx->csr.n_nodes;
{bwd_in_decls}
    if (n_nodes > 0 && ctx->csr.n_edges > 0) {{
      if (ctx->csr.d_x4 == nullptr || ctx->csr.d_row_ptr == nullptr || ctx->csr.d_col_idx == nullptr || ctx->csr.d_f_f32 == nullptr) return -4;
      const bool cv = (ctx->csr.compute_virial != 0) && (ctx->csr.d_virial6 != nullptr);
      const bool cav = (ctx->csr.compute_atom_virial != 0) && (ctx->csr.d_atom_virial6 != nullptr);
      if (n_nodes <= 384) {{
        const int blocks = (n_nodes * 8 + {bwd_sw_per_blk - 1}) / {bwd_sw_per_blk};
{_bwd_dispatch(8)}
      }} else if (n_nodes <= 1024) {{
        const int blocks = (n_nodes * 4 + {bwd_sw_per_blk - 1}) / {bwd_sw_per_blk};
{_bwd_dispatch(4)}
      }} else if (n_nodes <= 4096) {{
        const int blocks = (n_nodes * 2 + {bwd_sw_per_blk - 1}) / {bwd_sw_per_blk};
{_bwd_dispatch(2)}
      }} else {{
        const int blocks = (n_nodes + {bwd_sw_per_blk - 1}) / {bwd_sw_per_blk};
{_bwd_dispatch(1)}
      }}
    }}
  }}"""

    if subwarp_fwd_res is None:
        load_stmts = (
            f"  {prefix}edge_demat::{prefix}edge_demat_init_dynsmem();"
            if use_dyn_per_lane_smem_fwd
            else ""
        )
    return code, fwd_launch, bwd_launch, load_stmts


__all__ = [
    "EdgeDematBwdGatherSpec",
    "EdgeDematCostDecision",
    "EdgeDematScatterSpec",
    "GeneralEdgeDematMatch",
    "emit_general_edge_demat_kernels",
    "evaluate_edge_demat_cost",
    "match_general_edge_demat_csr",
]
