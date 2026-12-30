"""Pass 3: General E-Axis Dematerialization & Symbolic Rematerialization for CUDA CSR Graphs.

Generalizes zero-HBM inline-edge fusion beyond ``BilinearSplineScatter`` to *arbitrary*
edge-update + scatter TensorIR graphs (continuous-filter GNN layers, analytical
pairwise/many-body potentials like Morse/Yukawa/Buckingham/LJ without splines,
and custom radial/angular feature scatters):

1. **Dematerialization Discovery** (:func:`match_general_edge_demat_csr`):
   Finds dynamic ``(N, E)`` programs whose forward ``E``-axis DAG feeds a single
   ``runtime_indexed_scatter_add(payload_e, dst_idx)`` with ``axes == (0,)``
   (output width ``1 <= W <= 64``) and whose reverse-AD ``edge_grad (E, 3)``
   depends solely on forward ``E``-axis intermediates (symbolically
   rematerialized in registers), ``dOut (N, W)`` (loaded once per atom ``i``)
   or uniform constant adjoint, and immutable static weights/types.
2. **Hardware Cost Model** (:func:`evaluate_edge_demat_cost`):
   Compares HBM traffic eliminated across all dematerialized forward & backward
   ``E``-axis slots against per-edge register/recomputation pressure, approving
   dematerialization only when HBM savings are profitable and register count
   stays bounded.
3. **Zero-HBM Forward + Reverse-AD CSR Kernel Emitter**
   (:func:`emit_general_edge_demat_kernels`):
   Emits fused CSR forward and backward CUDA kernels (supporting ``kSplit``
   warp-splitting for wide GPUs, register warp-shuffle reduction for ``W <= 16``,
   SMEM accumulation for ``16 < W <= 64``, conservative forces, 6-component
   total virial, and 6-component per-atom virial) with **zero ``E``-axis HBM
   slot allocations**.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass
from math import prod

from .cuda_dynamic_bss_inline_edge import (
    _PURE_EDGE_OPS,
    _emit_scalar_edge_subgraph,
    _is_e_step,
    _is_static_step,
    _tail_shape,
)
from .cuda_resident_dynamic_plan import SymDim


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
    payload_step: int
    fwd_scatter_step: int
    out_width: int
    d_out_step: (
        int | None
    )  # Dynamic (N, W) dOut tensor (None when uniform constant/scalar only)
    d_out_uniform_const: float | None  # Scalar constant if dOut is in uniform_constants
    bwd_gather_step: (
        int | None
    )  # runtime_indexed_select(d_out_step, dst_idx) if present
    edge_grad_step: int
    fwd_edge_steps: tuple[int, ...]
    bwd_edge_steps: tuple[int, ...]
    all_absorbed_e_steps: frozenset[int]
    cost: EdgeDematCostDecision


def _is_n_step(sh: tuple[SymDim, ...]) -> bool:
    return bool(sh) and sh[0] == SymDim("N", 1) and all(d.sym is None for d in sh[1:])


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
) -> bool:
    """Verify a per-edge step is supported by the SSA scalar/vector edge emitter."""
    sh = sym_shapes[s]
    if not sh or sh[0] != SymDim("E", 1) or any(d.sym is not None for d in sh[1:]):
        return False
    if prod(int(d.factor) for d in sh[1:]) > max_width:
        return False
    st = plan.steps[s]
    op = st.node.op
    if op not in _PURE_EDGE_OPS:
        return False
    dt = st.node.spec.dtype
    if dt != "float32" and not (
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
        if tuple(st.node.attrs.get("axes", ())) != (0,) or len(st.inputs) != 2:
            return False
        tab_s, idx_s = st.inputs
        if not _is_static_step(sym_shapes[tab_s]):
            return False
        if tab_s not in static_offsets and tab_s not in uniform_constants:
            return False
        if idx_s not in (dst_type_e_step, src_type_e_step):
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
    max_edge_ops: int = 240,
    max_width: int = 64,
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
        if _is_e_step(sh):
            elems_per_edge = int(prod(_tail_shape(sh))) if len(sh) > 1 else 1
            if elems_per_edge > max_hidden_width:
                max_hidden_width = elems_per_edge
            # Each materialized E-axis buffer incurs at least 1 write + 1 read per edge.
            saved_bytes += 2 * elems_per_edge * int(plan.steps[s].node.spec.itemsize)

    fwd_arith = sum(
        1
        for s in fwd_steps - allowed_inputs
        if not plan.steps[s].virtual
        and plan.steps[s].node.op not in ("input", "constant")
    )
    bwd_arith = sum(
        1
        for s in bwd_steps - allowed_inputs
        if not plan.steps[s].virtual
        and plan.steps[s].node.op not in ("input", "constant")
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
            f"({fwd_arith} fwd + {bwd_arith} bwd per-edge ops, W={out_width}, "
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
    max_width: int = 64,
    max_edge_ops: int = 240,
) -> GeneralEdgeDematMatch | None:
    """Match an arbitrary non-BSS ``E->N`` scatter + ``N->E`` reverse-AD region for full E-demat."""
    u_consts = uniform_constants or {}
    s_offs = static_offsets or {}

    # 1. Identify E-axis runtime inputs (must only use edge_vec, dst_idx, optional dst/src types).
    edge_vec_step: int | None = None
    dst_idx_step: int | None = None
    dst_type_e_step: int | None = None
    src_type_e_step: int | None = None
    allowed_e_inputs: set[int] = set()
    for inp_i in plan.inputs:
        if not _is_e_step(sym_shapes[inp_i]):
            continue
        name = plan.steps[inp_i].node.attrs.get("name")
        if name == "edge_vec":
            if (
                sym_shapes[inp_i] != (SymDim("E", 1), SymDim(None, 3))
                or plan.steps[inp_i].node.spec.dtype != "float32"
            ):
                return None
            edge_vec_step = inp_i
            allowed_e_inputs.add(inp_i)
        elif name == "dst_idx":
            if (
                sym_shapes[inp_i] != (SymDim("E", 1),)
                or plan.steps[inp_i].node.spec.dtype != "int64"
            ):
                return None
            dst_idx_step = inp_i
            allowed_e_inputs.add(inp_i)
        elif name == "dst_type_e":
            if (
                sym_shapes[inp_i] != (SymDim("E", 1),)
                or plan.steps[inp_i].node.spec.dtype != "int64"
            ):
                return None
            dst_type_e_step = inp_i
            allowed_e_inputs.add(inp_i)
        elif name == "src_type_e":
            if (
                sym_shapes[inp_i] != (SymDim("E", 1),)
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

    # 2. Verify edge_grad output exists and is the ONLY E-axis program output.
    outputs_map = dict(plan.outputs)
    edge_grad_step = outputs_map.get("edge_grad")
    if edge_grad_step is None or edge_grad_step in excluded_steps:
        return None
    if (
        sym_shapes[edge_grad_step] != (SymDim("E", 1), SymDim(None, 3))
        or plan.steps[edge_grad_step].node.spec.dtype != "float32"
    ):
        return None
    for out_name, out_s in outputs_map.items():
        if out_name != "edge_grad" and _is_e_step(sym_shapes[out_s]):
            return None

    # 3. Locate the unique forward runtime_indexed_scatter_add(payload_e, dst_idx) with axes == (0,).
    scatter_candidates: list[tuple[int, int]] = []
    for i, st in enumerate(plan.steps):
        if i in excluded_steps or st.node.op != "runtime_indexed_scatter_add":
            continue
        if len(st.inputs) != 2 or tuple(st.node.attrs.get("axes", ())) != (0,):
            continue
        pay_s, idx_s = st.inputs
        if idx_s != dst_idx_step:
            continue
        if not _is_n_step(sym_shapes[i]) or not _is_e_step(sym_shapes[pay_s]):
            continue
        if (
            st.node.spec.dtype != "float32"
            or plan.steps[pay_s].node.spec.dtype != "float32"
        ):
            continue
        scatter_candidates.append((i, pay_s))

    if len(scatter_candidates) != 1:
        return None

    fwd_scatter_step, payload_step = scatter_candidates[0]
    if not (fwd_scatter_step < edge_grad_step):
        return None
    out_tail = _tail_shape(sym_shapes[fwd_scatter_step])
    out_width = int(prod(out_tail)) if out_tail else 1
    if out_width < 1 or out_width > max_width:
        return None

    # 4. Collect and validate all forward E-axis ancestors of payload_step.
    fwd_set: set[int] = set()
    stack = [payload_step]
    while stack:
        s = stack.pop()
        if s in fwd_set or s in allowed_e_inputs:
            continue
        if _is_static_step(sym_shapes[s]):
            continue
        if not _is_e_step(sym_shapes[s]) or s in excluded_steps:
            return None
        if not _validate_demat_edge_step(
            plan,
            sym_shapes,
            s,
            max_width=max(32, out_width),
            dst_type_e_step=dst_type_e_step,
            src_type_e_step=src_type_e_step,
            static_offsets=s_offs,
            uniform_constants=u_consts,
        ):
            return None
        fwd_set.add(s)
        for ch in plan.steps[s].inputs:
            stack.append(ch)

    # 5. Collect and validate all backward E-axis ancestors of edge_grad_step.
    #    May cross from N-axis into E-axis at most via runtime_indexed_select(d_out_step, dst_idx)
    #    where d_out_step has shape (N, *out_tail) (or uniform scalar bar_energy when W == 1).
    bwd_set: set[int] = set()
    bwd_gather_step: int | None = None
    d_out_step: int | None = None
    d_out_uniform_const: float | None = None
    stack = [edge_grad_step]
    while stack:
        s = stack.pop()
        if s in bwd_set or s in fwd_set or s in allowed_e_inputs:
            continue
        if _is_static_step(sym_shapes[s]):
            continue
        if not _is_e_step(sym_shapes[s]) or s in excluded_steps:
            return None
        st = plan.steps[s]
        if (
            st.node.op == "runtime_indexed_select"
            and len(st.inputs) == 2
            and tuple(st.node.attrs.get("axes", ())) == (0,)
            and st.inputs[1] == dst_idx_step
            and _is_n_step(sym_shapes[st.inputs[0]])
        ):
            cand_dout = st.inputs[0]
            dout_tail = _tail_shape(sym_shapes[cand_dout])
            dout_w = int(prod(dout_tail)) if dout_tail else 1
            if (
                dout_w != out_width
                or plan.steps[cand_dout].node.spec.dtype != "float32"
            ):
                return None
            if cand_dout in u_consts:
                uval = u_consts[cand_dout]
                cand_uconst = (
                    float(uval[0]) / float(uval[1])
                    if isinstance(uval, tuple) and len(uval) == 2
                    else float(typing.cast(float, uval))
                )
                cand_dout_slot: int | None = None
            else:
                if not (cand_dout < edge_grad_step):
                    return None
                cand_uconst = None
                cand_dout_slot = cand_dout
            if bwd_gather_step is not None and (
                bwd_gather_step != s
                or d_out_step != cand_dout_slot
                or d_out_uniform_const != cand_uconst
            ):
                return None
            bwd_gather_step = s
            d_out_step = cand_dout_slot
            d_out_uniform_const = cand_uconst
            bwd_set.add(s)
            continue
        if not _validate_demat_edge_step(
            plan,
            sym_shapes,
            s,
            max_width=max(32, out_width),
            dst_type_e_step=dst_type_e_step,
            src_type_e_step=src_type_e_step,
            static_offsets=s_offs,
            uniform_constants=u_consts,
        ):
            return None
        bwd_set.add(s)
        for ch in st.inputs:
            stack.append(ch)

    # 6. Verify NO non-absorbed E-axis steps remain in the entire program!
    absorbed_all = fwd_set | bwd_set
    extra_virt_e: set[int] = set()
    for i, st in enumerate(plan.steps):
        if i in allowed_e_inputs or i in absorbed_all or i in excluded_steps:
            continue
        if _is_e_step(sym_shapes[i]):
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
    # (other than fwd_scatter_step reading payload_step, and edge_grad output).
    for i, st in enumerate(plan.steps):
        if i in absorbed_all or i in extra_virt_e or i == fwd_scatter_step:
            continue
        for ch in st.inputs:
            if ch in absorbed_all or ch in extra_virt_e:
                return None

    # Verify static inputs referenced by fwd/bwd are immutable and have supported dtype.
    for s in absorbed_all:
        for ch in plan.steps[s].inputs:
            if _is_static_step(sym_shapes[ch]):
                if ch in mutable_static_steps:
                    return None
                if (
                    ch not in u_consts
                    and ch not in s_offs
                    and plan.steps[ch].node.op != "constant"
                ):
                    return None
                if (
                    ch in s_offs
                    and ch not in u_consts
                    and plan.steps[ch].node.spec.dtype
                    not in (
                        "float32",
                        "int64",
                    )
                ):
                    return None

    cost = evaluate_edge_demat_cost(
        plan,
        sym_shapes,
        fwd_steps=fwd_set,
        bwd_steps=bwd_set,
        allowed_inputs=allowed_e_inputs,
        out_width=out_width,
        max_edge_ops=max_edge_ops,
        max_width=max_width,
    )
    if not cost.profitable:
        return None

    all_absorbed = frozenset((absorbed_all | extra_virt_e) - allowed_e_inputs)
    return GeneralEdgeDematMatch(
        edge_vec_step=edge_vec_step,
        dst_idx_step=dst_idx_step,
        dst_type_e_step=dst_type_e_step,
        src_type_e_step=src_type_e_step,
        payload_step=payload_step,
        fwd_scatter_step=fwd_scatter_step,
        out_width=out_width,
        d_out_step=d_out_step,
        d_out_uniform_const=d_out_uniform_const,
        bwd_gather_step=bwd_gather_step,
        edge_grad_step=edge_grad_step,
        fwd_edge_steps=tuple(sorted(fwd_set)),
        bwd_edge_steps=tuple(sorted(bwd_set)),
        all_absorbed_e_steps=all_absorbed,
        cost=cost,
    )


def emit_general_edge_demat_kernels(
    m: GeneralEdgeDematMatch,
    *,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    prefix: str,
    uniform_constants: typing.Mapping[int, typing.Any],
    static_offsets: typing.Mapping[int, int],
    fwd_out_dyn_slot: int,
    bwd_in_dyn_slot: int | None,
) -> tuple[str, str, str]:
    """Emit zero-HBM forward + symbolic-remat backward CUDA CSR kernels and launch snippets."""
    w = m.out_width
    fwd_stmts, fwd_exprs = _emit_scalar_edge_subgraph(
        plan,
        sym_shapes,
        m.fwd_edge_steps,
        edge_vec_step=m.edge_vec_step,
        dst_type_e_step=m.dst_type_e_step,
        src_type_e_step=m.src_type_e_step,
        extra_inputs={},
        uniform_constants=uniform_constants,
        static_offsets=static_offsets,
        var_prefix="df",
    )
    pay_exprs = fwd_exprs[m.payload_step]

    bwd_extra: dict[int, list[str]] = {}
    if m.bwd_gather_step is not None:
        if m.d_out_uniform_const is not None:
            lit = f"{m.d_out_uniform_const:.9e}f"
            bwd_extra[m.bwd_gather_step] = [lit for _ in range(w)]
        else:
            bwd_extra[m.bwd_gather_step] = [f"dout_w[{k}]" for k in range(w)]
    # Restrict backward rematerialization to live ancestors of edge_grad_step.
    live_bwd: set[int] = set()
    stk = [m.edge_grad_step]
    pool = set(m.fwd_edge_steps) | set(m.bwd_edge_steps)
    while stk:
        cur = stk.pop()
        if cur in live_bwd or cur == m.bwd_gather_step or cur not in pool:
            continue
        live_bwd.add(cur)
        for ch in plan.steps[cur].inputs:
            stk.append(ch)
    bwd_topo = tuple(sorted(live_bwd))
    bwd_stmts, bwd_exprs = _emit_scalar_edge_subgraph(
        plan,
        sym_shapes,
        bwd_topo,
        edge_vec_step=m.edge_vec_step,
        dst_type_e_step=m.dst_type_e_step,
        src_type_e_step=m.src_type_e_step,
        extra_inputs=bwd_extra,
        uniform_constants=uniform_constants,
        static_offsets=static_offsets,
        var_prefix="db",
    )
    eg_exprs = bwd_exprs[m.edge_grad_step]

    sub_w = 8
    block_threads = 128
    sw_per_blk = block_threads // sub_w  # 16 atoms/block
    use_smem_fwd = w > 16

    fwd_assign = "\n".join(f"  out_w[{k}] = {pay_exprs[k]};" for k in range(w))
    fwd_body_stmts = "\n".join(f"  {s}" for s in fwd_stmts)
    bwd_body_stmts = "\n".join(f"  {s}" for s in bwd_stmts)

    if use_smem_fwd:
        smem_stride = w + 1
        fwd_kernel = f"""template <int kSplit>
__global__ void __launch_bounds__({block_threads}) {prefix}edge_demat_fwd_csr(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const float4* __restrict__ d_x4,
    const uint8_t* __restrict__ static_arena,
    float rcut_sq,
    float* __restrict__ d_Out) {{
  constexpr int kW = {w};
  constexpr int kSubW = {sub_w};
  constexpr int kSwPerBlk = {sw_per_blk};
  constexpr int kStride = {smem_stride};

  const int lane = threadIdx.x & 31;
  const int sw_id = threadIdx.x / kSubW;
  const int l_sub = threadIdx.x & (kSubW - 1);
  const unsigned sub_mask = 0xFFu << ((lane / kSubW) * kSubW);

  const int32_t gid = static_cast<int32_t>(blockIdx.x) * kSwPerBlk + sw_id;
  const int32_t i = gid / kSplit;
  const int s = gid % kSplit;
  if (i >= n_nodes) return;

  __shared__ float smem_acc[kSwPerBlk][kStride];
  float* sa = smem_acc[sw_id];
  #pragma unroll
  for (int k = l_sub; k < kW; k += kSubW) sa[k] = 0.0f;
  __syncwarp(sub_mask);

  const int32_t beg = d_row_ptr[i];
  const int32_t end = d_row_ptr[i + 1];
  const float4 xi4 = __ldg(d_x4 + i);
  const int64_t ti = static_cast<int64_t>(__float_as_int(xi4.w));

  for (int32_t e = beg + s * kSubW + l_sub; e < end; e += kSplit * kSubW) {{
    const int32_t j = __ldg(d_col_idx + e);
    const float4 xj4 = __ldg(d_x4 + j);
    const float dx = xj4.x - xi4.x;
    const float dy = xj4.y - xi4.y;
    const float dz = xj4.z - xi4.z;
    const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    if (r2 > 1e-12f && r2 < rcut_sq) {{
      const int64_t tj = static_cast<int64_t>(__float_as_int(xj4.w));
      float out_w[kW];
      {prefix}edge_demat_fwd_step(dx, dy, dz, ti, tj, static_arena, out_w);
      #pragma unroll
      for (int k = 0; k < kW; ++k) {{
        atomicAdd(sa + k, out_w[k]);
      }}
    }}
  }}
  __syncwarp(sub_mask);

  float* out_i = d_Out + static_cast<int64_t>(i) * kW;
  #pragma unroll
  for (int k = l_sub; k < kW; k += kSubW) {{
    if constexpr (kSplit == 1) {{
      out_i[k] = sa[k];
    }} else {{
      atomicAdd(out_i + k, sa[k]);
    }}
  }}
}}"""
    else:
        fwd_kernel = f"""template <int kSplit>
__global__ void __launch_bounds__({block_threads}) {prefix}edge_demat_fwd_csr(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const float4* __restrict__ d_x4,
    const uint8_t* __restrict__ static_arena,
    float rcut_sq,
    float* __restrict__ d_Out) {{
  constexpr int kW = {w};
  constexpr int kSubW = {sub_w};
  constexpr int kSwPerBlk = {sw_per_blk};

  const int lane = threadIdx.x & 31;
  const int sw_id = threadIdx.x / kSubW;
  const int l_sub = threadIdx.x & (kSubW - 1);
  const unsigned sub_mask = 0xFFu << ((lane / kSubW) * kSubW);

  const int32_t gid = static_cast<int32_t>(blockIdx.x) * kSwPerBlk + sw_id;
  const int32_t i = gid / kSplit;
  const int s = gid % kSplit;
  if (i >= n_nodes) return;

  const int32_t beg = d_row_ptr[i];
  const int32_t end = d_row_ptr[i + 1];
  const float4 xi4 = __ldg(d_x4 + i);
  const int64_t ti = static_cast<int64_t>(__float_as_int(xi4.w));

  float acc[kW];
  #pragma unroll
  for (int k = 0; k < kW; ++k) acc[k] = 0.0f;

  for (int32_t e = beg + s * kSubW + l_sub; e < end; e += kSplit * kSubW) {{
    const int32_t j = __ldg(d_col_idx + e);
    const float4 xj4 = __ldg(d_x4 + j);
    const float dx = xj4.x - xi4.x;
    const float dy = xj4.y - xi4.y;
    const float dz = xj4.z - xi4.z;
    const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    if (r2 > 1e-12f && r2 < rcut_sq) {{
      const int64_t tj = static_cast<int64_t>(__float_as_int(xj4.w));
      float out_w[kW];
      {prefix}edge_demat_fwd_step(dx, dy, dz, ti, tj, static_arena, out_w);
      #pragma unroll
      for (int k = 0; k < kW; ++k) acc[k] += out_w[k];
    }}
  }}

  #pragma unroll
  for (int k = 0; k < kW; ++k) {{
    #pragma unroll
    for (int off = kSubW / 2; off >= 1; off >>= 1) {{
      acc[k] += __shfl_down_sync(sub_mask, acc[k], off, kSubW);
    }}
  }}
  if (l_sub == 0) {{
    float* out_i = d_Out + static_cast<int64_t>(i) * kW;
    #pragma unroll
    for (int k = 0; k < kW; ++k) {{
      if constexpr (kSplit == 1) {{
        out_i[k] = acc[k];
      }} else {{
        atomicAdd(out_i + k, acc[k]);
      }}
    }}
  }}
}}"""

    has_dout = m.bwd_gather_step is not None and m.d_out_uniform_const is None
    dout_load_code = (
        """  float dout_w[kW];
  const float* in_i = d_dOut + static_cast<int64_t>(i) * kW;
  #pragma unroll
  for (int k = 0; k < kW; ++k) dout_w[k] = __ldg(in_i + k);"""
        if has_dout
        else "  (void)d_dOut;\n  const float* dout_w = nullptr;"
    )

    bwd_kernel = f"""template <int kSplit, bool kVirial, bool kAtomVirial>
__global__ void __launch_bounds__({block_threads}) {prefix}edge_demat_bwd_csr(
    int32_t n_nodes,
    const int32_t* __restrict__ d_row_ptr,
    const int32_t* __restrict__ d_col_idx,
    const float4* __restrict__ d_x4,
    const uint8_t* __restrict__ static_arena,
    float rcut_sq,
    const float* __restrict__ d_dOut,
    float* __restrict__ d_f_f32,
    double* __restrict__ d_virial6,
    double* __restrict__ d_atom_virial6) {{
  constexpr int kW = {w};
  constexpr int kSubW = {sub_w};
  constexpr int kSwPerBlk = {sw_per_blk};

  const int lane = threadIdx.x & 31;
  const int sw_id = threadIdx.x / kSubW;
  const int l_sub = threadIdx.x & (kSubW - 1);
  const unsigned sub_mask = 0xFFu << ((lane / kSubW) * kSubW);

  const int32_t gid = static_cast<int32_t>(blockIdx.x) * kSwPerBlk + sw_id;
  const int32_t i = gid / kSplit;
  const int s = gid % kSplit;
  if (i >= n_nodes) return;

  const int32_t beg = d_row_ptr[i];
  const int32_t end = d_row_ptr[i + 1];
  const float4 xi4 = __ldg(d_x4 + i);
  const int64_t ti = static_cast<int64_t>(__float_as_int(xi4.w));

{dout_load_code}

  float fx_i = 0.0f, fy_i = 0.0f, fz_i = 0.0f;
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f;

  for (int32_t e = beg + s * kSubW + l_sub; e < end; e += kSplit * kSubW) {{
    const int32_t j = __ldg(d_col_idx + e);
    const float4 xj4 = __ldg(d_x4 + j);
    const float dx = xj4.x - xi4.x;
    const float dy = xj4.y - xi4.y;
    const float dz = xj4.z - xi4.z;
    const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    if (r2 > 1e-12f && r2 < rcut_sq) {{
      const int64_t tj = static_cast<int64_t>(__float_as_int(xj4.w));
      float gx = 0.0f, gy = 0.0f, gz = 0.0f;
      {prefix}edge_demat_bwd_step(dx, dy, dz, ti, tj, static_arena, dout_w, gx, gy, gz);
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
      atomicAdd(d_virial6 + 0, static_cast<double>(v0));
      atomicAdd(d_virial6 + 1, static_cast<double>(v1));
      atomicAdd(d_virial6 + 2, static_cast<double>(v2));
      atomicAdd(d_virial6 + 3, static_cast<double>(v3));
      atomicAdd(d_virial6 + 4, static_cast<double>(v4));
      atomicAdd(d_virial6 + 5, static_cast<double>(v5));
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
}}"""

    code = f"""
namespace {prefix}edge_demat {{

__device__ __forceinline__ void {prefix}edge_demat_fwd_step(
    float dx, float dy, float dz, int64_t ti, int64_t tj,
    const uint8_t* __restrict__ static_arena,
    float* __restrict__ out_w) {{
  (void)ti; (void)tj; (void)static_arena;
{fwd_body_stmts}
{fwd_assign}
}}

__device__ __forceinline__ void {prefix}edge_demat_bwd_step(
    float dx, float dy, float dz, int64_t ti, int64_t tj,
    const uint8_t* __restrict__ static_arena,
    const float* __restrict__ dout_w,
    float& out_gx, float& out_gy, float& out_gz) {{
  (void)ti; (void)tj; (void)static_arena; (void)dout_w;
{bwd_body_stmts}
  out_gx = {eg_exprs[0]};
  out_gy = {eg_exprs[1]};
  out_gz = {eg_exprs[2]};
}}

{fwd_kernel}
{bwd_kernel}

}} // namespace {prefix}edge_demat
"""

    fwd_launch = f"""  {{
    const int32_t n_nodes = ctx->csr.n_nodes;
    float* out_buf = reinterpret_cast<float*>(ctx->dynamic_arena + ctx->dyn_offsets[{fwd_out_dyn_slot}]);
    if (n_nodes > 0) {{
      if (ctx->csr.d_x4 == nullptr || ctx->csr.d_row_ptr == nullptr) return -4;
      if (ctx->csr.n_edges > 0 && ctx->csr.d_col_idx == nullptr) return -4;
      if (ctx->csr.n_edges == 0) {{
        cudaMemsetAsync(out_buf, 0, static_cast<size_t>(n_nodes) * {w}ULL * sizeof(float), stream);
      }} else if (n_nodes <= 384) {{
        cudaMemsetAsync(out_buf, 0, static_cast<size_t>(n_nodes) * {w}ULL * sizeof(float), stream);
        const int blocks = (n_nodes * 8 + {sw_per_blk - 1}) / {sw_per_blk};
        {prefix}edge_demat::{prefix}edge_demat_fwd_csr<8><<<blocks, {block_threads}, 0, stream>>>(
            n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, ctx->csr.rcut_sq, out_buf);
      }} else if (n_nodes <= 1024) {{
        cudaMemsetAsync(out_buf, 0, static_cast<size_t>(n_nodes) * {w}ULL * sizeof(float), stream);
        const int blocks = (n_nodes * 4 + {sw_per_blk - 1}) / {sw_per_blk};
        {prefix}edge_demat::{prefix}edge_demat_fwd_csr<4><<<blocks, {block_threads}, 0, stream>>>(
            n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, ctx->csr.rcut_sq, out_buf);
      }} else if (n_nodes <= 4096) {{
        cudaMemsetAsync(out_buf, 0, static_cast<size_t>(n_nodes) * {w}ULL * sizeof(float), stream);
        const int blocks = (n_nodes * 2 + {sw_per_blk - 1}) / {sw_per_blk};
        {prefix}edge_demat::{prefix}edge_demat_fwd_csr<2><<<blocks, {block_threads}, 0, stream>>>(
            n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, ctx->csr.rcut_sq, out_buf);
      }} else {{
        const int blocks = (n_nodes + {sw_per_blk - 1}) / {sw_per_blk};
        {prefix}edge_demat::{prefix}edge_demat_fwd_csr<1><<<blocks, {block_threads}, 0, stream>>>(
            n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, ctx->csr.rcut_sq, out_buf);
      }}
    }}
  }}"""

    in_dout_decl = (
        f"const float* in_dout = reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{bwd_in_dyn_slot}]);"
        if bwd_in_dyn_slot is not None
        else "const float* in_dout = nullptr;"
    )

    def _bwd_dispatch(split_k: int) -> str:
        args = "n_nodes, ctx->csr.d_row_ptr, ctx->csr.d_col_idx, ctx->csr.d_x4, ctx->static_arena, ctx->csr.rcut_sq, in_dout, ctx->csr.d_f_f32, ctx->csr.d_virial6, ctx->csr.d_atom_virial6"
        return (
            f"        if (cav) {{\n"
            f"          if (cv) {prefix}edge_demat::{prefix}edge_demat_bwd_csr<{split_k}, true, true><<<blocks, {block_threads}, 0, stream>>>({args});\n"
            f"          else {prefix}edge_demat::{prefix}edge_demat_bwd_csr<{split_k}, false, true><<<blocks, {block_threads}, 0, stream>>>({args});\n"
            f"        }} else if (cv) {{\n"
            f"          {prefix}edge_demat::{prefix}edge_demat_bwd_csr<{split_k}, true, false><<<blocks, {block_threads}, 0, stream>>>({args});\n"
            f"        }} else {{\n"
            f"          {prefix}edge_demat::{prefix}edge_demat_bwd_csr<{split_k}, false, false><<<blocks, {block_threads}, 0, stream>>>({args});\n"
            f"        }}"
        )

    bwd_launch = f"""  {{
    const int32_t n_nodes = ctx->csr.n_nodes;
    {in_dout_decl}
    if (n_nodes > 0 && ctx->csr.n_edges > 0) {{
      if (ctx->csr.d_x4 == nullptr || ctx->csr.d_row_ptr == nullptr || ctx->csr.d_col_idx == nullptr || ctx->csr.d_f_f32 == nullptr) return -4;
      const bool cv = (ctx->csr.compute_virial != 0) && (ctx->csr.d_virial6 != nullptr);
      const bool cav = (ctx->csr.compute_atom_virial != 0) && (ctx->csr.d_atom_virial6 != nullptr);
      if (n_nodes <= 384) {{
        const int blocks = (n_nodes * 8 + {sw_per_blk - 1}) / {sw_per_blk};
{_bwd_dispatch(8)}
      }} else if (n_nodes <= 1024) {{
        const int blocks = (n_nodes * 4 + {sw_per_blk - 1}) / {sw_per_blk};
{_bwd_dispatch(4)}
      }} else if (n_nodes <= 4096) {{
        const int blocks = (n_nodes * 2 + {sw_per_blk - 1}) / {sw_per_blk};
{_bwd_dispatch(2)}
      }} else {{
        const int blocks = (n_nodes + {sw_per_blk - 1}) / {sw_per_blk};
{_bwd_dispatch(1)}
      }}
    }}
  }}"""

    return code, fwd_launch, bwd_launch


__all__ = [
    "EdgeDematCostDecision",
    "GeneralEdgeDematMatch",
    "emit_general_edge_demat_kernels",
    "evaluate_edge_demat_cost",
    "match_general_edge_demat_csr",
]
