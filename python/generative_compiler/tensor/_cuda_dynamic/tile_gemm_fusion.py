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

from ..cuda_resident_dynamic_expr import _emit_step_compute_stmt
from ..cuda_resident_dynamic_plan import _cuda_lit
from ..dynamic_symbolic import SymDim, _sym_product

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
        max_phi_steps: int = 24,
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
            max_phi_steps=max_phi_steps,
        )

    def select_tile_m(
        self, k1: int, h: int, d2: int, *, elem_bytes: int = 2
    ) -> tuple[int, int] | None:
        """Select ``(bm_small, bm_large)`` that fit this target's SMEM and register budgets.

        Returns ``None`` if ``(k1, h, d2)`` cannot sustain the target residency
        and warp-occupancy budgets without spilling.
        """
        if not self.supported or k1 < 1 or h < 16 or d2 < 4:
            return None
        k1_pad = ((k1 + 15) // 16) * 16
        h_pad = ((h + 15) // 16) * 16
        d2_pad = ((d2 + 15) // 16) * 16

        # Register estimate per thread: max(acc1, acc2) FP32 fragment accumulators
        # (4 regs per 8 output columns) + 24 regs for ldmatrix fragments, addresses,
        # and pointwise Phi temporaries, rounded up to 8-register granularity.
        acc_regs = (max(h_pad, d2_pad) // 8) * 4
        est_regs = ((acc_regs + 24 + 7) // 8) * 8
        if est_regs > self.max_regs_per_thread:
            return None

        act_stride = max(k1_pad, h_pad) + 8
        w1_stride = h_pad + 8
        w2_stride = d2_pad + 8
        sm_w_elems = max(k1_pad * w1_stride, h_pad * w2_stride)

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

    @property
    def hbm_output_steps(self) -> tuple[int, ...]:
        """All non-virtual step indices materialized to HBM by this fused kernel."""
        outs = [self.gemm2.gemm_step]
        if self.save_z:
            outs.append(self.gemm1.gemm_step)
        if self.save_h:
            outs.append(self.h_save_step)
        return tuple(outs)


def _parse_unbatched_2d_gemm(
    plan: typing.Any,
    g_step: int,
    sym_shapes: list[tuple[SymDim, ...]],
    is_dynamic_step: list[bool],
) -> tuple[str, TileGemmOp] | None:
    """Parse an unbatched dynamic-M, static-(K, N) float32 GEMM directly from einsum labels."""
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
    if not (len(dyn_lbls) == 2 and len(wt_lbls) == 2 and len(out_lbls) == 2):
        return None
    m_lbl, k_lbl = dyn_lbls
    if out_lbls[0] != m_lbl or k_lbl in out_lbls:
        return None
    n_lbl = out_lbls[1]
    if wt_lbls == (k_lbl, n_lbl):
        tb = False
    elif wt_lbls == (n_lbl, k_lbl):
        tb = True
    else:
        return None
    sh_a = sym_shapes[a_step]
    sh_b = sym_shapes[b_step]
    sh_o = sym_shapes[g_step]
    if not (
        len(sh_a) == 2
        and len(sh_b) == 2
        and len(sh_o) == 2
        and not sh_a[0].is_static
        and sh_a[0].sym is not None
        and sh_a[0].factor == 1
        and sh_o[0] == sh_a[0]
        and sh_a[1].is_static
        and sh_o[1].is_static
        and sh_b[0].is_static
        and sh_b[1].is_static
    ):
        return None
    sym_nm = sh_a[0].sym
    k_dim = int(sh_a[1].factor)
    n_dim = int(sh_o[1].factor)
    exp_b = (n_dim, k_dim) if tb else (k_dim, n_dim)
    if (int(sh_b[0].factor), int(sh_b[1].factor)) != exp_b:
        return None
    coeff = tuple(int(x) for x in st.node.attrs.get("coefficient", (1, 1)))
    return sym_nm, TileGemmOp(
        gemm_step=g_step,
        in_step=a_step,
        weight_step=b_step,
        k_dim=k_dim,
        n_dim=n_dim,
        weight_transposed=tb,
        coeff=(coeff[0], coeff[1]),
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
) -> list[TileCrossGemmRegion]:
    """Match non-overlapping 2-GEMM + arbitrary scalar pointwise Tile-IR regions.

    General and model-agnostic: matches forward MLPs (optionally saving ``Z``
    and/or ``H`` for backward/weight-gradient GEMMs), backward MLPs
    (``dY @ W2^T -> * act'(Z) -> @ W1^T``), and linear / residual 2-GEMM chains
    on any dynamic leading axis (``E`` or ``N``), bounded by hardware limits
    derived from ``target`` (:class:`CudaTargetInfo`).
    """
    hw_budget = budget if budget is not None else TileGemmBudget.from_target(target)
    if not hw_budget.supported:
        return []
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

    parsed_gemms: dict[int, tuple[str, TileGemmOp]] = {}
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

    used_steps: set[int] = set()
    hbm_kept_used: set[int] = set()
    regions: list[TileCrossGemmRegion] = []

    for g2 in sorted(parsed_gemms):
        if g2 in used_steps:
            continue
        sym2, op2 = parsed_gemms[g2]
        h_dim = op2.k_dim
        d_out = op2.n_dim
        if hw_budget.select_tile_m(16, h_dim, d_out) is None:
            continue
        if op2.weight_step not in static_offsets:
            continue

        # Walk backward from op2.in_step through pure lane-private pointwise ops
        # to locate the producer GEMM G1 on the same (sym2, h_dim).
        h_root = op2.in_step
        h_mat, h_chain = _unwrap_nonvirt_chain(h_root)
        h_chain_set = set(h_chain)
        stk = [h_root]
        visited: set[int] = set()
        phi_steps: set[int] = set()
        found_g1s: set[int] = set()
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
                    in (SymDim(sym2, h_dim), SymDim(sym2, 1))
                ):
                    ext_ins.add(cur)
                    continue
                ok_walk = False
                break
            if cur in parsed_gemms and cur != g2:
                g1_sym, g1_op = parsed_gemms[cur]
                if g1_sym == sym2 and g1_op.n_dim == h_dim:
                    found_g1s.add(cur)
                    continue
                # Otherwise treat as an external dynamic input tensor (width H or 1).
                if plan.steps[cur].node.spec.dtype == "float32" and _sym_product(
                    sym_shapes[cur]
                ) in (SymDim(sym2, h_dim), SymDim(sym2, 1)):
                    ext_ins.add(cur)
                    continue
                ok_walk = False
                break
            st_c = plan.steps[cur]
            op_c = st_c.node.op
            if cur in uniform_constants:
                continue
            if not is_dynamic_step[cur]:
                # Static scalar or 1D broadcast/bias vector of width H.
                if cur in static_offsets and int(
                    _sym_product(sym_shapes[cur]).factor
                ) in (1, h_dim):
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
            # Dynamic node: must be either an eligible lane-private pointwise op
            # or an external pre-computed input of matching (sym2, H) or (sym2, 1).
            sh_c = sym_shapes[cur]
            prod_c = _sym_product(sh_c)
            if prod_c not in (SymDim(sym2, h_dim), SymDim(sym2, 1)):
                ok_walk = False
                break
            if sh_c[0].sym != sym2:
                ok_walk = False
                break
            if op_c in _TILE_PHI_OPS and not st_c.node.spec.symmetries:
                # Allow h_root / h_mat to be an output_step_set via save_h below;
                # any earlier output_step_set intermediate cannot be absorbed.
                if cur in output_step_set and cur not in h_chain_set:
                    ext_ins.add(cur)
                    continue
                phi_steps.add(cur)
                for ch in st_c.inputs:
                    stk.append(ch)
            else:
                # External runtime tensor (e.g. input, gather, reduce, earlier op).
                if st_c.virtual:
                    ok_walk = False
                    break
                ext_ins.add(cur)

        if not ok_walk or not found_g1s:
            continue
        # If multiple earlier GEMMs feed Phi (e.g. backward dH GEMM plus an
        # unfused forward Z_saved GEMM), pick the latest GEMM as G1 and treat
        # any earlier GEMM as an external tensor input.
        g1 = max(found_g1s)
        for earlier_g in found_g1s:
            if earlier_g != g1:
                ext_ins.add(earlier_g)
        _, op1 = parsed_gemms[g1]
        k_in = op1.k_dim
        tile_m_pair = hw_budget.select_tile_m(k_in, h_dim, d_out)
        if tile_m_pair is None or op1.weight_step not in static_offsets:
            continue
        bm_small, bm_large = tile_m_pair
        x_unw, _ = _unwrap_nonvirt_chain(op1.in_step)
        if x_unw is None or plan.steps[x_unw].node.spec.dtype != "float32":
            continue
        if x_unw in excluded_steps:
            continue

        # Check whether the final Phi output (h_mat / virtual reshape wrapper
        # h_chain) has external consumers strictly after g2 (e.g. dW2 = H^T @ dY
        # in training or residual skip connections). If so, keep it inside Phi
        # and materialize val_h to HBM via save_h=True instead of aborting!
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
        if h_ext_cons:
            h_ext_nonvirt = _nonvirt_consumers(h_ext_cons, phi_steps | {g2})
            if (
                h_mat is None
                or h_mat in excluded_steps
                or any(c != -1 and c < g2 for c in h_ext_nonvirt)
            ):
                continue
            save_h = True
            h_save_step = h_mat

        # Refine phi_steps: any step outside h_chain (or h_chain when save_h is
        # False) with a consumer outside (phi_steps | {g2}) cannot be absorbed ->
        # demote it and its ancestors to ext_ins (aborting if it depends on g1!).
        protected_h_outputs = h_chain_set if save_h else frozenset()
        demoted: set[int] = set()
        changed_d = True
        while changed_d:
            changed_d = False
            for u in list(phi_steps):
                if u in demoted or u in protected_h_outputs:
                    continue
                if u in output_step_set or any(
                    c not in phi_steps and c != g2 for c in consumers[u]
                ):
                    demoted.add(u)
                    changed_d = True
        # Check if any demoted step transitively depends on g1 -> if so, abort this chain
        # (an intermediate of Phi escapes to an external consumer!).
        dep_on_g1: dict[int, bool] = {g1: True}
        for u in sorted(phi_steps):
            dep_on_g1[u] = any(dep_on_g1.get(ch, False) for ch in plan.steps[u].inputs)
        if any(dep_on_g1.get(u, False) for u in demoted):
            continue
        # Remove demoted steps (and any non-g1-dependent steps only feeding demoted)
        # from phi_steps and record non-virtual demoted boundary steps in ext_ins.
        if demoted:
            phi_steps -= demoted
            # Re-walk backward from h_root stopping at {g1} | demoted | ext_ins!
            new_phi: set[int] = set()
            new_ext: set[int] = set()
            stk2 = [h_root]
            vis2: set[int] = set()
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

        # Every external input to phi must be produced before g2 (and if dynamic,
        # not in excluded_steps, with <= 4 distinct dynamic ext inputs).
        dyn_ext_ins = [e for e in sorted(ext_ins) if is_dynamic_step[e]]
        if len(dyn_ext_ins) > 4:
            continue
        if any(
            e >= g2
            or e in excluded_steps
            or (e in used_steps and e not in hbm_kept_used)
            or plan.steps[e].virtual
            or plan.steps[e].node.spec.dtype != "float32"
            for e in dyn_ext_ins
        ):
            continue
        if len(phi_steps) > hw_budget.max_phi_steps:
            continue
        # Ensure g1's own external consumers (resolved through virtual ops) all
        # execute strictly AFTER g2 so anchoring the fused kernel at g2 preserves
        # topological order!
        g1_ext_cons = _nonvirt_consumers(consumers[g1], phi_steps | {g2})
        if any(c != -1 and c < g2 for c in g1_ext_cons):
            continue
        save_z = bool(g1_ext_cons)
        # Keep externally-referenced virtual reshape wrappers of h_save_step out
        # of absorbed_steps so downstream consumers still alias h_save_step cleanly.
        absorbed = frozenset(({g1, g2} | phi_steps) - h_virt_keep)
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
        if save_z and h_dim < 32 and not phi_steps:
            continue

        # Also check that g1's input X is not produced inside (g1, g2) (always < g1).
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
                width=h_dim,
            ),
            gemm2=op2,
            save_z=save_z,
            save_h=save_h,
            h_save_step=h_save_step,
            bm_small=bm_small,
            bm_large=bm_large,
            absorbed_steps=absorbed,
            first_step=g1,
            anchor_step=g2,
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
    h = g1.n_dim
    d2 = g2.n_dim

    k1_pad = ((k1 + 15) // 16) * 16
    h_pad = ((h + 15) // 16) * 16
    d2_pad = ((d2 + 15) // 16) * 16
    act_stride = max(k1_pad, h_pad) + 8
    w1_stride = h_pad + 8
    w2_stride = d2_pad + 8
    sm_w_elems = max(k1_pad * w1_stride, h_pad * w2_stride)
    h_tiles8 = h_pad // 8
    h_pairs16 = h_pad // 16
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

    ext_dyn_slots: set[int] = {x_sl, y_sl}
    read_keys: set[typing.Any] = {x_sl}
    write_keys: set[typing.Any] = {y_sl}
    if reg.save_z:
        ext_dyn_slots.add(z_sl)
        write_keys.add(z_sl)
    if reg.save_h:
        ext_dyn_slots.add(h_sl)
        write_keys.add(h_sl)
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
        g1.weight_step, k1, h, k1_pad, h_pad, w1_stride, g1.weight_transposed
    )
    w2_load_code = _emit_w_load(
        g2.weight_step, h, d2, h_pad, d2_pad, w2_stride, g2.weight_transposed
    )

    # Cooperative input X loader: loads [valid_m, K_in] -> sm_act[BM, ACT_STRIDE].
    x_is_lp = x_step in fp16_dyn_steps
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

    # Compile arbitrary pointwise DAG Phi(node_i, col_c, val_z) -> float.
    phi_lines: list[str] = []
    lvars_phi: dict[int, str] = {z_step: "val_z"}
    phi_tmp = [0]
    for s_p in pw.steps:
        if plan.steps[s_p].virtual:
            continue
        w_sp = int(_sym_product(sym_shapes[s_p]).factor)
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
        lvars_phi[s_p] = v_nm

    # Resolve final Phi output expression (handle virtual reshape/stop_gradient on pw.out_step).
    cur_out = pw.out_step
    while cur_out not in lvars_phi and plan.steps[cur_out].virtual:
        cur_out = plan.steps[cur_out].inputs[0]
    phi_ret_expr = lvars_phi.get(cur_out, "val_z")

    z_scale_expr = (
        "raw_z" if g1.coeff == (1, 1) else f"({_cuda_lit('float32', g1.coeff)} * raw_z)"
    )
    y_scale_expr = (
        "raw_y" if g2.coeff == (1, 1) else f"({_cuda_lit('float32', g2.coeff)} * raw_y)"
    )

    if reg.save_z:
        if z_step in fp16_dyn_steps:
            z_store_stmt = (
                f"reinterpret_cast<{el_ty}*>(dyn_arena + dyn_off_{z_sl})"
                f"[static_cast<size_t>(node_i) * {h}ULL + col_c] = {f_to_el}(val_z);"
            )
        else:
            z_store_stmt = (
                f"reinterpret_cast<float*>(dyn_arena + dyn_off_{z_sl})"
                f"[static_cast<size_t>(node_i) * {h}ULL + col_c] = val_z;"
            )
    else:
        z_store_stmt = ""

    if reg.save_h:
        if reg.h_save_step in fp16_dyn_steps:
            h_store_stmt = (
                f"reinterpret_cast<{el_ty}*>(dyn_arena + dyn_off_{h_sl})"
                f"[static_cast<size_t>(node_i) * {h}ULL + col_c] = {f_to_el}(val_h);"
            )
        else:
            h_store_stmt = (
                f"reinterpret_cast<float*>(dyn_arena + dyn_off_{h_sl})"
                f"[static_cast<size_t>(node_i) * {h}ULL + col_c] = val_h;"
            )
    else:
        h_store_stmt = ""

    if y_step in fp16_dyn_steps:
        y_store_stmt = (
            f"reinterpret_cast<{el_ty}*>(dyn_arena + dyn_off_{y_sl})"
            f"[static_cast<size_t>(node_i) * {d2}ULL + col_c] = {f_to_el}(val_y);"
        )
    else:
        y_store_stmt = (
            f"reinterpret_cast<float*>(dyn_arena + dyn_off_{y_sl})"
            f"[static_cast<size_t>(node_i) * {d2}ULL + col_c] = val_y;"
        )

    kname = f"{prefix}tile_gemm2_r{reg.region_id}"
    reg_sid = sym_ids[reg.sym_name]

    ksrc = f"""
template <int BM>
__global__ void __launch_bounds__((BM / 16) * 32) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena{wt16_param},
    uint8_t* __restrict__ dyn_arena{slot_params}) {{
  constexpr int THREADS = (BM / 16) * 32;
  __shared__ {el_ty} sm_act[BM * {act_stride}];
  __shared__ {el_ty} sm_w[{sm_w_elems}];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm0 = warp * 16;
  const int64_t blk_m0 = static_cast<int64_t>(blockIdx.x) * BM;
  const int valid_m = static_cast<int>(min(static_cast<int64_t>(BM), n_nodes - blk_m0));
  if (valid_m <= 0) return;

  // Stage 1: Load X tile [BM, K1] and W1 [K1, H] into shared memory.
{x_load_code}
{w1_load_code}
  __syncthreads();

  const int a_r = wm0 + (lane & 15);
  const int a_c_off = (lane >> 4) << 3;
  const int b_m_idx = lane >> 3;
  const int b_k_off = ((b_m_idx & 1) << 3) + (lane & 7);
  const int b_n_off = (b_m_idx >> 1) << 3;

  // GEMM 1: Z = X @ op(W1) [16 x H_pad per warp in FP32 registers]
  float acc1[{h_tiles8}][4];
#pragma unroll
  for (int nt = 0; nt < {h_tiles8}; ++nt) {{
    acc1[nt][0] = 0.0f; acc1[nt][1] = 0.0f; acc1[nt][2] = 0.0f; acc1[nt][3] = 0.0f;
  }}
#pragma unroll
  for (int kk = 0; kk < {k1_pad}; kk += 16) {{
    uint32_t a0, a1, a2, a3;
    {prefix}tile_ldmatrix_x4(a0, a1, a2, a3, &sm_act[a_r * {act_stride} + kk + a_c_off]);
#pragma unroll
    for (int np = 0; np < {h_pairs16}; ++np) {{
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

  // Stage 2: Load W2 [H, D2] into sm_w while applying Phi(Z) -> sm_act in registers!
{w2_load_code}
  auto apply_phi_store = [&](int r_loc, int c_loc, float raw_z) {{
    if (c_loc < {h} && r_loc < valid_m) {{
      const int64_t node_i = blk_m0 + r_loc;
      const unsigned int col_c = static_cast<unsigned int>(c_loc);
      const float val_z = {z_scale_expr};
      {z_store_stmt}
{chr(10).join(phi_lines)}
      const float val_h = {phi_ret_expr};
      {h_store_stmt}
      sm_act[r_loc * {act_stride} + c_loc] = {f_to_el}(val_h);
    }} else if (c_loc < {h_pad}) {{
      sm_act[r_loc * {act_stride} + c_loc] = {f_to_el}(0.0f);
    }}
  }};
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row0 = wm0 + g;
  const int row1 = wm0 + g + 8;
#pragma unroll
  for (int nt = 0; nt < {h_tiles8}; ++nt) {{
    const int col0 = nt * 8 + t * 2;
    apply_phi_store(row0, col0, acc1[nt][0]);
    apply_phi_store(row0, col0 + 1, acc1[nt][1]);
    apply_phi_store(row1, col0, acc1[nt][2]);
    apply_phi_store(row1, col0 + 1, acc1[nt][3]);
  }}
  __syncthreads();

  // Stage 3: GEMM 2: Y = H_act @ op(W2) [16 x D2_pad per warp]
  float acc2[{d2_tiles8}][4];
#pragma unroll
  for (int nt = 0; nt < {d2_tiles8}; ++nt) {{
    acc2[nt][0] = 0.0f; acc2[nt][1] = 0.0f; acc2[nt][2] = 0.0f; acc2[nt][3] = 0.0f;
  }}
#pragma unroll
  for (int kk = 0; kk < {h_pad}; kk += 16) {{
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

  auto store_y = [&](int r_loc, int c_loc, float raw_y) {{
    if (c_loc < {d2} && r_loc < valid_m) {{
      const int64_t node_i = blk_m0 + r_loc;
      const unsigned int col_c = static_cast<unsigned int>(c_loc);
      const float val_y = {y_scale_expr};
      {y_store_stmt}
    }}
  }};
#pragma unroll
  for (int nt = 0; nt < {d2_tiles8}; ++nt) {{
    const int col0 = nt * 8 + t * 2;
    store_y(row0, col0, acc2[nt][0]);
    store_y(row0, col0 + 1, acc2[nt][1]);
    store_y(row1, col0, acc2[nt][2]);
    store_y(row1, col0 + 1, acc2[nt][3]);
  }}
}}
"""

    bm_s = reg.bm_small
    bm_l = reg.bm_large
    thr_s = (bm_s // 16) * 32
    thr_l = (bm_l // 16) * 32
    if bm_s == bm_l:
        launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
      const int blocks = static_cast<int>((n_nodes + {bm_l - 1}LL) / {bm_l}LL);
      {kname}<{bm_l}><<<blocks, {thr_l}, 0, stream>>>(n_nodes, ctx->static_arena{wt16_arg}, ctx->dynamic_arena{slot_args});
    }}
  }}"""
    else:
        # Derive small-vs-large tile threshold from runtime SM count (>= 2 waves of bm_large).
        launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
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
