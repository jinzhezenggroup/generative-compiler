"""Pass-driven orchestration of dynamic CUDA fusion matchers.

Wires all primary, epilogue, and view fusion passes in
:func:`generative_compiler.tensor.cuda_resident_dynamic_emit.emit_cuda_resident_dynamic_source`
through :class:`DynamicFusionPipeline` with live :class:`RegionClaimTable`
enforcement:

- Primary passes (``csr_edge_fusion``, ``bilinear_spline_scatter``,
  ``edge_demat_csr``, ``receiver_moment_csr``, ``sparse_static_gemm``,
  ``fused_mlp``, ``tile_cross_gemm``, ``fused_static_chain``,
  ``nodelocal_fusion``) execute with ``strict_primary_claims=True`` so any
  step-ownership collision raises :class:`RegionClaimConflictError`.
- Cooperative epilogue and view passes (``nl_scatter_epilogue``,
  ``fused_dot_epilogue``, ``concat_slice_gemm_elision``,
  ``interleaved_batched_gemm``, ``dynk_dual_and_shared_a``) explicitly declare
  ``role="epilogue"`` or ``role="view"``.
- Disabling a pass via ``FusionPassConfig.disabled_passes`` or bisecting with
  ``FusionPassConfig.max_enabled_passes`` genuinely skips the matcher and
  falls back cleanly to valid CUDA codegen.
"""

from __future__ import annotations

import dataclasses
import typing
from fractions import Fraction

from generative_compiler.common.env import env_flag_enabled, env_get

from ....ad.dynamic_remat import _compute_phases
from ....ir.dynamic_symbolic import SymDim, _gemm_sym_dims, _sym_product
from ..cuda_dynamic_bilinear_scatter import (
    BilinearSplineScatterMatch,
    match_bilinear_spline_scatter_regions,
)
from ..cuda_dynamic_bss_inline_edge import (
    BssInlineEdgeMatch,
    match_bss_inline_edge_csr,
)
from ..cuda_dynamic_edge_demat import (
    GeneralEdgeDematMatch,
    match_general_edge_demat_csr,
)
from ..cuda_dynamic_edge_fusion import (
    FactorizedCsrEdgeMatch,
    match_factorized_csr_edge_regions,
)
from ..cuda_dynamic_edge_gemm_csr import (
    EdgeGemmCsrDiagnostic,
    EdgeGemmCsrMatch,
    match_edge_gemm_csr,
)
from ..cuda_dynamic_mlp_fusion import (
    FusedFp32ForwardMlpMatch,
    FusedFp32MlpMatch,
    FusedMlpSelectionDecision,
    match_fused_fp32_forward_mlp_chain,
    match_fused_fp32_mlp_chain,
    select_fused_mlp_implementation,
)
from ..cuda_resident_dynamic_plan import (
    _BroadcastBatchedGemm,
    _collect_virtual_deps,
    _is_cublas_gemm_step,
    _match_broadcast_batched_gemm,
    _match_run_grouped_batched_gemm,
    _NodeLocalRegion,
    _RunGroupedBatchedGemm,
)
from .csr_tile_match import (
    CsrTileMatchResult,
    match_csr_tile_loops,
)
from .fused_static_chain import FusedStaticChainRegion, match_fused_static_chains
from .fusion_pipeline import (
    DynamicFusionPass,
    DynamicFusionPipeline,
    FusionCostEstimate,
    FusionPassConfig,
    PassDecision,
    RegionClaimTable,
)
from .gemm_fusion_match import GemmFusionMatchContext, match_gemm_fusions
from .nodelocal_segment import NodeLocalSegmentContext, segment_nodelocal_regions
from .receiver_moment_csr import (
    ReceiverMomentBudget,
    ReceiverMomentMatchResult,
    match_receiver_moment_csr,
)
from .sparse_static_gemm import SparseStaticGemmBudget, match_sparse_static_gemms
from .tile_gemm_fusion import TileCrossGemmRegion, match_tile_cross_gemm_regions


def estimate_steps_cost(
    plan: typing.Any,
    sym_shapes: typing.Sequence[tuple[SymDim, ...]],
    trace_extents: typing.Mapping[str, int],
    steps: typing.Iterable[int],
    *,
    kept_steps: typing.AbstractSet[int] = frozenset(),
    smem_bytes: int = 0,
    launch_count: int = 1,
) -> FusionCostEstimate:
    """Estimate HBM traffic and launch savings for a set of fused steps.

    Pure-Python and NumPy-free so AOT dynamic compilation remains lightweight.
    """
    step_list = list(steps)
    saved_hbm = 0
    non_virt = 0
    for s in step_list:
        st = plan.steps[s]
        if st.virtual:
            continue
        non_virt += 1
        if s in kept_steps:
            continue
        elems = 1
        for dim in sym_shapes[s]:
            ext = int(trace_extents.get(dim.sym, 1)) if dim.sym is not None else 1
            elems *= int(dim.factor) * max(1, ext)
        # Eliminating a materialized intermediate saves one HBM write and read.
        saved_hbm += 2 * elems * int(st.node.spec.itemsize)
    saved_launches = max(0, non_virt - max(0, launch_count))
    benefit = round(saved_hbm / 1024.0 + saved_launches * 10.0, 2)
    return FusionCostEstimate(
        saved_hbm_bytes=saved_hbm,
        saved_launches=saved_launches,
        smem_bytes=max(0, int(smem_bytes)),
        benefit_score=benefit,
    )


@dataclasses.dataclass
class DynamicPipelineState:
    """Mutable working state threaded through the dynamic CUDA fusion pipeline."""

    # Immutable / pre-pipeline inputs
    plan: typing.Any
    sym_shapes: typing.Any
    trace_extents: typing.Mapping[str, int]
    sym_order: tuple[str, ...]
    sym_ids: dict[str, int]
    sym_roles: typing.Any
    row_sym: str | None
    edge_sym: str | None
    has_row_edge: bool
    static_names: frozenset[str]
    weight_feeds: typing.Mapping[str, typing.Any] | None
    index_target_symbols: typing.Mapping[str, str] | None
    gemm_precision: str
    use_lowp_gemm: bool
    output_step_set: set[int]
    uniform_constants: dict[int, typing.Any]
    extra_ptr_inputs: set[int]
    standalone_extra_ops: frozenset[str]
    depends_on_runtime_input: list[bool]
    depends_on_dyn_input: list[bool]
    node_invariant_widths: dict[int, int]
    is_dynamic_step: list[bool]
    static_const_values: dict[int, typing.Any]
    static_support_map: typing.Any
    pinned_load_time_static: frozenset[int]
    static_offsets: dict[int, int]
    static_arena_bytes: int
    mutable_static_steps: frozenset[int]
    is_immutable_load_time_static: typing.Callable[[int], bool]
    effective_disabled: frozenset[str]
    target_sm_major: int
    target_sm_minor: int
    max_smem_optin: int
    fp32_tc_env: str

    # Pass 1a..1e outputs
    csr_match: FactorizedCsrEdgeMatch | None = None
    csr_tile_match: CsrTileMatchResult = dataclasses.field(
        default_factory=CsrTileMatchResult
    )
    csr_tile_absorbed: frozenset[int] = frozenset()
    bss_matches: list[BilinearSplineScatterMatch] = dataclasses.field(
        default_factory=list
    )
    bss_inline_match: BssInlineEdgeMatch | None = None
    edge_demat_match: GeneralEdgeDematMatch | None = None
    edge_gemm_csr_match: EdgeGemmCsrMatch | None = None
    edge_gemm_csr_diag: EdgeGemmCsrDiagnostic | None = None
    bss_absorbed: frozenset[int] = frozenset()
    bss_bwd_skip_steps: set[int] = dataclasses.field(default_factory=set)
    bss_hbm_keep: set[int] = dataclasses.field(default_factory=set)
    force_materialize_steps: set[int] = dataclasses.field(default_factory=set)
    csr_absorbed: frozenset[int] = frozenset()

    rc_moment_budget: ReceiverMomentBudget = dataclasses.field(init=False)
    rc_moment_match: ReceiverMomentMatchResult = dataclasses.field(init=False)
    rc_moment_absorbed: frozenset[int] = frozenset()

    sparse_gemm_specs: dict[int, typing.Any] = dataclasses.field(default_factory=dict)
    sparse_gemm_absorbed: frozenset[int] = frozenset()
    transposed_ns_slots: dict[int, tuple[int, SymDim]] = dataclasses.field(
        default_factory=dict
    )
    sparse_gemm_val_offsets: dict[int, int] = dataclasses.field(default_factory=dict)

    # Structural GEMM classification (computed once after sparse_static_gemm)
    gemm_classified: bool = False
    gemm_steps: frozenset[int] = frozenset()
    broadcast_batched_gemms: dict[int, _BroadcastBatchedGemm] = dataclasses.field(
        default_factory=dict
    )
    run_grouped_gemms: dict[int, _RunGroupedBatchedGemm] = dataclasses.field(
        default_factory=dict
    )
    all_gemm_steps: frozenset[int] = frozenset()
    row_dot_info: dict[int, tuple[int, int, int, float]] = dataclasses.field(
        default_factory=dict
    )
    unbatched_gemm_steps: frozenset[int] = frozenset()

    # Pass 2b..2d outputs
    mlp_match: FusedFp32MlpMatch | None = None
    fwd_mlp_match: FusedFp32ForwardMlpMatch | None = None
    mlp_decision: FusedMlpSelectionDecision | None = None
    use_fp8_fused_mlp: bool = False
    use_fp32_tc_fused_mlp: bool = False
    mlp_absorbed: frozenset[int] = frozenset()
    mlp_hbm_keep: frozenset[int] = frozenset()

    tile_gemm_simt_fp32: bool = False
    tile_gemm_regions: list[TileCrossGemmRegion] = dataclasses.field(
        default_factory=list
    )
    tile_gemm_by_anchor: dict[int, TileCrossGemmRegion] = dataclasses.field(
        default_factory=dict
    )
    tile_gemm_absorbed: frozenset[int] = frozenset()
    tile_gemm_hbm_keep: frozenset[int] = frozenset()

    fsc_use_mma: bool = False
    fsc_regions: list[FusedStaticChainRegion] = dataclasses.field(default_factory=list)
    fsc_by_anchor: dict[int, FusedStaticChainRegion] = dataclasses.field(
        default_factory=dict
    )
    fsc_absorbed: frozenset[int] = frozenset()
    fsc_hbm_keep: frozenset[int] = frozenset()

    # Barriers & cross-symbol select virtualization
    barriers_prepared: bool = False
    csr_barriers: frozenset[int] = frozenset()
    csr_hbm_keep: set[int] = dataclasses.field(default_factory=set)

    # Pass 3 (nodelocal_fusion) outputs
    nodelocal_ran: bool = False
    node_regions: list[_NodeLocalRegion] = dataclasses.field(default_factory=list)
    step_to_region: dict[int, _NodeLocalRegion] = dataclasses.field(
        default_factory=dict
    )
    internal_smem_only: set[int] = dataclasses.field(default_factory=set)
    _eff_nonvirt_deps: typing.Any = None
    all_consumers: dict[int, set[int]] = dataclasses.field(default_factory=dict)
    direct_sparse_a_info: typing.Any = None
    folded_stranded_steps: typing.Any = None
    inline_gemm_absorbed: typing.Any = None
    inline_mma_absorbed: typing.Any = None
    inline_mma_budget: typing.Any = None
    inline_simt_absorbed: typing.Any = None
    inline_simt_budget: typing.Any = None
    reg_ext_dyn_in: typing.Any = None
    support_backing_sources: typing.Any = None
    support_elided_steps: typing.Any = None
    support_step_dep_overrides: typing.Any = None

    # Pass 3c (epilogue / view) outputs
    concat_gemm_elided: typing.Any = None
    fp16_dyn_steps: typing.Any = None
    fused_dot_absorbed: typing.Any = None
    fused_dot_by_reg: typing.Any = None
    fused_dot_epilogue: typing.Any = None
    gemm_beta1_alias: typing.Any = None
    interleaved_a_src: typing.Any = None
    interleaved_b_src: typing.Any = None
    interleaved_batched_elided: typing.Any = None
    interleaved_c_alias: typing.Any = None
    nl_scatter_absorbed: typing.Any = None
    nl_scatter_by_reg: typing.Any = None
    nl_scatter_elided_outputs: typing.Any = None
    nl_scatter_epilogue: typing.Any = None
    reg_zero_inputs: typing.Any = None
    slice_gemm_elided: typing.Any = None
    topo_invariant_steps: typing.Any = None
    used_beta1_res: typing.Any = None
    zero_add_alias: typing.Any = None

    def __post_init__(self) -> None:
        self.rc_moment_budget = ReceiverMomentBudget.from_target(self.plan.target)
        self.rc_moment_match = ReceiverMomentMatchResult(
            fwd_groups=(),
            bwd_groups=(),
            absorbed_steps=frozenset(),
            hbm_keep=frozenset(),
            lowp_eligible=frozenset(),
            force_materialize=frozenset(),
            barriers=frozenset(),
            auto_csr_dst_idx_step=None,
        )
        self.tile_gemm_simt_fp32 = self.gemm_precision in ("fp32", "fp32_native")
        self.fsc_use_mma = (
            self.gemm_precision in ("bf16", "fp16", "fp16_fast")
            and self.target_sm_major >= 8
        )

    def ensure_gemm_classified(self) -> None:
        """Classify cuBLAS/batched/run-grouped GEMMs and row-dot steps once."""
        if self.gemm_classified:
            return
        self.gemm_classified = True
        plan = self.plan
        sym_shapes = self.sym_shapes
        csr_absorbed = self.csr_absorbed
        uniform_constants = self.uniform_constants
        node_invariant_widths = self.node_invariant_widths
        edge_sym = self.edge_sym
        row_sym = self.row_sym
        sparse_gemm_specs = self.sparse_gemm_specs

        gemm_steps = frozenset(
            i
            for i in range(len(plan.steps))
            if i not in sparse_gemm_specs
            and _is_cublas_gemm_step(
                plan,
                i,
                sym_shapes,
                csr_absorbed,
                uniform_constants=uniform_constants,
                node_invariant_widths=node_invariant_widths,
                scatter_src_sym=edge_sym,
                static_support_map=self.static_support_map,
            )
        )
        broadcast_batched_gemms: dict[int, _BroadcastBatchedGemm] = {}
        run_grouped_gemms: dict[int, _RunGroupedBatchedGemm] = {}
        for i in range(len(plan.steps)):
            if i in gemm_steps or i in sparse_gemm_specs:
                continue
            bbg = _match_broadcast_batched_gemm(
                plan,
                i,
                sym_shapes,
                csr_absorbed,
                uniform_constants=uniform_constants,
                node_invariant_widths=node_invariant_widths,
                scatter_src_sym=edge_sym,
            )
            if bbg is not None:
                broadcast_batched_gemms[i] = bbg
                continue
            rgg = _match_run_grouped_batched_gemm(
                plan,
                i,
                sym_shapes,
                csr_absorbed,
                uniform_constants=uniform_constants,
                node_invariant_widths=node_invariant_widths,
            )
            if rgg is not None:
                run_grouped_gemms[i] = rgg

        all_gemm_steps = (
            gemm_steps
            | frozenset(sparse_gemm_specs)
            | frozenset(broadcast_batched_gemms)
            | frozenset(run_grouped_gemms)
        )

        row_dot_info: dict[int, tuple[int, int, int, float]] = {}
        for i, st in enumerate(plan.steps):
            if (
                st.virtual
                or i in csr_absorbed
                or i in all_gemm_steps
                or i in uniform_constants
                or i in node_invariant_widths
                or st.node.op != "einsum"
                or st.node.spec.dtype != "float32"
                or len(st.inputs) != 2
            ):
                continue
            if row_sym is None or _sym_product(sym_shapes[i]) != SymDim(row_sym, 1):
                continue
            in0, in1 = st.inputs
            if (
                plan.steps[in0].virtual
                or plan.steps[in1].virtual
                or in0 in node_invariant_widths
                or in1 in node_invariant_widths
            ):
                continue
            if (
                plan.steps[in0].node.spec.dtype != "float32"
                or plan.steps[in1].node.spec.dtype != "float32"
            ):
                continue
            p0, p1 = _sym_product(sym_shapes[in0]), _sym_product(sym_shapes[in1])
            if (
                p0.sym == row_sym
                and p1.is_static
                and p0.factor == p1.factor
                and p0.factor >= 32
                and (p0.factor % 4 == 0)
            ):
                x_s, w_s, w_len = in0, in1, int(p0.factor)
                x_pos, w_pos = 0, 1
            elif (
                p1.sym == row_sym
                and p0.is_static
                and p1.factor == p0.factor
                and p1.factor >= 32
                and (p1.factor % 4 == 0)
            ):
                x_s, w_s, w_len = in1, in0, int(p1.factor)
                x_pos, w_pos = 1, 0
            else:
                continue
            in_lbls = st.node.attrs["labels"]
            out_lbls = set(st.node.attrs["output"])
            x_sh = sym_shapes[x_s]
            w_sh = sym_shapes[w_s]
            n_lbls = [
                l for l, d in zip(in_lbls[x_pos], x_sh, strict=True) if d.sym == row_sym
            ]
            k_lbls_x = [
                l
                for l, d in zip(in_lbls[x_pos], x_sh, strict=True)
                if d.is_static and d.factor == w_len
            ]
            k_lbls_w = [
                l
                for l, d in zip(in_lbls[w_pos], w_sh, strict=True)
                if d.is_static and d.factor == w_len
            ]
            if w_s not in self.static_offsets:
                continue
            if (
                len(n_lbls) == 1
                and len(k_lbls_x) == 1
                and k_lbls_x == k_lbls_w
                and n_lbls[0] in out_lbls
                and k_lbls_x[0] not in out_lbls
            ):
                alpha_f = float(Fraction(*st.node.attrs["coefficient"]))
                row_dot_info[i] = (x_s, w_s, w_len, alpha_f)

        unbatched_gemm_steps = frozenset(
            g_s
            for g_s in gemm_steps
            if (
                (dims_u := _gemm_sym_dims(plan, g_s, sym_shapes))[0].is_static
                and dims_u[0].factor == 1
                and not dims_u[1].is_static
                and dims_u[3].is_static
            )
        )
        self.gemm_steps = gemm_steps
        self.broadcast_batched_gemms = broadcast_batched_gemms
        self.run_grouped_gemms = run_grouped_gemms
        self.all_gemm_steps = all_gemm_steps
        self.row_dot_info = row_dot_info
        self.unbatched_gemm_steps = unbatched_gemm_steps

    def ensure_barriers_and_virt_select(self) -> None:
        """Compute fusion barriers and run cross-symbol select virtualization once."""
        if self.barriers_prepared:
            return
        self.barriers_prepared = True
        self.ensure_gemm_classified()
        plan = self.plan
        sym_shapes = self.sym_shapes

        csr_barriers = (
            frozenset(
                (self.csr_match.fwd_scatter_step, self.csr_match.bwd_grad_output_step)
            )
            if self.csr_match is not None
            else frozenset()
        )
        if self.mlp_match is not None:
            csr_barriers = csr_barriers | frozenset((self.mlp_match.anchor_step,))
        elif self.fwd_mlp_match is not None:
            csr_barriers = csr_barriers | frozenset((self.fwd_mlp_match.anchor_step,))
        csr_hbm_keep: set[int] = set()
        if self.csr_match is not None:
            csr_hbm_keep.add(self.csr_match.fwd_scatter_step)
            csr_hbm_keep.add(plan.steps[self.csr_match.bwd_select_step].inputs[0])
        csr_hbm_keep |= self.bss_hbm_keep
        if self.bss_matches:
            bss_barriers = {bm.fwd_scatter_step for bm in self.bss_matches} | {
                bm.bwd_trigger_step for bm in self.bss_matches
            }
            csr_barriers = csr_barriers | frozenset(bss_barriers)
        if self.edge_demat_match is not None:
            csr_barriers = csr_barriers | frozenset(
                (
                    *self.edge_demat_match.fwd_scatter_steps,
                    self.edge_demat_match.edge_grad_step,
                )
            )
        if self.edge_gemm_csr_match is not None:
            eg_barriers = [self.edge_gemm_csr_match.fwd_scatter_step]
            if self.edge_gemm_csr_match.edge_grad_step is not None:
                eg_barriers.append(self.edge_gemm_csr_match.edge_grad_step)
            csr_barriers = csr_barriers | frozenset(eg_barriers)
        if self.rc_moment_match.barriers:
            csr_barriers = csr_barriers | self.rc_moment_match.barriers
        if self.csr_tile_match.matches:
            csr_barriers = csr_barriers | frozenset(
                ctm.anchor_step for ctm in self.csr_tile_match.matches
            )
        self.csr_barriers = csr_barriers
        self.csr_hbm_keep = csr_hbm_keep

        # Cross-symbol runtime_indexed_select virtualization.
        _virt_sel_users: dict[int, list[int]] = {
            idx_u: [] for idx_u in range(len(plan.steps))
        }
        for idx_u, st_u in enumerate(plan.steps):
            for ch_u in st_u.inputs:
                _virt_sel_users[ch_u].append(idx_u)
        _virt_sel_protected: set[int] = (
            set(self.output_step_set)
            | set(csr_hbm_keep)
            | set(self.csr_absorbed)
            | set(self.mlp_absorbed)
            | set(self.tile_gemm_absorbed)
            | set(self.tile_gemm_hbm_keep)
            | set(self.fsc_absorbed)
            | set(self.fsc_hbm_keep)
            | set(self.force_materialize_steps)
            | set(self.node_invariant_widths)
            | set(self.row_dot_info)
            | set(self.all_gemm_steps)
        )
        for _tgr in self.tile_gemm_regions:
            _virt_sel_protected.add(_tgr.gemm1.in_step)
            _virt_sel_protected.update(_tgr.pointwise.ext_inputs)
        for _fscr in self.fsc_regions:
            _virt_sel_protected.update(_fscr.ext_dyn_inputs)
        if self.mlp_match is not None:
            _virt_sel_protected.add(self.mlp_match.x_step)
            if self.mlp_match.e_bias_step is not None:
                _virt_sel_protected.add(self.mlp_match.e_bias_step)
        elif self.fwd_mlp_match is not None:
            _virt_sel_protected.add(self.fwd_mlp_match.x_step)
        if self.csr_match is not None:
            _virt_sel_protected.add(self.csr_match.bwd_select_step)
        for bm_p in self.bss_matches:
            for s_p in (
                bm_p.x_step,
                bm_p.b_step,
                bm_p.dst_idx_step,
                bm_p.dacc_step,
                bm_p.h_table_step,
                bm_p.h_idx_step,
            ):
                if s_p is not None:
                    _virt_sel_protected.add(s_p)
        _virt_sel_disallowed_cons = (
            set(self.all_gemm_steps)
            | set(self.row_dot_info)
            | set(self.csr_absorbed)
            | set(self.mlp_absorbed)
            | set(self.node_invariant_widths)
        )
        _virt_sel_updates: dict[int, int] = {}
        _virt_sel_set: set[int] = set()
        _view_only_ops = frozenset(
            (
                "concat",
                "reshape",
                "transpose",
                "slice",
                "broadcast",
                "stop_gradient",
                "cast",
                "gather",
                "indexed_gather",
                "add",
                "multiply",
                "divide",
                "where",
            )
        )
        for s_vs, st_vs in enumerate(plan.steps):
            if (
                st_vs.virtual
                or st_vs.node.op != "runtime_indexed_select"
                or not self.is_dynamic_step[s_vs]
                or s_vs in _virt_sel_protected
                or s_vs in self.uniform_constants
            ):
                continue
            sh_vs = sym_shapes[s_vs]
            if (
                not sh_vs
                or sh_vs[0].sym is None
                or sh_vs[0].factor != 1
                or not all(d.is_static for d in sh_vs[1:])
            ):
                continue
            sym_vs = sh_vs[0].sym
            tbl_vs = st_vs.inputs[0]
            tbl_s = sym_shapes[tbl_vs]
            sel_axes_vs = set(st_vs.node.attrs["axes"])
            if any(d.sym == sym_vs for d in tbl_s):
                continue
            if any(
                not d.is_static and ax not in sel_axes_vs for ax, d in enumerate(tbl_s)
            ):
                continue
            tbl_ok = True
            if plan.steps[tbl_vs].virtual:
                v_deps_tbl = (tbl_vs, *_collect_virtual_deps(plan, tbl_vs))
                if (
                    len(v_deps_tbl) > 12
                    or plan.steps[tbl_vs].node.op not in _view_only_ops
                ):
                    tbl_ok = False
                else:
                    for v_dep in v_deps_tbl:
                        if plan.steps[v_dep].node.op not in _view_only_ops:
                            tbl_ok = False
                            break
                        for v_ch in plan.steps[v_dep].inputs:
                            if not plan.steps[v_ch].virtual:
                                if any(d.sym == sym_vs for d in sym_shapes[v_ch]):
                                    tbl_ok = False
                                    break
                                if v_ch in self.mutable_static_steps and plan.steps[
                                    v_ch
                                ].node.op not in ("input", "constant"):
                                    tbl_ok = False
                                    break
                        if not tbl_ok:
                            break
            elif tbl_vs in self.mutable_static_steps and plan.steps[
                tbl_vs
            ].node.op not in ("input", "constant"):
                tbl_ok = False
            if not tbl_ok:
                continue
            maps_ok = True
            for m_vs in st_vs.inputs[1:]:
                if sym_shapes[m_vs] != (SymDim(sym_vs, 1),):
                    maps_ok = False
                    break
                if plan.steps[m_vs].virtual and plan.steps[m_vs].node.op not in (
                    "reshape",
                    "slice",
                    "broadcast",
                    "stop_gradient",
                ):
                    maps_ok = False
                    break
            if not maps_ok:
                continue
            nv_cons: set[int] = set()
            stk_vs = list(_virt_sel_users[s_vs])
            seen_vs: set[int] = set()
            cons_ok = True
            while stk_vs:
                cu = stk_vs.pop()
                if cu in seen_vs:
                    continue
                seen_vs.add(cu)
                if plan.steps[cu].virtual:
                    stk_vs.extend(_virt_sel_users[cu])
                    continue
                if (
                    cu in _virt_sel_disallowed_cons
                    or plan.steps[cu].node.op in self.standalone_extra_ops
                    or plan.steps[cu].node.op == "cubic_spline_1d"
                ):
                    cons_ok = False
                    break
                nv_cons.add(cu)
            if not cons_ok or not (1 <= len(nv_cons) <= 12):
                continue
            _virt_sel_set.add(s_vs)
            _virt_sel_updates[s_vs] = max(nv_cons)

        if _virt_sel_set:
            cloned_steps = list(plan.steps)
            for s_vs in _virt_sel_set:
                cloned_steps[s_vs] = dataclasses.replace(
                    cloned_steps[s_vs], virtual=True
                )
            temp_plan = dataclasses.replace(plan, steps=tuple(cloned_steps))
            for s_vs, max_c in _virt_sel_updates.items():
                for dep_vs in (s_vs, *_collect_virtual_deps(temp_plan, s_vs)):
                    for ch_vs in cloned_steps[dep_vs].inputs:
                        if (
                            not cloned_steps[ch_vs].virtual
                            and cloned_steps[ch_vs].last_use < max_c
                        ):
                            cloned_steps[ch_vs] = dataclasses.replace(
                                cloned_steps[ch_vs], last_use=max_c
                            )
            self.plan = dataclasses.replace(plan, steps=tuple(cloned_steps))


def _run_csr_edge_fusion(
    state: DynamicPipelineState, claims: RegionClaimTable
) -> PassDecision:
    if state.has_row_edge:
        assert state.row_sym is not None and state.edge_sym is not None
        cand_csr = match_factorized_csr_edge_regions(
            state.plan,
            state.sym_shapes,
            row_sym=state.row_sym,
            edge_sym=state.edge_sym,
        )
        if cand_csr is not None:
            csr_table_steps = [
                cand_csr.spline_coeffs_step,
                cand_csr.scale_table_step,
                cand_csr.shift_table_step,
            ]
            if cand_csr.mix_table_step is not None:
                csr_table_steps.append(cand_csr.mix_table_step)
            if all(state.is_immutable_load_time_static(s) for s in csr_table_steps):
                state.csr_match = cand_csr
    if state.csr_match is None:
        return PassDecision(
            "csr_edge_fusion",
            priority=10,
            matched=False,
            detail="factorized CSR edge fusion",
            role="primary",
        )
    claimed = claims.claim(
        "csr_edge_fusion", state.csr_match.absorbed_steps, allow_overlap=False
    )
    state.csr_absorbed = state.csr_absorbed | frozenset(claimed)
    cost = estimate_steps_cost(
        state.plan,
        state.sym_shapes,
        state.trace_extents,
        claimed,
        kept_steps=frozenset((state.csr_match.fwd_scatter_step,)),
        launch_count=2,
    )
    return PassDecision(
        "csr_edge_fusion",
        priority=10,
        matched=True,
        claimed_steps=claimed,
        detail="factorized CSR edge fusion matched",
        role="primary",
        cost=cost,
    )


def _run_csr_tile_loop(
    state: DynamicPipelineState, claims: RegionClaimTable
) -> PassDecision:
    if state.has_row_edge and state.row_sym is not None and state.edge_sym is not None:
        state.csr_tile_match = match_csr_tile_loops(
            state.plan,
            state.sym_shapes,
            row_sym=state.row_sym,
            edge_sym=state.edge_sym,
            excluded_steps=state.csr_absorbed | claims.claimed_steps(),
            output_step_set=state.output_step_set,
            uniform_constants=state.uniform_constants,
            static_offsets=state.static_offsets,
            is_immutable_static=state.is_immutable_load_time_static,
        )
    if not state.csr_tile_match.matches:
        return PassDecision(
            "csr_tile_loop",
            priority=15,
            matched=False,
            detail="0 CSR tile loop regions",
            role="primary",
        )
    claimed = claims.claim(
        "csr_tile_loop", state.csr_tile_match.absorbed_steps, allow_overlap=False
    )
    state.csr_tile_absorbed = frozenset(claimed)
    state.bss_hbm_keep.update(state.csr_tile_match.hbm_keep)
    state.csr_absorbed = state.csr_absorbed | state.csr_tile_absorbed
    cost = estimate_steps_cost(
        state.plan,
        state.sym_shapes,
        state.trace_extents,
        claimed,
        kept_steps=state.csr_tile_match.hbm_keep,
        launch_count=len(state.csr_tile_match.matches),
    )
    return PassDecision(
        "csr_tile_loop",
        priority=15,
        matched=True,
        claimed_steps=claimed,
        detail=f"{len(state.csr_tile_match.matches)} low_ir CSR tile loop region(s)",
        role="primary",
        cost=cost,
    )


def _run_bilinear_spline_scatter(
    state: DynamicPipelineState, claims: RegionClaimTable
) -> PassDecision:
    if state.has_row_edge:
        assert state.row_sym is not None and state.edge_sym is not None
        state.bss_matches = match_bilinear_spline_scatter_regions(
            state.plan,
            state.sym_shapes,
            excluded_steps=state.csr_absorbed,
            uniform_constants=state.uniform_constants,
            row_sym=state.row_sym,
            edge_sym=state.edge_sym,
        )
    if state.csr_match is None and len(state.bss_matches) == 1:
        assert state.edge_sym is not None
        state.bss_inline_match = match_bss_inline_edge_csr(
            state.plan,
            state.sym_shapes,
            state.bss_matches[0],
            weight_feeds=state.weight_feeds or {},
            uniform_constants=state.uniform_constants,
            static_offsets=state.static_offsets,
            edge_sym=state.edge_sym,
        )
    if state.bss_inline_match is None:
        state.bss_matches = [m for m in state.bss_matches if m.n_m <= 32]

    if state.bss_inline_match is not None:
        bm0 = state.bss_inline_match.bss
        state.bss_hbm_keep.update((bm0.fwd_scatter_step, bm0.dacc_step))
        if state.plan.steps[bm0.dacc_step].virtual:
            state.force_materialize_steps.add(bm0.dacc_step)
        steps_to_claim = state.bss_inline_match.all_absorbed_e_steps
        claimed = claims.claim(
            "bilinear_spline_scatter", steps_to_claim, allow_overlap=False
        )
        state.bss_absorbed = state.bss_absorbed | frozenset(claimed)
        state.csr_absorbed = state.csr_absorbed | frozenset(claimed)
        cost = estimate_steps_cost(
            state.plan,
            state.sym_shapes,
            state.trace_extents,
            claimed,
            kept_steps=state.bss_hbm_keep,
            launch_count=2,
        )
        return PassDecision(
            "bilinear_spline_scatter",
            priority=20,
            matched=True,
            claimed_steps=claimed,
            detail="1 inline bilinear spline scatter CSR match",
            role="primary",
            cost=cost,
        )

    if not state.bss_matches:
        return PassDecision(
            "bilinear_spline_scatter",
            priority=20,
            matched=False,
            detail="0 bilinear spline scatter match(es)",
            role="primary",
        )

    for bm in state.bss_matches:
        state.bss_hbm_keep.update(
            s
            for s in (
                bm.fwd_scatter_step,
                bm.dacc_step,
                bm.x_step,
                bm.b_step,
                bm.dst_idx_step,
                bm.h_table_step,
                bm.h_idx_step,
                bm.dx_step,
                bm.db_step,
                bm.dh_table_step,
            )
            if s is not None
        )
        for s_req in (
            bm.x_step,
            bm.b_step,
            bm.dacc_step,
            bm.h_table_step,
            bm.db_step,
        ):
            if s_req is not None and state.plan.steps[s_req].virtual:
                state.force_materialize_steps.add(s_req)
        for s_out in (bm.dx_step, bm.db_step, bm.dh_table_step):
            if s_out is not None and s_out != bm.bwd_trigger_step:
                state.bss_bwd_skip_steps.add(s_out)

    raw_bss = frozenset().union(*(m.absorbed_steps for m in state.bss_matches))
    steps_to_claim = raw_bss | frozenset(state.bss_bwd_skip_steps)
    claimed = claims.claim(
        "bilinear_spline_scatter", steps_to_claim, allow_overlap=False
    )
    state.bss_absorbed = state.bss_absorbed | raw_bss
    state.csr_absorbed = state.csr_absorbed | frozenset(claimed)
    cost = estimate_steps_cost(
        state.plan,
        state.sym_shapes,
        state.trace_extents,
        claimed,
        kept_steps=state.bss_hbm_keep,
        launch_count=2 * len(state.bss_matches),
    )
    return PassDecision(
        "bilinear_spline_scatter",
        priority=20,
        matched=True,
        claimed_steps=claimed,
        detail=f"{len(state.bss_matches)} bilinear spline scatter match(es)",
        role="primary",
        cost=cost,
    )


def _run_edge_demat_csr(
    state: DynamicPipelineState, claims: RegionClaimTable
) -> PassDecision:
    if "csr_edge_fusion" in state.effective_disabled:
        if state.has_row_edge:
            state.edge_gemm_csr_diag = EdgeGemmCsrDiagnostic(
                matched=False,
                candidate_seen=False,
                rejection_reason="csr_edge_fusion_disabled",
                rejection_detail="csr_edge_fusion disabled fused edge-GEMM-CSR lowering.",
            )
        return PassDecision(
            "edge_demat_csr",
            priority=22,
            matched=False,
            detail="skipped because csr_edge_fusion is disabled",
            role="primary",
        )
    if (
        state.csr_match is None
        and state.bss_inline_match is None
        and not state.bss_matches
        and state.has_row_edge
        and state.row_sym is not None
        and state.edge_sym is not None
    ):
        state.edge_gemm_csr_match, state.edge_gemm_csr_diag = match_edge_gemm_csr(
            state.plan,
            state.sym_shapes,
            excluded_steps=state.csr_absorbed,
            static_names=state.static_names,
            uniform_constants=state.uniform_constants,
            static_offsets=state.static_offsets,
            mutable_static_steps=state.mutable_static_steps,
            trace_extents=state.trace_extents,
            row_sym=state.row_sym,
            edge_sym=state.edge_sym,
            canonical_dst_idx_step=state.sym_roles.canonical_dst_idx_step,
        )
        _edge_gemm_declined_single = (
            state.edge_gemm_csr_diag is not None
            and state.edge_gemm_csr_diag.candidate_seen
            and state.edge_gemm_csr_diag.rejection_reason
            != "multiple_scatter_reductions"
        )
        if state.edge_gemm_csr_match is None and not _edge_gemm_declined_single:
            state.edge_demat_match = match_general_edge_demat_csr(
                state.plan,
                state.sym_shapes,
                excluded_steps=state.csr_absorbed,
                uniform_constants=state.uniform_constants,
                static_offsets=state.static_offsets,
                mutable_static_steps=state.mutable_static_steps,
                pinned_static_steps=state.pinned_load_time_static,
                row_sym=state.row_sym,
                edge_sym=state.edge_sym,
                canonical_dst_idx_step=state.sym_roles.canonical_dst_idx_step,
            )

    if state.edge_demat_match is not None:
        state.bss_hbm_keep.update(state.edge_demat_match.fwd_scatter_steps)
        for d_s in state.edge_demat_match.bwd_d_out_steps:
            state.bss_hbm_keep.add(d_s)
            if state.plan.steps[d_s].virtual:
                state.force_materialize_steps.add(d_s)
        claimed = claims.claim(
            "edge_demat_csr",
            state.edge_demat_match.all_absorbed_e_steps,
            allow_overlap=False,
        )
        state.bss_absorbed = state.bss_absorbed | frozenset(claimed)
        state.csr_absorbed = state.csr_absorbed | frozenset(claimed)
        cost = estimate_steps_cost(
            state.plan,
            state.sym_shapes,
            state.trace_extents,
            claimed,
            kept_steps=state.bss_hbm_keep,
            launch_count=2,
        )
        return PassDecision(
            "edge_demat_csr",
            priority=22,
            matched=True,
            claimed_steps=claimed,
            detail="general edge demat CSR fusion matched",
            role="primary",
            cost=cost,
        )

    if state.edge_gemm_csr_match is not None:
        state.bss_hbm_keep.add(state.edge_gemm_csr_match.fwd_scatter_step)
        if state.edge_gemm_csr_match.d_out_step is not None:
            state.bss_hbm_keep.add(state.edge_gemm_csr_match.d_out_step)
            if state.plan.steps[state.edge_gemm_csr_match.d_out_step].virtual:
                state.force_materialize_steps.add(state.edge_gemm_csr_match.d_out_step)
        if state.edge_gemm_csr_match.edge_grad_step is not None:
            state.bss_hbm_keep.add(state.edge_gemm_csr_match.edge_grad_step)
        claimed = claims.claim(
            "edge_demat_csr",
            state.edge_gemm_csr_match.all_absorbed_e_steps,
            allow_overlap=False,
        )
        state.bss_absorbed = state.bss_absorbed | frozenset(claimed)
        state.csr_absorbed = state.csr_absorbed | frozenset(claimed)
        cost = estimate_steps_cost(
            state.plan,
            state.sym_shapes,
            state.trace_extents,
            claimed,
            kept_steps=state.bss_hbm_keep,
            launch_count=2,
        )
        return PassDecision(
            "edge_demat_csr",
            priority=22,
            matched=True,
            claimed_steps=claimed,
            detail="edge-GEMM CSR fusion matched",
            role="primary",
            cost=cost,
        )

    return PassDecision(
        "edge_demat_csr",
        priority=22,
        matched=False,
        detail="no edge-demat or edge-GEMM CSR match",
        role="primary",
    )


def _run_receiver_moment_csr(
    state: DynamicPipelineState, claims: RegionClaimTable
) -> PassDecision:
    state.rc_moment_match = match_receiver_moment_csr(
        state.plan,
        state.sym_shapes,
        state.output_step_set,
        state.csr_absorbed,
        state.rc_moment_budget,
        row_sym=state.row_sym or "N",
        edge_sym=state.edge_sym or "E",
    )
    state.rc_moment_absorbed = state.rc_moment_match.absorbed_steps
    if not (state.rc_moment_match.fwd_groups or state.rc_moment_match.bwd_groups):
        return PassDecision(
            "receiver_moment_csr",
            priority=25,
            matched=False,
            detail="0 fwd, 0 bwd",
            role="primary",
        )
    claimed = claims.claim(
        "receiver_moment_csr", state.rc_moment_absorbed, allow_overlap=False
    )
    state.bss_hbm_keep.update(state.rc_moment_match.hbm_keep)
    state.force_materialize_steps.update(state.rc_moment_match.force_materialize)
    state.csr_absorbed = state.csr_absorbed | state.rc_moment_absorbed
    cost = estimate_steps_cost(
        state.plan,
        state.sym_shapes,
        state.trace_extents,
        claimed,
        kept_steps=state.rc_moment_match.hbm_keep,
        launch_count=(
            len(state.rc_moment_match.fwd_groups)
            + len(state.rc_moment_match.bwd_groups)
        ),
    )
    return PassDecision(
        "receiver_moment_csr",
        priority=25,
        matched=True,
        claimed_steps=claimed,
        detail=(
            f"{len(state.rc_moment_match.fwd_groups)} fwd, "
            f"{len(state.rc_moment_match.bwd_groups)} bwd"
        ),
        role="primary",
        cost=cost,
    )


def _run_sparse_static_gemm(
    state: DynamicPipelineState, claims: RegionClaimTable
) -> PassDecision:
    _early_consumers: list[list[int]] = [[] for _ in range(len(state.plan.steps))]
    for _ec_i, _ec_st in enumerate(state.plan.steps):
        for _ec_ch in _ec_st.inputs:
            _early_consumers[_ec_ch].append(_ec_i)
    for _ec_o in state.output_step_set:
        _early_consumers[_ec_o].append(-1)
    sparse_gemm_budget = SparseStaticGemmBudget.from_target(state.plan.target)
    (
        state.sparse_gemm_specs,
        state.sparse_gemm_absorbed,
        state.transposed_ns_slots,
    ) = match_sparse_static_gemms(
        state.plan,
        state.sym_shapes,
        static_const_values=state.static_const_values,
        weight_feeds=state.weight_feeds,
        is_immutable_static=state.is_immutable_load_time_static,
        all_consumers=_early_consumers,
        output_step_set=state.output_step_set,
        csr_absorbed=state.csr_absorbed,
        uniform_constants=state.uniform_constants,
        node_invariant_widths=state.node_invariant_widths,
        use_lowp_gemm=state.use_lowp_gemm,
        budget=sparse_gemm_budget,
    )
    if state.sparse_gemm_absorbed:
        state.csr_absorbed = state.csr_absorbed | state.sparse_gemm_absorbed
    for _sg_i, _sg_spec in sorted(state.sparse_gemm_specs.items()):
        state.static_arena_bytes = (state.static_arena_bytes + 15) & ~15
        state.sparse_gemm_val_offsets[_sg_i] = state.static_arena_bytes
        state.static_arena_bytes += _sg_spec.packed_floats * 4
    state.static_arena_bytes = (state.static_arena_bytes + 15) & ~15

    owned = frozenset(state.sparse_gemm_specs) | state.sparse_gemm_absorbed
    if not owned:
        return PassDecision(
            "sparse_static_gemm",
            priority=28,
            matched=False,
            detail="0 sparse static GEMM(s)",
            role="primary",
        )
    claimed = claims.claim("sparse_static_gemm", owned, allow_overlap=False)
    cost = estimate_steps_cost(
        state.plan,
        state.sym_shapes,
        state.trace_extents,
        claimed,
        kept_steps=frozenset(state.sparse_gemm_specs),
        launch_count=len(state.sparse_gemm_specs),
    )
    return PassDecision(
        "sparse_static_gemm",
        priority=28,
        matched=True,
        claimed_steps=claimed,
        detail=f"{len(state.sparse_gemm_specs)} sparse static GEMM(s)",
        role="primary",
        cost=cost,
    )


def _run_fused_mlp(
    state: DynamicPipelineState, claims: RegionClaimTable
) -> PassDecision:
    state.ensure_gemm_classified()
    if (
        state.gemm_precision
        in ("fp32", "fp32_native", "fp64", "fp16", "fp16_fast", "bf16", "fp8")
        and state.row_sym is not None
    ):
        cand_mlp = match_fused_fp32_mlp_chain(
            state.plan,
            state.sym_shapes,
            state.unbatched_gemm_steps,
            state.row_dot_info,
            state.static_offsets,
            state.uniform_constants,
            state.output_step_set,
            state.csr_absorbed,
            row_sym=state.row_sym,
            max_layers=6,
        )
        if cand_mlp is not None:
            mlp_weight_steps = [cand_mlp.w_out_step]
            if cand_mlp.b_out_step is not None:
                mlp_weight_steps.append(cand_mlp.b_out_step)
            for layer in cand_mlp.layers:
                mlp_weight_steps.append(layer.weight_step)
                mlp_weight_steps.append(layer.bias_step)
            if not all(
                state.is_immutable_load_time_static(s) for s in mlp_weight_steps
            ):
                cand_mlp = None
        if cand_mlp is not None:
            state.mlp_decision = select_fused_mlp_implementation(
                cand_mlp,
                gemm_precision=state.gemm_precision,
                target_sm_major=state.target_sm_major,
                target_sm_minor=state.target_sm_minor,
                max_smem_per_block=state.max_smem_optin,
                fp32_tc_policy=state.fp32_tc_env,
            )
            if state.mlp_decision.selected is not None:
                state.mlp_match = cand_mlp
                state.use_fp8_fused_mlp = state.mlp_decision.selected == "fp8_tc"
                state.use_fp32_tc_fused_mlp = (
                    state.mlp_decision.selected == "fp32_3xfp16_compensated_tc"
                )
        if state.mlp_match is None:
            cand_fwd_mlp = match_fused_fp32_forward_mlp_chain(
                state.plan,
                state.sym_shapes,
                state.unbatched_gemm_steps,
                state.row_dot_info,
                state.static_offsets,
                state.uniform_constants,
                state.output_step_set,
                state.csr_absorbed,
                state.is_dynamic_step,
                row_sym=state.row_sym,
                max_layers=6,
            )
            if cand_fwd_mlp is not None:
                fwd_weight_steps = [ly.weight_step for ly in cand_fwd_mlp.layers]
                for ly in cand_fwd_mlp.layers:
                    if ly.bias_step is not None:
                        fwd_weight_steps.append(ly.bias_step)
                if all(
                    state.is_immutable_load_time_static(s) for s in fwd_weight_steps
                ):
                    state.fwd_mlp_match = cand_fwd_mlp

    state.mlp_absorbed = (
        state.mlp_match.absorbed_steps
        if state.mlp_match is not None
        else (
            state.fwd_mlp_match.absorbed_steps
            if state.fwd_mlp_match is not None
            else frozenset()
        )
    )
    state.mlp_hbm_keep = (
        state.mlp_match.hbm_keep_steps
        if state.mlp_match is not None
        else (
            state.fwd_mlp_match.hbm_keep_steps
            if state.fwd_mlp_match is not None
            else frozenset()
        )
    )
    if state.mlp_match is None and state.fwd_mlp_match is None:
        return PassDecision(
            "fused_mlp",
            priority=30,
            matched=False,
            detail="fused forward/backward MLP chain",
            role="primary",
        )
    claimed = claims.claim("fused_mlp", state.mlp_absorbed, allow_overlap=False)
    state.gemm_steps = state.gemm_steps - state.mlp_absorbed
    state.unbatched_gemm_steps = state.unbatched_gemm_steps - state.mlp_absorbed
    for k_rd in list(state.row_dot_info):
        if k_rd in state.mlp_absorbed:
            state.row_dot_info.pop(k_rd, None)
    cost = estimate_steps_cost(
        state.plan,
        state.sym_shapes,
        state.trace_extents,
        claimed,
        kept_steps=state.mlp_hbm_keep,
        launch_count=1,
    )
    return PassDecision(
        "fused_mlp",
        priority=30,
        matched=True,
        claimed_steps=claimed,
        detail="fused forward/backward MLP chain matched",
        role="primary",
        cost=cost,
    )


def _run_tile_cross_gemm(
    state: DynamicPipelineState, claims: RegionClaimTable
) -> PassDecision:
    state.ensure_gemm_classified()
    if (
        state.gemm_precision in ("bf16", "fp16", "fp16_fast")
        and state.target_sm_major >= 8
    ) or state.tile_gemm_simt_fp32:
        # Keep wide BF16 nk_tiled TileCrossGemm on high-cardinality axes so
        # low-cardinality index-target axes (e.g. N=4K -> 65 CTAs on 170 SMs)
        # do not under-saturate Tensor Cores, while allowing FP32 SIMT 2-GEMM
        # fusion on all axes (where eliminating HBM traffic + cuBLAS
        # serialization wins even at moderate cardinality).
        _idx_tgt_syms = frozenset((state.index_target_symbols or {}).values())
        _non_tgt_syms = (
            frozenset(s for s in state.sym_order if s not in _idx_tgt_syms)
            if (len(state.sym_order) > 1 and _idx_tgt_syms)
            else None
        )
        state.tile_gemm_regions = match_tile_cross_gemm_regions(
            state.plan,
            state.sym_shapes,
            state.is_dynamic_step,
            state.unbatched_gemm_steps,
            target=state.plan.target,
            excluded_steps=(
                state.csr_absorbed
                | state.mlp_absorbed
                | frozenset(state.broadcast_batched_gemms)
                | frozenset(state.run_grouped_gemms)
                | frozenset(state.row_dot_info)
                | frozenset(state.node_invariant_widths)
            ),
            uniform_constants=state.uniform_constants,
            static_offsets=state.static_offsets,
            output_step_set=state.output_step_set,
            simt_fp32=state.tile_gemm_simt_fp32,
            allowed_syms=None,
            nk_allowed_syms=None if state.tile_gemm_simt_fp32 else _non_tgt_syms,
        )
    state.tile_gemm_by_anchor = {r.anchor_step: r for r in state.tile_gemm_regions}
    state.tile_gemm_absorbed = frozenset().union(
        *(r.absorbed_steps for r in state.tile_gemm_regions)
    )
    state.tile_gemm_hbm_keep = frozenset(
        s for r in state.tile_gemm_regions for s in r.hbm_output_steps
    )
    if not state.tile_gemm_regions:
        return PassDecision(
            "tile_cross_gemm",
            priority=40,
            matched=False,
            detail="0 tile cross-GEMM region(s)",
            role="primary",
        )
    claimed = claims.claim(
        "tile_cross_gemm", state.tile_gemm_absorbed, allow_overlap=False
    )
    state.gemm_steps = state.gemm_steps - state.tile_gemm_absorbed
    state.unbatched_gemm_steps = state.unbatched_gemm_steps - state.tile_gemm_absorbed
    cost = estimate_steps_cost(
        state.plan,
        state.sym_shapes,
        state.trace_extents,
        claimed,
        kept_steps=state.tile_gemm_hbm_keep,
        launch_count=len(state.tile_gemm_regions),
    )
    return PassDecision(
        "tile_cross_gemm",
        priority=40,
        matched=True,
        claimed_steps=claimed,
        detail=f"{len(state.tile_gemm_regions)} tile cross-GEMM region(s)",
        role="primary",
        cost=cost,
    )


def _run_fused_static_chain(
    state: DynamicPipelineState, claims: RegionClaimTable
) -> PassDecision:
    state.ensure_gemm_classified()
    fsc_enabled = env_flag_enabled(
        "GC_FUSED_STATIC_CHAIN", "GQC_FUSED_STATIC_CHAIN", default=True
    )
    if fsc_enabled and (
        state.fsc_use_mma or state.gemm_precision in ("fp32", "fp32_native")
    ):
        state.fsc_regions = match_fused_static_chains(
            state.plan,
            state.sym_shapes,
            state.is_dynamic_step,
            state.unbatched_gemm_steps,
            target=state.plan.target,
            excluded_steps=(
                state.csr_absorbed
                | state.mlp_absorbed
                | state.tile_gemm_absorbed
                | frozenset(state.broadcast_batched_gemms)
                | frozenset(state.run_grouped_gemms)
                | frozenset(state.row_dot_info)
                | frozenset(v[0] for v in state.row_dot_info.values())
                | frozenset(state.sparse_gemm_specs)
                | state.sparse_gemm_absorbed
                | frozenset(state.node_invariant_widths)
            ),
            uniform_constants=state.uniform_constants,
            static_offsets=state.static_offsets,
            mutable_static_steps=state.mutable_static_steps,
            output_step_set=state.output_step_set,
            sym_order=state.sym_order,
            index_target_symbols=state.index_target_symbols,
            use_mma=state.fsc_use_mma,
        )
    state.fsc_by_anchor = {r.anchor_step: r for r in state.fsc_regions}
    state.fsc_absorbed = frozenset().union(
        *(r.absorbed_steps for r in state.fsc_regions)
    )
    state.fsc_hbm_keep = frozenset(
        s for r in state.fsc_regions for s in r.hbm_output_steps
    )
    if not state.fsc_regions:
        return PassDecision(
            "fused_static_chain",
            priority=45,
            matched=False,
            detail="0 fused static chain region(s)",
            role="primary",
        )
    claimed = claims.claim(
        "fused_static_chain", state.fsc_absorbed, allow_overlap=False
    )
    state.gemm_steps = state.gemm_steps - state.fsc_absorbed
    state.unbatched_gemm_steps = state.unbatched_gemm_steps - state.fsc_absorbed
    cost = estimate_steps_cost(
        state.plan,
        state.sym_shapes,
        state.trace_extents,
        claimed,
        kept_steps=state.fsc_hbm_keep,
        launch_count=len(state.fsc_regions),
    )
    return PassDecision(
        "fused_static_chain",
        priority=45,
        matched=True,
        claimed_steps=claimed,
        detail=f"{len(state.fsc_regions)} fused static chain region(s)",
        role="primary",
        cost=cost,
    )


def _apply_nodelocal_segment_result(
    state: DynamicPipelineState, enable_fusion: bool
) -> None:
    _nls_res = segment_nodelocal_regions(
        NodeLocalSegmentContext(
            all_gemm_steps=state.all_gemm_steps,
            broadcast_batched_gemms=state.broadcast_batched_gemms,
            bss_absorbed=state.bss_absorbed,
            csr_absorbed=state.csr_absorbed,
            csr_barriers=state.csr_barriers,
            csr_hbm_keep=state.csr_hbm_keep,
            edge_sym=state.edge_sym,
            enable_node_local_fusion=enable_fusion,
            extra_ptr_inputs=state.extra_ptr_inputs,
            force_materialize_steps=state.force_materialize_steps,
            fsc_absorbed=state.fsc_absorbed,
            fsc_regions=state.fsc_regions,
            fwd_mlp_match=state.fwd_mlp_match,
            gemm_precision=state.gemm_precision,
            gemm_steps=state.gemm_steps,
            index_target_symbols=state.index_target_symbols,
            internal_smem_only=state.internal_smem_only,
            is_dynamic_step=state.is_dynamic_step,
            mlp_absorbed=state.mlp_absorbed,
            mlp_hbm_keep=state.mlp_hbm_keep,
            mlp_match=state.mlp_match,
            mutable_static_steps=state.mutable_static_steps,
            node_invariant_widths=state.node_invariant_widths,
            node_regions=state.node_regions,
            output_step_set=state.output_step_set,
            plan=state.plan,
            row_dot_info=state.row_dot_info,
            run_grouped_gemms=state.run_grouped_gemms,
            static_arena_bytes=state.static_arena_bytes,
            static_offsets=state.static_offsets,
            static_support_map=state.static_support_map,
            step_to_region=state.step_to_region,
            sym_order=state.sym_order,
            sym_shapes=state.sym_shapes,
            tile_gemm_absorbed=state.tile_gemm_absorbed,
            tile_gemm_hbm_keep=state.tile_gemm_hbm_keep,
            tile_gemm_regions=state.tile_gemm_regions,
            unbatched_gemm_steps=state.unbatched_gemm_steps,
            uniform_constants=state.uniform_constants,
        )
    )
    state._eff_nonvirt_deps = _nls_res._eff_nonvirt_deps
    state.all_consumers = _nls_res.all_consumers
    state.direct_sparse_a_info = _nls_res.direct_sparse_a_info
    state.folded_stranded_steps = _nls_res.folded_stranded_steps
    state.gemm_steps = _nls_res.gemm_steps
    state.inline_gemm_absorbed = _nls_res.inline_gemm_absorbed
    state.inline_mma_absorbed = _nls_res.inline_mma_absorbed
    state.inline_mma_budget = _nls_res.inline_mma_budget
    state.inline_simt_absorbed = _nls_res.inline_simt_absorbed
    state.inline_simt_budget = _nls_res.inline_simt_budget
    state.node_regions = _nls_res.node_regions
    state.reg_ext_dyn_in = _nls_res.reg_ext_dyn_in
    state.static_arena_bytes = _nls_res.static_arena_bytes
    state.step_to_region = _nls_res.step_to_region
    state.support_backing_sources = _nls_res.support_backing_sources
    state.support_elided_steps = _nls_res.support_elided_steps
    state.support_step_dep_overrides = _nls_res.support_step_dep_overrides
    state.unbatched_gemm_steps = _nls_res.unbatched_gemm_steps


def _run_nodelocal_fusion(
    state: DynamicPipelineState, claims: RegionClaimTable
) -> PassDecision:
    state.ensure_gemm_classified()
    state.ensure_barriers_and_virt_select()
    state.nodelocal_ran = True
    _apply_nodelocal_segment_result(state, enable_fusion=True)
    if not state.step_to_region:
        return PassDecision(
            "nodelocal_fusion",
            priority=60,
            matched=False,
            detail="0 NodeLocal region(s)",
            role="primary",
        )
    claimed = claims.claim(
        "nodelocal_fusion", state.step_to_region.keys(), allow_overlap=False
    )
    kept_outputs = frozenset().union(*(r.external_outputs for r in state.node_regions))
    max_smem = max((int(r.smem_floats) * 4 for r in state.node_regions), default=0)
    cost = estimate_steps_cost(
        state.plan,
        state.sym_shapes,
        state.trace_extents,
        claimed,
        kept_steps=kept_outputs,
        smem_bytes=max_smem,
        launch_count=len(state.node_regions),
    )
    return PassDecision(
        "nodelocal_fusion",
        priority=60,
        matched=True,
        claimed_steps=claimed,
        detail=f"{len(state.node_regions)} NodeLocal region(s)",
        role="primary",
        cost=cost,
    )


def _run_nl_scatter_epilogue(
    state: DynamicPipelineState, claims: RegionClaimTable
) -> PassDecision:
    steps = state.nl_scatter_absorbed
    if not steps:
        return PassDecision(
            "nl_scatter_epilogue",
            priority=65,
            matched=False,
            detail="0 NodeLocal scatter epilogue(s)",
            role="epilogue",
        )
    claimed = claims.claim_for_role(
        "nl_scatter_epilogue", steps, role="epilogue", strict_primary=False
    )
    cost = estimate_steps_cost(
        state.plan,
        state.sym_shapes,
        state.trace_extents,
        steps,
        launch_count=0,
    )
    return PassDecision(
        "nl_scatter_epilogue",
        priority=65,
        matched=True,
        claimed_steps=claimed,
        detail=f"{len(state.nl_scatter_epilogue)} NodeLocal scatter epilogue(s)",
        role="epilogue",
        cost=cost,
    )


def _run_fused_dot_epilogue(
    state: DynamicPipelineState, claims: RegionClaimTable
) -> PassDecision:
    steps = state.fused_dot_absorbed
    if not steps:
        return PassDecision(
            "fused_dot_epilogue",
            priority=70,
            matched=False,
            detail="0 fused dot epilogue(s)",
            role="epilogue",
        )
    claimed = claims.claim_for_role(
        "fused_dot_epilogue", steps, role="epilogue", strict_primary=False
    )
    cost = estimate_steps_cost(
        state.plan,
        state.sym_shapes,
        state.trace_extents,
        steps,
        launch_count=0,
    )
    return PassDecision(
        "fused_dot_epilogue",
        priority=70,
        matched=True,
        claimed_steps=claimed,
        detail=f"{len(state.fused_dot_by_reg)} fused dot epilogue(s)",
        role="epilogue",
        cost=cost,
    )


def _run_concat_slice_gemm_elision(
    state: DynamicPipelineState, claims: RegionClaimTable
) -> PassDecision:
    steps = set(state.concat_gemm_elided) | set(state.slice_gemm_elided)
    if not steps:
        return PassDecision(
            "concat_slice_gemm_elision",
            priority=75,
            matched=False,
            detail="0 concat, 0 slice elided",
            role="view",
        )
    claimed = claims.claim_for_role(
        "concat_slice_gemm_elision", steps, role="view", strict_primary=False
    )
    cost = estimate_steps_cost(
        state.plan,
        state.sym_shapes,
        state.trace_extents,
        steps,
        launch_count=0,
    )
    return PassDecision(
        "concat_slice_gemm_elision",
        priority=75,
        matched=True,
        claimed_steps=claimed,
        detail=(
            f"{len(state.concat_gemm_elided)} concat, "
            f"{len(state.slice_gemm_elided)} slice elided"
        ),
        role="view",
        cost=cost,
    )


def _run_interleaved_batched_gemm(
    state: DynamicPipelineState, claims: RegionClaimTable
) -> PassDecision:
    steps = state.interleaved_batched_elided
    if not steps:
        return PassDecision(
            "interleaved_batched_gemm",
            priority=80,
            matched=False,
            detail="0 interleaved GEMM step(s) elided",
            role="view",
        )
    claimed = claims.claim_for_role(
        "interleaved_batched_gemm", steps, role="view", strict_primary=False
    )
    cost = estimate_steps_cost(
        state.plan,
        state.sym_shapes,
        state.trace_extents,
        steps,
        launch_count=0,
    )
    return PassDecision(
        "interleaved_batched_gemm",
        priority=80,
        matched=True,
        claimed_steps=claimed,
        detail=f"{len(steps)} interleaved GEMM step(s) elided",
        role="view",
        cost=cost,
    )


def build_primary_fusion_pipeline() -> DynamicFusionPipeline:
    """Build the ordered primary fusion pass pipeline (strict disjoint ownership)."""
    return DynamicFusionPipeline(
        [
            DynamicFusionPass(
                "csr_edge_fusion",
                10,
                "Factorized CSR edge-map-reduce forward/backward fusion",
                _run_csr_edge_fusion,
                role="primary",
            ),
            DynamicFusionPass(
                "csr_tile_loop",
                15,
                "Register/SMEM-resident low_ir CSR macro-tile loop fusion",
                _run_csr_tile_loop,
                role="primary",
            ),
            DynamicFusionPass(
                "bilinear_spline_scatter",
                20,
                "Bilinear spline scatter/gather edge fusion",
                _run_bilinear_spline_scatter,
                role="primary",
            ),
            DynamicFusionPass(
                "edge_demat_csr",
                22,
                "General edge dematerialization and edge-GEMM CSR fusion",
                _run_edge_demat_csr,
                role="primary",
            ),
            DynamicFusionPass(
                "receiver_moment_csr",
                25,
                "Receiver-centric bilinear edge-to-node moment CSR fusion",
                _run_receiver_moment_csr,
                role="primary",
            ),
            DynamicFusionPass(
                "sparse_static_gemm",
                28,
                "Sparse immutable-weight 2D contraction specialization",
                _run_sparse_static_gemm,
                role="primary",
            ),
            DynamicFusionPass(
                "fused_mlp",
                30,
                "Fully-fused multi-layer residual MLP forward+backward kernel",
                _run_fused_mlp,
                role="primary",
            ),
            DynamicFusionPass(
                "tile_cross_gemm",
                40,
                "Two-layer cross-GEMM shared-memory tile fusion",
                _run_tile_cross_gemm,
                role="primary",
            ),
            DynamicFusionPass(
                "fused_static_chain",
                45,
                "Persistent cp.async weight-ring static contraction chain fusion",
                _run_fused_static_chain,
                role="primary",
            ),
            DynamicFusionPass(
                "nodelocal_fusion",
                60,
                "Per-row SymAxisLocal float4/SMEM subgraph fusion",
                _run_nodelocal_fusion,
                role="primary",
            ),
        ]
    )


def build_epilogue_fusion_pipeline() -> DynamicFusionPipeline:
    """Build cooperative epilogue/view passes executed after NodeLocal segmentation."""
    return DynamicFusionPipeline(
        [
            DynamicFusionPass(
                "nl_scatter_epilogue",
                65,
                "NodeLocal trailing scatter-add epilogue fusion",
                _run_nl_scatter_epilogue,
                role="epilogue",
            ),
            DynamicFusionPass(
                "fused_dot_epilogue",
                70,
                "NodeLocal trailing row-dot epilogue fusion",
                _run_fused_dot_epilogue,
                role="epilogue",
            ),
            DynamicFusionPass(
                "concat_slice_gemm_elision",
                75,
                "Zero-copy concat/slice GEMM operand elision",
                _run_concat_slice_gemm_elision,
                role="view",
            ),
            DynamicFusionPass(
                "interleaved_batched_gemm",
                80,
                "Interleaved strided-batched GEMM transpose elision",
                _run_interleaved_batched_gemm,
                role="view",
            ),
        ]
    )


def run_primary_and_epilogue_fusion_pipeline(
    state: DynamicPipelineState,
    *,
    config: FusionPassConfig,
) -> tuple[RegionClaimTable, list[PassDecision], int | None]:
    """Run primary passes (strict claims) and epilogue/view passes via DynamicFusionPipeline.

    Returns ``(claims, decisions, remaining_pass_budget)`` so the post-slot
    ``dynk_dual_and_shared_a`` pass can share the same claim table and bisection budget.
    """
    claims = RegionClaimTable()
    primary_pipe = build_primary_fusion_pipeline()
    claims, primary_decisions = primary_pipe.run(state, config=config, claims=claims)

    # Ensure structural GEMM classification, barriers, and consumer maps exist
    # even if late primary passes were disabled or bisected out.
    state.ensure_gemm_classified()
    state.ensure_barriers_and_virt_select()
    if not state.nodelocal_ran:
        _apply_nodelocal_segment_result(state, enable_fusion=False)

    # Compute remaining pass-bisection budget after primary passes.
    primary_ran = sum(
        1 for d in primary_decisions if d.status not in ("disabled", "bisected_out")
    )
    rem_budget: int | None = (
        None
        if config.max_enabled_passes is None
        else max(0, config.max_enabled_passes - primary_ran)
    )

    # Determine which of the 4 epilogue/view passes will execute under config+budget
    # so match_gemm_fusions genuinely skips disabled or bisected-out passes.
    epilogue_pipe = build_epilogue_fusion_pipeline()
    epilogue_enabled: set[str] = set()
    budget_left = rem_budget
    for fpass in epilogue_pipe.ordered_passes():
        if fpass.pass_id in config.disabled_passes:
            continue
        if budget_left is not None:
            if budget_left <= 0:
                continue
            budget_left -= 1
        epilogue_enabled.add(fpass.pass_id)

    _gfm_res = match_gemm_fusions(
        GemmFusionMatchContext(
            _STANDALONE_EXTRA_OPS=state.standalone_extra_ops,
            all_consumers=state.all_consumers,
            all_gemm_steps=state.all_gemm_steps,
            broadcast_batched_gemms=state.broadcast_batched_gemms,
            bss_absorbed=state.bss_absorbed,
            csr_absorbed=state.csr_absorbed,
            csr_hbm_keep=state.csr_hbm_keep,
            depends_on_dyn_input=state.depends_on_dyn_input,
            depends_on_runtime_input=state.depends_on_runtime_input,
            edge_sym=state.edge_sym,
            enable_node_local_fusion=state.nodelocal_ran,
            force_materialize_steps=state.force_materialize_steps,
            fsc_absorbed=state.fsc_absorbed,
            fsc_by_anchor=state.fsc_by_anchor,
            fsc_hbm_keep=state.fsc_hbm_keep,
            fsc_regions=state.fsc_regions,
            fwd_mlp_match=state.fwd_mlp_match,
            gemm_steps=state.gemm_steps,
            inline_gemm_absorbed=state.inline_gemm_absorbed,
            internal_smem_only=state.internal_smem_only,
            is_dynamic_step=state.is_dynamic_step,
            mlp_absorbed=state.mlp_absorbed,
            mlp_hbm_keep=state.mlp_hbm_keep,
            mlp_match=state.mlp_match,
            mutable_static_steps=state.mutable_static_steps,
            node_invariant_widths=state.node_invariant_widths,
            node_regions=state.node_regions,
            output_step_set=state.output_step_set,
            plan=state.plan,
            rc_moment_match=state.rc_moment_match,
            reg_ext_dyn_in=state.reg_ext_dyn_in,
            row_dot_info=state.row_dot_info,
            row_sym=state.row_sym,
            run_grouped_gemms=state.run_grouped_gemms,
            static_offsets=state.static_offsets,
            step_to_region=state.step_to_region,
            support_elided_steps=state.support_elided_steps,
            sym_ids=state.sym_ids,
            sym_shapes=state.sym_shapes,
            tile_gemm_absorbed=state.tile_gemm_absorbed,
            tile_gemm_by_anchor=state.tile_gemm_by_anchor,
            tile_gemm_hbm_keep=state.tile_gemm_hbm_keep,
            tile_gemm_regions=state.tile_gemm_regions,
            unbatched_gemm_steps=state.unbatched_gemm_steps,
            uniform_constants=state.uniform_constants,
            use_lowp_gemm=state.use_lowp_gemm,
            enable_fused_dot_epilogue=("fused_dot_epilogue" in epilogue_enabled),
            enable_concat_slice_elision=(
                "concat_slice_gemm_elision" in epilogue_enabled
            ),
            enable_interleaved_batched_gemm=(
                "interleaved_batched_gemm" in epilogue_enabled
            ),
            enable_nl_scatter_epilogue=("nl_scatter_epilogue" in epilogue_enabled),
        )
    )
    state.concat_gemm_elided = _gfm_res.concat_gemm_elided
    state.fp16_dyn_steps = _gfm_res.fp16_dyn_steps
    state.fused_dot_absorbed = _gfm_res.fused_dot_absorbed
    state.fused_dot_by_reg = _gfm_res.fused_dot_by_reg
    state.fused_dot_epilogue = _gfm_res.fused_dot_epilogue
    state.gemm_beta1_alias = _gfm_res.gemm_beta1_alias
    state.interleaved_a_src = _gfm_res.interleaved_a_src
    state.interleaved_b_src = _gfm_res.interleaved_b_src
    state.interleaved_batched_elided = _gfm_res.interleaved_batched_elided
    state.interleaved_c_alias = _gfm_res.interleaved_c_alias
    state.nl_scatter_absorbed = _gfm_res.nl_scatter_absorbed
    state.nl_scatter_by_reg = _gfm_res.nl_scatter_by_reg
    state.nl_scatter_elided_outputs = _gfm_res.nl_scatter_elided_outputs
    state.nl_scatter_epilogue = _gfm_res.nl_scatter_epilogue
    state.node_regions = _gfm_res.node_regions
    state.reg_zero_inputs = _gfm_res.reg_zero_inputs
    state.slice_gemm_elided = _gfm_res.slice_gemm_elided
    state.step_to_region = _gfm_res.step_to_region
    state.topo_invariant_steps = _gfm_res.topo_invariant_steps
    state.used_beta1_res = _gfm_res.used_beta1_res
    state.zero_add_alias = _gfm_res.zero_add_alias

    epilogue_cfg = FusionPassConfig(
        disabled_passes=config.disabled_passes,
        strict_primary_claims=config.strict_primary_claims,
        max_enabled_passes=rem_budget,
    )
    claims, epilogue_decisions = epilogue_pipe.run(
        state, config=epilogue_cfg, claims=claims
    )
    epilogue_ran = sum(
        1 for d in epilogue_decisions if d.status not in ("disabled", "bisected_out")
    )
    rem_after_epilogue: int | None = (
        None if rem_budget is None else max(0, rem_budget - epilogue_ran)
    )
    return claims, [*primary_decisions, *epilogue_decisions], rem_after_epilogue


@dataclasses.dataclass
class DynkPostSlotState:
    """Inputs and outputs for the post-slot ``dynk_dual_and_shared_a`` pass."""

    plan: typing.Any
    sym_shapes: typing.Any
    trace_extents: typing.Mapping[str, int]
    sym_order: tuple[str, ...]
    index_target_symbols: typing.Mapping[str, str] | None
    gemm_steps: frozenset[int]
    broadcast_batched_gemms: dict[int, typing.Any]
    run_grouped_gemms: dict[int, typing.Any]
    step_to_region: dict[int, typing.Any]
    dyn_slot_id: dict[int, int]
    csr_absorbed: frozenset[int]
    bss_absorbed: frozenset[int]
    mlp_absorbed: frozenset[int]
    interleaved_a_src: dict[int, int]
    interleaved_b_src: dict[int, int]
    concat_gemm_elided: dict[int, typing.Any]
    gemm_beta1_alias: dict[int, int]
    static_gemm_add_elided: set[int]
    static_gemm_add_target: dict[int, int]
    static_offsets: dict[int, int]
    fp16_dyn_steps: set[int]
    disjoint_static_zero_steps: set[int]
    batched_static_zero_ranges: dict[int, int]
    all_consumers: dict[int, set[int]]
    use_lowp_gemm: bool
    dynk_tn_size_ok: typing.Callable[[int, int], bool]

    # Outputs
    beta1_aliased_dyn_slots: set[int] = dataclasses.field(default_factory=set)
    dual_sum_dynk_partner: dict[int, int] = dataclasses.field(default_factory=dict)
    dual_sum_dynk_elided: set[int] = dataclasses.field(default_factory=set)
    ds2_meta: dict[int, tuple[int, int, int, int, SymDim]] = dataclasses.field(
        default_factory=dict
    )
    shared_a_b2_partner: dict[int, int] = dataclasses.field(default_factory=dict)
    shared_a_b2_elided: set[int] = dataclasses.field(default_factory=set)
    sb2_meta: dict[int, tuple[int, int, int, int, SymDim, int, int, int]] = (
        dataclasses.field(default_factory=dict)
    )


def _run_dynk_dual_and_shared_a(
    st: DynkPostSlotState, claims: RegionClaimTable
) -> PassDecision:
    plan = st.plan
    sym_shapes = st.sym_shapes
    st.beta1_aliased_dyn_slots = {
        st.dyn_slot_id[s_b1] for s_b1 in st.gemm_beta1_alias if s_b1 in st.dyn_slot_id
    }
    _ds2_nodes_proxy = [(s.node, s.inputs) for s in plan.steps]
    _ds2_step_sym = [_sym_product(sym_shapes[k]).sym for k in range(len(plan.steps))]
    _ds2_phase_cache: dict[str, list[int]] = {}
    _ds2_idx_targets = frozenset((st.index_target_symbols or {}).values())

    for _add_s in sorted(st.static_gemm_add_elided):
        _a_ins_d = plan.steps[_add_s].inputs
        _cands_by_sig: dict[tuple[int, int, SymDim], list[int]] = {}
        for _cg in sorted(_a_ins_d):
            if (
                _cg in st.broadcast_batched_gemms
                or _cg in st.run_grouped_gemms
                or _cg in st.step_to_region
                or _cg in st.dyn_slot_id
                or _cg in st.csr_absorbed
                or _cg in st.bss_absorbed
                or _cg in st.mlp_absorbed
                or _cg in st.interleaved_a_src
                or _cg in st.interleaved_b_src
                or plan.steps[_cg].virtual
                or plan.steps[_cg].node.spec.dtype != "float32"
            ):
                continue
            _bd_d, _md_d, _nd_d, _kd_d = _gemm_sym_dims(plan, _cg, sym_shapes)
            if not (
                _bd_d.is_static
                and _bd_d.factor == 1
                and not _kd_d.is_static
                and _kd_d.sym is not None
                and _md_d.is_static
                and _nd_d.is_static
            ):
                continue
            _kind_d = str(plan.steps[_cg].gemm)
            _sw_d = _kind_d.startswith("direct-swap-")
            _fl_d = _kind_d.removeprefix("direct-swap-").removeprefix("direct-")
            if not (_fl_d[0] == "T" and _fl_d[1] == "N"):
                continue
            _as_d, _bs_d = (
                (plan.steps[_cg].inputs[1], plan.steps[_cg].inputs[0])
                if _sw_d
                else (plan.steps[_cg].inputs[0], plan.steps[_cg].inputs[1])
            )
            if _sw_d:
                _md_d, _nd_d = _nd_d, _md_d
            _mv_d, _nv_d = int(_md_d.factor), int(_nd_d.factor)
            if not st.dynk_tn_size_ok(_mv_d, _nv_d):
                continue
            if (
                _as_d in st.concat_gemm_elided
                or _bs_d in st.concat_gemm_elided
                or _as_d not in st.dyn_slot_id
                or _bs_d not in st.dyn_slot_id
                or st.dyn_slot_id[_as_d] in st.beta1_aliased_dyn_slots
                or st.dyn_slot_id[_bs_d] in st.beta1_aliased_dyn_slots
            ):
                continue
            st.ds2_meta[_cg] = (_as_d, _bs_d, _mv_d, _nv_d, _kd_d)
            _cands_by_sig.setdefault((_mv_d, _nv_d, _kd_d), []).append(_cg)
        for (_mv_d, _nv_d, _kd_d), _cg_list in _cands_by_sig.items():
            if len(_cg_list) < 2:
                continue
            _sym_d = _kd_d.sym
            assert _sym_d is not None
            _is_low_card = (len(st.sym_order) > 1) and (_sym_d in _ds2_idx_targets)
            if not _is_low_card and _sym_d not in _ds2_phase_cache:
                _ep_d, _, _ = _compute_phases(_ds2_nodes_proxy, _ds2_step_sym, _sym_d)
                _ds2_phase_cache[_sym_d] = _ep_d
            _used_d: set[int] = set()
            for _i0, _g0_d in enumerate(_cg_list):
                if _i0 in _used_d:
                    continue
                for _i1 in range(_i0 + 1, len(_cg_list)):
                    if _i1 in _used_d:
                        continue
                    _g1_d = _cg_list[_i1]
                    if not _is_low_card:
                        _ep_s = _ds2_phase_cache[_sym_d]
                        if _ep_s[_g0_d] != _ep_s[_g1_d]:
                            continue
                    st.dual_sum_dynk_partner[_g1_d] = _g0_d
                    st.dual_sum_dynk_elided.add(_g0_d)
                    _used_d.add(_i0)
                    _used_d.add(_i1)
                    break

    for _gi in sorted(st.gemm_steps):
        if (
            _gi in st.dual_sum_dynk_partner
            or _gi in st.dual_sum_dynk_elided
            or _gi in st.broadcast_batched_gemms
            or _gi in st.run_grouped_gemms
            or _gi in st.step_to_region
            or _gi in st.dyn_slot_id
            or _gi in st.csr_absorbed
            or _gi in st.bss_absorbed
            or _gi in st.mlp_absorbed
            or plan.steps[_gi].virtual
            or plan.steps[_gi].node.spec.dtype != "float32"
        ):
            continue
        _bd, _md, _nd, _kd = _gemm_sym_dims(plan, _gi, sym_shapes)
        if not (
            _bd.is_static
            and _bd.factor == 1
            and not _kd.is_static
            and _md.is_static
            and _nd.is_static
        ):
            continue
        _kind = str(plan.steps[_gi].gemm)
        _sw = _kind.startswith("direct-swap-")
        _fl = _kind.removeprefix("direct-swap-").removeprefix("direct-")
        if not (_fl[0] == "T" and _fl[1] == "N"):
            continue
        _as, _bs = (
            (plan.steps[_gi].inputs[1], plan.steps[_gi].inputs[0])
            if _sw
            else (plan.steps[_gi].inputs[0], plan.steps[_gi].inputs[1])
        )
        if _sw:
            _md, _nd = _nd, _md
        if (
            _as in st.concat_gemm_elided
            or _bs in st.concat_gemm_elided
            or _as not in st.dyn_slot_id
            or _bs not in st.dyn_slot_id
        ):
            continue
        _mv, _nv = int(_md.factor), int(_nd.factor)
        _is_wide_b2 = 16 <= _mv <= 64 and 8 <= _nv <= 64 and (_nv % 8 == 0)
        _is_narrow_b2 = (
            (not _is_wide_b2)
            and 4 <= _mv <= 32
            and (_mv % 4 == 0)
            and 4 <= _nv <= 8
            and (_nv % 4 == 0)
        )
        if not (_is_wide_b2 or _is_narrow_b2):
            continue
        _cout = st.static_gemm_add_target.get(_gi, _gi)
        if _cout not in st.static_offsets:
            continue
        st.sb2_meta[_gi] = (
            _as,
            _bs,
            _mv,
            _nv,
            _kd,
            _cout,
            int(_bs in st.fp16_dyn_steps),
            int(_is_narrow_b2),
        )
    _sb2_by_a: dict[tuple[int, SymDim, int, int, int], list[int]] = {}
    for _gi, (_as, _bs, _mv, _nv, _kd, _cout, _blp, _is_nr_b2) in st.sb2_meta.items():
        _sb2_by_a.setdefault((_as, _kd, _mv, _blp, _is_nr_b2), []).append(_gi)
    for _glist in _sb2_by_a.values():
        if len(_glist) < 2:
            continue
        _used_idx: set[int] = set()
        for _idx0, _g0 in enumerate(_glist):
            if _idx0 in _used_idx:
                continue
            _as0, _bs0, _mv0, _nv0, _kd0, _cout0, _blp0, _is_nr0 = st.sb2_meta[_g0]
            for _idx1 in range(_idx0 + 1, len(_glist)):
                if _idx1 in _used_idx:
                    continue
                _g1 = _glist[_idx1]
                _as1, _bs1, _mv1, _nv1, _kd1, _cout1, _blp1, _is_nr1 = st.sb2_meta[_g1]
                if _is_nr0:
                    if _nv0 + _nv1 > 16:
                        continue
                else:
                    if _nv0 + _nv1 > 128:
                        continue
                    if st.use_lowp_gemm and (_nv0 + _nv1) > 64 and _mv0 > 32:
                        continue
                if _cout0 == _cout1:
                    continue
                if _bs1 >= _g0:
                    continue
                if _cout1 not in st.disjoint_static_zero_steps:
                    continue
                if any(
                    _g0 <= _cu < _g1
                    for _cu in st.all_consumers.get(_cout1, ())
                    if _cu >= 0
                ):
                    continue
                st.batched_static_zero_ranges[st.static_offsets[_cout1]] = (
                    _mv1 * _nv1 * 4
                )
                if _cout0 in st.disjoint_static_zero_steps:
                    st.batched_static_zero_ranges[st.static_offsets[_cout0]] = (
                        _mv0 * _nv0 * 4
                    )
                st.shared_a_b2_partner[_g0] = _g1
                st.shared_a_b2_elided.add(_g1)
                _used_idx.add(_idx0)
                _used_idx.add(_idx1)
                break

    steps = st.dual_sum_dynk_elided | st.shared_a_b2_elided
    if not steps:
        return PassDecision(
            "dynk_dual_and_shared_a",
            priority=85,
            matched=False,
            detail="0 dual-sum, 0 shared-A b2",
            role="epilogue",
        )
    claimed = claims.claim_for_role(
        "dynk_dual_and_shared_a", steps, role="epilogue", strict_primary=False
    )
    cost = estimate_steps_cost(
        st.plan,
        st.sym_shapes,
        st.trace_extents,
        steps,
        launch_count=0,
    )
    return PassDecision(
        "dynk_dual_and_shared_a",
        priority=85,
        matched=True,
        claimed_steps=claimed,
        detail=(
            f"{len(st.dual_sum_dynk_elided)} dual-sum, "
            f"{len(st.shared_a_b2_elided)} shared-A b2"
        ),
        role="epilogue",
        cost=cost,
    )


def run_post_slot_dynk_fusion_pass(
    st: DynkPostSlotState,
    *,
    claims: RegionClaimTable,
    disabled_passes: frozenset[str],
    remaining_budget: int | None,
) -> list[PassDecision]:
    """Execute the post-slot ``dynk_dual_and_shared_a`` pass through DynamicFusionPipeline."""
    st.beta1_aliased_dyn_slots = {
        st.dyn_slot_id[s_b1] for s_b1 in st.gemm_beta1_alias if s_b1 in st.dyn_slot_id
    }
    pipe = DynamicFusionPipeline(
        [
            DynamicFusionPass(
                "dynk_dual_and_shared_a",
                85,
                "Dynamic-K dual-sum and shared-A dual-output GEMM fusion",
                _run_dynk_dual_and_shared_a,
                role="epilogue",
            )
        ]
    )
    cfg = FusionPassConfig(
        disabled_passes=disabled_passes,
        strict_primary_claims=True,
        max_enabled_passes=remaining_budget,
    )
    _, decisions = pipe.run(st, config=cfg, claims=claims)
    return decisions


def resolve_fp32_tc_mlp_env() -> str:
    """Read the FP32 Tensor Core MLP policy environment flag."""
    return (
        (env_get("GC_FP32_TC_MLP", "GQC_FP32_TC_MLP", default="auto") or "auto")
        .strip()
        .lower()
    )


__all__ = [
    "DynamicPipelineState",
    "DynkPostSlotState",
    "build_epilogue_fusion_pipeline",
    "build_primary_fusion_pipeline",
    "estimate_steps_cost",
    "resolve_fp32_tc_mlp_env",
    "run_post_slot_dynk_fusion_pass",
    "run_primary_and_epilogue_fusion_pipeline",
]
