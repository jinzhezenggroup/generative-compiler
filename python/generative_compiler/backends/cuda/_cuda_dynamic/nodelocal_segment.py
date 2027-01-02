"""NodeLocal per-node region discovery, merging, remat splitting, and inline GEMM matching.

Extracted from :mod:`generative_compiler.tensor.cuda_resident_dynamic_emit` so
per-node fusion segmentation, structural support elision, inline MMA/SIMT GEMM
absorption, and cross-region rematerialization planning live in a dedicated module.
"""

from __future__ import annotations

import dataclasses
import math
import typing

from ....backends.cpu.cpu_resident_emit import _accumulation_dtype
from ....ir.dynamic_symbolic import _sym_product
from ..cuda_resident_dynamic_plan import (
    _collect_virtual_deps,
    _find_region_structural_cse,
    _is_node_local_step,
    _is_pure_vec_ew_step,
    _leading_sym_axis,
    _NodeLocalRegion,
    _nonlead_sym_layout,
    _pack_smem_intervals,
    _plan_node_local_regions,
)
from .nodelocal_inline_mma import (
    InlineMmaBudget,
    InlineMmaGemmSpec,
    match_inline_mma_gemms,
)
from .nodelocal_inline_simt import (
    InlineSimtBudget,
    InlineSimtGemmSpec,
    match_inline_simt_gemms,
)

if typing.TYPE_CHECKING:
    from ....opt.static_support import StaticSupport


@dataclasses.dataclass
class NodeLocalSegmentContext:
    """Explicit inputs for :func:`segment_nodelocal_regions`."""

    all_gemm_steps: typing.Any
    broadcast_batched_gemms: typing.Any
    bss_absorbed: typing.Any
    csr_absorbed: typing.Any
    csr_barriers: typing.Any
    csr_hbm_keep: typing.Any
    edge_sym: typing.Any
    enable_node_local_fusion: typing.Any
    extra_ptr_inputs: typing.Any
    force_materialize_steps: typing.Any
    fsc_absorbed: typing.Any
    fsc_regions: typing.Any
    fwd_mlp_match: typing.Any
    gemm_precision: typing.Any
    gemm_steps: typing.Any
    index_target_symbols: typing.Any
    internal_smem_only: typing.Any
    is_dynamic_step: typing.Any
    mlp_absorbed: typing.Any
    mlp_hbm_keep: typing.Any
    mlp_match: typing.Any
    mutable_static_steps: typing.Any
    node_invariant_widths: typing.Any
    node_regions: typing.Any
    output_step_set: typing.Any
    plan: typing.Any
    row_dot_info: typing.Any
    run_grouped_gemms: typing.Any
    static_arena_bytes: typing.Any
    static_offsets: typing.Any
    static_support_map: typing.Any
    step_to_region: typing.Any
    sym_order: typing.Any
    sym_shapes: typing.Any
    tile_gemm_absorbed: typing.Any
    tile_gemm_hbm_keep: typing.Any
    tile_gemm_regions: typing.Any
    unbatched_gemm_steps: typing.Any
    uniform_constants: typing.Any


@dataclasses.dataclass
class NodeLocalSegmentResult:
    """Outputs produced by :func:`segment_nodelocal_regions`."""

    _eff_nonvirt_deps: typing.Any
    all_consumers: typing.Any
    direct_sparse_a_info: typing.Any
    folded_stranded_steps: typing.Any
    gemm_steps: typing.Any
    inline_gemm_absorbed: typing.Any
    inline_mma_absorbed: typing.Any
    inline_mma_budget: typing.Any
    inline_simt_absorbed: typing.Any
    inline_simt_budget: typing.Any
    node_regions: typing.Any
    reg_ext_dyn_in: typing.Any
    static_arena_bytes: typing.Any
    step_to_region: typing.Any
    support_backing_sources: typing.Any
    support_elided_steps: typing.Any
    support_step_dep_overrides: typing.Any
    unbatched_gemm_steps: typing.Any


def segment_nodelocal_regions(
    ctx: NodeLocalSegmentContext,
) -> NodeLocalSegmentResult:
    """Discover, merge, optimize, and split NodeLocal fusion regions."""
    all_gemm_steps = ctx.all_gemm_steps
    broadcast_batched_gemms = ctx.broadcast_batched_gemms
    bss_absorbed = ctx.bss_absorbed
    csr_absorbed = ctx.csr_absorbed
    csr_barriers = ctx.csr_barriers
    csr_hbm_keep = ctx.csr_hbm_keep
    edge_sym = ctx.edge_sym
    enable_node_local_fusion = ctx.enable_node_local_fusion
    extra_ptr_inputs = ctx.extra_ptr_inputs
    force_materialize_steps = ctx.force_materialize_steps
    fsc_absorbed = ctx.fsc_absorbed
    fsc_regions = ctx.fsc_regions
    fsc_hbm_keep = frozenset(s for _fscr in fsc_regions for s in _fscr.hbm_output_steps)
    fwd_mlp_match = ctx.fwd_mlp_match
    gemm_precision = ctx.gemm_precision
    gemm_steps = ctx.gemm_steps
    index_target_symbols = ctx.index_target_symbols
    internal_smem_only = ctx.internal_smem_only
    is_dynamic_step = ctx.is_dynamic_step
    mlp_absorbed = ctx.mlp_absorbed
    mlp_hbm_keep = ctx.mlp_hbm_keep
    mlp_match = ctx.mlp_match
    mutable_static_steps = ctx.mutable_static_steps
    node_invariant_widths = ctx.node_invariant_widths
    node_regions = ctx.node_regions
    output_step_set = ctx.output_step_set
    plan = ctx.plan
    row_dot_info = ctx.row_dot_info
    run_grouped_gemms = ctx.run_grouped_gemms
    static_arena_bytes = ctx.static_arena_bytes
    static_offsets = ctx.static_offsets
    static_support_map = ctx.static_support_map
    step_to_region = ctx.step_to_region
    sym_order = ctx.sym_order
    sym_shapes = ctx.sym_shapes
    tile_gemm_absorbed = ctx.tile_gemm_absorbed
    tile_gemm_hbm_keep = ctx.tile_gemm_hbm_keep
    tile_gemm_regions = ctx.tile_gemm_regions
    unbatched_gemm_steps = ctx.unbatched_gemm_steps
    uniform_constants = ctx.uniform_constants
    direct_sparse_a_info: dict[
        int, tuple[int, bool, StaticSupport, tuple[int, ...]]
    ] = {}
    support_step_dep_overrides: dict[int, tuple[int, ...]] = {}
    support_backing_sources: frozenset[int] = frozenset()
    support_elided_steps: frozenset[int] = frozenset()
    inline_mma_budget: InlineMmaBudget | None = None
    inline_simt_budget: InlineSimtBudget | None = None
    if enable_node_local_fusion:
        raw_regions: list[_NodeLocalRegion] = []
        base_region_absorbed = (
            csr_absorbed
            | mlp_absorbed
            | tile_gemm_absorbed
            | fsc_absorbed
            | frozenset(node_invariant_widths)
            | frozenset(row_dot_info)
        )
        # Collect ONLY true live boundary inputs consumed by absorbed fused kernels
        # (avoiding dead internal intermediates inside csr_absorbed / mlp_absorbed).
        absorbed_boundary_ins: set[int] = set()
        if mlp_match is not None:
            absorbed_boundary_ins.add(mlp_match.x_step)
            if mlp_match.e_bias_step is not None:
                absorbed_boundary_ins.add(mlp_match.e_bias_step)
        elif fwd_mlp_match is not None:
            absorbed_boundary_ins.add(fwd_mlp_match.x_step)
        for _tgr in tile_gemm_regions:
            absorbed_boundary_ins.add(_tgr.gemm1.in_step)
            for _ei in _tgr.pointwise.ext_inputs:
                if _ei not in base_region_absorbed:
                    absorbed_boundary_ins.add(_ei)
        for _fscr in fsc_regions:
            for _ei in _fscr.ext_dyn_inputs:
                if _ei not in base_region_absorbed:
                    absorbed_boundary_ins.add(_ei)
        for i_niw in frozenset(node_invariant_widths) | frozenset(row_dot_info):
            if i_niw in csr_absorbed or i_niw in mlp_absorbed:
                continue
            for d in (i_niw, *_collect_virtual_deps(plan, i_niw)):
                for ch in plan.steps[d].inputs:
                    if not plan.steps[ch].virtual and ch not in base_region_absorbed:
                        absorbed_boundary_ins.add(ch)

        # Static-support direct source-backed sparse contractions:
        # For any NodeLocal-eligible 3D float32 NN/TN einsum whose sparse operand A
        # has exact affine StaticSupport backed by compact materialized source(s),
        # bypass the dense sparse-assembly chain (concat/gather/scatter_add/transpose)
        # and dead-code-elide any assembly steps that become unreferenced.
        def _unwrap_b_candidate(
            ch_raw: int, reg_sym_c: str, expected_elems: int
        ) -> int | None:
            cur = ch_raw
            while plan.steps[cur].virtual:
                nd_c = plan.steps[cur].node
                if (
                    nd_c.op in ("reshape", "stop_gradient")
                    and len(plan.steps[cur].inputs) == 1
                ):
                    cur = plan.steps[cur].inputs[0]
                else:
                    return None
            sh_c = sym_shapes[cur]
            if (
                sh_c
                and sh_c[0].sym == reg_sym_c
                and sh_c[0].factor == 1
                and all(d.is_static for d in sh_c[1:])
                and math.prod(int(d.factor) for d in sh_c[1:]) == expected_elems
                and plan.steps[cur].node.spec.dtype == "float32"
                and cur not in base_region_absorbed
            ):
                return cur
            return None

        bypassed_a_roots: set[int] = set()
        backing_src_set: set[int] = set()
        for s_ds, st_ds in enumerate(plan.steps):
            if (
                st_ds.virtual
                or s_ds in base_region_absorbed
                or s_ds in all_gemm_steps
                or st_ds.node.op != "einsum"
                or len(st_ds.inputs) != 2
                or st_ds.node.spec.dtype != "float32"
                or _accumulation_dtype(plan, s_ds) != "float32"
            ):
                continue
            sh_ds = sym_shapes[s_ds]
            if not (
                len(sh_ds) == 3
                and sh_ds[0].sym is not None
                and sh_ds[0].factor == 1
                and sh_ds[1].is_static
                and sh_ds[2].is_static
            ):
                continue
            reg_sym_ds = sh_ds[0].sym
            if not _is_node_local_step(
                plan,
                s_ds,
                sym_shapes,
                uniform_constants,
                base_region_absorbed,
                all_gemm_steps,
                reg_sym_ds,
            ):
                continue
            m_ds, n_ds = int(sh_ds[1].factor), int(sh_ds[2].factor)
            if not (4 <= m_ds <= 48 and 16 <= n_ds and m_ds * n_ds >= 64):
                continue
            a_ds = st_ds.node.attrs
            out_lbls_ds = tuple(a_ds["output"])
            if len(out_lbls_ds) != 3:
                continue
            m_lbl_ds, n_lbl_ds = out_lbls_ds[1], out_lbls_ds[2]
            in0_ds, in1_ds = st_ds.inputs
            l0_ds, l1_ds = tuple(a_ds["labels"][0]), tuple(a_ds["labels"][1])
            sh0_ds, sh1_ds = sym_shapes[in0_ds], sym_shapes[in1_ds]
            if not (
                len(l0_ds) == 3
                and len(l1_ds) == 3
                and l0_ds[0] == out_lbls_ds[0]
                and l1_ds[0] == out_lbls_ds[0]
                and sh0_ds[0].sym == reg_sym_ds
                and sh0_ds[0].factor == 1
                and sh1_ds[0].sym == reg_sym_ds
                and sh1_ds[0].factor == 1
                and sh0_ds[1].is_static
                and sh0_ds[2].is_static
                and sh1_ds[1].is_static
                and sh1_ds[2].is_static
            ):
                continue
            a_pos_ds: int | None = None
            a_raw_ds = -1
            b_raw_ds = -1
            a_trans_ds = False
            k_ds = 0
            if l1_ds[2] == n_lbl_ds and l1_ds[1] not in out_lbls_ds:
                k_lbl_ds = l1_ds[1]
                if l0_ds[1] == m_lbl_ds and l0_ds[2] == k_lbl_ds:
                    a_pos_ds, a_raw_ds, b_raw_ds, a_trans_ds, k_ds = (
                        0,
                        in0_ds,
                        in1_ds,
                        False,
                        int(sh1_ds[1].factor),
                    )
                elif l0_ds[1] == k_lbl_ds and l0_ds[2] == m_lbl_ds:
                    a_pos_ds, a_raw_ds, b_raw_ds, a_trans_ds, k_ds = (
                        0,
                        in0_ds,
                        in1_ds,
                        True,
                        int(sh1_ds[1].factor),
                    )
            elif l0_ds[2] == n_lbl_ds and l0_ds[1] not in out_lbls_ds:
                k_lbl_ds = l0_ds[1]
                if l1_ds[1] == m_lbl_ds and l1_ds[2] == k_lbl_ds:
                    a_pos_ds, a_raw_ds, b_raw_ds, a_trans_ds, k_ds = (
                        1,
                        in1_ds,
                        in0_ds,
                        False,
                        int(sh0_ds[1].factor),
                    )
                elif l1_ds[1] == k_lbl_ds and l1_ds[2] == m_lbl_ds:
                    a_pos_ds, a_raw_ds, b_raw_ds, a_trans_ds, k_ds = (
                        1,
                        in1_ds,
                        in0_ds,
                        True,
                        int(sh0_ds[1].factor),
                    )
            if a_pos_ds is None or not (4 <= k_ds <= 48):
                continue
            if _unwrap_b_candidate(b_raw_ds, reg_sym_ds, k_ds * n_ds) is None:
                continue
            sup_ds = static_support_map.get(a_raw_ds)
            if sup_ds is None:
                continue
            if not (
                (
                    sup_ds.sym is None
                    or (sup_ds.sym == reg_sym_ds and sup_ds.sym_ax == 0)
                )
                and len(sup_ds.entries) == m_ds * k_ds
            ):
                continue
            if not all(e is not None and len(e.terms) <= 2 for e in sup_ds.entries):
                continue
            nnz_ds = sum(1 for e in sup_ds.entries if e is not None and not e.is_zero)
            srcs_ds = tuple(sorted(sup_ds.source_ids()))
            if len(srcs_ds) > 8:
                continue
            if a_raw_ds in srcs_ds:
                continue
            srcs_ok = True
            total_src_w = 0
            for src_id in srcs_ds:
                st_src = plan.steps[src_id]
                if (
                    st_src.virtual
                    or st_src.node.spec.dtype != "float32"
                    or (
                        src_id in base_region_absorbed
                        and src_id not in tile_gemm_hbm_keep
                        and src_id not in fsc_hbm_keep
                    )
                ):
                    srcs_ok = False
                    break
                if (
                    src_id in uniform_constants
                    or src_id in static_offsets
                    or (
                        is_dynamic_step[src_id]
                        and _leading_sym_axis(sym_shapes[src_id], reg_sym_ds)
                        is not None
                    )
                ):
                    total_src_w += int(_sym_product(sym_shapes[src_id]).factor)
                else:
                    srcs_ok = False
                    break
            if not srcs_ok:
                continue
            if not (nnz_ds <= int(0.75 * m_ds * k_ds) or total_src_w < m_ds * k_ds):
                continue
            direct_sparse_a_info[s_ds] = (a_pos_ds, a_trans_ds, sup_ds, srcs_ds)
            support_step_dep_overrides[s_ds] = (b_raw_ds, *srcs_ds)
            bypassed_a_roots.add(a_raw_ds)
            backing_src_set.update(srcs_ds)

        if direct_sparse_a_info:
            support_backing_sources = frozenset(backing_src_set)
            # Collect candidate assembly steps reachable backward from bypassed
            # sparse A operands (stopping at backing sources / inputs / constants).
            bypassed_anc: set[int] = set()
            anc_stk = list(bypassed_a_roots)
            while anc_stk:
                cur_a = anc_stk.pop()
                if (
                    cur_a in bypassed_anc
                    or cur_a in backing_src_set
                    or cur_a in base_region_absorbed
                    or plan.steps[cur_a].node.op in ("input", "constant")
                ):
                    continue
                bypassed_anc.add(cur_a)
                for ch_a in plan.steps[cur_a].inputs:
                    if ch_a not in bypassed_anc:
                        anc_stk.append(ch_a)
            raw_cons_ds: dict[int, set[int]] = {
                idx_d: set() for idx_d in range(len(plan.steps))
            }
            for idx_d, st_d in enumerate(plan.steps):
                if (
                    (st_d.virtual and idx_d not in csr_hbm_keep)
                    or idx_d in csr_absorbed
                    or idx_d in mlp_absorbed
                    or idx_d in uniform_constants
                ):
                    continue
                if idx_d in support_step_dep_overrides:
                    for ch_d in support_step_dep_overrides[idx_d]:
                        if not plan.steps[ch_d].virtual:
                            raw_cons_ds[ch_d].add(idx_d)
                        else:
                            for dv_d in (ch_d, *_collect_virtual_deps(plan, ch_d)):
                                for ch_dv in plan.steps[dv_d].inputs:
                                    if not plan.steps[ch_dv].virtual:
                                        raw_cons_ds[ch_dv].add(idx_d)
                else:
                    for dv_d in (idx_d, *_collect_virtual_deps(plan, idx_d)):
                        for ch_d in plan.steps[dv_d].inputs:
                            if not plan.steps[ch_d].virtual:
                                raw_cons_ds[ch_d].add(idx_d)
            protected_ds = (
                set(output_step_set)
                | set(csr_hbm_keep)
                | set(mlp_hbm_keep)
                | set(force_materialize_steps)
                | set(all_gemm_steps)
                | set(base_region_absorbed)
                | set(absorbed_boundary_ins)
                | backing_src_set
            )
            elided_ds: set[int] = set()
            for u_a in sorted(bypassed_anc, reverse=True):
                if u_a in protected_ds or plan.steps[u_a].virtual:
                    continue
                if raw_cons_ds[u_a].issubset(elided_ds):
                    elided_ds.add(u_a)
            support_elided_steps = frozenset(elided_ds)

        region_absorbed = base_region_absorbed | support_elided_steps
        region_barriers = set(csr_barriers) | set(row_dot_info)
        if mlp_match is not None:
            region_barriers.add(mlp_match.anchor_step)
        elif fwd_mlp_match is not None:
            region_barriers.add(fwd_mlp_match.anchor_step)
        for _tgr in tile_gemm_regions:
            region_barriers.add(_tgr.anchor_step)
        for _fscr in fsc_regions:
            region_barriers.add(_fscr.anchor_step)
        inline_mma_budget = InlineMmaBudget.from_target(plan.target)
        inline_simt_budget = InlineSimtBudget.from_target(plan.target)
        inline_mma_candidates: dict[int, InlineMmaGemmSpec] = {}
        inline_simt_candidates: dict[int, InlineSimtGemmSpec] = {}
        _inline_gemm_excl = (
            region_absorbed
            | frozenset(region_barriers)
            | frozenset(broadcast_batched_gemms)
            | frozenset(run_grouped_gemms)
            | frozenset(node_invariant_widths)
        )
        if (
            gemm_precision in ("bf16", "fp16", "fp16_fast")
            and enable_node_local_fusion
            and inline_mma_budget.supported
        ):
            inline_mma_candidates = match_inline_mma_gemms(
                plan,
                sym_shapes,
                is_dynamic_step,
                unbatched_gemm_steps,
                budget=inline_mma_budget,
                excluded_steps=_inline_gemm_excl,
                static_offsets=static_offsets,
                mutable_static_steps=mutable_static_steps,
                sym_order=sym_order,
                index_target_symbols=index_target_symbols,
            )
        elif (
            gemm_precision in ("fp32", "fp32_native")
            and enable_node_local_fusion
            and inline_simt_budget.supported
        ):
            inline_simt_candidates = match_inline_simt_gemms(
                plan,
                sym_shapes,
                is_dynamic_step,
                unbatched_gemm_steps,
                budget=inline_simt_budget,
                excluded_steps=_inline_gemm_excl,
                static_offsets=static_offsets,
                mutable_static_steps=mutable_static_steps,
                sym_order=sym_order,
                index_target_symbols=index_target_symbols,
            )
        inline_gemm_candidates: typing.Mapping[
            int, InlineMmaGemmSpec | InlineSimtGemmSpec
        ] = inline_mma_candidates if inline_mma_candidates else inline_simt_candidates
        nl_dep_overrides: dict[int, tuple[int, ...]] = dict(support_step_dep_overrides)
        nl_no_inline: set[int] = set(support_backing_sources)
        for _g_im, _sp_im in inline_gemm_candidates.items():
            nl_dep_overrides[_g_im] = (_sp_im.a_base_step,)
            nl_no_inline.add(_g_im)
            nl_no_inline.add(_sp_im.a_base_step)
        if inline_mma_candidates:
            _inline_gemm_max_smf = inline_mma_budget.max_smem_floats_for(
                inline_mma_budget.max_r, inline_mma_budget.max_n
            )
            _inline_gemm_single_smf = inline_mma_budget.max_smem_floats_for(
                inline_mma_budget.max_r,
                inline_mma_budget.max_n,
                single_gemm=True,
            )
        elif inline_simt_candidates:
            _simt_max_r_cand = max(sp.r_sub for sp in inline_simt_candidates.values())
            _simt_max_n_cand = max(sp.n_dim for sp in inline_simt_candidates.values())
            _inline_gemm_max_smf = inline_simt_budget.max_smem_floats_for(
                _simt_max_r_cand, _simt_max_n_cand
            )
            _inline_gemm_single_smf = inline_simt_budget.max_smem_floats_for(
                _simt_max_r_cand,
                _simt_max_n_cand,
                single_gemm=True,
            )
        else:
            _inline_gemm_max_smf = 0
            _inline_gemm_single_smf = 0
        for axis_sym in sym_order:
            axis_inline_steps = frozenset(
                g for g, sp in inline_gemm_candidates.items() if sp.sym_name == axis_sym
            )
            raw_regions.extend(
                _plan_node_local_regions(
                    plan,
                    sym_shapes,
                    uniform_constants,
                    region_absorbed,
                    all_gemm_steps,
                    axis_sym,
                    barriers=frozenset(region_barriers),
                    force_materialize=frozenset(csr_hbm_keep),
                    absorbed_boundary_inputs=frozenset(absorbed_boundary_ins),
                    step_dep_overrides=nl_dep_overrides or None,
                    no_inline_steps=frozenset(nl_no_inline),
                    inline_mma_steps=axis_inline_steps,
                    inline_mma_max_smem_floats=_inline_gemm_max_smf,
                    inline_mma_single_max_smem_floats=_inline_gemm_single_smf,
                )
            )
        # Barrier-aware NodeLocal output partitioning:
        # When a multi-output NodeLocal region produces both tiny early outputs
        # (<=16 floats) feeding an immediate cross-symbol reduction barrier
        # (e.g. scatter_add / indexed_max / segment_sum) AND wide late outputs
        # (>=64 floats) consumed strictly AFTER that reduction barrier, fusing
        # both into one kernel hoists the wide outputs across the barrier and
        # forces them out of post-barrier L2 chunking into full-size HBM buffers.
        # Split such regions cleanly into an early pre-barrier slice and a late
        # slice so ALAP phase scheduling sinks the wide outputs into L2 chunks.
        _CROSS_RED_BARRIER_OPS = frozenset(
            (
                "runtime_indexed_scatter_add",
                "runtime_indexed_max",
                "runtime_segment_sum",
                "runtime_cartesian_scatter_add",
            )
        )
        _split_raw_cons: dict[int, set[int]] = {
            idx_c: set() for idx_c in range(len(plan.steps))
        }
        _cross_red_steps: list[int] = []
        for idx_c, st_c in enumerate(plan.steps):
            if (
                (st_c.virtual and idx_c not in csr_hbm_keep)
                or idx_c in region_absorbed
                or idx_c in uniform_constants
            ):
                continue
            if st_c.node.op in _CROSS_RED_BARRIER_OPS:
                _cross_red_steps.append(idx_c)
            if idx_c in support_step_dep_overrides:
                for ch_c in support_step_dep_overrides[idx_c]:
                    if not plan.steps[ch_c].virtual:
                        _split_raw_cons[ch_c].add(idx_c)
                    else:
                        for dv_c in (ch_c, *_collect_virtual_deps(plan, ch_c)):
                            for ch_vc in plan.steps[dv_c].inputs:
                                if not plan.steps[ch_vc].virtual:
                                    _split_raw_cons[ch_vc].add(idx_c)
            else:
                for dv_c in (idx_c, *_collect_virtual_deps(plan, idx_c)):
                    for ch_vc in plan.steps[dv_c].inputs:
                        if not plan.steps[ch_vc].virtual:
                            _split_raw_cons[ch_vc].add(idx_c)
        for _tgr_s in tile_gemm_regions:
            _split_raw_cons[_tgr_s.gemm1.in_step].add(_tgr_s.anchor_step)
            for _ei_s in _tgr_s.pointwise.ext_inputs:
                _split_raw_cons[_ei_s].add(_tgr_s.anchor_step)
        for _fscr_s in fsc_regions:
            for _ei_s in _fscr_s.ext_dyn_inputs:
                _split_raw_cons[_ei_s].add(_fscr_s.anchor_step)
        for _out_s in output_step_set:
            _split_raw_cons[_out_s].add(len(plan.steps))

        if _cross_red_steps:
            _partitioned_regions: list[_NodeLocalRegion] = []
            for r in raw_regions:
                if (
                    r.is_vec_ew
                    or len(r.external_outputs) < 2
                    or len(r.steps) < 3
                    or any(s in inline_gemm_candidates for s in r.steps)
                ):
                    _partitioned_regions.append(r)
                    continue
                r_set = set(r.steps)
                out_min_c: dict[int, int] = {}
                for o_s in r.external_outputs:
                    ext_cs = [c for c in _split_raw_cons[o_s] if c not in r_set]
                    out_min_c[o_s] = min(ext_cs) if ext_cs else len(plan.steps)
                lo_c = min(out_min_c.values())
                hi_c = max(out_min_c.values())
                # Find the earliest cross-symbol reduction barrier strictly separating
                # tiny early outputs from wide late outputs.
                chosen_barrier: int | None = None
                for b_s in _cross_red_steps:
                    if b_s <= r.steps[-1]:
                        continue
                    if b_s >= hi_c:
                        break
                    if b_s < lo_c:
                        continue
                    o_early = {o for o, mc in out_min_c.items() if mc <= b_s}
                    o_late = {o for o, mc in out_min_c.items() if mc > b_s}
                    if not o_early or not o_late:
                        continue
                    # Require at least one early output to directly feed this barrier.
                    if not any(b_s in _split_raw_cons[o] for o in o_early):
                        continue
                    w_early = sum(
                        int(_sym_product(sym_shapes[o]).factor) for o in o_early
                    )
                    w_late = sum(
                        int(_sym_product(sym_shapes[o]).factor) for o in o_late
                    )
                    if w_early <= 16 and w_late >= 64:
                        chosen_barrier = b_s
                        break
                if chosen_barrier is None:
                    _partitioned_regions.append(r)
                    continue
                o_early = {o for o, mc in out_min_c.items() if mc <= chosen_barrier}
                o_late = {o for o, mc in out_min_c.items() if mc > chosen_barrier}
                # Compute internal backward closure of O_early within r_set.
                s_early_set: set[int] = set(o_early)
                stk_e = list(o_early)
                while stk_e:
                    cur_e = stk_e.pop()
                    deps_e = (
                        support_step_dep_overrides[cur_e]
                        if cur_e in support_step_dep_overrides
                        else (
                            ch_e
                            for dv_e in (cur_e, *_collect_virtual_deps(plan, cur_e))
                            for ch_e in plan.steps[dv_e].inputs
                            if not plan.steps[ch_e].virtual
                        )
                    )
                    for ch_e in deps_e:
                        if ch_e in r_set and ch_e not in s_early_set:
                            s_early_set.add(ch_e)
                            stk_e.append(ch_e)
                s_late_steps = [s for s in r.steps if s not in s_early_set]
                if not s_late_steps:
                    _partitioned_regions.append(r)
                    continue
                # Any step in S_early consumed by S_late becomes a small external output
                # of S_early; abort split if that interface is wide (> 16 floats).
                s_shared: set[int] = set()
                for s_l in s_late_steps:
                    deps_l = (
                        support_step_dep_overrides[s_l]
                        if s_l in support_step_dep_overrides
                        else (
                            ch_l
                            for dv_l in (s_l, *_collect_virtual_deps(plan, s_l))
                            for ch_l in plan.steps[dv_l].inputs
                            if not plan.steps[ch_l].virtual
                        )
                    )
                    for ch_l in deps_l:
                        if ch_l in s_early_set:
                            s_shared.add(ch_l)
                w_shared = sum(
                    int(_sym_product(sym_shapes[s]).factor) for s in s_shared
                )
                if w_shared > 16:
                    _partitioned_regions.append(r)
                    continue
                s_early_steps = [s for s in r.steps if s in s_early_set]
                s_late_set = set(s_late_steps)

                # Causal invariant: each NodeLocal region launches at its first step
                # `sub[0]` in topological plan order. Reject the split if either
                # sub-region depends on any non-virtual step produced at or after
                # its own launch step `sub[0]` outside itself (which would read an
                # uninitialized slot before its producer runs).
                def _causal_sub_ok(sub_steps: list[int], sub_set: set[int]) -> bool:
                    if not sub_steps:
                        return True
                    sub_start = sub_steps[0]
                    for s_k in sub_steps:
                        deps_k = (
                            support_step_dep_overrides[s_k]
                            if s_k in support_step_dep_overrides
                            else (
                                ch_k
                                for dv_k in (s_k, *_collect_virtual_deps(plan, s_k))
                                for ch_k in plan.steps[dv_k].inputs
                                if not plan.steps[ch_k].virtual
                            )
                        )
                        for ch_k in deps_k:
                            if ch_k in sub_set:
                                continue
                            if (
                                ch_k not in uniform_constants
                                and plan.steps[ch_k].node.op
                                not in ("input", "constant")
                                and ch_k >= sub_start
                            ):
                                return False
                    return True

                if not (
                    _causal_sub_ok(s_early_steps, s_early_set)
                    and _causal_sub_ok(s_late_steps, s_late_set)
                ):
                    _partitioned_regions.append(r)
                    continue
                # Preserve every original external output belonging to each partition
                # (including any o_late step pulled into s_early_set by shared deps),
                # and only commit the split when wide outputs (>=64 floats) actually
                # migrate into the post-barrier late partition.
                ext_early = frozenset((r.external_outputs & s_early_set) | s_shared)
                ext_late = frozenset(r.external_outputs & s_late_set)
                w_late_eff = sum(
                    int(_sym_product(sym_shapes[o]).factor) for o in ext_late
                )
                if not ext_late or w_late_eff < 64:
                    _partitioned_regions.append(r)
                    continue
                # Keep each sub-group as a repacked NodeLocal region if it has >=2 steps
                # (1-step scalar early groups fall back naturally to lightweight step_gen).
                for sub_steps, sub_ext in (
                    (s_early_steps, ext_early),
                    (s_late_steps, ext_late),
                ):
                    if len(sub_steps) < 2:
                        continue
                    sub_offs, sub_smf, sub_al, sub_inl = _pack_smem_intervals(
                        sub_steps,
                        plan,
                        sym_shapes,
                        sub_ext,
                        step_dep_overrides=nl_dep_overrides or None,
                        no_inline_steps=frozenset(nl_no_inline),
                    )
                    _partitioned_regions.append(
                        _NodeLocalRegion(
                            region_id=0,
                            steps=tuple(sub_steps),
                            external_outputs=sub_ext,
                            smem_offsets=sub_offs,
                            smem_floats=sub_smf,
                            is_vec_ew=False,
                            vec_width=0,
                            sym_name=r.sym_name,
                            smem_aliases=sub_al,
                            smem_inlines=sub_inl,
                        )
                    )
            raw_regions = _partitioned_regions

        # Sort by first step and assign contiguous region_ids across all symbols.
        raw_regions.sort(key=lambda r: r.steps[0])
        node_regions = [
            _NodeLocalRegion(
                region_id=idx_r,
                steps=r.steps,
                external_outputs=r.external_outputs,
                smem_offsets=r.smem_offsets,
                smem_floats=r.smem_floats,
                is_vec_ew=r.is_vec_ew,
                vec_width=r.vec_width,
                sym_name=r.sym_name,
                remat_steps=r.remat_steps,
                smem_aliases=r.smem_aliases,
                smem_inlines=r.smem_inlines,
                smem_alias_targets=r.smem_alias_targets,
            )
            for idx_r, r in enumerate(raw_regions)
        ]

    inline_mma_absorbed: dict[int, InlineMmaGemmSpec] = (
        {
            s: inline_mma_candidates[s]
            for r in node_regions
            for s in r.steps
            if s in inline_mma_candidates
        }
        if enable_node_local_fusion
        else {}
    )
    inline_simt_absorbed: dict[int, InlineSimtGemmSpec] = (
        {
            s: inline_simt_candidates[s]
            for r in node_regions
            for s in r.steps
            if s in inline_simt_candidates
        }
        if enable_node_local_fusion
        else {}
    )
    inline_gemm_absorbed: dict[int, InlineMmaGemmSpec | InlineSimtGemmSpec] = {
        **inline_mma_absorbed,
        **inline_simt_absorbed,
    }
    if inline_gemm_absorbed:
        _ig_abs_set = frozenset(inline_gemm_absorbed)
        gemm_steps = gemm_steps - _ig_abs_set
        unbatched_gemm_steps = unbatched_gemm_steps - _ig_abs_set
    # Restrict inline-GEMM dependency/no-inline overrides strictly to absorbed
    # GEMMs so unabsorbed candidates never suppress inlining in non-inline regions.
    if enable_node_local_fusion:
        nl_dep_overrides = dict(support_step_dep_overrides)
        nl_no_inline = set(support_backing_sources)
        for _g_im, _sp_im in inline_gemm_absorbed.items():
            nl_dep_overrides[_g_im] = (_sp_im.a_base_step,)
            nl_no_inline.add(_g_im)
            nl_no_inline.add(_sp_im.a_base_step)

    def _eff_nonvirt_deps(step_i: int) -> tuple[int, ...]:
        if step_i in inline_gemm_absorbed:
            return (inline_gemm_absorbed[step_i].a_base_step,)
        if step_i in support_step_dep_overrides:
            out_d: list[int] = []
            for ch in support_step_dep_overrides[step_i]:
                if not plan.steps[ch].virtual:
                    out_d.append(ch)
                else:
                    for dv in (ch, *_collect_virtual_deps(plan, ch)):
                        for ch_v in plan.steps[dv].inputs:
                            if not plan.steps[ch_v].virtual:
                                out_d.append(ch_v)
            return tuple(out_d)
        return tuple(
            ch
            for d in (step_i, *_collect_virtual_deps(plan, step_i))
            for ch in plan.steps[d].inputs
            if not plan.steps[ch].virtual
        )

    # 3b. Generic cheap-elementwise rematerialization across vec_ew regions:
    #     If a vec_ew region writes an activation intermediate (e.g. exp(-z), sigmoid(z))
    #     solely consumed by later vec_ew region(s) of the same width that ALREADY read
    #     all of its external dynamic inputs, recompute it in registers inside the
    #     consumer and eliminate the intermediate's HBM write/read/slot entirely!
    all_consumers: dict[int, set[int]] = {i: set() for i in range(len(plan.steps))}
    for i, st in enumerate(plan.steps):
        if (
            (st.virtual and i not in csr_hbm_keep)
            or i in csr_absorbed
            or i in mlp_absorbed
            or i in tile_gemm_absorbed
            or i in fsc_absorbed
            or i in support_elided_steps
            or i in uniform_constants
        ):
            continue
        for ch in _eff_nonvirt_deps(i):
            all_consumers[ch].add(i)
    if mlp_match is not None:
        all_consumers[mlp_match.x_step].add(mlp_match.anchor_step)
        if mlp_match.e_bias_step is not None:
            all_consumers[mlp_match.e_bias_step].add(mlp_match.anchor_step)
    elif fwd_mlp_match is not None:
        all_consumers[fwd_mlp_match.x_step].add(fwd_mlp_match.anchor_step)
    for _tgr in tile_gemm_regions:
        all_consumers[_tgr.gemm1.in_step].add(_tgr.anchor_step)
        all_consumers[_tgr.gemm1.weight_step].add(_tgr.anchor_step)
        all_consumers[_tgr.gemm2.weight_step].add(_tgr.anchor_step)
        for _ei in _tgr.pointwise.ext_inputs:
            all_consumers[_ei].add(_tgr.anchor_step)
    for _fscr in fsc_regions:
        for _ei in (*_fscr.ext_dyn_inputs, *_fscr.ext_static_inputs):
            all_consumers[_ei].add(_fscr.anchor_step)
    for out_s in output_step_set:
        all_consumers[out_s].add(-1)
    for k_s in csr_hbm_keep:
        all_consumers[k_s].add(-2)

    # 3a-merge. Dependency-safe hoist-merge of pure vec_ew regions on the same
    #           (sym_name, vec_width) separated by unrelated steps on other branches
    #           (e.g. z = X@W + b and SiLU(z) split by an interleaved reduction/gather),
    #           AND merging width-W vec_ew producers into lane-private trailing-axis
    #           concat consumers (e.g. gated-MLP backward combining two width-W
    #           branches into width 2*W) so they fuse into a single float4/uint2
    #           kernel or dynK Mode-2 operand prologue.
    #           Hoisting reg_c into reg_p is sound whenever every non-virtual input of
    #           reg_c outside (reg_p | reg_c) is already produced before reg_p.steps[0].
    if node_regions:
        _MERGE_CONCAT_EW_DISALLOWED = frozenset(
            (
                "reduce",
                "einsum",
                "gather",
                "indexed_gather",
                "scatter_add",
                "transpose",
                "runtime_indexed_scatter_add",
                "runtime_indexed_max",
                "runtime_cartesian_scatter_add",
                "runtime_segment_sum",
                "runtime_segment_broadcast",
                "grouped_einsum",
                "cholesky",
                "triangular_solve",
                "solve",
                "eigh_values",
                "eigh_vectors",
                "conv_nd",
                "conv_nd_transpose",
            )
        )

        def _is_lane_private_concat_consumer(
            reg_cand: _NodeLocalRegion, target_w: int, sym_n: str
        ) -> bool:
            if reg_cand.is_vec_ew or reg_cand.sym_name != sym_n:
                return False
            if len(reg_cand.steps) > 48:
                return False
            has_concat = False
            for sc_i in reg_cand.steps:
                st_sc = plan.steps[sc_i]
                op_sc = st_sc.node.op
                if op_sc == "concat":
                    if len(st_sc.inputs) < 2:
                        return False
                    ax_c = int(st_sc.node.attrs.get("axis", -1))
                    ndim_c = len(sym_shapes[sc_i])
                    if ax_c < 0:
                        ax_c += ndim_c
                    if ax_c < 1 or any(
                        int(sym_shapes[sc_i][a].factor) != 1 for a in range(1, ax_c)
                    ):
                        return False
                    seg_ws = {
                        int(_sym_product(sym_shapes[ch_c]).factor)
                        for ch_c in st_sc.inputs
                    }
                    if seg_ws != {target_w}:
                        return False
                    has_concat = True
                    continue
                if op_sc in _MERGE_CONCAT_EW_DISALLOWED:
                    return False
                w_sc = int(_sym_product(sym_shapes[sc_i]).factor)
                if w_sc not in (1, target_w):
                    return False
            return has_concat

        merged_regs: list[_NodeLocalRegion] = list(node_regions)
        changed = True
        while changed:
            changed = False
            s2idx = {s: idx for idx, r in enumerate(merged_regs) for s in r.steps}
            for p_idx in range(len(merged_regs)):
                reg_p = merged_regs[p_idx]
                if not reg_p.is_vec_ew:
                    continue
                p_set = set(reg_p.steps)
                p_first = reg_p.steps[0]
                cand_c_indices: set[int] = set()
                for s_out in reg_p.external_outputs:
                    for c_step in all_consumers[s_out]:
                        c_idx = s2idx.get(c_step)
                        if c_idx is not None and c_idx > p_idx:
                            cand_c_indices.add(c_idx)
                for c_idx in sorted(cand_c_indices):
                    reg_c = merged_regs[c_idx]
                    same_vec_ew = (
                        reg_c.is_vec_ew
                        and reg_c.sym_name == reg_p.sym_name
                        and reg_c.vec_width == reg_p.vec_width
                    )
                    concat_merge = (
                        not same_vec_ew
                        and (reg_p.vec_width % 4 == 0)
                        and _is_lane_private_concat_consumer(
                            reg_c, reg_p.vec_width, reg_p.sym_name
                        )
                    )
                    if not (same_vec_ew or concat_merge):
                        continue
                    c_first = reg_c.steps[0]
                    if (c_first - p_first) > 250:
                        continue
                    c_set = set(reg_c.steps)
                    union_set = p_set | c_set
                    hoist_ok = True
                    for sc in reg_c.steps:
                        for d in (sc, *_collect_virtual_deps(plan, sc)):
                            for ch in plan.steps[d].inputs:
                                if plan.steps[ch].virtual or ch in union_set:
                                    continue
                                if (
                                    is_dynamic_step[ch] or ch in mutable_static_steps
                                ) and ch >= p_first:
                                    hoist_ok = False
                                    break
                            if not hoist_ok:
                                break
                        if not hoist_ok:
                            break
                    if not hoist_ok:
                        continue
                    new_steps = tuple(sorted(union_set))
                    new_ext = frozenset(
                        s
                        for s in new_steps
                        if s in output_step_set
                        or s in csr_hbm_keep
                        or s in force_materialize_steps
                        or any(u not in union_set for u in all_consumers[s])
                    )
                    if same_vec_ew:
                        merged_regs[p_idx] = _NodeLocalRegion(
                            region_id=reg_p.region_id,
                            steps=new_steps,
                            external_outputs=new_ext,
                            smem_offsets={},
                            smem_floats=0,
                            is_vec_ew=True,
                            vec_width=reg_p.vec_width,
                            sym_name=reg_p.sym_name,
                        )
                    else:
                        c_offs, c_smem_f, c_aliases, c_inlines = _pack_smem_intervals(
                            new_steps,
                            plan,
                            sym_shapes,
                            new_ext,
                            step_dep_overrides=support_step_dep_overrides,
                        )
                        if c_smem_f > 640:
                            continue
                        merged_regs[p_idx] = _NodeLocalRegion(
                            region_id=reg_p.region_id,
                            steps=new_steps,
                            external_outputs=new_ext,
                            smem_offsets=c_offs,
                            smem_floats=c_smem_f,
                            is_vec_ew=False,
                            vec_width=0,
                            sym_name=reg_p.sym_name,
                            smem_aliases=c_aliases,
                            smem_inlines=c_inlines,
                        )
                    merged_regs.pop(c_idx)
                    changed = True
                    break
                if changed:
                    break

        # 3a-merge-vertical: DAG-aware vertical fusion of producer->consumer
        # general NodeLocal regions on the same dynamic symbol (e.g. back-to-back
        # warp-cooperative regions split by unrelated other-symbol ops or an
        # interleaved barrier). Hoisting reg_c into reg_p eliminates wide
        # intermediate HBM round-trips (>=64 floats/unit) whenever all external
        # inputs of reg_c precede reg_p.steps[0], neither region uses inline MMA,
        # and repacked SMEM fits within the target-derived occupancy budget.
        _nl_vm_smem_sm = int(getattr(plan.target, "shared_memory_per_sm", 102400))
        _nl_vm_max_smem_f = min(640, max(256, _nl_vm_smem_sm // (4 * 8 * 4)))
        v_changed = True
        while v_changed:
            v_changed = False
            s2idx = {s: idx for idx, r in enumerate(merged_regs) for s in r.steps}
            for p_idx in range(len(merged_regs)):
                reg_p = merged_regs[p_idx]
                if reg_p.is_vec_ew:
                    continue
                if any(s in inline_gemm_absorbed for s in reg_p.steps):
                    continue
                if len(reg_p.steps) >= 56:
                    continue
                p_set = set(reg_p.steps)
                p_first = reg_p.steps[0]
                cand_c_indices = set()
                for s_out in reg_p.external_outputs:
                    for c_step in all_consumers[s_out]:
                        c_idx = s2idx.get(c_step)
                        if c_idx is not None and c_idx > p_idx:
                            cand_c_indices.add(c_idx)
                for c_idx in sorted(cand_c_indices):
                    reg_c = merged_regs[c_idx]
                    # Keep pure 128-bit float4/uint2 vec_ew consumers vectorized
                    # and eligible for fused scratch-cast / remat / dynK prologue
                    # passes; only vertically merge general non-vec_ew regions.
                    if reg_c.is_vec_ew or reg_c.sym_name != reg_p.sym_name:
                        continue
                    if any(s in inline_gemm_absorbed for s in reg_c.steps):
                        continue
                    if (reg_c.steps[0] - p_first) > 250:
                        continue
                    c_set = set(reg_c.steps)
                    union_set = p_set | c_set
                    if len(union_set) > 64:
                        continue
                    hoist_ok = True
                    for sc in reg_c.steps:
                        for d in (sc, *_collect_virtual_deps(plan, sc)):
                            for ch in plan.steps[d].inputs:
                                if plan.steps[ch].virtual or ch in union_set:
                                    continue
                                if (
                                    is_dynamic_step[ch] or ch in mutable_static_steps
                                ) and ch >= p_first:
                                    hoist_ok = False
                                    break
                            if not hoist_ok:
                                break
                        if not hoist_ok:
                            break
                    if not hoist_ok:
                        continue
                    new_steps = tuple(sorted(union_set))
                    new_ext = frozenset(
                        s
                        for s in new_steps
                        if s in output_step_set
                        or s in csr_hbm_keep
                        or s in force_materialize_steps
                        or any(u not in union_set for u in all_consumers[s])
                    )
                    # Require genuine HBM elimination of at least one >=64-float
                    # intermediate produced by reg_p.
                    elim_steps = [s for s in reg_p.external_outputs if s not in new_ext]
                    elim_floats = sum(
                        int(_sym_product(sym_shapes[s]).factor) for s in elim_steps
                    )
                    if elim_floats < 64:
                        continue
                    # L2-chunking safety guard: hoisting reg_c across a non-trivial
                    # gap (> 8 steps, spanning intervening GEMMs/NodeLocal regions)
                    # extends the live range of reg_c's external outputs backward
                    # across [p_first, reg_c.steps[0]]. Only allow wide-gap hoists
                    # when eliminated intermediates are at least as wide as the
                    # newly-hoisted outputs so peak live BPU never inflates across
                    # an L2 chunk boundary.
                    if (reg_c.steps[0] - reg_p.steps[-1]) > 8:
                        hoisted_out_floats = sum(
                            int(_sym_product(sym_shapes[s]).factor)
                            for s in reg_c.external_outputs
                            if s in new_ext
                        )
                        if hoisted_out_floats > elim_floats:
                            continue
                    v_offs, v_smem_f, v_aliases, v_inlines = _pack_smem_intervals(
                        new_steps,
                        plan,
                        sym_shapes,
                        new_ext,
                        step_dep_overrides=support_step_dep_overrides,
                    )
                    if v_smem_f > _nl_vm_max_smem_f:
                        continue
                    merged_regs[p_idx] = _NodeLocalRegion(
                        region_id=reg_p.region_id,
                        steps=new_steps,
                        external_outputs=new_ext,
                        smem_offsets=v_offs,
                        smem_floats=v_smem_f,
                        is_vec_ew=False,
                        vec_width=0,
                        sym_name=reg_p.sym_name,
                        smem_aliases=v_aliases,
                        smem_inlines=v_inlines,
                    )
                    merged_regs.pop(c_idx)
                    v_changed = True
                    break
                if v_changed:
                    break
        node_regions = [
            _NodeLocalRegion(
                region_id=new_id,
                steps=r.steps,
                external_outputs=r.external_outputs,
                smem_offsets=r.smem_offsets,
                smem_floats=r.smem_floats,
                is_vec_ew=r.is_vec_ew,
                vec_width=r.vec_width,
                sym_name=r.sym_name,
                remat_steps=r.remat_steps,
                smem_aliases=r.smem_aliases,
                smem_inlines=r.smem_inlines,
                smem_alias_targets=r.smem_alias_targets,
            )
            for new_id, r in enumerate(merged_regs)
        ]
        step_to_region = {s: r for r in node_regions for s in r.steps}

    folded_stranded_steps: set[int] = set()
    reg_ext_dyn_in: dict[int, set[int]] = {}
    if node_regions:
        tmp_s2r = {s: reg for reg in node_regions for s in reg.steps}
        for reg in node_regions:
            rset = set(reg.steps)
            ins: set[int] = set()
            for s in reg.steps:
                for ch in _eff_nonvirt_deps(s):
                    if is_dynamic_step[ch] and ch not in rset:
                        ins.add(ch)
            reg_ext_dyn_in[reg.region_id] = ins

        remat_ops = frozenset(
            (
                "add",
                "multiply",
                "divide",
                "exp",
                "expm1",
                "tanh",
                "sqrt",
                "sin",
                "cos",
                "log1p",
                "where",
                "broadcast",
                "reshape",
                "cast",
                "scaled_bilinear",
                "stop_gradient",
                "logical_and",
                "logical_or",
                "logical_not",
                "equal",
                "not_equal",
                "less",
                "less_equal",
                "greater",
                "greater_equal",
                "slice",
                "transpose",
                "runtime_indexed_select",
            )
        )
        remat_drop_by_prod: dict[int, set[int]] = {}
        remat_pinned_by_prod: dict[int, set[int]] = {}
        remat_add_by_cons: dict[int, set[int]] = {}
        remat_new_ext_by_cons: dict[int, set[int]] = {}
        all_dropped_3bi: set[int] = set()
        reg_by_id_3bi = {reg.region_id: reg for reg in node_regions}
        for reg_p in node_regions:
            if not reg_p.is_vec_ew:
                continue
            p_set = set(reg_p.steps)
            for s in sorted(reg_p.external_outputs):
                if (
                    s in output_step_set
                    or s in csr_hbm_keep
                    or s in csr_absorbed
                    or s in remat_pinned_by_prod.get(reg_p.region_id, set())
                ):
                    continue
                cons = all_consumers[s] - p_set
                if not cons:
                    continue
                cons_regs: set[int] = set()
                ok = True
                for c in cons:
                    rc = tmp_s2r.get(c)
                    if (
                        rc is None
                        or rc.region_id <= reg_p.region_id
                        or rc.sym_name != reg_p.sym_name
                        or (rc.is_vec_ew and rc.vec_width != reg_p.vec_width)
                    ):
                        ok = False
                        break
                    cons_regs.add(rc.region_id)
                if not ok:
                    continue
                # Collect intra-region closure of `s` and verify every op is cheap and
                # rematerializing strictly reduces net HBM traffic across producer+consumers.
                closure: set[int] = set()
                ext_dyn: set[int] = set()
                pinned_here: set[int] = set()
                dropped_here = remat_drop_by_prod.get(reg_p.region_id, set())
                stack = [s]
                while stack:
                    cur = stack.pop()
                    if cur in closure:
                        continue
                    closure.add(cur)
                    if len(closure) > 12:
                        ok = False
                        break
                    for d in (cur, *_collect_virtual_deps(plan, cur)):
                        if plan.steps[d].node.op not in remat_ops:
                            ok = False
                            break
                        for ch in plan.steps[d].inputs:
                            if plan.steps[ch].virtual:
                                continue
                            if ch in p_set:
                                if (
                                    ch in reg_p.external_outputs
                                    and ch not in dropped_here
                                    and all(
                                        ch in reg_ext_dyn_in[rc_id]
                                        for rc_id in cons_regs
                                    )
                                ):
                                    ext_dyn.add(ch)
                                    pinned_here.add(ch)
                                else:
                                    stack.append(ch)
                            elif is_dynamic_step[ch]:
                                if ch in all_dropped_3bi:
                                    ok = False
                                    break
                                ext_dyn.add(ch)
                    if not ok:
                        break
                if not ok or not closure:
                    continue
                # Ensure any SMEM consumer stays within static SMEM occupancy budget.
                for rc_id in cons_regs:
                    rc_obj = reg_by_id_3bi[rc_id]
                    if not rc_obj.is_vec_ew:
                        cand_rem = sorted(
                            set(rc_obj.remat_steps)
                            | remat_add_by_cons.get(rc_id, set())
                            | closure
                        )
                        _, cand_smem_f, _, _ = _pack_smem_intervals(
                            (*cand_rem, *rc_obj.steps),
                            plan,
                            sym_shapes,
                            rc_obj.external_outputs,
                            step_dep_overrides=nl_dep_overrides or None,
                            no_inline_steps=frozenset(nl_no_inline),
                        )
                        _nl_smem_blk_3bi = min(
                            48128,
                            int(getattr(plan.target, "shared_memory_per_block", 49152)),
                        )
                        _nl_smem_sm_3bi = int(
                            getattr(plan.target, "shared_memory_per_sm", 102400)
                        )
                        _nl_max_blk_3bi = max(
                            1, int(getattr(plan.target, "maximum_blocks_per_sm", 16))
                        )
                        _nl_remat_smf = (
                            min(
                                _nl_smem_blk_3bi,
                                _nl_smem_sm_3bi // min(4, _nl_max_blk_3bi),
                            )
                            // 32
                        )
                        _n_mma_rc = sum(
                            1 for _x in rc_obj.steps if _x in inline_gemm_absorbed
                        )
                        _rc_sm_lim = (
                            (
                                _inline_gemm_single_smf
                                if (_n_mma_rc == 1 and _inline_gemm_single_smf > 0)
                                else _inline_gemm_max_smf
                            )
                            if (_inline_gemm_max_smf > 0 and _n_mma_rc > 0)
                            else _nl_remat_smf
                        )
                        if cand_smem_f > _rc_sm_lim or any(
                            _x in inline_gemm_absorbed for _x in closure
                        ):
                            ok = False
                            break
                if not ok:
                    continue
                w_s = int(_sym_product(sym_shapes[s]).factor)
                saved_fl = w_s * (1 + len(cons_regs))

                # If an external dynamic input `ch` is only accessed through `slice`
                # views inside `closure` (e.g. half-channel gated activations), threads
                # only fetch the sliced sub-range from HBM rather than the full width.
                reg_p_sym = reg_p.sym_name

                def _eff_read_floats(ch_i: int) -> int:
                    full_w = int(_sym_product(sym_shapes[ch_i]).factor)
                    if _sym_product(sym_shapes[ch_i]).sym != reg_p_sym:
                        return max(1, full_w // 16)
                    only_sliced = True
                    sliced_w = 0
                    for cur_cl in closure:
                        for d_cl in (cur_cl, *_collect_virtual_deps(plan, cur_cl)):
                            st_cl = plan.steps[d_cl]
                            if ch_i in st_cl.inputs:
                                if st_cl.node.op == "slice":
                                    sliced_w = max(
                                        sliced_w,
                                        int(_sym_product(sym_shapes[d_cl]).factor),
                                    )
                                else:
                                    only_sliced = False
                                    break
                        if not only_sliced:
                            break
                    if only_sliced and 0 < sliced_w < full_w:
                        return sliced_w
                    return full_w

                added_fl = sum(
                    _eff_read_floats(ch)
                    for rc_id in cons_regs
                    for ch in (ext_dyn - reg_ext_dyn_in[rc_id])
                )
                if saved_fl > added_fl:
                    remat_drop_by_prod.setdefault(reg_p.region_id, set()).add(s)
                    all_dropped_3bi.add(s)
                    if pinned_here:
                        remat_pinned_by_prod.setdefault(reg_p.region_id, set()).update(
                            pinned_here
                        )
                    for rc_id in cons_regs:
                        remat_add_by_cons.setdefault(rc_id, set()).update(closure)
                        remat_new_ext_by_cons.setdefault(rc_id, set()).update(ext_dyn)
                        reg_ext_dyn_in[rc_id].update(ext_dyn)

        if remat_drop_by_prod:
            new_regions: list[_NodeLocalRegion] = []
            for reg in node_regions:
                dropped = remat_drop_by_prod.get(reg.region_id, set())
                added = tuple(
                    sorted(
                        set(reg.remat_steps)
                        | remat_add_by_cons.get(reg.region_id, set())
                    )
                )
                for ch in remat_new_ext_by_cons.get(reg.region_id, set()):
                    all_consumers[ch].add(reg.steps[0])
                if dropped or (added != reg.remat_steps):
                    new_ext = reg.external_outputs - dropped
                    if reg.is_vec_ew:
                        sm_offs, sm_f, sm_al, sm_in = (
                            reg.smem_offsets,
                            reg.smem_floats,
                            reg.smem_aliases,
                            reg.smem_inlines,
                        )
                    else:
                        sm_offs, sm_f, sm_al, sm_in = _pack_smem_intervals(
                            (*added, *reg.steps),
                            plan,
                            sym_shapes,
                            new_ext,
                            step_dep_overrides=nl_dep_overrides or None,
                            no_inline_steps=frozenset(nl_no_inline),
                        )
                    new_regions.append(
                        _NodeLocalRegion(
                            region_id=reg.region_id,
                            steps=reg.steps,
                            external_outputs=new_ext,
                            smem_offsets=sm_offs,
                            smem_floats=sm_f,
                            is_vec_ew=reg.is_vec_ew,
                            vec_width=reg.vec_width,
                            sym_name=reg.sym_name,
                            remat_steps=added,
                            smem_aliases=sm_al,
                            smem_inlines=sm_in,
                        )
                    )
                else:
                    new_regions.append(reg)
            node_regions = new_regions

        # 3b-ii. Generic Cross-Region SMEM NodeLocal Rematerialization:
        #        When an earlier SMEM NodeLocal region `reg_p` (e.g. descriptor/moment
        #        forward or E-axis spherical harmonics) writes intermediates solely
        #        consumed by downstream NodeLocal regions (SMEM or pure vec_ew), and
        #        recomputing their intra-`reg_p` closure at the start of each consumer
        #        reduces net HBM traffic within static SMEM / vec_ew constraints, drop
        #        those intermediates from `reg_p.external_outputs` (zero HBM write/read).
        smem_s2r = {s: reg for reg in node_regions for s in reg.steps}
        reg_by_id = {reg.region_id: reg for reg in node_regions}
        droppable_by_group: dict[tuple[int, tuple[int, ...]], set[int]] = {}
        for reg_p in node_regions:
            if reg_p.is_vec_ew:
                continue
            p_set = set(reg_p.steps)
            for s in sorted(reg_p.external_outputs):
                if s in output_step_set or s in csr_hbm_keep or s in csr_absorbed:
                    continue
                cons = all_consumers[s] - p_set
                if not cons:
                    continue
                target_c_ids: set[int] = set()
                ok = True
                for c in cons:
                    rc = smem_s2r.get(c)
                    if (
                        rc is None
                        or rc.region_id <= reg_p.region_id
                        or rc.sym_name != reg_p.sym_name
                    ):
                        ok = False
                        break
                    target_c_ids.add(rc.region_id)
                max_consumers = (
                    6 if (edge_sym is not None and reg_p.sym_name == edge_sym) else 2
                )
                if ok and 1 <= len(target_c_ids) <= max_consumers:
                    c_key = tuple(sorted(target_c_ids))
                    droppable_by_group.setdefault((reg_p.region_id, c_key), set()).add(
                        s
                    )

        if droppable_by_group:
            max_static_smem = min(
                48128, int(getattr(plan.target, "shared_memory_per_block", 49152))
            )
            # Keep <32, 4> (4 nodes/block * 4 bytes/float = 16 bytes per smem float) within static SMEM.
            max_remat_smem_floats = max_static_smem // 16

            def _einsum_fmas_per_node(rs: int) -> int:
                nd = plan.steps[rs].node
                lbl_ext: dict[str, int] = {}
                for ch_i, lbls in zip(
                    plan.steps[rs].inputs, nd.attrs["labels"], strict=True
                ):
                    for ax_i, lbl in enumerate(lbls):
                        d_i = sym_shapes[ch_i][ax_i]
                        if d_i.is_static:
                            lbl_ext[lbl] = max(lbl_ext.get(lbl, 1), int(d_i.factor))
                prod = 1
                for ext in lbl_ext.values():
                    prod *= ext
                return prod

            for (p_id, c_ids), drop_set in sorted(droppable_by_group.items()):
                reg_p = reg_by_id[p_id]
                p_all_steps = (*reg_p.remat_steps, *reg_p.steps)
                p_set = set(p_all_steps)
                # Cap per-node SMEM after remat so N-axis <32, 8> regions stay <= 24.3 KB/block
                # (4 * (24320 + 1024) = 101376 B -> 4 blocks/SM = 32 warps/SM on sm_80..sm_120)
                # instead of spilling over 32 KB/block and halving occupancy to 2 blocks/SM.
                optin_smem = int(
                    getattr(
                        plan.target, "shared_memory_per_block_optin", max_static_smem
                    )
                )
                n_cap_4blk = 760 if optin_smem >= 98304 else (max_static_smem // 64)
                reg_p_sym_drop = reg_p.sym_name
                eff_max_smem_f = (
                    max_remat_smem_floats
                    if (edge_sym is not None and reg_p_sym_drop == edge_sym)
                    else min(max_remat_smem_floats, n_cap_4blk)
                )

                def _try_drop_subset(
                    cand_drop: set[int],
                ) -> (
                    tuple[
                        set[int],
                        list[
                            tuple[
                                int,
                                tuple[int, ...],
                                set[int],
                                dict[int, int],
                                int,
                                frozenset[int],
                                frozenset[int],
                            ]
                        ],
                    ]
                    | None
                ):
                    if not cand_drop:
                        return None
                    dropped_floats = sum(
                        int(_sym_product(sym_shapes[s]).factor) for s in cand_drop
                    )
                    per_consumer_plan: list[
                        tuple[
                            int,
                            tuple[int, ...],
                            set[int],
                            dict[int, int],
                            int,
                            frozenset[int],
                            frozenset[int],
                        ]
                    ] = []
                    total_extra_in_floats = 0
                    for c_id in c_ids:
                        reg_c = reg_by_id[c_id]
                        c_step_set = set(reg_c.steps)
                        c_existing = c_step_set | set(reg_c.remat_steps)
                        drop_for_c = {
                            s
                            for s in cand_drop
                            if (all_consumers[s] - p_set) & c_step_set
                        }
                        if not drop_for_c:
                            return None
                        closure: set[int] = set()
                        ext_dyn_in: set[int] = set()
                        stack = list(drop_for_c)
                        while stack:
                            cur = stack.pop()
                            if cur in closure:
                                continue
                            closure.add(cur)
                            for ch in _eff_nonvirt_deps(cur):
                                if ch in p_set:
                                    stack.append(ch)
                                elif is_dynamic_step[ch]:
                                    ext_dyn_in.add(ch)
                        if not closure or (closure & c_existing):
                            return None
                        remat_from_p = tuple(s for s in p_all_steps if s in closure)
                        remat_einsum_fmas = sum(
                            _einsum_fmas_per_node(rs)
                            for rs in remat_from_p
                            if plan.steps[rs].node.op == "einsum"
                        )
                        max_einsum_fmas = (
                            0
                            if len(c_ids) > 1
                            else max(512, 8 * (1 + len(c_ids)) * dropped_floats)
                        )
                        if remat_einsum_fmas > max_einsum_fmas:
                            return None
                        c_ext_in = reg_ext_dyn_in.get(c_id, set())
                        # Cross-symbol inputs (e.g. N-axis node tables gathered by E-axis
                        # edges) are orders of magnitude smaller than E-axis buffers and
                        # stay L2-resident; weight them accordingly in the HBM cost model.
                        total_extra_in_floats += sum(
                            (
                                int(_sym_product(sym_shapes[ch]).factor)
                                if _sym_product(sym_shapes[ch]).sym == reg_p_sym_drop
                                else max(
                                    1, int(_sym_product(sym_shapes[ch]).factor) // 16
                                )
                            )
                            for ch in ext_dyn_in
                            if ch not in c_ext_in
                        )
                        comb_remat = tuple(
                            sorted(set(reg_c.remat_steps) | set(remat_from_p))
                        )
                        comb_steps = (*comb_remat, *reg_c.steps)
                        if reg_c.is_vec_ew:
                            if len(remat_from_p) > 12 or not all(
                                _is_pure_vec_ew_step(
                                    plan,
                                    rs,
                                    sym_shapes,
                                    reg_c.vec_width,
                                    reg_c.sym_name,
                                )
                                for rs in remat_from_p
                            ):
                                return None
                            c_offs, c_smem_f, c_aliases, c_inlines = (
                                {},
                                0,
                                frozenset(),
                                frozenset(),
                            )
                        else:
                            if any(_x in inline_gemm_absorbed for _x in remat_from_p):
                                return None
                            c_offs, c_smem_f, c_aliases, c_inlines = (
                                _pack_smem_intervals(
                                    comb_steps,
                                    plan,
                                    sym_shapes,
                                    reg_c.external_outputs,
                                    step_dep_overrides=nl_dep_overrides or None,
                                    no_inline_steps=frozenset(nl_no_inline),
                                )
                            )
                            _n_mma_c = sum(
                                1 for _x in reg_c.steps if _x in inline_gemm_absorbed
                            )
                            _c_im_lim = (
                                _inline_gemm_single_smf
                                if (_n_mma_c == 1 and _inline_gemm_single_smf > 0)
                                else _inline_gemm_max_smf
                            )
                            _c_sm_lim = (
                                min(eff_max_smem_f, _c_im_lim)
                                if (_c_im_lim > 0 and _n_mma_c > 0)
                                else eff_max_smem_f
                            )
                            if c_smem_f > _c_sm_lim:
                                return None
                        per_consumer_plan.append(
                            (
                                c_id,
                                remat_from_p,
                                ext_dyn_in,
                                c_offs,
                                c_smem_f,
                                c_aliases,
                                c_inlines,
                            )
                        )
                    saved_hbm = (1 + len(c_ids)) * dropped_floats
                    if (
                        saved_hbm
                        <= (2 if len(c_ids) > 1 else 1) * total_extra_in_floats
                    ):
                        return None
                    return cand_drop, per_consumer_plan

                chosen = _try_drop_subset(drop_set)
                if chosen is None and len(drop_set) > 1:
                    # Full drop_set exceeded eff_max_smem_f or FMA budget: greedily
                    # rematerialize cheap/zero-einsum slices first (largest HBM savings
                    # first) while strictly preserving 4 blocks/SM SMEM occupancy!
                    def _cand_priority(s_item: int) -> tuple[float, int, int]:
                        fl = max(1, int(_sym_product(sym_shapes[s_item]).factor))
                        clo: set[int] = set()
                        stk = [s_item]
                        while stk:
                            cur = stk.pop()
                            if cur in clo:
                                continue
                            clo.add(cur)
                            for d in (cur, *_collect_virtual_deps(plan, cur)):
                                for ch in plan.steps[d].inputs:
                                    if not plan.steps[ch].virtual and ch in p_set:
                                        stk.append(ch)
                        fmas = sum(
                            _einsum_fmas_per_node(rs)
                            for rs in clo
                            if plan.steps[rs].node.op == "einsum"
                        )
                        return (fmas / fl, -fl, s_item)

                    acc_drop: set[int] = set()
                    acc_plan = None
                    for s_cand in sorted(drop_set, key=_cand_priority):
                        res = _try_drop_subset(acc_drop | {s_cand})
                        if res is not None:
                            acc_drop, acc_plan = res
                    if acc_plan is not None:
                        chosen = (acc_drop, acc_plan)

                if chosen is None:
                    continue
                accepted_drop, per_consumer_plan = chosen
                new_ext_p = reg_p.external_outputs - accepted_drop
                p_offs, p_smem_f, p_aliases, p_inlines = _pack_smem_intervals(
                    (*reg_p.remat_steps, *reg_p.steps),
                    plan,
                    sym_shapes,
                    new_ext_p,
                    step_dep_overrides=nl_dep_overrides or None,
                    no_inline_steps=frozenset(nl_no_inline),
                )
                reg_by_id[p_id] = _NodeLocalRegion(
                    region_id=reg_p.region_id,
                    steps=reg_p.steps,
                    external_outputs=new_ext_p,
                    smem_offsets=p_offs,
                    smem_floats=p_smem_f,
                    is_vec_ew=False,
                    vec_width=0,
                    sym_name=reg_p.sym_name,
                    remat_steps=reg_p.remat_steps,
                    smem_aliases=p_aliases,
                    smem_inlines=p_inlines,
                )
                for (
                    c_id,
                    remat_from_p,
                    ext_dyn_in,
                    c_offs,
                    c_smem_f,
                    c_aliases,
                    c_inlines,
                ) in per_consumer_plan:
                    reg_c = reg_by_id[c_id]
                    reg_by_id[c_id] = _NodeLocalRegion(
                        region_id=reg_c.region_id,
                        steps=reg_c.steps,
                        external_outputs=reg_c.external_outputs,
                        smem_offsets=c_offs,
                        smem_floats=c_smem_f,
                        is_vec_ew=reg_c.is_vec_ew,
                        vec_width=reg_c.vec_width,
                        sym_name=reg_c.sym_name,
                        remat_steps=tuple(
                            sorted(set(reg_c.remat_steps) | set(remat_from_p))
                        ),
                        smem_aliases=c_aliases,
                        smem_inlines=c_inlines,
                    )
                    reg_ext_dyn_in[c_id] = reg_ext_dyn_in.get(c_id, set()) | ext_dyn_in
                    # Record newly introduced rematerialized reads in all_consumers
                    # so later liveness/in-place passes (e.g. gemm_beta1_alias) do
                    # not overwrite a still-live dynamic tensor before reg_c runs.
                    for ch in ext_dyn_in:
                        all_consumers[ch].add(reg_c.steps[0])
            node_regions = [reg_by_id[reg.region_id] for reg in node_regions]

        # 3b-iii. Stranded 1-step producer/sibling folding + Sibling NodeLocal
        #         Merge with Intra-Region Structural CSE:
        #         (a) Fold single-region-consumer stranded eligible steps (e.g.
        #             contiguous zero-pad scatter_add or cheap EW steps <= 512
        #             floats) directly into their consumer NodeLocal region
        #             (contiguous scatter_add inlines with 0 SMEM!), and fold
        #             tiny (<= 16 float) stranded 1-step siblings into an
        #             adjacent same-symbol NodeLocal region when causally safe.
        #         (b) Merge sibling / post-remat NodeLocal regions on the same
        #             symbol that share rematerialized producers, duplicate
        #             structural subexpressions, or wide external inputs. Run
        #             intra-region structural CSE BEFORE SMEM interval packing
        #             so shared/cloned producers are evaluated once with zero
        #             SMEM double-counting.
        folded_stranded_steps.clear()
        _fold_max_static_smem = min(
            48128, int(getattr(plan.target, "shared_memory_per_block", 49152))
        )
        _fold_optin_smem = int(
            getattr(plan.target, "shared_memory_per_block_optin", _fold_max_static_smem)
        )
        _fold_e_max_smf = min(2560, _fold_max_static_smem // 16)
        _fold_n_cap_4blk = (
            760 if _fold_optin_smem >= 98304 else (_fold_max_static_smem // 64)
        )
        _fold_cheap_ops = frozenset(
            (
                "scatter_add",
                "add",
                "multiply",
                "divide",
                "scaled_bilinear",
                "exp",
                "expm1",
                "tanh",
                "sqrt",
                "sin",
                "cos",
                "log",
                "log1p",
                "power",
                "where",
                "broadcast",
                "reshape",
                "transpose",
                "slice",
                "concat",
                "cast",
                "stop_gradient",
                "floor",
                "round",
                "logical_and",
                "logical_or",
                "logical_not",
                "equal",
                "not_equal",
                "less",
                "less_equal",
                "greater",
                "greater_equal",
                "runtime_indexed_select",
            )
        )
        _nl_owned_steps = {s for r in node_regions for s in r.steps}
        _nl_s2r_idx = {s: r_i for r_i, r in enumerate(node_regions) for s in r.steps}
        _fold_excluded = (
            _nl_owned_steps
            | set(uniform_constants)
            | set(gemm_steps)
            | set(all_gemm_steps)
            | set(csr_absorbed)
            | set(bss_absorbed)
            | set(mlp_absorbed)
            | set(tile_gemm_absorbed)
            | set(fsc_absorbed)
            | set(support_elided_steps)
            | set(output_step_set)
            | set(force_materialize_steps)
            | set(csr_hbm_keep)
            | set(extra_ptr_inputs)
            | set(region_barriers)
        )
        for s_str in range(len(plan.steps)):
            if s_str in _fold_excluded:
                continue
            st_str = plan.steps[s_str]
            if (
                st_str.virtual
                or not is_dynamic_step[s_str]
                or st_str.node.op not in _fold_cheap_ops
            ):
                continue
            tot_str = _sym_product(sym_shapes[s_str])
            if tot_str.sym is None:
                continue
            str_sym = tot_str.sym
            str_w = int(tot_str.factor)
            if not _is_node_local_step(
                plan,
                s_str,
                sym_shapes,
                uniform_constants,
                region_absorbed,
                all_gemm_steps,
                str_sym,
            ):
                continue
            cons_str = all_consumers[s_str]
            # (a1) Single-region consumer sink (e.g. static zero-pad scatter_add
            #      feeding one NodeLocal region -> 0 SMEM when contiguous!).
            if cons_str and str_w <= 512:
                cons_r_idxs = {_nl_s2r_idx.get(c, -1) for c in cons_str}
                if len(cons_r_idxs) == 1:
                    tgt_ri = next(iter(cons_r_idxs))
                    if tgt_ri >= 0:
                        reg_t = node_regions[tgt_ri]
                        if (
                            not reg_t.is_vec_ew
                            and reg_t.sym_name == str_sym
                            and s_str < reg_t.steps[0]
                            and s_str not in reg_t.remat_steps
                            and not any(x in inline_gemm_absorbed for x in reg_t.steps)
                        ):
                            # Keep L2-chunkable leading-sym regions leading-sym.
                            str_nonlead = _nonlead_sym_layout(
                                sym_shapes[s_str], str_sym
                            ) is not None or any(
                                _nonlead_sym_layout(sym_shapes[ch_s], str_sym)
                                is not None
                                for ch_s in _eff_nonvirt_deps(s_str)
                            )
                            reg_has_nonlead = any(
                                _nonlead_sym_layout(sym_shapes[rs], str_sym) is not None
                                for rs in (*reg_t.remat_steps, *reg_t.steps)
                            )
                            if not (str_nonlead and not reg_has_nonlead):
                                # Check mutable static deps are not clobbered.
                                mut_ok = True
                                for ch_s in _eff_nonvirt_deps(s_str):
                                    if (
                                        not is_dynamic_step[ch_s]
                                        and ch_s in mutable_static_steps
                                        and plan.steps[ch_s].node.op
                                        not in ("input", "constant")
                                        and int(plan.steps[ch_s].last_use)
                                        < reg_t.steps[-1]
                                    ):
                                        mut_ok = False
                                        break
                                if mut_ok:
                                    cand_rem = tuple(
                                        sorted((*reg_t.remat_steps, s_str))
                                    )
                                    cand_all = (*cand_rem, *reg_t.steps)
                                    cand_cse = _find_region_structural_cse(
                                        cand_all,
                                        plan,
                                        sym_shapes,
                                        reg_t.external_outputs,
                                        no_inline_steps=frozenset(nl_no_inline),
                                    )
                                    f_offs, f_smf, f_al, f_inl = _pack_smem_intervals(
                                        cand_all,
                                        plan,
                                        sym_shapes,
                                        reg_t.external_outputs,
                                        step_dep_overrides=nl_dep_overrides or None,
                                        no_inline_steps=frozenset(nl_no_inline),
                                        cse_aliases=cand_cse or None,
                                    )
                                    f_cap = (
                                        max(reg_t.smem_floats, _fold_e_max_smf)
                                        if (
                                            edge_sym is not None and str_sym == edge_sym
                                        )
                                        else max(reg_t.smem_floats, _fold_n_cap_4blk)
                                    )
                                    if f_smf <= min(
                                        f_cap, max(reg_t.smem_floats + 64, 760)
                                    ):
                                        node_regions[tgt_ri] = _NodeLocalRegion(
                                            region_id=reg_t.region_id,
                                            steps=reg_t.steps,
                                            external_outputs=reg_t.external_outputs,
                                            smem_offsets=f_offs,
                                            smem_floats=f_smf,
                                            is_vec_ew=False,
                                            vec_width=0,
                                            sym_name=reg_t.sym_name,
                                            remat_steps=cand_rem,
                                            smem_aliases=f_al,
                                            smem_inlines=f_inl,
                                            smem_alias_targets=tuple(
                                                sorted(
                                                    (sd, cand_cse[sd])
                                                    for sd in cand_cse
                                                    if sd in f_al
                                                )
                                            ),
                                        )
                                        folded_stranded_steps.add(s_str)
                                        internal_smem_only.add(s_str)
                                        for ch_s in _eff_nonvirt_deps(s_str):
                                            if is_dynamic_step[ch_s]:
                                                all_consumers[ch_s].add(reg_t.steps[0])
                                                reg_ext_dyn_in.setdefault(
                                                    reg_t.region_id, set()
                                                ).add(ch_s)
                                        continue
            # (a2) Tiny (<= 16 float) stranded 1-step sibling fold into an
            #      immediately preceding same-symbol NodeLocal region when
            #      causally safe (0 extra SMEM since it is external-only).
            if (
                str_w <= 16
                and _leading_sym_axis(sym_shapes[s_str], str_sym) is not None
                and all(
                    _leading_sym_axis(sym_shapes[ch_s], str_sym) is not None
                    for ch_s in _eff_nonvirt_deps(s_str)
                    if is_dynamic_step[ch_s]
                    and _sym_product(sym_shapes[ch_s]).sym == str_sym
                )
            ):
                best_ri: int | None = None
                for r_i, reg_a in enumerate(node_regions):
                    if (
                        reg_a.is_vec_ew
                        or reg_a.sym_name != str_sym
                        or any(x in inline_gemm_absorbed for x in reg_a.steps)
                    ):
                        continue
                    if reg_a.steps[-1] < s_str <= reg_a.steps[-1] + 24:
                        best_ri = r_i
                if best_ri is not None:
                    reg_a = node_regions[best_ri]
                    ra_set = set(reg_a.steps) | set(reg_a.remat_steps)
                    hoist_str_ok = True
                    for ch_s in _eff_nonvirt_deps(s_str):
                        if ch_s in ra_set:
                            continue
                        if (
                            (is_dynamic_step[ch_s] or ch_s in mutable_static_steps)
                            and plan.steps[ch_s].node.op not in ("input", "constant")
                            and ch_s >= reg_a.steps[0]
                        ):
                            hoist_str_ok = False
                            break
                    if hoist_str_ok:
                        new_a_steps = tuple(sorted((*reg_a.steps, s_str)))
                        new_a_ext = reg_a.external_outputs | {s_str}
                        cand_all_a = (*reg_a.remat_steps, *new_a_steps)
                        cand_cse_a = _find_region_structural_cse(
                            cand_all_a,
                            plan,
                            sym_shapes,
                            new_a_ext,
                            no_inline_steps=frozenset(nl_no_inline),
                        )
                        fa_offs, fa_smf, fa_al, fa_inl = _pack_smem_intervals(
                            cand_all_a,
                            plan,
                            sym_shapes,
                            new_a_ext,
                            step_dep_overrides=nl_dep_overrides or None,
                            no_inline_steps=frozenset(nl_no_inline),
                            cse_aliases=cand_cse_a or None,
                        )
                        if fa_smf <= max(reg_a.smem_floats, 760):
                            node_regions[best_ri] = _NodeLocalRegion(
                                region_id=reg_a.region_id,
                                steps=new_a_steps,
                                external_outputs=new_a_ext,
                                smem_offsets=fa_offs,
                                smem_floats=fa_smf,
                                is_vec_ew=False,
                                vec_width=0,
                                sym_name=reg_a.sym_name,
                                remat_steps=reg_a.remat_steps,
                                smem_aliases=fa_al,
                                smem_inlines=fa_inl,
                                smem_alias_targets=tuple(
                                    sorted(
                                        (sd, cand_cse_a[sd])
                                        for sd in cand_cse_a
                                        if sd in fa_al
                                    )
                                ),
                            )
                            _nl_s2r_idx[s_str] = best_ri
                            for ch_s in _eff_nonvirt_deps(s_str):
                                if is_dynamic_step[ch_s] and ch_s not in ra_set:
                                    reg_ext_dyn_in.setdefault(
                                        reg_a.region_id, set()
                                    ).add(ch_s)

        # (b) Sibling & Post-Remat NodeLocal Merge + Intra-Region Structural CSE.
        def _reg_has_scatter_epilogue_cand(r_obj: _NodeLocalRegion) -> bool:
            r_own = set(r_obj.steps)
            for s_o in r_obj.external_outputs:
                for c_o in all_consumers[s_o]:
                    if (
                        c_o >= 0
                        and c_o not in r_own
                        and plan.steps[c_o].node.op == "runtime_indexed_scatter_add"
                    ):
                        return True
            return False

        def _reg_has_heavy_contraction(r_obj: _NodeLocalRegion) -> bool:
            return any(
                plan.steps[s_h].node.op in ("einsum", "sampled_contract")
                and int(_sym_product(sym_shapes[s_h]).factor) >= 64
                for s_h in r_obj.steps
            )

        sib_regs = list(node_regions)
        sib_ext_in: dict[int, set[int]] = {}
        for _sr in sib_regs:
            _sr_set = set(_sr.steps) | set(_sr.remat_steps)
            sib_ext_in[_sr.region_id] = {
                ch
                for s in (*_sr.remat_steps, *_sr.steps)
                for ch in _eff_nonvirt_deps(s)
                if is_dynamic_step[ch] and ch not in _sr_set
            }
        sib_changed = True
        while sib_changed:
            sib_changed = False
            for a_idx in range(len(sib_regs)):
                reg_a = sib_regs[a_idx]
                if (
                    reg_a.is_vec_ew
                    or not reg_a.external_outputs
                    or any(x in inline_gemm_absorbed for x in reg_a.steps)
                ):
                    continue
                a_first = reg_a.steps[0]
                a_last = reg_a.steps[-1]
                a_steps_set = set(reg_a.steps)
                a_remat_set = set(reg_a.remat_steps)
                a_ext_in = sib_ext_in.get(reg_a.region_id, set())
                a_has_nl = any(
                    _nonlead_sym_layout(sym_shapes[s], reg_a.sym_name) is not None
                    for s in (*reg_a.remat_steps, *reg_a.steps)
                ) or any(
                    _nonlead_sym_layout(sym_shapes[ch], reg_a.sym_name) is not None
                    for ch in a_ext_in
                )
                for b_idx in range(a_idx + 1, len(sib_regs)):
                    reg_b = sib_regs[b_idx]
                    if (
                        reg_b.is_vec_ew
                        or not reg_b.external_outputs
                        or reg_b.sym_name != reg_a.sym_name
                        or any(x in inline_gemm_absorbed for x in reg_b.steps)
                    ):
                        continue
                    gap_ab = reg_b.steps[0] - a_last
                    if gap_ab > 200:
                        break
                    b_steps_set = set(reg_b.steps)
                    b_remat_set = set(reg_b.remat_steps)
                    union_steps = a_steps_set | b_steps_set
                    if len(union_steps) > 80:
                        continue
                    # Don't mix leading-only E-chunkable regions with non-leading E regions.
                    b_ext_in = sib_ext_in.get(reg_b.region_id, set())
                    b_has_nl = any(
                        _nonlead_sym_layout(sym_shapes[s], reg_b.sym_name) is not None
                        for s in (*reg_b.remat_steps, *reg_b.steps)
                    ) or any(
                        _nonlead_sym_layout(sym_shapes[ch], reg_b.sym_name) is not None
                        for ch in b_ext_in
                    )
                    if (
                        edge_sym is not None
                        and reg_a.sym_name == edge_sym
                        and a_has_nl != b_has_nl
                    ):
                        continue
                    # Quick pre-filter: require shared remat steps, producer->consumer
                    # link, or shared same-symbol external dynamic inputs.
                    shared_remat = a_remat_set & b_remat_set
                    shared_remat_fl = sum(
                        int(_sym_product(sym_shapes[s]).factor) for s in shared_remat
                    )
                    shared_in = {
                        ch
                        for ch in (a_ext_in & b_ext_in)
                        if _sym_product(sym_shapes[ch]).sym == reg_a.sym_name
                    }
                    shared_in_fl = sum(
                        int(_sym_product(sym_shapes[ch]).factor) for ch in shared_in
                    )
                    new_ext = frozenset(
                        s
                        for s in (reg_a.external_outputs | reg_b.external_outputs)
                        if s in output_step_set
                        or s in csr_hbm_keep
                        or s in force_materialize_steps
                        or any(u not in union_steps for u in all_consumers[s])
                    )
                    elim_inter_fl = sum(
                        int(_sym_product(sym_shapes[s]).factor)
                        for s in reg_a.external_outputs
                        if s not in new_ext
                    )
                    # Also check if structural CSE finds cloned producers across a & b.
                    comb_remat = tuple(
                        sorted((a_remat_set | b_remat_set) - union_steps)
                    )
                    comb_steps = tuple(sorted(union_steps))
                    comb_all = (*comb_remat, *comb_steps)
                    cand_cse_ab = _find_region_structural_cse(
                        comb_all,
                        plan,
                        sym_shapes,
                        new_ext,
                        no_inline_steps=frozenset(nl_no_inline),
                    )
                    cse_saved_fl = sum(
                        int(_sym_product(sym_shapes[sd]).factor) for sd in cand_cse_ab
                    )
                    if not (
                        shared_remat_fl >= 32
                        or cse_saved_fl >= 32
                        or elim_inter_fl >= 64
                        or (shared_in_fl >= 128 and gap_ab <= 40)
                    ):
                        continue
                    # Keep merged kernel parameter footprint within fast
                    # constant-bank / register pressure bounds (<= 36 external
                    # dynamic slots).
                    merged_ext_in_cnt = len((a_ext_in | b_ext_in) - set(comb_all))
                    if (merged_ext_in_cnt + len(new_ext)) > 36:
                        continue
                    # Causal hoist check: every external non-virtual input of reg_b
                    # outside `union_steps | set(comb_remat)` must be available before
                    # `a_first` (the launch anchor of the merged region).
                    comb_all_set = set(comb_all)
                    hoist_ok_ab = True
                    for sb in (*reg_b.remat_steps, *reg_b.steps):
                        for ch_b in _eff_nonvirt_deps(sb):
                            if ch_b in comb_all_set:
                                continue
                            if (
                                (is_dynamic_step[ch_b] or ch_b in mutable_static_steps)
                                and plan.steps[ch_b].node.op
                                not in ("input", "constant")
                                and ch_b >= a_first
                            ):
                                hoist_ok_ab = False
                                break
                        if not hoist_ok_ab:
                            break
                    if not hoist_ok_ab:
                        continue
                    # L2-chunking safety guard for wide-gap sibling hoists.
                    if gap_ab > 16:
                        hoisted_out_fl = sum(
                            int(_sym_product(sym_shapes[s]).factor)
                            for s in reg_b.external_outputs
                            if s in new_ext
                        )
                        if (
                            hoisted_out_fl
                            > shared_remat_fl
                            + shared_in_fl
                            + elim_inter_fl
                            + cse_saved_fl
                            + 256
                        ):
                            continue
                    # Pack SMEM AFTER structural CSE deduplication so shared/cloned
                    # producers are never double-counted.
                    ab_offs, ab_smf, ab_al, ab_inl = _pack_smem_intervals(
                        comb_all,
                        plan,
                        sym_shapes,
                        new_ext,
                        step_dep_overrides=nl_dep_overrides or None,
                        no_inline_steps=frozenset(nl_no_inline),
                        cse_aliases=cand_cse_ab or None,
                    )
                    eff_cap_ab = (
                        _fold_e_max_smf
                        if (edge_sym is not None and reg_a.sym_name == edge_sym)
                        else min(_fold_e_max_smf, _fold_n_cap_4blk)
                    )
                    max_orig_smf = max(reg_a.smem_floats, reg_b.smem_floats)
                    if ab_smf > eff_cap_ab:
                        continue
                    if ab_smf > 760 and ab_smf > max_orig_smf + 128:
                        continue
                    # Protect high-occupancy atomic scatter epilogue regions
                    # (kNodesPerBlk=8, 32 warps/SM) from being dragged into
                    # high-SMEM (>760 floats, kNodesPerBlk=4) contraction
                    # kernels where atomic coalescing halves and latency-hiding
                    # occupancy drops from 32 to 12 warps/SM.
                    if ab_smf > 760 and (
                        _reg_has_scatter_epilogue_cand(reg_a)
                        != _reg_has_scatter_epilogue_cand(reg_b)
                    ):
                        continue
                    # Do not serialize two independent heavy compute-bound
                    # contraction regions (`smem > 400`) into one kernel: on
                    # wide multi-SM GPUs they overlap across DAG streams and
                    # fusing them forces the lower-register sibling to run at
                    # the heavier sibling's reduced occupancy.
                    if (
                        reg_a.smem_floats > 400
                        and reg_b.smem_floats > 400
                        and _reg_has_heavy_contraction(reg_a)
                        and _reg_has_heavy_contraction(reg_b)
                    ):
                        continue
                    sib_regs[a_idx] = _NodeLocalRegion(
                        region_id=reg_a.region_id,
                        steps=comb_steps,
                        external_outputs=new_ext,
                        smem_offsets=ab_offs,
                        smem_floats=ab_smf,
                        is_vec_ew=False,
                        vec_width=0,
                        sym_name=reg_a.sym_name,
                        remat_steps=comb_remat,
                        smem_aliases=ab_al,
                        smem_inlines=ab_inl,
                        smem_alias_targets=tuple(
                            sorted(
                                (sd, cand_cse_ab[sd])
                                for sd in cand_cse_ab
                                if sd in ab_al
                            )
                        ),
                    )
                    for s_drop in (
                        reg_a.external_outputs | reg_b.external_outputs
                    ) - new_ext:
                        internal_smem_only.add(s_drop)
                    new_ext_in_a = (a_ext_in | b_ext_in) - comb_all_set
                    sib_ext_in[reg_a.region_id] = new_ext_in_a
                    for ch_b in b_ext_in - comb_all_set:
                        all_consumers[ch_b].add(comb_steps[0])
                    sib_regs.pop(b_idx)
                    sib_changed = True
                    break
                if sib_changed:
                    break
        node_regions = [
            _NodeLocalRegion(
                region_id=new_id,
                steps=r.steps,
                external_outputs=r.external_outputs,
                smem_offsets=r.smem_offsets,
                smem_floats=r.smem_floats,
                is_vec_ew=r.is_vec_ew,
                vec_width=r.vec_width,
                sym_name=r.sym_name,
                remat_steps=r.remat_steps,
                smem_aliases=r.smem_aliases,
                smem_inlines=r.smem_inlines,
                smem_alias_targets=r.smem_alias_targets,
            )
            for new_id, r in enumerate(sib_regs)
        ]
        reg_ext_dyn_in = {
            r.region_id: {
                ch
                for s in (*r.remat_steps, *r.steps)
                for ch in _eff_nonvirt_deps(s)
                if is_dynamic_step[ch]
                and ch not in set(r.steps)
                and ch not in set(r.remat_steps)
            }
            for r in node_regions
        }

        # Relocate any reusable mutable static-arena step whose read lifetime was
        # extended past its original plan.steps[ch].last_use by cross-region
        # rematerialization (Pass 3b-i or 3b-ii) to a dedicated tail slot in
        # static_arena. This prevents later reusable static steps from clobbering
        # it before the consumer region runs while preserving all pinned prefix
        # weight/table offsets and full Pass 3b-ii HBM savings.
        extended_mut_static: set[int] = set()
        for reg in node_regions:
            if not reg.remat_steps:
                continue
            r_end = reg.steps[-1]
            for s_rm in reg.remat_steps:
                for d_rm in (s_rm, *_collect_virtual_deps(plan, s_rm)):
                    for ch_rm in plan.steps[d_rm].inputs:
                        if (
                            not plan.steps[ch_rm].virtual
                            and ch_rm in mutable_static_steps
                            and plan.steps[ch_rm].node.op not in ("input", "constant")
                            and ch_rm not in node_invariant_widths
                            and plan.steps[ch_rm].node.spec.size > 0
                            and int(plan.steps[ch_rm].last_use) < r_end
                        ):
                            extended_mut_static.add(ch_rm)
        for ch_ext in sorted(extended_mut_static):
            static_arena_bytes = (static_arena_bytes + 15) & ~15
            static_offsets[ch_ext] = static_arena_bytes
            static_arena_bytes += int(
                plan.steps[ch_ext].node.spec.size
                * plan.steps[ch_ext].node.spec.itemsize
            )
        static_arena_bytes = (static_arena_bytes + 15) & ~15

        for reg in node_regions:
            for s in reg.steps:
                step_to_region[s] = reg
                if s not in reg.external_outputs:
                    internal_smem_only.add(s)

    return NodeLocalSegmentResult(
        _eff_nonvirt_deps=_eff_nonvirt_deps,
        all_consumers=all_consumers,
        direct_sparse_a_info=direct_sparse_a_info,
        folded_stranded_steps=folded_stranded_steps,
        gemm_steps=gemm_steps,
        inline_gemm_absorbed=inline_gemm_absorbed,
        inline_mma_absorbed=inline_mma_absorbed,
        inline_mma_budget=inline_mma_budget,
        inline_simt_absorbed=inline_simt_absorbed,
        inline_simt_budget=inline_simt_budget,
        node_regions=node_regions,
        reg_ext_dyn_in=reg_ext_dyn_in,
        static_arena_bytes=static_arena_bytes,
        step_to_region=step_to_region,
        support_backing_sources=support_backing_sources,
        support_elided_steps=support_elided_steps,
        support_step_dep_overrides=support_step_dep_overrides,
        unbatched_gemm_steps=unbatched_gemm_steps,
    )
