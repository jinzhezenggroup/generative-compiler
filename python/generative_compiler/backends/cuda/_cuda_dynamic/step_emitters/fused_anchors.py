"""Fused anchor step emitters (sparse GEMM, CSR/BSS/moment, MLP, Tile/FSC, NodeLocal, row-dot)."""

from __future__ import annotations

import typing

from ...cuda_resident_dynamic_plan import (
    _nonlead_sym_layout,
)
from ..fused_static_chain import (
    emit_fused_static_chain_mma_kernel,
    emit_fused_static_chain_simt_kernel,
)
from ..sparse_static_gemm import emit_sparse_static_gemm_kernels_and_launch
from ..tile_gemm_fusion import (
    emit_tile_cross_gemm_kernel,
    emit_tile_cross_gemm_simt_kernel,
)

if typing.TYPE_CHECKING:
    from .state import StepEmitState


def try_emit_fused_anchor(state: StepEmitState, i: int, step: typing.Any) -> bool:
    """Emit a fused anchor or skip an absorbed step; return True if handled."""
    ctx = state.ctx
    _add_eval = ctx._add_eval
    _classify_step_node_reads = ctx._classify_step_node_reads
    _is_pure_pointwise_node_op = ctx._is_pure_pointwise_node_op
    _rb_node_sym = ctx._rb_node_sym
    _region_rw_slots = ctx._region_rw_slots
    _static_key = ctx._static_key
    bss_absorbed = ctx.bss_absorbed
    bss_bwd_launch_by_step = ctx.bss_bwd_launch_by_step
    bss_bwd_skip_steps = ctx.bss_bwd_skip_steps
    bss_fwd_launch_by_step = ctx.bss_fwd_launch_by_step
    bss_inline_match = ctx.bss_inline_match
    bss_matches = ctx.bss_matches
    concat_gemm_elided = ctx.concat_gemm_elided
    csr_absorbed = ctx.csr_absorbed
    csr_bwd_launch = ctx.csr_bwd_launch
    csr_fwd_launch = ctx.csr_fwd_launch
    csr_match = ctx.csr_match
    csr_tile_absorbed = ctx.csr_tile_absorbed
    csr_tile_launch = ctx.csr_tile_launch
    dual_sum_dynk_elided = ctx.dual_sum_dynk_elided
    dyn_slot_id = ctx.dyn_slot_id
    dynk_prologue_elided_regions = ctx.dynk_prologue_elided_regions
    edge_demat_match = ctx.edge_demat_match
    edge_gemm_csr_match = ctx.edge_gemm_csr_match
    folded_stranded_steps = ctx.folded_stranded_steps
    force_materialize_steps = ctx.force_materialize_steps
    fp16_dyn_steps = ctx.fp16_dyn_steps
    fp16_weight_map = ctx.fp16_weight_map
    fsc_absorbed = ctx.fsc_absorbed
    fsc_by_anchor = ctx.fsc_by_anchor
    fused_dot_absorbed = ctx.fused_dot_absorbed
    fused_dot_by_reg = ctx.fused_dot_by_reg
    fused_dot_epilogue = ctx.fused_dot_epilogue
    fused_fp16_reg_step = ctx.fused_fp16_reg_step
    fwd_mlp_match = ctx.fwd_mlp_match
    identity_copy_alias = ctx.identity_copy_alias
    interleaved_batched_elided = ctx.interleaved_batched_elided
    kernel_defs = ctx.kernel_defs
    load_time_stmts = ctx.load_time_stmts
    mlp_absorbed = ctx.mlp_absorbed
    mlp_eval_launch = ctx.mlp_eval_launch
    mlp_match = ctx.mlp_match
    mutable_static_steps = ctx.mutable_static_steps
    nl_receiver_csr_launches = ctx.nl_receiver_csr_launches
    nl_scatter_absorbed = ctx.nl_scatter_absorbed
    nl_scatter_by_reg = ctx.nl_scatter_by_reg
    node_invariant_widths = ctx.node_invariant_widths
    plan = ctx.plan
    prefix = ctx.prefix
    rc_moment_absorbed = ctx.rc_moment_absorbed
    rc_moment_bwd_launch = ctx.rc_moment_bwd_launch
    rc_moment_fwd_launch = ctx.rc_moment_fwd_launch
    reg_ext_dyn_in = ctx.reg_ext_dyn_in
    region_emitted = ctx.region_emitted
    row_dot_info = ctx.row_dot_info
    row_sym = ctx.row_sym
    shared_a_b2_elided = ctx.shared_a_b2_elided
    slice_gemm_elided = ctx.slice_gemm_elided
    sparse_gemm_absorbed = ctx.sparse_gemm_absorbed
    sparse_gemm_specs = ctx.sparse_gemm_specs
    sparse_gemm_val_offsets = ctx.sparse_gemm_val_offsets
    static_gemm_add_elided = ctx.static_gemm_add_elided
    static_identity_alias = ctx.static_identity_alias
    static_offsets = ctx.static_offsets
    step_to_region = ctx.step_to_region
    support_elided_steps = ctx.support_elided_steps
    sym_ids = ctx.sym_ids
    sym_roles = ctx.sym_roles
    sym_shapes = ctx.sym_shapes
    table_offsets = ctx.table_offsets
    tile_gemm_absorbed = ctx.tile_gemm_absorbed
    tile_gemm_by_anchor = ctx.tile_gemm_by_anchor
    tile_gemm_simt_fp32 = ctx.tile_gemm_simt_fp32
    uniform_constants = ctx.uniform_constants
    use_bf16_gemm = ctx.use_bf16_gemm
    _emit_region_kernel = state.emit_region_kernel
    _set_fp16_scratch_cache = state.set_fp16_scratch_cache
    emitted_tile_gemm_ids = state.emitted_tile_gemm_ids
    emitted_fsc_ids = state.emitted_fsc_ids
    if i in sparse_gemm_specs:
        _sg_spec = sparse_gemm_specs[i]
        _sg_defs, _sg_load, _sg_eval = emit_sparse_static_gemm_kernels_and_launch(
            _sg_spec,
            prefix=prefix,
            sym_ids=sym_ids,
            dyn_slot_id=dyn_slot_id,
            static_offsets=static_offsets,
            fp16_dyn_steps=fp16_dyn_steps,
            use_bf16_gemm=use_bf16_gemm,
            sp_val_arena_off=sparse_gemm_val_offsets[i],
        )
        kernel_defs.append(_sg_defs)
        load_time_stmts.append(_sg_load)
        _sg_reads: list[typing.Any] = [dyn_slot_id[_sg_spec.x_step]]
        if _sg_spec.x_mul_step is not None:
            _sg_reads.append(dyn_slot_id[_sg_spec.x_mul_step])
        _sg_chunk_ok = (not _sg_spec.x_is_ks) and (not _sg_spec.store_as_ns)
        _add_eval(
            _sg_eval,
            i,
            i,
            (dyn_slot_id[i],),
            tuple(_sg_reads),
            force_lane0=False,
            cost=2,
            chunk_sym=_sg_spec.sym if _sg_chunk_ok else None,
            chunk_kind="normal" if _sg_chunk_ok else "none",
        )
        return True
    if (
        i not in tile_gemm_by_anchor
        and i not in fsc_by_anchor
        and (
            (step.virtual and i not in force_materialize_steps)
            or i in uniform_constants
            or i in fused_dot_absorbed
            or i in concat_gemm_elided
            or i in slice_gemm_elided
            or i in static_gemm_add_elided
            or i in dual_sum_dynk_elided
            or i in interleaved_batched_elided
            or i in shared_a_b2_elided
            or i in nl_scatter_absorbed
            or i in sparse_gemm_absorbed
            or i in identity_copy_alias
            or i in static_identity_alias
            or i in folded_stranded_steps
        )
    ):
        return True
    if step.node.op in ("input", "constant"):
        return True
    if i in bss_fwd_launch_by_step:
        bm_f = next(
            (bm for bm in bss_matches if bm.fwd_scatter_step == i),
            bss_inline_match.bss if bss_inline_match is not None else None,
        )
        r_bm = (
            [
                dyn_slot_id[s]
                for s in (
                    bm_f.x_step,
                    bm_f.b_step,
                    bm_f.dst_idx_step,
                    bm_f.h_table_step,
                    bm_f.h_idx_step,
                )
                if s is not None and s in dyn_slot_id
            ]
            if bm_f is not None
            else (
                [
                    dyn_slot_id[s]
                    for s in (
                        edge_gemm_csr_match.edge_vec_step,
                        edge_gemm_csr_match.dst_idx_step,
                        edge_gemm_csr_match.dst_type_e_step,
                        edge_gemm_csr_match.src_type_e_step,
                    )
                    if s is not None and s in dyn_slot_id
                ]
                if edge_gemm_csr_match is not None
                and edge_gemm_csr_match.fwd_scatter_step == i
                else []
            )
        )
        if edge_demat_match is not None and edge_demat_match.fwd_anchor_step == i:
            w_bm = [
                dyn_slot_id[s]
                for s in edge_demat_match.fwd_scatter_steps
                if s in dyn_slot_id
            ]
            r_bm = [_static_key(s) for s in edge_demat_match.mutable_static_deps]
        else:
            w_bm = [dyn_slot_id[i]] if i in dyn_slot_id else []
        _add_eval(
            bss_fwd_launch_by_step[i],
            i,
            i,
            w_bm,
            r_bm,
            force_lane0=True,
            cost=3,
            coalescing_barrier=True,
        )
        return True
    if i in bss_bwd_launch_by_step:
        bm_b = next(
            (bm for bm in bss_matches if bm.bwd_trigger_step == i),
            bss_inline_match.bss if bss_inline_match is not None else None,
        )
        if bm_b is not None:
            r_bm = [
                dyn_slot_id[s]
                for s in (
                    bm_b.dacc_step,
                    bm_b.x_step,
                    bm_b.b_step,
                    bm_b.dst_idx_step,
                    bm_b.h_table_step,
                    bm_b.h_idx_step,
                )
                if s is not None and s in dyn_slot_id
            ]
            w_bm = [
                dyn_slot_id[s]
                for s in (bm_b.dx_step, bm_b.db_step, bm_b.dh_table_step)
                if s is not None and s in dyn_slot_id
            ]
        elif edge_demat_match is not None and edge_demat_match.edge_grad_step == i:
            r_bm = [
                dyn_slot_id[d_s]
                for d_s in edge_demat_match.bwd_d_out_steps
                if d_s in dyn_slot_id
            ] + [_static_key(s) for s in edge_demat_match.mutable_static_deps]
            w_bm = []
        elif (
            edge_gemm_csr_match is not None and edge_gemm_csr_match.edge_grad_step == i
        ):
            r_bm = [
                dyn_slot_id[s]
                for s in (
                    edge_gemm_csr_match.d_out_step,
                    edge_gemm_csr_match.edge_vec_step,
                    edge_gemm_csr_match.dst_idx_step,
                    edge_gemm_csr_match.dst_type_e_step,
                    edge_gemm_csr_match.src_type_e_step,
                )
                if s is not None and s in dyn_slot_id
            ]
            w_bm = [dyn_slot_id[i]] if i in dyn_slot_id else []
        else:
            r_bm = []
            w_bm = []
        _add_eval(
            bss_bwd_launch_by_step[i],
            i,
            i,
            w_bm,
            r_bm,
            force_lane0=True,
            cost=3,
            coalescing_barrier=True,
        )
        return True
    if i in rc_moment_fwd_launch:
        (
            _rm_full,
            _rm_chunk,
            _rm_m1,
            _rm_m2,
            _rm_pz,
            _rm_sym,
            _rm_is_csr_red,
            _rm_w,
            _rm_r,
        ) = rc_moment_fwd_launch[i]
        _add_eval(
            _rm_full,
            i,
            i,
            _rm_w,
            _rm_r,
            force_lane0=False,
            cost=3,
            chunk_sym=_rm_sym,
            chunk_kind="accum",
            pre_zero_stmt=_rm_pz,
            chunk_stmt=_rm_chunk,
            mode1_band_stmt=_rm_m1,
            mode2_chunk_stmt=_rm_m2,
            accum_writes=tuple(_rm_w),
            is_dst_csr_reduction=_rm_is_csr_red,
        )
        return True
    if i in rc_moment_bwd_launch:
        (
            _rm_full,
            _rm_chunk,
            _rm_m1,
            _rm_m2,
            _rm_sym,
            _rm_dst_n_slots,
            _rm_w,
            _rm_r,
        ) = rc_moment_bwd_launch[i]
        _add_eval(
            _rm_full,
            i,
            i,
            _rm_w,
            _rm_r,
            force_lane0=False,
            cost=3,
            chunk_sym=_rm_sym,
            chunk_kind="normal",
            chunk_stmt=_rm_chunk,
            mode1_band_stmt=_rm_m1,
            mode2_chunk_stmt=_rm_m2,
            reads_dst_only_node_slots=_rm_dst_n_slots,
        )
        return True
    if i in csr_tile_launch:
        _ct_stmt, _ct_w, _ct_r = csr_tile_launch[i]
        _add_eval(
            _ct_stmt,
            i,
            i,
            tuple(_ct_w),
            tuple(_ct_r),
            force_lane0=False,
            cost=3,
        )
        return True
    if i in csr_tile_absorbed:
        return True
    if i in bss_bwd_skip_steps or i in bss_absorbed or i in rc_moment_absorbed:
        return True
    if csr_match is not None:
        if i == csr_match.fwd_scatter_step:
            _add_eval(
                csr_fwd_launch,
                i,
                i,
                (dyn_slot_id[i],),
                (),
                force_lane0=True,
                cost=3,
                coalescing_barrier=True,
            )
            return True
        if i == csr_match.bwd_grad_output_step:
            bwd_in_s = plan.steps[csr_match.bwd_select_step].inputs[0]
            _add_eval(
                csr_bwd_launch,
                i,
                i,
                (),
                (dyn_slot_id[bwd_in_s],) if bwd_in_s in dyn_slot_id else (),
                force_lane0=True,
                cost=3,
                coalescing_barrier=True,
            )
            return True
        if i in csr_absorbed:
            return True
    if mlp_match is not None:
        if i == mlp_match.anchor_step:
            r_mlp = [
                dyn_slot_id[s]
                for s in (mlp_match.x_step, mlp_match.e_bias_step)
                if s is not None and s in dyn_slot_id
            ]
            w_mlp = [
                dyn_slot_id[s] if s in dyn_slot_id else _static_key(s)
                for s in (
                    mlp_match.dx_step,
                    mlp_match.atom_energy_step,
                    mlp_match.total_energy_step,
                )
                if s is not None and (s in dyn_slot_id or s in mutable_static_steps)
            ]
            _add_eval(
                mlp_eval_launch,
                mlp_match.first_step,
                i,
                w_mlp,
                r_mlp,
                uses_cublas=True,
                force_lane0=True,
                cost=4,
                coalescing_barrier=True,
            )
            return True
        if i in mlp_absorbed:
            return True
    elif fwd_mlp_match is not None:
        if i == fwd_mlp_match.anchor_step:
            r_mlp = (
                [dyn_slot_id[fwd_mlp_match.x_step]]
                if fwd_mlp_match.x_step in dyn_slot_id
                else []
            )
            w_mlp = (
                [dyn_slot_id[fwd_mlp_match.out_step]]
                if fwd_mlp_match.out_step in dyn_slot_id
                else []
            )
            _add_eval(
                mlp_eval_launch,
                fwd_mlp_match.first_step,
                i,
                w_mlp,
                r_mlp,
                uses_cublas=False,
                force_lane0=False,
                cost=3,
                coalescing_barrier=True,
            )
            return True
        if i in mlp_absorbed:
            return True

    if i in tile_gemm_absorbed:
        if i in tile_gemm_by_anchor:
            _tgr = tile_gemm_by_anchor[i]
            if tile_gemm_simt_fp32:
                _tg_ksrc, _tg_launch, _tg_w, _tg_r = emit_tile_cross_gemm_simt_kernel(
                    _tgr,
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    node_invariant_widths=node_invariant_widths,
                    prefix=prefix,
                )
            else:
                _tg_ksrc, _tg_launch, _tg_w, _tg_r = emit_tile_cross_gemm_kernel(
                    _tgr,
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    fp16_dyn_steps=frozenset(fp16_dyn_steps),
                    fp16_weight_map=fp16_weight_map,
                    node_invariant_widths=node_invariant_widths,
                    use_bf16=use_bf16_gemm,
                    prefix=prefix,
                )
            kernel_defs.append(_tg_ksrc)
            emitted_tile_gemm_ids.add(_tgr.region_id)
            _tg_dst_n, _tg_non_dst_n = _classify_step_node_reads(_tgr.absorbed_steps)
            _tg_is_row_node = (
                _tgr.sym_name == _rb_node_sym
                and _tgr.sym_factor == 1
                and ("ctx->d_dyn_offsets" not in _tg_launch)
                and _is_pure_pointwise_node_op(
                    _tgr.absorbed_steps, _tg_w, _tg_r, uses_offs_ptr=False
                )
            )
            _add_eval(
                _tg_launch,
                _tgr.first_step,
                _tgr.anchor_step,
                _tg_w,
                _tg_r,
                uses_cublas=False,
                force_lane0=False,
                cost=2,
                chunk_sym=_tgr.sym_name,
                chunk_kind="normal",
                is_pointwise_node_op=_tg_is_row_node,
                reads_dst_only_node_slots=_tg_dst_n,
                reads_non_dst_node_slots=_tg_non_dst_n,
            )
        return True

    if i in fsc_absorbed:
        if i in fsc_by_anchor:
            _fscr = fsc_by_anchor[i]
            if _fscr.use_mma:
                _fsc_ksrc, _fsc_launch, _fsc_w, _fsc_r = (
                    emit_fused_static_chain_mma_kernel(
                        _fscr,
                        plan=plan,
                        sym_shapes=sym_shapes,
                        sym_ids=sym_ids,
                        uniform_constants=uniform_constants,
                        static_offsets=static_offsets,
                        table_offsets=table_offsets,
                        mutable_static_steps=mutable_static_steps,
                        dyn_slot_id=dyn_slot_id,
                        fp16_dyn_steps=frozenset(fp16_dyn_steps),
                        fp16_weight_map=fp16_weight_map,
                        node_invariant_widths=node_invariant_widths,
                        use_bf16=use_bf16_gemm,
                        prefix=prefix,
                    )
                )
            else:
                _fsc_ksrc, _fsc_launch, _fsc_w, _fsc_r = (
                    emit_fused_static_chain_simt_kernel(
                        _fscr,
                        plan=plan,
                        sym_shapes=sym_shapes,
                        sym_ids=sym_ids,
                        uniform_constants=uniform_constants,
                        static_offsets=static_offsets,
                        table_offsets=table_offsets,
                        mutable_static_steps=mutable_static_steps,
                        dyn_slot_id=dyn_slot_id,
                        node_invariant_widths=node_invariant_widths,
                        prefix=prefix,
                    )
                )
            kernel_defs.append(_fsc_ksrc)
            emitted_fsc_ids.add(_fscr.region_id)
            _fsc_dst_n, _fsc_non_dst_n = _classify_step_node_reads(_fscr.absorbed_steps)
            _fsc_is_row_node = (
                _fscr.sym_name == _rb_node_sym
                and _fscr.sym_factor == 1
                and ("ctx->d_dyn_offsets" not in _fsc_launch)
                and _is_pure_pointwise_node_op(
                    _fscr.absorbed_steps, _fsc_w, _fsc_r, uses_offs_ptr=False
                )
            )
            _add_eval(
                _fsc_launch,
                _fscr.first_step,
                _fscr.anchor_step,
                _fsc_w,
                _fsc_r,
                uses_cublas=False,
                force_lane0=False,
                cost=2,
                chunk_sym=_fscr.sym_name,
                chunk_kind="normal",
                is_pointwise_node_op=_fsc_is_row_node,
                reads_dst_only_node_slots=_fsc_dst_n,
                reads_non_dst_node_slots=_fsc_non_dst_n,
            )
        return True

    if i in support_elided_steps:
        return True
    if i in step_to_region:
        reg = step_to_region[i]
        if reg.region_id in dynk_prologue_elided_regions:
            region_emitted.add(reg.region_id)
            return True
        if reg.region_id not in region_emitted:
            region_emitted.add(reg.region_id)
            ksrc, launch = _emit_region_kernel(reg)
            if not launch:
                return True
            kernel_defs.append(ksrc)
            w_r, r_r = _region_rw_slots(reg)
            uses_fp16_scr = reg.region_id in fused_fp16_reg_step
            fe_r = fused_dot_epilogue.get(reg.region_id)
            writes_static = bool(
                fe_r is not None and fe_r[1] is not None and fe_r[1] not in dyn_slot_id
            )
            _reg_has_nonlead_io = any(
                _nonlead_sym_layout(sym_shapes[s_io], reg.sym_name) is not None
                for s_io in reg.external_outputs
            ) or any(
                _nonlead_sym_layout(sym_shapes[ch_io], reg.sym_name) is not None
                for ch_io in reg_ext_dyn_in.get(reg.region_id, ())
            )
            nl_chunk_ok = (
                reg.region_id not in fused_dot_by_reg
                and reg.region_id not in fused_dot_epilogue
                and not _reg_has_nonlead_io
            )
            reg_sc_list = nl_scatter_by_reg.get(reg.region_id)
            nl_mode1_band = ""
            nl_mode2_chunk = ""
            nl_m1_skip_pz = False
            nl_is_dst_csr_red = False
            if reg_sc_list:
                _rb_dst_step_nl = sym_roles.canonical_dst_idx_step
                _rb_node_sid_nl = (
                    sym_ids.get(_rb_node_sym, -1) if _rb_node_sym is not None else -1
                )

                def _unwrap_map_nl(ms_i: int) -> int:
                    cur_m = ms_i
                    seen_m: set[int] = set()
                    while cur_m not in seen_m:
                        seen_m.add(cur_m)
                        st_m = plan.steps[cur_m]
                        if (
                            st_m.node.op in ("reshape", "stop_gradient")
                            and len(st_m.inputs) == 1
                        ):
                            cur_m = st_m.inputs[0]
                            continue
                        break
                    return cur_m

                _all_dst_scatters = bool(
                    nl_chunk_ok
                    and (not uses_fp16_scr)
                    and (not writes_static)
                    and _rb_dst_step_nl is not None
                    and _rb_node_sid_nl >= 0
                    and reg.sym_name != _rb_node_sym
                    and all(
                        _sc_z in dyn_slot_id
                        and _ds_z == _rb_node_sid_nl
                        and _unwrap_map_nl(_ms_z) == _rb_dst_step_nl
                        for _, _sc_z, _ms_z, _ds_z, _ in reg_sc_list
                    )
                )
                if reg.region_id in nl_receiver_csr_launches:
                    (
                        nl_full_stmt,
                        nl_pre_zero,
                        nl_chunk_launch,
                        nl_mode1_band,
                        nl_mode2_chunk,
                        nl_m1_skip_pz,
                    ) = nl_receiver_csr_launches[reg.region_id]
                else:
                    _sc_zero_parts = [
                        f"  {{\n"
                        f"    const int64_t dst_cnt = ({_w_z}LL * ctx->sym_extents[{_ds_z}]);\n"
                        f"    if (dst_cnt > 0) {{\n"
                        f"      cudaMemsetAsync(reinterpret_cast<float*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[_sc_z]}]), 0, static_cast<size_t>(dst_cnt) * sizeof(float), stream);\n"
                        f"    }}\n"
                        f"  }}"
                        for _, _sc_z, _, _ds_z, _w_z in reg_sc_list
                    ]
                    nl_pre_zero = "\n".join(_sc_zero_parts)
                    nl_full_stmt = f"{nl_pre_zero}\n{launch}"
                    nl_chunk_launch = launch
                    nl_mode1_band = launch
                    # Clamp Mode-2 staged padding edges inside non-CSR scatter NodeLocal kernels.
                    _m2_lines_nl: list[str] = []
                    for _ln_m2 in launch.splitlines():
                        if (
                            f"{prefix}nodelocal_r{reg.region_id}<" in _ln_m2
                            and _ln_m2.rstrip().endswith(");")
                        ):
                            _ln_m2 = _ln_m2.rstrip()[:-2] + ", _d_rptr_rb, _n0, _n1);"
                        _m2_lines_nl.append(_ln_m2)
                    nl_mode2_chunk = "\n".join(_m2_lines_nl)
                nl_is_dst_csr_red = _all_dst_scatters
                nl_chunk_kind = "accum" if nl_chunk_ok else "none"
                nl_acc_writes = tuple(
                    dyn_slot_id[_sc_z]
                    for _, _sc_z, _, _, _ in reg_sc_list
                    if _sc_z in dyn_slot_id
                )
            else:
                nl_pre_zero = ""
                nl_full_stmt = launch
                nl_chunk_launch = ""
                nl_chunk_kind = "normal" if nl_chunk_ok else "none"
                nl_acc_writes = ()
            nl_all_steps = (*reg.remat_steps, *reg.steps)
            nl_dst_only_n, nl_non_dst_n = _classify_step_node_reads(nl_all_steps)
            nl_uses_offs_ptr = "ctx->d_dyn_offsets" in launch
            nl_is_pw_node = (
                nl_chunk_ok
                and nl_chunk_kind == "normal"
                and reg.sym_name == _rb_node_sym
                and (not uses_fp16_scr)
                and (not writes_static)
                and _is_pure_pointwise_node_op(
                    nl_all_steps, w_r, r_r, uses_offs_ptr=nl_uses_offs_ptr
                )
            )
            reg_op_id = _add_eval(
                nl_full_stmt,
                reg.steps[0],
                reg.steps[-1],
                w_r,
                r_r,
                uses_cublas=uses_fp16_scr,
                force_lane0=uses_fp16_scr or writes_static,
                chunk_sym=reg.sym_name if nl_chunk_ok else None,
                chunk_kind=nl_chunk_kind,
                pre_zero_stmt=nl_pre_zero if nl_chunk_ok else "",
                chunk_stmt=nl_chunk_launch if (reg_sc_list and nl_chunk_ok) else "",
                mode1_band_stmt=nl_mode1_band if (reg_sc_list and nl_chunk_ok) else "",
                mode2_chunk_stmt=nl_mode2_chunk
                if (reg_sc_list and nl_chunk_ok)
                else "",
                mode1_skips_pre_zero=bool(nl_m1_skip_pz and nl_is_dst_csr_red),
                writes_scratch=uses_fp16_scr,
                accum_writes=nl_acc_writes,
                is_dst_csr_reduction=nl_is_dst_csr_red,
                is_pointwise_node_op=nl_is_pw_node,
                reads_dst_only_node_slots=nl_dst_only_n,
                reads_non_dst_node_slots=nl_non_dst_n,
            )
            if uses_fp16_scr:
                _set_fp16_scratch_cache(
                    fused_fp16_reg_step[reg.region_id][0], reg_op_id
                )
        return True

    if i in row_dot_info:
        # Coalesced 1-warp-per-atom float4 row dot-product kernel (replaces
        # 32x-uncoalesced 1-thread-per-atom einsum loop).
        x_s, w_s, w_len, alpha_f = row_dot_info[i]
        x_sl = dyn_slot_id[x_s]
        d_sl = dyn_slot_id[i]
        w_off = static_offsets[w_s]
        kname = f"{prefix}step_{i}_rowdot"
        scale_expr = "acc" if alpha_f == 1.0 else f"(acc * {alpha_f:.9e}f)"
        kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena, size_t dyn_off_x, size_t dyn_off_out) {{
  const int warp_in_blk = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t node_i = static_cast<int64_t>(blockIdx.x) * 8LL + warp_in_blk;
  if (node_i >= n_nodes) return;
  const float4* __restrict__ x4 = reinterpret_cast<const float4*>(dyn_arena + dyn_off_x) + node_i * ({w_len // 4}LL);
  const float4* __restrict__ w4 = reinterpret_cast<const float4*>(static_arena + {w_off}ULL);
  float acc = 0.0f;
  for (int c4 = lane; c4 < {w_len // 4}; c4 += 32) {{
    const float4 xv = x4[c4];
    const float4 wv = __ldg(w4 + c4);
    acc = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, acc))));
  }}
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) reinterpret_cast<float*>(dyn_arena + dyn_off_out)[node_i] = {scale_expr};
}}
""")
        assert row_sym is not None
        n_sid = sym_ids[row_sym]
        _add_eval(
            f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{n_sid}];
    if (n_nodes > 0) {{
      const int blocks = static_cast<int>((n_nodes + 7LL) / 8LL);
      {kname}<<<blocks, 256, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena, ctx->dyn_offsets[{x_sl}], ctx->dyn_offsets[{d_sl}]);
    }}
  }}""",
            i,
            i,
            (d_sl,),
            (x_sl,),
        )
        return True

    return False
