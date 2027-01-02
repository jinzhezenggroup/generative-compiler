"""Direct cuBLAS, low-precision, SIMT/MMA, and dynamic-B GEMM step emitter."""

from __future__ import annotations

import typing
from fractions import Fraction

from .....ir.dynamic_symbolic import _gemm_sym_dims
from ...cuda_gemm import gemm_contract
from .gemm_dynk_emit import GemmStepSetup, emit_dynk_gemm_branch

if typing.TYPE_CHECKING:
    from .state import StepEmitState


def try_emit_gemm_step(state: StepEmitState, i: int, step: typing.Any) -> bool:
    """Emit a ``gemm_steps`` entry; return True if handled."""
    ctx = state.ctx
    _add_eval = ctx._add_eval
    _bcast_a_max_elems = ctx._bcast_a_max_elems
    _classify_step_node_reads = ctx._classify_step_node_reads
    _is_pure_pointwise_node_op = ctx._is_pure_pointwise_node_op
    _rb_node_sym = ctx._rb_node_sym
    _static_key = ctx._static_key
    _static_read_keys = ctx._static_read_keys
    batched_static_zero_ranges = ctx.batched_static_zero_ranges
    concat_gemm_elided = ctx.concat_gemm_elided
    depends_on_dyn_input = ctx.depends_on_dyn_input
    disjoint_static_zero_steps = ctx.disjoint_static_zero_steps
    dyn_slot_id = ctx.dyn_slot_id
    fp16_dyn_steps = ctx.fp16_dyn_steps
    fp16_weight_map = ctx.fp16_weight_map
    fused_fp16_gemms = ctx.fused_fp16_gemms
    gemm_beta1_alias = ctx.gemm_beta1_alias
    gemm_precision = ctx.gemm_precision
    gemm_steps = ctx.gemm_steps
    interleaved_a_src = ctx.interleaved_a_src
    interleaved_b_src = ctx.interleaved_b_src
    interleaved_c_alias = ctx.interleaved_c_alias
    is_dynamic_step = ctx.is_dynamic_step
    load_time_stmts = ctx.load_time_stmts
    lowp_cast_kname = ctx.lowp_cast_kname
    lowp_cuda_ty = ctx.lowp_cuda_ty
    lowp_ty = ctx.lowp_ty
    mutable_static_steps = ctx.mutable_static_steps
    node_invariant_widths = ctx.node_invariant_widths
    plan = ctx.plan
    prefix = ctx.prefix
    rgg_simt_budget = ctx.rgg_simt_budget
    single_mma_configs = ctx.single_mma_configs
    single_simt_configs = ctx.single_simt_configs
    slice_gemm_elided = ctx.slice_gemm_elided
    static_gemm_add_beta1 = ctx.static_gemm_add_beta1
    static_gemm_add_read_target = ctx.static_gemm_add_read_target
    static_gemm_add_scale = ctx.static_gemm_add_scale
    static_gemm_add_target = ctx.static_gemm_add_target
    static_offsets = ctx.static_offsets
    sym_ids = ctx.sym_ids
    sym_shapes = ctx.sym_shapes
    use_lowp_gemm = ctx.use_lowp_gemm
    _set_fp16_scratch_cache = state.set_fp16_scratch_cache
    if i in gemm_steps:
        # Direct cuBLAS GEMM (unbatched cublasGemmEx and static/dynamic batched
        # cublasGemmStridedBatchedEx; row-major C[B,M,N] = alpha*op(A)@op(B) + beta*C
        #  <=> col-major C^T[N,M] = alpha*op(B)^T @ op(A)^T + beta*C^T).
        g = gemm_contract(step.node)
        assert g is not None
        b_dim, m_dim, n_dim, k_dim = _gemm_sym_dims(plan, i, sym_shapes)
        kind = str(step.gemm)
        swapped = kind.startswith("direct-swap-")
        flags = kind.removeprefix("direct-swap-").removeprefix("direct-")
        trans_a = flags[0] == "T"
        trans_b = flags[1] == "T"
        a_step, b_step = (
            (step.inputs[1], step.inputs[0])
            if swapped
            else (step.inputs[0], step.inputs[1])
        )
        a_is_interleaved = i in interleaved_a_src
        b_is_interleaved = i in interleaved_b_src
        c_is_interleaved = i in interleaved_c_alias
        if a_is_interleaved:
            a_step = interleaved_a_src[i]
        if b_is_interleaved:
            b_step = interleaved_b_src[i]
        if swapped:
            m_dim, n_dim = n_dim, m_dim
        op_a_cm = "CUBLAS_OP_T" if trans_a else "CUBLAS_OP_N"
        op_b_cm = "CUBLAS_OP_T" if trans_b else "CUBLAS_OP_N"
        n_g_val = int(n_dim.factor)
        k_g_val = int(k_dim.factor)
        ldb_cm = k_g_val if trans_b else n_g_val
        ldc_cm = n_g_val
        alpha_val = float(Fraction(*step.node.attrs["coefficient"]))
        if i in static_gemm_add_scale:
            alpha_val *= static_gemm_add_scale[i]
        step_is_f64 = step.node.spec.dtype == "float64"
        g_cty = "double" if step_is_f64 else "float"
        g_cuda_ty = "CUDA_R_64F" if step_is_f64 else "CUDA_R_32F"
        g_alpha_lit = f"{alpha_val:.17e}" if step_is_f64 else f"{alpha_val:.9e}f"
        a_ptr = (
            ""
            if a_step in concat_gemm_elided
            else (
                f"(reinterpret_cast<const {g_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[slice_gemm_elided[a_step][0]]}]) + {slice_gemm_elided[a_step][1]}LL)"
                if a_step in slice_gemm_elided
                else (
                    f"reinterpret_cast<const {g_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}])"
                    if a_step in dyn_slot_id
                    else f"reinterpret_cast<const {g_cty}*>(ctx->static_arena + {static_offsets[a_step]}ULL)"
                )
            )
        )
        b_ptr = (
            ""
            if b_step in concat_gemm_elided
            else (
                f"reinterpret_cast<const {g_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[b_step]}])"
                if b_step in dyn_slot_id
                else f"reinterpret_cast<const {g_cty}*>(ctx->static_arena + {static_offsets[b_step]}ULL)"
            )
        )
        c_out_dyn_step = interleaved_c_alias.get(i, i)
        c_is_f16 = (not step_is_f64) and (c_out_dyn_step in fp16_dyn_steps)
        c_out_step = static_gemm_add_target.get(i, i)
        is_beta1_gemm = (i in gemm_beta1_alias) or (i in static_gemm_add_beta1)
        if i in dyn_slot_id:
            c_ptr = (
                f"reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
                if c_is_f16
                else f"reinterpret_cast<{g_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
            )
            gemm_w_sl: tuple[typing.Any, ...] = (dyn_slot_id[i],)
        else:
            c_ptr = f"reinterpret_cast<{g_cty}*>(ctx->static_arena + {static_offsets[c_out_step]}ULL)"
            gemm_w_sl = (_static_key(c_out_step),)
        c_cuda_ty = lowp_cuda_ty if c_is_f16 else g_cuda_ty
        beta_val = (
            ("1.0" if is_beta1_gemm else "0.0")
            if step_is_f64
            else ("1.0f" if is_beta1_gemm else "0.0f")
        )
        compute_t = (
            "CUBLAS_COMPUTE_64F"
            if step_is_f64
            else (
                "CUBLAS_COMPUTE_32F_FAST_TF32"
                if gemm_precision == "tf32"
                else "CUBLAS_COMPUTE_32F"
            )
        )
        use_lowp_step = use_lowp_gemm and not step_is_f64
        gemm_dyn_reads: list[int] = []
        for ch_gr in (a_step, b_step):
            if ch_gr in concat_gemm_elided:
                for sub_gr, _, _ in concat_gemm_elided[ch_gr]:
                    if sub_gr in dyn_slot_id:
                        gemm_dyn_reads.append(dyn_slot_id[sub_gr])
            elif ch_gr in slice_gemm_elided:
                sub_sl_gr = slice_gemm_elided[ch_gr][0]
                if sub_sl_gr in dyn_slot_id:
                    gemm_dyn_reads.append(dyn_slot_id[sub_sl_gr])
            elif ch_gr in dyn_slot_id:
                gemm_dyn_reads.append(dyn_slot_id[ch_gr])
        gemm_r_sl = tuple(
            {
                *gemm_dyn_reads,
                *_static_read_keys(step.inputs),
                *([dyn_slot_id[i]] if i in gemm_beta1_alias else []),
                *(
                    [_static_key(c_out_step)]
                    if i in static_gemm_add_read_target
                    else []
                ),
            }
        )
        gemm_uses_cublas = True
        gemm_reads_scratch = False
        gemm_writes_scratch = False
        gemm_scratch_producer_op: int | None = None
        gemm_scratch_cache_action: tuple[str, int | None] = ("keep", None)
        if b_dim.is_static and not k_dim.is_static:
            _dk_res = emit_dynk_gemm_branch(
                state,
                i,
                step,
                GemmStepSetup(
                    a_is_interleaved=a_is_interleaved,
                    a_ptr=a_ptr,
                    a_step=a_step,
                    alpha_val=alpha_val,
                    b_dim=b_dim,
                    b_is_interleaved=b_is_interleaved,
                    b_ptr=b_ptr,
                    b_step=b_step,
                    beta_val=beta_val,
                    c_out_step=c_out_step,
                    c_ptr=c_ptr,
                    compute_t=compute_t,
                    g_alpha_lit=g_alpha_lit,
                    g_cty=g_cty,
                    g_cuda_ty=g_cuda_ty,
                    gemm_dyn_reads=gemm_dyn_reads,
                    gemm_r_sl=gemm_r_sl,
                    gemm_w_sl=gemm_w_sl,
                    is_beta1_gemm=is_beta1_gemm,
                    k_dim=k_dim,
                    ldc_cm=ldc_cm,
                    m_dim=m_dim,
                    n_g_val=n_g_val,
                    op_a_cm=op_a_cm,
                    op_b_cm=op_b_cm,
                    step_is_f64=step_is_f64,
                    trans_a=trans_a,
                    trans_b=trans_b,
                    use_lowp_step=use_lowp_step,
                ),
            )
            gemm_stmt = _dk_res.gemm_stmt
            gemm_uses_cublas = _dk_res.gemm_uses_cublas
            gemm_writes_scratch = _dk_res.gemm_writes_scratch
            gemm_scratch_cache_action = _dk_res.gemm_scratch_cache_action
            gemm_w_sl = _dk_res.gemm_w_sl
            gemm_r_sl = _dk_res.gemm_r_sl
        elif (
            b_dim.is_static
            and b_dim.factor == 1
            and m_dim.is_static
            and n_dim.is_static
            and k_dim.is_static
        ):
            # Case 1c: All-static GEMM (e.g. weight-space contractions) -> cublasGemmEx.
            m_s = int(m_dim.factor)
            n_s = int(n_dim.factor)
            k_s = int(k_dim.factor)
            lda_s = m_s if trans_a else k_s
            ldb_s = k_s if trans_b else n_s
            gemm_stmt = f"""  {{
    const {g_cty} alpha = {g_alpha_lit}, beta = {beta_val};
    cublasGemmEx(ctx->cublas, {op_b_cm}, {op_a_cm}, {n_s}, {m_s}, {k_s},
                 &alpha, {b_ptr}, {g_cuda_ty}, {ldb_s}, {a_ptr}, {g_cuda_ty}, {lda_s},
                 &beta, {c_ptr}, {g_cuda_ty}, {n_s},
                 {compute_t}, CUBLAS_GEMM_DEFAULT);
  }}"""
        elif b_dim.is_static and b_dim.factor == 1:
            assert m_dim.sym is not None
            m_host_expr = (
                f"ctx->sym_extents[{sym_ids[m_dim.sym]}]"
                if m_dim.factor == 1
                else f"({m_dim.factor}LL * ctx->sym_extents[{sym_ids[m_dim.sym]}])"
            )
            lda_expr = (
                f"{slice_gemm_elided[a_step][2]}"
                if (a_step in slice_gemm_elided and not trans_a)
                else (f"static_cast<int>({m_host_expr})" if trans_a else f"{k_g_val}")
            )
            if a_step in concat_gemm_elided:
                # Algebraic concat-GEMM split for Case 1:
                #   concat(A_0, A_1) @ W = A_0 @ W[:K_0, :] + A_1 @ W[K_0:, :]
                c1_slices = concat_gemm_elided[a_step]
                use_lowp_c1s = use_lowp_step and (
                    b_step in fp16_weight_map or b_step in mutable_static_steps
                )
                c1_lines: list[str] = []
                if use_lowp_c1s:
                    if b_step in fp16_weight_map:
                        b16_off, _ = fp16_weight_map[b_step]
                        c1_lines.append(
                            f"      const {lowp_ty}* b16_base = reinterpret_cast<const {lowp_ty}*>(ctx->fp16_weights_arena + {b16_off}ULL);"
                        )
                        b16_scr_pad = 0
                    else:
                        b_tot = int(plan.steps[b_step].node.spec.size)
                        b16_scr_pad = (b_tot + 127) & ~127
                        c1_lines.append(
                            f"      {lowp_ty}* b16_base = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                        )
                        c1_lines.append(
                            f"      {lowp_cast_kname}<<<static_cast<int>(({b_tot}LL + 1023LL) / 1024LL), 256, 0, stream>>>({b_ptr}, b16_base, {b_tot}LL);"
                        )
                        gemm_writes_scratch = True
                        gemm_scratch_cache_action = ("clear", None)
                    for j_sl, (sub_a, k_off, k_w) in enumerate(c1_slices):
                        sub_beta_lit = beta_val if j_sl == 0 else "1.0f"
                        b_off_el = k_off if trans_b else k_off * n_g_val
                        if sub_a in fp16_dyn_steps:
                            a16_s = f"      const {lowp_ty}* a16_{j_sl} = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[sub_a]}]);"
                        else:
                            sa_f_p = f"reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[sub_a]}])"
                            a16_dst = (
                                f"b16_base + {b16_scr_pad}LL"
                                if b16_scr_pad > 0
                                else f"reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset)"
                            )
                            a16_s = (
                                f"      {lowp_ty}* a16_{j_sl} = {a16_dst};\n"
                                f"      const int64_t total_a_{j_sl} = static_cast<int64_t>(M_g) * {k_w}LL;\n"
                                f"      {lowp_cast_kname}<<<static_cast<int>((total_a_{j_sl} + 1023LL) / 1024LL), 256, 0, stream>>>({sa_f_p}, a16_{j_sl}, total_a_{j_sl});"
                            )
                            gemm_writes_scratch = True
                            gemm_scratch_cache_action = ("clear", None)
                        c1_lines.append(a16_s)
                        c1_lines.append(
                            f"      const float beta_{j_sl} = {sub_beta_lit};"
                        )
                        c1_lines.append(
                            f"      cublasGemmEx(ctx->cublas, {op_b_cm}, CUBLAS_OP_N, {n_g_val}, M_g, {k_w},\n"
                            f"                   &alpha, b16_base + {b_off_el}LL, {lowp_cuda_ty}, {ldb_cm}, a16_{j_sl}, {lowp_cuda_ty}, {k_w},\n"
                            f"                   &beta_{j_sl}, {c_ptr}, {c_cuda_ty}, {ldc_cm},\n"
                            f"                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);"
                        )
                else:
                    for j_sl, (sub_a, k_off, k_w) in enumerate(c1_slices):
                        sub_beta_lit = beta_val if j_sl == 0 else "1.0f"
                        b_off_el = k_off if trans_b else k_off * n_g_val
                        sa_f_p = f"reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[sub_a]}])"
                        c1_lines.append(
                            f"      const float beta_{j_sl} = {sub_beta_lit};"
                        )
                        c1_lines.append(
                            f"      cublasGemmEx(ctx->cublas, {op_b_cm}, CUBLAS_OP_N, {n_g_val}, M_g, {k_w},\n"
                            f"                   &alpha, ({b_ptr}) + {b_off_el}LL, CUDA_R_32F, {ldb_cm}, {sa_f_p}, CUDA_R_32F, {k_w},\n"
                            f"                   &beta_{j_sl}, {c_ptr}, CUDA_R_32F, {ldc_cm},\n"
                            f"                   {compute_t}, CUBLAS_GEMM_DEFAULT);"
                        )
                gemm_stmt = (
                    "  {\n"
                    f"    const int M_g = static_cast<int>({m_host_expr});\n"
                    "    if (M_g > 0) {\n"
                    f"      const float alpha = {alpha_val:.9e}f;\n"
                    + "\n".join(c1_lines)
                    + "\n    }\n  }"
                )
            elif i in single_simt_configs:
                (_sf_bms, _sf_bns, _sf_bml, _sf_bnl, _sf_alg4), _sf_lda, _sf_b1 = (
                    single_simt_configs[i]
                )
                gemm_uses_cublas = False
                ctx.uses_simt_fp32_grouped_gemm = True
                _sf_tb = "true" if trans_b else "false"
                _sf_al = "true" if _sf_alg4 else "false"
                _sf_b1_s = "true" if _sf_b1 else "false"

                def _sf_launch(bm_v: int, bn_v: int, ind: str) -> str:
                    thr_v = 128 if bn_v == 32 else 256
                    nt_v = (n_g_val + bn_v - 1) // bn_v
                    return (
                        f"{ind}const int m_tiles = static_cast<int>((M_g + {bm_v - 1}LL) / {bm_v}LL);\n"
                        f"{ind}dim3 sf_grid(m_tiles, {nt_v});\n"
                        f"{ind}{prefix}static_simt_fp32<{bm_v}, {bn_v}, {_sf_tb}, {_sf_al}, 1, {_sf_b1_s}><<<sf_grid, {thr_v}, 0, stream>>>(\n"
                        f"{ind}    {a_ptr}, {b_ptr}, {c_ptr}, M_g, {k_g_val}, {n_g_val}, {_sf_lda}, {n_g_val}, {alpha_val:.9e}f);"
                    )

                if (_sf_bms, _sf_bns) == (_sf_bml, _sf_bnl):
                    _sf_body = _sf_launch(_sf_bml, _sf_bnl, "      ")
                else:
                    _sf_ntl = (n_g_val + _sf_bnl - 1) // _sf_bnl
                    _sf_body = (
                        f"      if (M_g * {_sf_ntl}LL < static_cast<int64_t>(ctx->sm_count) * {_sf_bml * 2}LL) {{\n"
                        + _sf_launch(_sf_bms, _sf_bns, "        ")
                        + "\n      } else {\n"
                        + _sf_launch(_sf_bml, _sf_bnl, "        ")
                        + "\n      }"
                    )
                gemm_stmt = (
                    "  {\n"
                    f"    const int64_t M_g = static_cast<int64_t>({m_host_expr});\n"
                    "    if (M_g > 0) {\n" + _sf_body + "\n    }\n  }"
                )
            elif i in single_mma_configs:
                sg_bm, sg_bn, sg_stages, sg_aligned = single_mma_configs[i]
                b16_off_s, _ = fp16_weight_map[b_step]
                sg_a_lowp = a_step in fp16_dyn_steps
                sg_y_lowp = i in fp16_dyn_steps
                gemm_uses_cublas = False
                sg_threads = 256 if (sg_bm == 64 or sg_bn >= 64) else 128
                sg_ntiles = (n_g_val + sg_bn - 1) // sg_bn
                sg_tb_s = "true" if trans_b else "false"
                sg_al_s = "true" if sg_a_lowp else "false"
                sg_yl_s = "true" if sg_y_lowp else "false"
                sg_alg_s = "true" if sg_aligned else "false"
                a_raw_s = f"static_cast<const void*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}])"
                y_raw_s = f"static_cast<void*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
                gemm_stmt = f"""  {{
    const int64_t M_g = static_cast<int64_t>({m_host_expr});
    if (M_g > 0) {{
      const {lowp_ty}* b16 = reinterpret_cast<const {lowp_ty}*>(ctx->fp16_weights_arena + {b16_off_s}ULL);
      const {prefix}RggRuns sg_runs = {{1, {{0}}, {{1}}, {{0}}}};
      const int m_tiles = static_cast<int>((M_g + {sg_bm - 1}LL) / {sg_bm}LL);
      dim3 sg_grid(m_tiles, {sg_ntiles});
      {prefix}run_grouped_mma<{sg_bm}, {sg_bn}, {sg_tb_s}, {sg_al_s}, {sg_yl_s}, {sg_stages}, {sg_alg_s}><<<sg_grid, {sg_threads}, 0, stream>>>(
          {a_raw_s}, b16, {y_raw_s}, M_g, {k_g_val}, {n_g_val}, {alpha_val:.9e}f, sg_runs);
    }}
  }}"""
            elif (
                use_lowp_step
                and (b_step in fp16_weight_map or b_step in mutable_static_steps)
                and (
                    a_step in dyn_slot_id
                    or (
                        a_step in slice_gemm_elided
                        and slice_gemm_elided[a_step][0] in fp16_dyn_steps
                        and slice_gemm_elided[a_step][0] in dyn_slot_id
                    )
                )
                and not trans_a
            ):
                if b_step in fp16_weight_map:
                    b16_off, _ = fp16_weight_map[b_step]
                    if a_step in slice_gemm_elided:
                        _sl_b, _sl_off, _ = slice_gemm_elided[a_step]
                        a16_setup = f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[_sl_b]}]) + {_sl_off}LL;\n"
                    elif a_step in fp16_dyn_steps:
                        a16_setup = f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}]);\n"
                    elif (
                        i in fused_fp16_gemms or state.last_fp16_scratch_step == a_step
                    ):
                        a16_setup = f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);\n"
                        gemm_reads_scratch = True
                        gemm_scratch_producer_op = state.last_fp16_scratch_op
                    else:
                        a16_setup = (
                            f"      {lowp_ty}* a16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);\n"
                            f"      const int64_t total_a = static_cast<int64_t>(M_g) * {k_g_val}LL;\n"
                            f"      {lowp_cast_kname}<<<static_cast<int>((total_a + 1023LL) / 1024LL), 256, 0, stream>>>({a_ptr}, a16, total_a);\n"
                        )
                        gemm_writes_scratch = True
                        gemm_scratch_cache_action = ("set", a_step)
                    b16_setup = f"      const {lowp_ty}* b16 = reinterpret_cast<const {lowp_ty}*>(ctx->fp16_weights_arena + {b16_off}ULL);\n"
                else:
                    b_tot = int(plan.steps[b_step].node.spec.size)
                    if a_step in slice_gemm_elided:
                        _sl_b, _sl_off, _ = slice_gemm_elided[a_step]
                        a16_setup = f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[_sl_b]}]) + {_sl_off}LL;\n"
                        b16_setup = (
                            f"      {lowp_ty}* b16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);\n"
                            f"      {lowp_cast_kname}<<<static_cast<int>(({b_tot}LL + 1023LL) / 1024LL), 256, 0, stream>>>({b_ptr}, b16, {b_tot}LL);\n"
                        )
                    elif a_step in fp16_dyn_steps:
                        a16_setup = f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}]);\n"
                        b16_setup = (
                            f"      {lowp_ty}* b16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);\n"
                            f"      {lowp_cast_kname}<<<static_cast<int>(({b_tot}LL + 1023LL) / 1024LL), 256, 0, stream>>>({b_ptr}, b16, {b_tot}LL);\n"
                        )
                    else:
                        a16_setup = (
                            f"      {lowp_ty}* a16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);\n"
                            f"      const int64_t total_a = static_cast<int64_t>(M_g) * {k_g_val}LL;\n"
                            f"      {lowp_cast_kname}<<<static_cast<int>((total_a + 1023LL) / 1024LL), 256, 0, stream>>>({a_ptr}, a16, total_a);\n"
                        )
                        b16_setup = (
                            "      const int64_t a16_al = (total_a + 127LL) & ~127LL;\n"
                            f"      {lowp_ty}* b16 = a16 + a16_al;\n"
                            f"      {lowp_cast_kname}<<<static_cast<int>(({b_tot}LL + 1023LL) / 1024LL), 256, 0, stream>>>({b_ptr}, b16, {b_tot}LL);\n"
                        )
                    gemm_writes_scratch = True
                    gemm_scratch_cache_action = ("clear", None)
                if a_step in slice_gemm_elided and int(m_dim.factor) > 1:
                    _r_sub = int(m_dim.factor)
                    _m_e_expr = f"ctx->sym_extents[{sym_ids[m_dim.sym]}]"
                    gemm_stmt = f"""  {{
    const int M_e = static_cast<int>({_m_e_expr});
    if (M_e > 0) {{
      const float alpha = {alpha_val:.9e}f, beta = {beta_val};
{a16_setup}{b16_setup}      cublasGemmStridedBatchedEx(ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, M_e, {k_g_val},
                                 &alpha, b16, {lowp_cuda_ty}, {ldb_cm}, 0LL,
                                 a16, {lowp_cuda_ty}, {lda_expr}, {k_g_val}LL,
                                 &beta, {c_ptr}, {c_cuda_ty}, {_r_sub * n_g_val}, {n_g_val}LL,
                                 {_r_sub}, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }}
  }}"""
                else:
                    gemm_stmt = f"""  {{
    const int M_g = static_cast<int>({m_host_expr});
    if (M_g > 0) {{
      const float alpha = {alpha_val:.9e}f, beta = {beta_val};
{a16_setup}{b16_setup}      cublasGemmEx(ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, M_g, {k_g_val},
                   &alpha, b16, {lowp_cuda_ty}, {ldb_cm}, a16, {lowp_cuda_ty}, {lda_expr},
                   &beta, {c_ptr}, {c_cuda_ty}, {ldc_cm},
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }}
  }}"""
            else:
                if a_step in slice_gemm_elided and int(m_dim.factor) > 1:
                    _r_sub = int(m_dim.factor)
                    _m_e_expr = f"ctx->sym_extents[{sym_ids[m_dim.sym]}]"
                    _sl_base_s, _sl_col_off_s, _sl_src_w_s = slice_gemm_elided[a_step]
                    _sl_simt_cfg = (
                        rgg_simt_budget.select_config(
                            k_dim=k_g_val,
                            n_dim=n_g_val,
                            n_runs=1,
                            lda_row=int(_sl_src_w_s),
                            ldc_row=_r_sub * n_g_val,
                            sub_b=_r_sub,
                            a_col_offset=int(_sl_col_off_s),
                            prefer_bm128=(k_g_val >= 64 or n_g_val >= 64),
                        )
                        if (
                            gemm_precision in ("fp32", "fp32_native")
                            and not step_is_f64
                            and not trans_a
                            and not is_beta1_gemm
                            and b_step not in dyn_slot_id
                            and b_step not in concat_gemm_elided
                            and i in dyn_slot_id
                        )
                        else None
                    )
                    if _sl_simt_cfg is not None:
                        _s_bms, _s_bns, _s_bml, _s_bnl, _s_alg4 = _sl_simt_cfg
                        gemm_uses_cublas = False
                        ctx.uses_simt_fp32_grouped_gemm = True
                        _s_tb = "true" if trans_b else "false"
                        _s_al = "true" if _s_alg4 else "false"

                        def _sl_launch(bm_v: int, bn_v: int, ind: str) -> str:
                            thr_v = 128 if bn_v == 32 else 256
                            nt_v = (n_g_val + bn_v - 1) // bn_v
                            return (
                                f"{ind}const int m_tiles = static_cast<int>((M_e * {_r_sub}LL + {bm_v - 1}LL) / {bm_v}LL);\n"
                                f"{ind}dim3 sl_grid(m_tiles, {nt_v});\n"
                                f"{ind}{prefix}static_simt_fp32<{bm_v}, {bn_v}, {_s_tb}, {_s_al}, {_r_sub}><<<sl_grid, {thr_v}, 0, stream>>>(\n"
                                f"{ind}    {a_ptr}, {b_ptr}, {c_ptr}, M_e, {k_g_val}, {n_g_val}, {int(_sl_src_w_s)}, {_r_sub * n_g_val}, {alpha_val:.9e}f);"
                            )

                        if (_s_bms, _s_bns) == (_s_bml, _s_bnl):
                            _sl_body = _sl_launch(_s_bml, _s_bnl, "      ")
                        else:
                            _sl_ntl = (n_g_val + _s_bnl - 1) // _s_bnl
                            _sl_body = (
                                f"      if (M_e * {_r_sub * _sl_ntl}LL < static_cast<int64_t>(ctx->sm_count) * {_s_bml * 2}LL) {{\n"
                                + _sl_launch(_s_bms, _s_bns, "        ")
                                + "\n      } else {\n"
                                + _sl_launch(_s_bml, _s_bnl, "        ")
                                + "\n      }"
                            )
                        gemm_stmt = (
                            "  {\n"
                            f"    const int64_t M_e = static_cast<int64_t>({_m_e_expr});\n"
                            "    if (M_e > 0) {\n" + _sl_body + "\n    }\n  }"
                        )
                    else:
                        gemm_stmt = f"""  {{
    const int M_e = static_cast<int>({_m_e_expr});
    if (M_e > 0) {{
      const {g_cty} alpha = {g_alpha_lit}, beta = {beta_val};
      cublasGemmStridedBatchedEx(ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, M_e, {k_g_val},
                                 &alpha, {b_ptr}, {g_cuda_ty}, {ldb_cm}, 0LL,
                                 {a_ptr}, {g_cuda_ty}, {lda_expr}, {k_g_val}LL,
                                 &beta, {c_ptr}, {g_cuda_ty}, {_r_sub * n_g_val}, {n_g_val}LL,
                                 {_r_sub}, {compute_t}, CUBLAS_GEMM_DEFAULT);
    }}
  }}"""
                else:
                    gemm_stmt = f"""  {{
    const int M_g = static_cast<int>({m_host_expr});
    if (M_g > 0) {{
      const {g_cty} alpha = {g_alpha_lit}, beta = {beta_val};
      cublasGemmEx(ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, M_g, {k_g_val},
                   &alpha, {b_ptr}, {g_cuda_ty}, {ldb_cm}, {a_ptr}, {g_cuda_ty}, {lda_expr},
                   &beta, {c_ptr}, {g_cuda_ty}, {ldc_cm},
                   {compute_t}, CUBLAS_GEMM_DEFAULT);
    }}
  }}"""
        elif b_dim.is_static and b_dim.factor > 1:
            # Case 2: Static batch B > 1, dynamic M, static N & K.
            assert m_dim.sym is not None
            b_cnt = int(b_dim.factor)
            m_host_expr = (
                f"ctx->sym_extents[{sym_ids[m_dim.sym]}]"
                if m_dim.factor == 1
                else f"({m_dim.factor}LL * ctx->sym_extents[{sym_ids[m_dim.sym]}])"
            )
            lda_expr = (
                f"{b_cnt * k_g_val}"
                if a_is_interleaved
                else (f"static_cast<int>({m_host_expr})" if trans_a else f"{k_g_val}")
            )
            stride_a_c2 = (
                f"{k_g_val}LL"
                if a_is_interleaved
                else f"static_cast<long long>(M_g) * {k_g_val}LL"
            )
            ldc_c2 = b_cnt * n_g_val if c_is_interleaved else ldc_cm
            stride_c_c2 = (
                f"{n_g_val}LL"
                if c_is_interleaved
                else f"static_cast<long long>(M_g) * {n_g_val}LL"
            )
            if use_lowp_step and b_step in fp16_weight_map and a_step in dyn_slot_id:
                b16_off, _ = fp16_weight_map[b_step]
                if a_step in fp16_dyn_steps:
                    a16_setup_b2 = f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}]);\n"
                elif i in fused_fp16_gemms or state.last_fp16_scratch_step == a_step:
                    a16_setup_b2 = f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);\n"
                    gemm_reads_scratch = True
                    gemm_scratch_producer_op = state.last_fp16_scratch_op
                else:
                    a16_setup_b2 = (
                        f"      const int64_t total_a = {b_cnt}LL * static_cast<int64_t>(M_g) * {k_g_val}LL;\n"
                        f"      {lowp_ty}* a16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);\n"
                        f"      {lowp_cast_kname}<<<static_cast<int>((total_a + 1023LL) / 1024LL), 256, 0, stream>>>({a_ptr}, a16, total_a);\n"
                    )
                    gemm_writes_scratch = True
                    gemm_scratch_cache_action = ("set", a_step)
                gemm_stmt = f"""  {{
    const int M_g = static_cast<int>({m_host_expr});
    if (M_g > 0) {{
      const float alpha = {alpha_val:.9e}f, beta = {beta_val};
{a16_setup_b2}      const {lowp_ty}* b16 = reinterpret_cast<const {lowp_ty}*>(ctx->fp16_weights_arena + {b16_off}ULL);
      cublasGemmStridedBatchedEx(
          ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, M_g, {k_g_val},
          &alpha,
          b16, {lowp_cuda_ty}, {ldb_cm}, {k_g_val * n_g_val}LL,
          a16, {lowp_cuda_ty}, {lda_expr}, {stride_a_c2},
          &beta,
          {c_ptr}, {c_cuda_ty}, {ldc_c2}, {stride_c_c2},
          {b_cnt}, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }}
  }}"""
            else:
                _c2_simt_cfg = (
                    rgg_simt_budget.select_config(
                        k_dim=k_g_val,
                        n_dim=n_g_val,
                        n_runs=b_cnt,
                        lda_row=k_g_val,
                        ldc_row=n_g_val,
                        sub_b=1,
                        prefer_bm128=(k_g_val >= 64 and n_g_val >= 64),
                    )
                    if (
                        gemm_precision in ("fp32", "fp32_native")
                        and not step_is_f64
                        and not trans_a
                        and not is_beta1_gemm
                        and not a_is_interleaved
                        and not c_is_interleaved
                        and a_step in dyn_slot_id
                        and a_step not in slice_gemm_elided
                        and a_step not in concat_gemm_elided
                        and b_step not in dyn_slot_id
                        and b_step not in concat_gemm_elided
                        and i in dyn_slot_id
                    )
                    else None
                )
                if _c2_simt_cfg is not None:
                    _c2_bms, _c2_bns, _c2_bml, _c2_bnl, _c2_alg4 = _c2_simt_cfg
                    gemm_uses_cublas = False
                    ctx.uses_simt_fp32_grouped_gemm = True
                    _c2_tb = "true" if trans_b else "false"
                    _c2_al = "true" if _c2_alg4 else "false"
                    _c2_sb = ", ".join(str(bi) for bi in range(b_cnt))
                    _c2_rl = ", ".join("1" for _ in range(b_cnt))

                    def _c2_launch(bm_v: int, bn_v: int, ind: str) -> str:
                        thr_v = 128 if bn_v == 32 else 256
                        nt_v = (n_g_val + bn_v - 1) // bn_v
                        return (
                            f"{ind}const int m_tiles = {b_cnt} * static_cast<int>((M_g + {bm_v - 1}LL) / {bm_v}LL);\n"
                            f"{ind}dim3 c2_grid(m_tiles, {nt_v});\n"
                            f"{ind}{prefix}run_grouped_simt_fp32<{bm_v}, {bn_v}, {_c2_tb}, {_c2_al}, 1><<<c2_grid, {thr_v}, 0, stream>>>(\n"
                            f"{ind}    {a_ptr}, {b_ptr}, {c_ptr}, M_g, {k_g_val}, {n_g_val}, {k_g_val}, {n_g_val}, {alpha_val:.9e}f, c2_runs);"
                        )

                    if (_c2_bms, _c2_bns) == (_c2_bml, _c2_bnl):
                        _c2_body = _c2_launch(_c2_bml, _c2_bnl, "      ")
                    else:
                        _c2_ntl = (n_g_val + _c2_bnl - 1) // _c2_bnl
                        _c2_body = (
                            f"      if ({b_cnt}LL * M_g * {_c2_ntl}LL < static_cast<int64_t>(ctx->sm_count) * {_c2_bml * 2}LL) {{\n"
                            + _c2_launch(_c2_bms, _c2_bns, "        ")
                            + "\n      } else {\n"
                            + _c2_launch(_c2_bml, _c2_bnl, "        ")
                            + "\n      }"
                        )
                    gemm_stmt = (
                        "  {\n"
                        f"    const int64_t M_g = static_cast<int64_t>({m_host_expr});\n"
                        "    if (M_g > 0) {\n"
                        f"      const {prefix}RggSimtRuns c2_runs = {{{b_cnt}, {{{_c2_sb}}}, {{{_c2_rl}}}, {{{_c2_sb}}}}};\n"
                        + _c2_body
                        + "\n    }\n  }"
                    )
                else:
                    gemm_stmt = f"""  {{
    const int M_g = static_cast<int>({m_host_expr});
    if (M_g > 0) {{
      const {g_cty} alpha = {g_alpha_lit}, beta = {beta_val};
      cublasGemmStridedBatchedEx(
          ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, M_g, {k_g_val},
          &alpha,
          {b_ptr}, {g_cuda_ty}, {ldb_cm}, {k_g_val * n_g_val}LL,
          {a_ptr}, {g_cuda_ty}, {lda_expr}, {stride_a_c2},
          &beta,
          {c_ptr}, {g_cuda_ty}, {ldc_c2}, {stride_c_c2},
          {b_cnt}, {compute_t}, CUBLAS_GEMM_DEFAULT);
    }}
  }}"""
        else:
            # Case 3: Dynamic batch B, static M, N, K (dynamic x dynamic or
            # broadcast node-invariant x dynamic via stride=0 on Tensor Cores!).
            assert b_dim.sym is not None
            m_g_val = int(m_dim.factor)
            lda_val = m_g_val if trans_a else k_g_val
            a_is_niw = a_step in node_invariant_widths
            b_is_niw = b_step in node_invariant_widths
            stride_a_c3 = 0 if a_is_niw else m_g_val * k_g_val
            stride_b_c3 = 0 if b_is_niw else k_g_val * n_g_val
            b_host_expr = (
                f"ctx->sym_extents[{sym_ids[b_dim.sym]}]"
                if b_dim.factor == 1
                else f"({b_dim.factor}LL * ctx->sym_extents[{sym_ids[b_dim.sym]}])"
            )
            if (
                (not step_is_f64)
                and a_is_niw
                and (not b_is_niw)
                and b_step in dyn_slot_id
                and (not trans_b)
                and 1 <= m_g_val <= 128
                and 1 <= k_g_val <= 128
                and m_g_val * k_g_val <= _bcast_a_max_elems
                and 32 <= n_g_val <= 512
                and (n_g_val % 32) == 0
            ):
                gemm_uses_cublas = False
                a_is_f16_bc = a_step in fp16_dyn_steps
                b_is_f16_bc = b_step in fp16_dyn_steps
                a_ptr_bc = (
                    f"reinterpret_cast<const void*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}])"
                    if a_is_f16_bc
                    else f"reinterpret_cast<const void*>({a_ptr})"
                )
                b_ptr_bc = (
                    f"reinterpret_cast<const void*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[b_step]}])"
                    if b_is_f16_bc
                    else f"reinterpret_cast<const void*>({b_ptr})"
                )
                c_ptr_bc = f"reinterpret_cast<void*>({c_ptr})"
                ta_bc = "true" if trans_a else "false"
                al_bc = "true" if a_is_f16_bc else "false"
                bl_bc = "true" if b_is_f16_bc else "false"
                ol_bc = "true" if c_is_f16 else "false"
                b1_bc = "true" if is_beta1_gemm else "false"
                use_tiled_bc = (
                    (
                        (not b_is_f16_bc and k_g_val > 16)
                        or (b_is_f16_bc and k_g_val > 32)
                    )
                    and m_g_val >= 8
                    and n_g_val >= 64
                    and (n_g_val % 64) == 0
                )
                if use_tiled_bc:
                    ctx.uses_lowp_bcast_a_tiled_gemm = True
                    n_tiles_bc = n_g_val // 64
                    gemm_stmt = f"""  {{
    const int B_g = static_cast<int>({b_host_expr});
    if (B_g > 0) {{
      dim3 grid_bc(static_cast<unsigned int>(B_g), {n_tiles_bc}u);
      {prefix}lowp_bcast_a_batched_gemm_tiled<{m_g_val}, {n_g_val}, {k_g_val}, {ta_bc}, {al_bc}, {bl_bc}, {ol_bc}, {b1_bc}><<<grid_bc, 128, 0, stream>>>(
          B_g, {alpha_val:.9e}f, {a_ptr_bc}, {b_ptr_bc}, {c_ptr_bc});
    }}
  }}"""
                else:
                    ctx.uses_lowp_bcast_a_gemm = True
                    cols2_bc = n_g_val // 2
                    b_per_blk_bc = (
                        4 if cols2_bc <= 64 else (2 if cols2_bc <= 128 else 1)
                    )
                    nthr_bc = b_per_blk_bc * cols2_bc
                    gemm_stmt = f"""  {{
    const int B_g = static_cast<int>({b_host_expr});
    if (B_g > 0) {{
      const int blks_bc = (B_g + {b_per_blk_bc - 1}) / {b_per_blk_bc};
      {prefix}lowp_bcast_a_batched_gemm<{m_g_val}, {n_g_val}, {k_g_val}, {ta_bc}, {al_bc}, {bl_bc}, {ol_bc}, {b1_bc}><<<blks_bc, {nthr_bc}, 0, stream>>>(
          B_g, {alpha_val:.9e}f, {a_ptr_bc}, {b_ptr_bc}, {c_ptr_bc});
    }}
  }}"""
            elif use_lowp_step and (
                (a_step in dyn_slot_id or a_is_niw)
                and (b_step in dyn_slot_id or b_is_niw)
            ):
                a_is_f16 = a_step in fp16_dyn_steps
                b_is_f16 = b_step in fp16_dyn_steps
                a_in_scratch = (
                    not a_is_f16
                    and not a_is_niw
                    and (
                        i in fused_fp16_gemms or state.last_fp16_scratch_step == a_step
                    )
                )
                ab_setup_lines: list[str] = []
                a_tot_expr = (
                    f"{m_g_val * k_g_val}LL"
                    if a_is_niw
                    else f"static_cast<int64_t>(B_g) * {m_g_val * k_g_val}LL"
                )
                b_tot_expr = (
                    f"{k_g_val * n_g_val}LL"
                    if b_is_niw
                    else f"static_cast<int64_t>(B_g) * {k_g_val * n_g_val}LL"
                )
                if a_is_f16:
                    ab_setup_lines.append(
                        f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}]);"
                    )
                elif a_in_scratch:
                    ab_setup_lines.append(
                        f"      const int64_t total_a = {a_tot_expr};"
                    )
                    ab_setup_lines.append(
                        f"      {lowp_ty}* a16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                    )
                    gemm_reads_scratch = True
                    gemm_scratch_producer_op = state.last_fp16_scratch_op
                else:
                    ab_setup_lines.append(
                        f"      const int64_t total_a = {a_tot_expr};"
                    )
                    ab_setup_lines.append(
                        f"      {lowp_ty}* a16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                    )
                    ab_setup_lines.append(
                        f"      {lowp_cast_kname}<<<static_cast<int>((total_a + 1023LL) / 1024LL), 256, 0, stream>>>({a_ptr}, a16, total_a);"
                    )
                    gemm_writes_scratch = True
                if b_is_f16:
                    ab_setup_lines.append(
                        f"      const {lowp_ty}* b16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[b_step]}]);"
                    )
                    if not a_is_f16:
                        if a_is_niw:
                            gemm_scratch_cache_action = ("clear", None)
                        elif not a_in_scratch:
                            gemm_scratch_cache_action = ("set", a_step)
                else:
                    ab_setup_lines.append(
                        f"      const int64_t total_b = {b_tot_expr};"
                    )
                    if a_is_f16:
                        if not b_is_niw and state.last_fp16_scratch_step == b_step:
                            ab_setup_lines.append(
                                f"      const {lowp_ty}* b16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                            )
                            gemm_reads_scratch = True
                            gemm_scratch_producer_op = state.last_fp16_scratch_op
                        else:
                            ab_setup_lines.append(
                                f"      {lowp_ty}* b16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                            )
                            ab_setup_lines.append(
                                f"      {lowp_cast_kname}<<<static_cast<int>((total_b + 1023LL) / 1024LL), 256, 0, stream>>>({b_ptr}, b16, total_b);"
                            )
                            gemm_writes_scratch = True
                            gemm_scratch_cache_action = (
                                ("clear", None) if b_is_niw else ("set", b_step)
                            )
                    else:
                        # Simultaneous read+write when a_in_scratch=True:
                        # a16 reads the prior scratch value at offset 0 while
                        # b16 casts into a disjoint upper slice of scratch.
                        ab_setup_lines.append(
                            "      const int64_t a16_aligned = (total_a + 127LL) & ~127LL;"
                        )
                        ab_setup_lines.append(
                            f"      {lowp_ty}* b16 = a16 + a16_aligned;"
                        )
                        ab_setup_lines.append(
                            f"      {lowp_cast_kname}<<<static_cast<int>((total_b + 1023LL) / 1024LL), 256, 0, stream>>>({b_ptr}, b16, total_b);"
                        )
                        gemm_writes_scratch = True
                        if a_is_niw:
                            gemm_scratch_cache_action = ("clear", None)
                        elif not a_in_scratch:
                            gemm_scratch_cache_action = ("set", a_step)
                ab_setup_str = "\n".join(ab_setup_lines) + "\n"
                gemm_stmt = f"""  {{
    const int B_g = static_cast<int>({b_host_expr});
    if (B_g > 0) {{
      const float alpha = {alpha_val:.9e}f, beta = {beta_val};
{ab_setup_str}      cublasGemmStridedBatchedEx(
          ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, {m_g_val}, {k_g_val},
          &alpha,
          b16, {lowp_cuda_ty}, {ldb_cm}, {stride_b_c3}LL,
          a16, {lowp_cuda_ty}, {lda_val}, {stride_a_c3}LL,
          &beta,
          {c_ptr}, {c_cuda_ty}, {ldc_cm}, {m_g_val * n_g_val}LL,
          B_g, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }}
  }}"""
            else:
                gemm_stmt = f"""  {{
    const int B_g = static_cast<int>({b_host_expr});
    if (B_g > 0) {{
      const {g_cty} alpha = {g_alpha_lit}, beta = {beta_val};
      cublasGemmStridedBatchedEx(
          ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, {m_g_val}, {k_g_val},
          &alpha,
          {b_ptr}, {g_cuda_ty}, {ldb_cm}, {stride_b_c3}LL,
          {a_ptr}, {g_cuda_ty}, {lda_val}, {stride_a_c3}LL,
          &beta,
          {c_ptr}, {g_cuda_ty}, {ldc_cm}, {m_g_val * n_g_val}LL,
          B_g, {compute_t}, CUBLAS_GEMM_DEFAULT);
    }}
  }}"""
        gemm_chunk_sym: str | None = None
        gemm_chunk_kind = "none"
        gemm_pre_zero = ""
        gemm_chunk_stmt = ""
        if b_dim.is_static and not k_dim.is_static:
            if (
                i not in dyn_slot_id
                and k_dim.sym is not None
                and (
                    (not a_is_interleaved and not b_is_interleaved)
                    or (a_is_interleaved and b_is_interleaved)
                )
            ):
                gemm_chunk_sym = k_dim.sym
                gemm_chunk_kind = "accum"
                tot_c_chk = int(b_dim.factor) * int(m_dim.factor) * n_g_val
                if not is_beta1_gemm:
                    if c_out_step in disjoint_static_zero_steps:
                        item_b_chk = 8 if step_is_f64 else 4
                        batched_static_zero_ranges[static_offsets[c_out_step]] = (
                            tot_c_chk * item_b_chk
                        )
                        gemm_pre_zero = ""
                    else:
                        gemm_pre_zero = f"  cudaMemsetAsync({c_ptr}, 0, {tot_c_chk}ULL * sizeof({g_cty}), stream);"
                # Strip per-chunk zeroing and switch to accumulation (write_direct=0 / beta=1).
                c_lines_dk: list[str] = []
                for raw_ln_dk in gemm_stmt.splitlines():
                    if f"cudaMemsetAsync({c_ptr}," in raw_ln_dk:
                        continue
                    ln_dk = raw_ln_dk.replace("(split_k == 1 ? 1 : 0)", "0")
                    ln_dk = ln_dk.replace("beta = 0.0f;", "beta = 1.0f;")
                    ln_dk = ln_dk.replace("beta = 0.0;", "beta = 1.0;")
                    c_lines_dk.append(ln_dk)
                gemm_chunk_stmt = "\n".join(c_lines_dk)
        elif b_dim.is_static and k_dim.is_static:
            if m_dim.sym is not None and (
                (not a_is_interleaved and not c_is_interleaved)
                or (a_is_interleaved and c_is_interleaved)
            ):
                gemm_chunk_sym = m_dim.sym
                gemm_chunk_kind = "normal"
        elif not b_dim.is_static and b_dim.sym is not None:
            gemm_chunk_sym = b_dim.sym
            gemm_chunk_kind = "normal"
        is_load_time_gemm = (
            (not is_dynamic_step[i])
            and (not depends_on_dyn_input[i])
            and gemm_chunk_kind == "none"
        )
        if is_load_time_gemm:
            # Purely weight-only static GEMMs (e.g. type-pair embedding MLPs)
            # must execute in load_time_stmts in topological order BEFORE any
            # downstream load-time static kernels consume their outputs, and
            # doing so eliminates redundant GEMM launches from every eval step!
            if gemm_uses_cublas:
                load_time_stmts.append("  cublasSetStream(ctx->cublas, 0);")
            load_time_stmts.append(gemm_stmt)
            if gemm_scratch_cache_action[0] == "clear":
                _set_fp16_scratch_cache(None, None)
            return True
        gemm_dst_n, gemm_non_dst_n = _classify_step_node_reads((i,))
        gemm_is_row_node = (
            gemm_chunk_sym == _rb_node_sym
            and gemm_chunk_kind == "normal"
            and (not gemm_reads_scratch)
            and (not gemm_writes_scratch)
            and (not a_is_interleaved)
            and (not c_is_interleaved)
            and ("ctx->d_dyn_offsets" not in gemm_stmt)
            and _is_pure_pointwise_node_op(
                (i,), gemm_w_sl, gemm_r_sl, uses_offs_ptr=False
            )
        )
        gemm_op_id = _add_eval(
            gemm_stmt,
            i,
            i,
            gemm_w_sl,
            gemm_r_sl,
            uses_cublas=gemm_uses_cublas,
            cost=3,
            chunk_sym=gemm_chunk_sym,
            chunk_kind=gemm_chunk_kind,
            pre_zero_stmt=gemm_pre_zero,
            chunk_stmt=gemm_chunk_stmt,
            reads_scratch=gemm_reads_scratch,
            writes_scratch=gemm_writes_scratch,
            scratch_producer_op=gemm_scratch_producer_op,
            is_pointwise_node_op=gemm_is_row_node,
            reads_dst_only_node_slots=gemm_dst_n,
            reads_non_dst_node_slots=gemm_non_dst_n,
        )
        if gemm_scratch_cache_action[0] == "set":
            _set_fp16_scratch_cache(gemm_scratch_cache_action[1], gemm_op_id)
        elif gemm_scratch_cache_action[0] == "clear":
            _set_fp16_scratch_cache(None, None)
        return True

    return False
