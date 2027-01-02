"""Broadcast-batched and run-grouped GEMM step emitters."""

from __future__ import annotations

import typing

from .....backends.cpu.cpu_resident_emit import _ctype

if typing.TYPE_CHECKING:
    from .state import StepEmitState


def try_emit_batched_gemm(state: StepEmitState, i: int, step: typing.Any) -> bool:
    """Emit broadcast-batched or run-grouped GEMM steps; return True if handled."""
    ctx = state.ctx
    _add_eval = ctx._add_eval
    _classify_step_node_reads = ctx._classify_step_node_reads
    _is_pure_pointwise_node_op = ctx._is_pure_pointwise_node_op
    _rb_node_sym = ctx._rb_node_sym
    _static_read_keys = ctx._static_read_keys
    broadcast_batched_gemms = ctx.broadcast_batched_gemms
    dyn_slot_id = ctx.dyn_slot_id
    fp16_dyn_steps = ctx.fp16_dyn_steps
    fp16_weight_map = ctx.fp16_weight_map
    gemm_precision = ctx.gemm_precision
    lowp_cast_kname = ctx.lowp_cast_kname
    lowp_cuda_ty = ctx.lowp_cuda_ty
    lowp_ty = ctx.lowp_ty
    mutable_static_steps = ctx.mutable_static_steps
    plan = ctx.plan
    prefix = ctx.prefix
    rgg_mma_configs = ctx.rgg_mma_configs
    rgg_simt_configs = ctx.rgg_simt_configs
    run_grouped_gemms = ctx.run_grouped_gemms
    static_offsets = ctx.static_offsets
    sym_ids = ctx.sym_ids
    use_lowp_gemm = ctx.use_lowp_gemm
    _set_fp16_scratch_cache = state.set_fp16_scratch_cache
    if i in broadcast_batched_gemms:
        # Broadcast-batched strided GEMM (one operand unbatched with stride=0,
        # one operand batched on dynamic leading symbol B).
        bbg = broadcast_batched_gemms[i]
        assert bbg.b_dim.sym is not None
        op_a_cm = "CUBLAS_OP_T" if bbg.trans_a else "CUBLAS_OP_N"
        op_b_cm = "CUBLAS_OP_T" if bbg.trans_b else "CUBLAS_OP_N"
        g_dtype = step.node.spec.dtype
        g_cty = _ctype(g_dtype)
        g_cuda_ty = "CUDA_R_64F" if g_dtype == "float64" else "CUDA_R_32F"
        compute_t = (
            "CUBLAS_COMPUTE_64F" if g_dtype == "float64" else "CUBLAS_COMPUTE_32F"
        )
        g_alpha_lit = (
            f"{bbg.alpha:.17e}" if g_dtype == "float64" else f"{bbg.alpha:.9e}f"
        )
        m_g_val = int(bbg.m_dim.factor)
        n_g_val = int(bbg.n_dim.factor)
        k_g_val = int(bbg.k_dim.factor)
        lda_val = m_g_val if bbg.trans_a else k_g_val
        ldb_val = k_g_val if bbg.trans_b else n_g_val
        ldc_val = n_g_val
        stride_a = (m_g_val * k_g_val) if bbg.a_batched else 0
        stride_b = (k_g_val * n_g_val) if bbg.b_batched else 0
        stride_c = m_g_val * n_g_val
        b_host_expr = (
            f"ctx->sym_extents[{sym_ids[bbg.b_dim.sym]}]"
            if bbg.b_dim.factor == 1
            else f"({bbg.b_dim.factor}LL * ctx->sym_extents[{sym_ids[bbg.b_dim.sym]}])"
        )

        def _bbg_ptr(s_idx: int) -> str:
            if s_idx in dyn_slot_id:
                return f"reinterpret_cast<const {g_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[s_idx]}])"
            return f"reinterpret_cast<const {g_cty}*>(ctx->static_arena + {static_offsets[s_idx]}ULL)"

        a_ptr_b = _bbg_ptr(bbg.a_step)
        b_ptr_b = _bbg_ptr(bbg.b_step)
        c_ptr_b = f"reinterpret_cast<{g_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
        bbg_w_sl = [dyn_slot_id[i]]
        bbg_r_sl = [
            dyn_slot_id[s] for s in (bbg.a_step, bbg.b_step) if s in dyn_slot_id
        ]
        use_lowp_bbg = (
            use_lowp_gemm
            and g_dtype == "float32"
            and (
                (
                    bbg.a_batched
                    and bbg.a_step in dyn_slot_id
                    and bbg.b_step in fp16_weight_map
                )
                or (
                    bbg.b_batched
                    and bbg.b_step in dyn_slot_id
                    and bbg.a_step in fp16_weight_map
                )
            )
        )
        bbg_writes_scratch = False
        bbg_cache_step: int | None = None
        if use_lowp_bbg:
            c_cuda_ty_b = lowp_cuda_ty if i in fp16_dyn_steps else "CUDA_R_32F"
            c_ptr_lowp = (
                f"reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
                if i in fp16_dyn_steps
                else c_ptr_b
            )
            if bbg.a_batched:
                b16_off, _ = fp16_weight_map[bbg.b_step]
                if bbg.a_step in fp16_dyn_steps:
                    setup_b = f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[bbg.a_step]}]);\n"
                else:
                    setup_b = (
                        f"      const int64_t total_dyn = static_cast<int64_t>(B_g) * {m_g_val * k_g_val}LL;\n"
                        f"      {lowp_ty}* a16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);\n"
                        f"      {lowp_cast_kname}<<<static_cast<int>((total_dyn + 1023LL) / 1024LL), 256, 0, stream>>>({a_ptr_b}, a16, total_dyn);\n"
                    )
                    bbg_writes_scratch = True
                    bbg_cache_step = bbg.a_step
                setup_b += f"      const {lowp_ty}* b16 = reinterpret_cast<const {lowp_ty}*>(ctx->fp16_weights_arena + {b16_off}ULL);\n"
            else:
                a16_off, _ = fp16_weight_map[bbg.a_step]
                setup_b = f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->fp16_weights_arena + {a16_off}ULL);\n"
                if bbg.b_step in fp16_dyn_steps:
                    setup_b += f"      const {lowp_ty}* b16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[bbg.b_step]}]);\n"
                else:
                    setup_b += (
                        f"      const int64_t total_dyn = static_cast<int64_t>(B_g) * {k_g_val * n_g_val}LL;\n"
                        f"      {lowp_ty}* b16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);\n"
                        f"      {lowp_cast_kname}<<<static_cast<int>((total_dyn + 1023LL) / 1024LL), 256, 0, stream>>>({b_ptr_b}, b16, total_dyn);\n"
                    )
                    bbg_writes_scratch = True
                    bbg_cache_step = bbg.b_step
            bbg_stmt = f"""  {{
    const int B_g = static_cast<int>({b_host_expr});
    if (B_g > 0) {{
      const float alpha = {bbg.alpha:.9e}f, beta = 0.0f;
{setup_b}      cublasGemmStridedBatchedEx(
          ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, {m_g_val}, {k_g_val},
          &alpha,
          b16, {lowp_cuda_ty}, {ldb_val}, {stride_b}LL,
          a16, {lowp_cuda_ty}, {lda_val}, {stride_a}LL,
          &beta,
          {c_ptr_lowp}, {c_cuda_ty_b}, {ldc_val}, {stride_c}LL,
          B_g, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }}
  }}"""
        else:
            bbg_stmt = f"""  {{
    const int B_g = static_cast<int>({b_host_expr});
    if (B_g > 0) {{
      const {g_cty} alpha = {g_alpha_lit}, beta = 0;
      cublasGemmStridedBatchedEx(
          ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, {m_g_val}, {k_g_val},
          &alpha,
          {b_ptr_b}, {g_cuda_ty}, {ldb_val}, {stride_b}LL,
          {a_ptr_b}, {g_cuda_ty}, {lda_val}, {stride_a}LL,
          &beta,
          {c_ptr_b}, {g_cuda_ty}, {ldc_val}, {stride_c}LL,
          B_g, {compute_t}, CUBLAS_GEMM_DEFAULT);
    }}
  }}"""
        bbg_dst_n, bbg_non_dst_n = _classify_step_node_reads((i,))
        bbg_is_row_node = (
            bbg.b_dim.sym == _rb_node_sym
            and int(bbg.b_dim.factor) == 1
            and (not bbg_writes_scratch)
            and ("ctx->d_dyn_offsets" not in bbg_stmt)
            and _is_pure_pointwise_node_op(
                (i,), bbg_w_sl, bbg_r_sl, uses_offs_ptr=False
            )
        )
        bbg_op_id = _add_eval(
            bbg_stmt,
            i,
            i,
            bbg_w_sl,
            bbg_r_sl,
            uses_cublas=True,
            cost=3,
            chunk_sym=bbg.b_dim.sym,
            chunk_kind="normal" if bbg.b_dim.sym is not None else "none",
            writes_scratch=bbg_writes_scratch,
            is_pointwise_node_op=bbg_is_row_node,
            reads_dst_only_node_slots=bbg_dst_n,
            reads_non_dst_node_slots=bbg_non_dst_n,
        )
        if bbg_writes_scratch:
            _set_fp16_scratch_cache(bbg_cache_step, bbg_op_id)
        return True

    if i in run_grouped_gemms:
        # Run-grouped static-batch GEMM over a repeated-index gather weight:
        # emits one contiguous cublasGemmEx per unique weight run, eliminating
        # 4x-49x weight duplication and increasing Tensor Core occupancy.
        rgg = run_grouped_gemms[i]
        assert rgg.m_dim.sym is not None
        op_b_cm = "CUBLAS_OP_T" if rgg.trans_b else "CUBLAS_OP_N"
        g_dtype = step.node.spec.dtype
        g_cty = _ctype(g_dtype)
        g_cuda_ty = "CUDA_R_64F" if g_dtype == "float64" else "CUDA_R_32F"
        compute_t = (
            "CUBLAS_COMPUTE_64F"
            if g_dtype == "float64"
            else (
                "CUBLAS_COMPUTE_32F_FAST_TF32"
                if gemm_precision == "tf32"
                else "CUBLAS_COMPUTE_32F"
            )
        )
        g_alpha_lit = (
            f"{rgg.alpha:.17e}" if g_dtype == "float64" else f"{rgg.alpha:.9e}f"
        )
        n_g_val = int(rgg.n_dim.factor)
        k_g_val = int(rgg.k_dim.factor)
        ldb_cm = k_g_val if rgg.trans_b else n_g_val
        ldc_cm = n_g_val
        m_host_expr = (
            f"ctx->sym_extents[{sym_ids[rgg.m_dim.sym]}]"
            if rgg.m_dim.factor == 1
            else f"({rgg.m_dim.factor}LL * ctx->sym_extents[{sym_ids[rgg.m_dim.sym]}])"
        )
        a_ptr_r = f"reinterpret_cast<const {g_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[rgg.a_step]}])"
        w_ptr_r = f"reinterpret_cast<const {g_cty}*>(ctx->static_arena + {static_offsets[rgg.w_step]}ULL)"
        c_ptr_r = f"reinterpret_cast<{g_cty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
        rgg_w_sl = [dyn_slot_id[i]]
        rgg_r_sl = tuple(
            {
                dyn_slot_id[rgg.a_step],
                *_static_read_keys((rgg.w_step,)),
            }
        )
        use_lowp_rgg = (
            use_lowp_gemm
            and g_dtype == "float32"
            and (rgg.w_step in fp16_weight_map or rgg.w_step in mutable_static_steps)
        )
        rgg_reads_scratch = False
        rgg_writes_scratch = False
        rgg_scratch_producer_op: int | None = None
        rgg_cache_action: tuple[str, int | None] = ("keep", None)
        rgg_uses_cublas = True
        if use_lowp_rgg and i in rgg_mma_configs:
            # Fused multi-group Tensor-Core MMA kernel: executes all weight
            # runs in one saturated grid launch, reads FP32 or BF16/FP16 A
            # directly (zero scratch cast), and frees the cuBLAS stream.
            rgg_bm, rgg_bn, rgg_stages, rgg_aligned = rgg_mma_configs[i]
            rgg_a_lowp = rgg.a_step in fp16_dyn_steps
            rgg_y_lowp = i in fp16_dyn_steps
            rgg_uses_cublas = False
            rgg_setup_m: list[str] = []
            if rgg.w_step in fp16_weight_map:
                w16_off, _ = fp16_weight_map[rgg.w_step]
                rgg_setup_m.append(
                    f"      const {lowp_ty}* w16 = reinterpret_cast<const {lowp_ty}*>(ctx->fp16_weights_arena + {w16_off}ULL);"
                )
            else:
                w_tot = int(plan.steps[rgg.w_step].node.spec.size)
                rgg_setup_m.append(
                    f"      {lowp_ty}* w16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                )
                rgg_setup_m.append(
                    f"      {lowp_cast_kname}<<<static_cast<int>(({w_tot}LL + 1023LL) / 1024LL), 256, 0, stream>>>({w_ptr_r}, w16, {w_tot}LL);"
                )
                rgg_writes_scratch = True
                rgg_cache_action = ("clear", None)
            a_raw_expr = f"static_cast<const void*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[rgg.a_step]}])"
            y_raw_expr = f"static_cast<void*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
            n_runs_m = len(rgg.runs)
            sb_init = ", ".join(str(sb) for sb, _, _ in rgg.runs)
            rl_init = ", ".join(str(rl) for _, rl, _ in rgg.runs)
            si_init = ", ".join(str(si) for _, _, si in rgg.runs)
            tot_tiles_expr = " + ".join(
                f"static_cast<int>((({rl}LL * M_g) + {rgg_bm - 1}LL) / {rgg_bm}LL)"
                for _, rl, _ in rgg.runs
            )
            n_tiles_m = (n_g_val + rgg_bn - 1) // rgg_bn
            rgg_threads_m = 256 if (rgg_bm == 64 or rgg_bn >= 64) else 128
            rgg_tb_s = "true" if rgg.trans_b else "false"
            rgg_al_s = "true" if rgg_a_lowp else "false"
            rgg_yl_s = "true" if rgg_y_lowp else "false"
            rgg_alg_s = "true" if rgg_aligned else "false"
            rgg_stmt = (
                "  {\n"
                f"    const int64_t M_g = static_cast<int64_t>({m_host_expr});\n"
                "    if (M_g > 0) {\n"
                + "\n".join(rgg_setup_m)
                + "\n"
                + f"      const {prefix}RggRuns rgg_runs = {{{n_runs_m}, {{{sb_init}}}, {{{rl_init}}}, {{{si_init}}}}};\n"
                + f"      const int tot_m_tiles = {tot_tiles_expr};\n"
                + f"      dim3 rgg_grid(tot_m_tiles, {n_tiles_m});\n"
                + f"      {prefix}run_grouped_mma<{rgg_bm}, {rgg_bn}, {rgg_tb_s}, {rgg_al_s}, {rgg_yl_s}, {rgg_stages}, {rgg_alg_s}><<<rgg_grid, {rgg_threads_m}, 0, stream>>>(\n"
                + f"          {a_raw_expr}, w16, {y_raw_expr}, M_g, {k_g_val}, {n_g_val}, {rgg.alpha:.9e}f, rgg_runs);\n"
                + "    }\n  }"
            )
        elif use_lowp_rgg:
            c_cuda_ty_r = lowp_cuda_ty if i in fp16_dyn_steps else "CUDA_R_32F"
            c_ptr_lowp_r = (
                f"reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
                if i in fp16_dyn_steps
                else c_ptr_r
            )
            setup_lines_r: list[str] = []
            if rgg.a_step in fp16_dyn_steps:
                setup_lines_r.append(
                    f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[rgg.a_step]}]);"
                )
            elif (
                state.last_fp16_scratch_step == rgg.a_step
                and rgg.w_step not in mutable_static_steps
            ):
                setup_lines_r.append(
                    f"      const {lowp_ty}* a16 = reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                )
                rgg_reads_scratch = True
                rgg_scratch_producer_op = state.last_fp16_scratch_op
            else:
                setup_lines_r.append(
                    f"      const int64_t total_a = {rgg.b_total}LL * static_cast<int64_t>(M_g) * {k_g_val}LL;"
                )
                setup_lines_r.append(
                    f"      {lowp_ty}* a16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                )
                setup_lines_r.append(
                    f"      {lowp_cast_kname}<<<static_cast<int>((total_a + 1023LL) / 1024LL), 256, 0, stream>>>({a_ptr_r}, a16, total_a);"
                )
                rgg_writes_scratch = True
            if rgg.w_step in fp16_weight_map:
                w16_off, _ = fp16_weight_map[rgg.w_step]
                setup_lines_r.append(
                    f"      const {lowp_ty}* w16 = reinterpret_cast<const {lowp_ty}*>(ctx->fp16_weights_arena + {w16_off}ULL);"
                )
                if rgg.a_step not in fp16_dyn_steps and not rgg_reads_scratch:
                    rgg_cache_action = ("set", rgg.a_step)
            else:
                w_tot = int(plan.steps[rgg.w_step].node.spec.size)
                if rgg.a_step in fp16_dyn_steps:
                    setup_lines_r.append(
                        f"      {lowp_ty}* w16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                    )
                else:
                    setup_lines_r.append(
                        "      const int64_t a16_al = (total_a + 127LL) & ~127LL;"
                    )
                    setup_lines_r.append(f"      {lowp_ty}* w16 = a16 + a16_al;")
                setup_lines_r.append(
                    f"      {lowp_cast_kname}<<<static_cast<int>(({w_tot}LL + 1023LL) / 1024LL), 256, 0, stream>>>({w_ptr_r}, w16, {w_tot}LL);"
                )
                rgg_writes_scratch = True
                rgg_cache_action = ("clear", None)
            run_calls: list[str] = []
            for start_b, run_len, src_idx in rgg.runs:
                run_calls.append(
                    f"      cublasGemmEx(ctx->cublas, {op_b_cm}, CUBLAS_OP_N, {n_g_val}, {run_len} * M_g, {k_g_val},\n"
                    f"                   &alpha, w16 + {src_idx * k_g_val * n_g_val}LL, {lowp_cuda_ty}, {ldb_cm},\n"
                    f"                   a16 + {start_b * k_g_val}LL * static_cast<int64_t>(M_g), {lowp_cuda_ty}, {k_g_val},\n"
                    f"                   &beta, ({c_ptr_lowp_r}) + {start_b * n_g_val}LL * static_cast<int64_t>(M_g), {c_cuda_ty_r}, {ldc_cm},\n"
                    f"                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);"
                )
            rgg_stmt = (
                "  {\n"
                f"    const int M_g = static_cast<int>({m_host_expr});\n"
                "    if (M_g > 0) {\n"
                f"      const float alpha = {rgg.alpha:.9e}f, beta = 0.0f;\n"
                + "\n".join(setup_lines_r)
                + "\n"
                + "\n".join(run_calls)
                + "\n    }\n  }"
            )
        elif (not use_lowp_rgg) and i in rgg_simt_configs:
            # Fused multi-group strict IEEE FP32 SIMT kernel: dispatches to
            # BM=64 on small M for CTA occupancy and 128x64 / 128x128 on
            # larger M for peak FP32 FMA throughput, with uses_cublas=False.
            rs_bms, rs_bns, rs_bml, rs_bnl, rs_aligned4 = rgg_simt_configs[i]
            rgg_uses_cublas = False
            ctx.uses_simt_fp32_grouped_gemm = True
            n_runs_s = len(rgg.runs)
            sb_init_s = ", ".join(str(sb) for sb, _, _ in rgg.runs)
            rl_init_s = ", ".join(str(rl) for _, rl, _ in rgg.runs)
            si_init_s = ", ".join(str(si) for _, _, si in rgg.runs)
            rs_tb_s = "true" if rgg.trans_b else "false"
            rs_alg_s = "true" if rs_aligned4 else "false"

            def _rgg_launch(bm_v: int, bn_v: int, ind: str) -> str:
                tot_t = " + ".join(
                    f"static_cast<int>((({rl}LL * M_g) + {bm_v - 1}LL) / {bm_v}LL)"
                    for _, rl, _ in rgg.runs
                )
                nt_v = (n_g_val + bn_v - 1) // bn_v
                thr_v = 128 if bn_v == 32 else 256
                return (
                    f"{ind}const int tot_m_tiles = {tot_t};\n"
                    f"{ind}dim3 rgg_grid(tot_m_tiles, {nt_v});\n"
                    f"{ind}{prefix}run_grouped_simt_fp32<{bm_v}, {bn_v}, {rs_tb_s}, {rs_alg_s}, 1><<<rgg_grid, {thr_v}, 0, stream>>>(\n"
                    f"{ind}    {a_ptr_r}, {w_ptr_r}, {c_ptr_r}, M_g, {k_g_val}, {n_g_val}, {k_g_val}, {n_g_val}, {rgg.alpha:.9e}f, rgg_runs);"
                )

            if (rs_bms, rs_bns) == (rs_bml, rs_bnl):
                rgg_body_s = _rgg_launch(rs_bml, rs_bnl, "      ")
            else:
                _rgg_tot_rl = sum(rl for _, rl, _ in rgg.runs)
                _rgg_ntl = (n_g_val + rs_bnl - 1) // rs_bnl
                rgg_body_s = (
                    f"      if ({_rgg_tot_rl}LL * M_g * {_rgg_ntl}LL < static_cast<int64_t>(ctx->sm_count) * {rs_bml * 2}LL) {{\n"
                    + _rgg_launch(rs_bms, rs_bns, "        ")
                    + "\n      } else {\n"
                    + _rgg_launch(rs_bml, rs_bnl, "        ")
                    + "\n      }"
                )
            rgg_stmt = (
                "  {\n"
                f"    const int64_t M_g = static_cast<int64_t>({m_host_expr});\n"
                "    if (M_g > 0) {\n"
                + f"      const {prefix}RggSimtRuns rgg_runs = {{{n_runs_s}, {{{sb_init_s}}}, {{{rl_init_s}}}, {{{si_init_s}}}}};\n"
                + rgg_body_s
                + "\n    }\n  }"
            )
        else:
            run_calls_f: list[str] = []
            for start_b, run_len, src_idx in rgg.runs:
                run_calls_f.append(
                    f"      cublasGemmEx(ctx->cublas, {op_b_cm}, CUBLAS_OP_N, {n_g_val}, {run_len} * M_g, {k_g_val},\n"
                    f"                   &alpha, ({w_ptr_r}) + {src_idx * k_g_val * n_g_val}LL, {g_cuda_ty}, {ldb_cm},\n"
                    f"                   ({a_ptr_r}) + {start_b * k_g_val}LL * static_cast<int64_t>(M_g), {g_cuda_ty}, {k_g_val},\n"
                    f"                   &beta, ({c_ptr_r}) + {start_b * n_g_val}LL * static_cast<int64_t>(M_g), {g_cuda_ty}, {ldc_cm},\n"
                    f"                   {compute_t}, CUBLAS_GEMM_DEFAULT);"
                )
            rgg_stmt = (
                "  {\n"
                f"    const int M_g = static_cast<int>({m_host_expr});\n"
                "    if (M_g > 0) {\n"
                f"      const {g_cty} alpha = {g_alpha_lit}, beta = 0;\n"
                + "\n".join(run_calls_f)
                + "\n    }\n  }"
            )
        rgg_dst_n, rgg_non_dst_n = _classify_step_node_reads((i,))
        rgg_op_id = _add_eval(
            rgg_stmt,
            i,
            i,
            rgg_w_sl,
            rgg_r_sl,
            uses_cublas=rgg_uses_cublas,
            cost=3,
            chunk_sym=rgg.m_dim.sym,
            chunk_kind="normal" if rgg.m_dim.sym is not None else "none",
            reads_scratch=rgg_reads_scratch,
            writes_scratch=rgg_writes_scratch,
            scratch_producer_op=rgg_scratch_producer_op,
            reads_dst_only_node_slots=rgg_dst_n,
            reads_non_dst_node_slots=rgg_non_dst_n,
        )
        if rgg_cache_action[0] == "set":
            _set_fp16_scratch_cache(rgg_cache_action[1], rgg_op_id)
        elif rgg_cache_action[0] == "clear":
            _set_fp16_scratch_cache(None, None)
        return True

    return False
