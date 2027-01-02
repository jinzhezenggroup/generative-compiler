"""Dynamic-K weight-gradient GEMM step emitters (split-K, WMMA, dual-sum, shared-A b2)."""

from __future__ import annotations

import dataclasses
import typing
from fractions import Fraction

if typing.TYPE_CHECKING:
    from .state import StepEmitState


@dataclasses.dataclass
class GemmStepSetup:
    """Shared per-step GEMM setup passed from :mod:`.gemm_emit` to dynamic-K branches."""

    a_is_interleaved: typing.Any
    a_ptr: typing.Any
    a_step: typing.Any
    alpha_val: typing.Any
    b_dim: typing.Any
    b_is_interleaved: typing.Any
    b_ptr: typing.Any
    b_step: typing.Any
    beta_val: typing.Any
    c_out_step: typing.Any
    c_ptr: typing.Any
    compute_t: typing.Any
    g_alpha_lit: typing.Any
    g_cty: typing.Any
    g_cuda_ty: typing.Any
    gemm_dyn_reads: typing.Any
    gemm_r_sl: typing.Any
    gemm_w_sl: typing.Any
    is_beta1_gemm: typing.Any
    k_dim: typing.Any
    ldc_cm: typing.Any
    m_dim: typing.Any
    n_g_val: typing.Any
    op_a_cm: typing.Any
    op_b_cm: typing.Any
    step_is_f64: typing.Any
    trans_a: typing.Any
    trans_b: typing.Any
    use_lowp_step: typing.Any


@dataclasses.dataclass
class GemmBranchResult:
    """Result returned by :func:`emit_dynk_gemm_branch` for dynamic-K GEMMs."""

    gemm_stmt: str
    gemm_uses_cublas: bool
    gemm_writes_scratch: bool
    gemm_scratch_cache_action: tuple[str, int | None]
    gemm_w_sl: tuple[typing.Any, ...]
    gemm_r_sl: tuple[typing.Any, ...]


def emit_dynk_gemm_branch(
    state: StepEmitState, i: int, step: typing.Any, g: GemmStepSetup
) -> GemmBranchResult:
    """Emit unbatched or batched dynamic-K GEMM codegen (Cases 1b and 2b)."""
    ctx = state.ctx
    _ds2_meta = ctx._ds2_meta
    _dynk_splitk_params = ctx._dynk_splitk_params
    _dynk_target_ctas_per_sm = ctx._dynk_target_ctas_per_sm
    _dynk_tn_size_ok = ctx._dynk_tn_size_ok
    _emit_dynk_prologue_kernel = ctx._emit_dynk_prologue_kernel
    _emit_dynk_sum2_prologue_kernel = ctx._emit_dynk_sum2_prologue_kernel
    _sb2_meta = ctx._sb2_meta
    _static_key = ctx._static_key
    batched_static_zero_ranges = ctx.batched_static_zero_ranges
    concat_gemm_elided = ctx.concat_gemm_elided
    disjoint_static_zero_steps = ctx.disjoint_static_zero_steps
    dual_sum_dynk_partner = ctx.dual_sum_dynk_partner
    dyn_slot_id = ctx.dyn_slot_id
    dynk_b2_a_prologue = ctx.dynk_b2_a_prologue
    dynk_concat_b2_a_prologue = ctx.dynk_concat_b2_a_prologue
    dynk_single_prologue = ctx.dynk_single_prologue
    dynk_sum2_prologue = ctx.dynk_sum2_prologue
    fp16_dyn_steps = ctx.fp16_dyn_steps
    kernel_defs = ctx.kernel_defs
    lowp_cast_kname = ctx.lowp_cast_kname
    lowp_cuda_ty = ctx.lowp_cuda_ty
    lowp_ty = ctx.lowp_ty
    plan = ctx.plan
    prefix = ctx.prefix
    shared_a_b2_partner = ctx.shared_a_b2_partner
    static_gemm_add_read_target = ctx.static_gemm_add_read_target
    static_gemm_add_scale = ctx.static_gemm_add_scale
    static_offsets = ctx.static_offsets
    sym_ids = ctx.sym_ids
    sym_order = ctx.sym_order
    use_lowp_gemm = ctx.use_lowp_gemm
    a_is_interleaved = g.a_is_interleaved
    a_ptr = g.a_ptr
    a_step = g.a_step
    alpha_val = g.alpha_val
    b_dim = g.b_dim
    b_is_interleaved = g.b_is_interleaved
    b_ptr = g.b_ptr
    b_step = g.b_step
    beta_val = g.beta_val
    c_out_step = g.c_out_step
    c_ptr = g.c_ptr
    compute_t = g.compute_t
    g_alpha_lit = g.g_alpha_lit
    g_cty = g.g_cty
    g_cuda_ty = g.g_cuda_ty
    gemm_dyn_reads = g.gemm_dyn_reads
    gemm_r_sl = g.gemm_r_sl
    gemm_w_sl = g.gemm_w_sl
    is_beta1_gemm = g.is_beta1_gemm
    k_dim = g.k_dim
    ldc_cm = g.ldc_cm
    m_dim = g.m_dim
    n_g_val = g.n_g_val
    op_a_cm = g.op_a_cm
    op_b_cm = g.op_b_cm
    step_is_f64 = g.step_is_f64
    trans_a = g.trans_a
    trans_b = g.trans_b
    use_lowp_step = g.use_lowp_step
    gemm_stmt = ""
    gemm_uses_cublas = True
    gemm_writes_scratch = False
    gemm_scratch_cache_action: tuple[str, int | None] = ("keep", None)
    if b_dim.is_static and b_dim.factor == 1 and not k_dim.is_static:
        # Case 1b: Unbatched dynamic-K GEMM (training weight gradients A^T @ B).
        assert k_dim.sym is not None
        m_g_val = int(m_dim.factor)
        k_host_expr = (
            f"ctx->sym_extents[{sym_ids[k_dim.sym]}]"
            if k_dim.factor == 1
            else f"({k_dim.factor}LL * ctx->sym_extents[{sym_ids[k_dim.sym]}])"
        )
        lda_dynk = f"{m_g_val}" if trans_a else "K_g"
        ldb_dynk = "K_g" if trans_b else f"{n_g_val}"
        if a_step in concat_gemm_elided or b_step in concat_gemm_elided:
            # Algebraic concat-GEMM split for Case 1b:
            #   concat(A_0, ...)^T @ B -> row slices of C (ldc = N)
            #   A^T @ concat(B_0, ...) -> col slices of C (ldc = N)
            beta_is_one = is_beta1_gemm
            can_batch_zero_1b = (
                (not beta_is_one)
                and (i not in dyn_slot_id)
                and (c_out_step in disjoint_static_zero_steps)
                and (not step_is_f64)
            )
            if can_batch_zero_1b:
                batched_static_zero_ranges[static_offsets[c_out_step]] = (
                    m_g_val * n_g_val * 4
                )
            split_calls: list[str] = []
            any_cublas_sub = False
            if a_step in concat_gemm_elided:
                sub_specs_1b = [
                    (sub_a, b_step, m_w, n_g_val, m_off * n_g_val)
                    for sub_a, m_off, m_w in concat_gemm_elided[a_step]
                ]
            else:
                sub_specs_1b = [
                    (a_step, sub_b, m_g_val, n_w, n_off)
                    for sub_b, n_off, n_w in concat_gemm_elided[b_step]
                ]
            zero_full_c = (
                ""
                if (beta_is_one or can_batch_zero_1b)
                else f"      cudaMemsetAsync({c_ptr}, 0, {m_g_val * n_g_val}ULL * sizeof(float), stream);\n"
            )
            # Fuse 2-slice A^T @ concat(B0, B1) into a single dynamic-K
            # launch that reads the shared A matrix once per tile.
            fused_b2_done = False
            _max_nb2_c = 128 if (use_lowp_gemm and m_g_val <= 32) else 64
            if (
                b_step in concat_gemm_elided
                and a_step not in concat_gemm_elided
                and len(sub_specs_1b) == 2
                and m_g_val <= 64
                and n_g_val <= _max_nb2_c
                and m_g_val >= 16
                and n_g_val >= 16
            ):
                (_, sb0, _, sn0, off0), (_, sb1, _, sn1, off1) = sub_specs_1b
                if (
                    off0 == 0
                    and off1 == sn0
                    and sn0 + sn1 == n_g_val
                    and sn0 >= 8
                    and sn1 >= 8
                    and (sn0 % 8 == 0)
                    and (sn1 % 8 == 0)
                    and ((sb0 in fp16_dyn_steps) == (sb1 in fp16_dyn_steps))
                ):
                    sa_lp2 = a_step in fp16_dyn_steps
                    sb_lp2 = sb0 in fp16_dyn_steps
                    sa_ty2 = lowp_ty if sa_lp2 else "float"
                    sb_ty2 = lowp_ty if sb_lp2 else "float"
                    sa_p2 = (
                        f"reinterpret_cast<const {sa_ty2}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}])"
                        if a_step in dyn_slot_id
                        else f"reinterpret_cast<const float*>(ctx->static_arena + {static_offsets[a_step]}ULL)"
                    )
                    sb0_p2 = (
                        f"reinterpret_cast<const {sb_ty2}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[sb0]}])"
                        if sb0 in dyn_slot_id
                        else f"reinterpret_cast<const float*>(ctx->static_arena + {static_offsets[sb0]}ULL)"
                    )
                    sb1_p2 = (
                        f"reinterpret_cast<const {sb_ty2}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[sb1]}])"
                        if sb1 in dyn_slot_id
                        else f"reinterpret_cast<const float*>(ctx->static_arena + {static_offsets[sb1]}ULL)"
                    )

                    def _dynk_splitk_setup_2(
                        m_o: int,
                        n_o: int,
                        *,
                        gxy_o: int = 1,
                        wmma_o: bool = True,
                    ) -> str:
                        sm_o, kc_o = _dynk_splitk_params(
                            m_o * n_o, gxy_v=gxy_o, wmma_v=wmma_o
                        )
                        ms_rhs = (
                            f"({sm_o} * ctx->sm_count)"
                            if gxy_o == 1
                            else f"({sm_o} * ctx->sm_count) / {gxy_o}"
                        )
                        return (
                            f"const int max_sk = std::max(1, {ms_rhs}); "
                            f"const int64_t k_cta = {kc_o}; "
                            "int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta); "
                            "if (split_k < 1) split_k = 1; if (split_k > max_sk) split_k = max_sk;"
                        )

                    if i in dynk_concat_b2_a_prologue:
                        pro_cb2 = dynk_concat_b2_a_prologue[i]
                        a_sl_el2 = dyn_slot_id[a_step]
                        gemm_dyn_reads = [
                            *[sl for sl in gemm_dyn_reads if sl != a_sl_el2],
                            *pro_cb2["ext_slots"],
                        ]
                        gemm_r_sl = tuple(
                            {
                                *(sl for sl in gemm_r_sl if sl != a_sl_el2),
                                *pro_cb2["ext_slots"],
                                *pro_cb2["static_read_keys"],
                            }
                        )
                        bm_2 = 16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                        bn_2 = 32 if n_g_val <= 32 else (64 if n_g_val <= 64 else 128)
                        if use_lowp_gemm:
                            ctx.uses_dynk_gemm_tn_wmma = True
                        else:
                            ctx.uses_dynk_gemm_tn_64 = True
                        pro_kname2 = f"{prefix}dynk_gemm_tn_b2_pro_{i}"
                        kernel_defs.append(
                            _emit_dynk_prologue_kernel(
                                pro_kname2,
                                pro_cb2,
                                is_b2=True,
                                pro_side="A",
                                m_val=m_g_val,
                                n0_val=sn0,
                                n1_val=sn1,
                                bm=bm_2,
                                bn=bn_2,
                                other_ty=sb_ty2,
                                use_wmma=use_lowp_gemm,
                                ldc0=n_g_val,
                                ldc1=n_g_val,
                            )
                        )
                        pro_sl_args2 = "".join(
                            f", ctx->dyn_offsets[{sl}]" for sl in pro_cb2["ext_slots"]
                        )
                        pro_sym_args2 = "".join(
                            f", ctx->sym_extents[{k}]" for k in range(len(sym_order))
                        )
                        sk_s_2 = _dynk_splitk_setup_2(
                            m_g_val, n_g_val, wmma_o=use_lowp_gemm
                        )
                        split_calls.append(
                            f"      {{ {sk_s_2}\n"
                            f"        dim3 grid_dk(1u, 1u, static_cast<unsigned int>(split_k));\n"
                            f"        {pro_kname2}<<<grid_dk, 256, 0, stream>>>(\n"
                            f"            K_g64, {alpha_val:.9e}f, {alpha_val:.9e}f, {sb0_p2}, {sb1_p2}, {c_ptr}, (({c_ptr}) + {sn0}LL), split_k, ctx->static_arena, ctx->dynamic_arena{pro_sl_args2}{pro_sym_args2}); }}"
                        )
                        fused_b2_done = True
                    elif use_lowp_gemm:
                        ctx.uses_dynk_gemm_tn_wmma = True
                        ctx.uses_dynk_gemm_tn_wmma_b2 = True
                        bm_2 = 16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                        bn_2 = 32 if n_g_val <= 32 else (64 if n_g_val <= 64 else 128)
                        sk_s_2 = _dynk_splitk_setup_2(m_g_val, n_g_val, wmma_o=True)
                        split_calls.append(
                            f"      {{ {sk_s_2}\n"
                            f"        dim3 grid_dk(1u, 1u, static_cast<unsigned int>(split_k));\n"
                            f"        {prefix}dynk_gemm_tn_wmma_b2<{lowp_ty}, {sa_ty2}, {sb_ty2}, {bm_2}, {bn_2}><<<grid_dk, 256, 0, stream>>>(\n"
                            f"            {m_g_val}, {sn0}, {sn1}, K_g64, {alpha_val:.9e}f, {alpha_val:.9e}f, {sa_p2}, {sb0_p2}, {sb1_p2}, {c_ptr}, {n_g_val}, (({c_ptr}) + {sn0}LL), {n_g_val}, split_k, 0, 0); }}"
                        )
                        fused_b2_done = True
                    else:
                        ctx.uses_dynk_gemm_tn_64 = True
                        ctx.uses_dynk_gemm_tn_64_b2 = True
                        bm_2 = 16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                        sk_s_2 = _dynk_splitk_setup_2(m_g_val, n_g_val, wmma_o=False)
                        split_calls.append(
                            f"      {{ {sk_s_2}\n"
                            f"        dim3 grid_dk(1u, 1u, static_cast<unsigned int>(split_k));\n"
                            f"        {prefix}dynk_gemm_tn_64x64_b2<{sa_ty2}, {sb_ty2}, {bm_2}><<<grid_dk, 256, 0, stream>>>(\n"
                            f"            {m_g_val}, {sn0}, {sn1}, K_g64, {alpha_val:.9e}f, {alpha_val:.9e}f, {sa_p2}, {sb0_p2}, {sb1_p2}, {c_ptr}, {n_g_val}, (({c_ptr}) + {sn0}LL), {n_g_val}, split_k, 0, 0); }}"
                        )
                        fused_b2_done = True
            for sub_a_s, sub_b_s, sm_v, sn_v, c_off_el in (
                [] if fused_b2_done else sub_specs_1b
            ):
                sa_lowp = sub_a_s in fp16_dyn_steps
                sb_lowp = sub_b_s in fp16_dyn_steps
                sa_ty = lowp_ty if sa_lowp else "float"
                sb_ty = lowp_ty if sb_lowp else "float"
                sa_p = (
                    f"reinterpret_cast<const {sa_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[sub_a_s]}])"
                    if sub_a_s in dyn_slot_id
                    else f"reinterpret_cast<const float*>(ctx->static_arena + {static_offsets[sub_a_s]}ULL)"
                )
                sb_p = (
                    f"reinterpret_cast<const {sb_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[sub_b_s]}])"
                    if sub_b_s in dyn_slot_id
                    else f"reinterpret_cast<const float*>(ctx->static_arena + {static_offsets[sub_b_s]}ULL)"
                )
                sc_p = f"(({c_ptr}) + {c_off_el}LL)"
                if _dynk_tn_size_ok(sm_v, sn_v):
                    use_wmma_s = use_lowp_gemm and (
                        (sm_v >= 16 and sn_v >= 16)
                        or (sa_lowp and sb_lowp and sm_v >= 8 and sn_v >= 16)
                        or (sa_lowp and sb_lowp and sn_v >= 8 and sm_v >= 16)
                    )
                    use_nr_s = (not use_wmma_s) and (
                        (sm_v <= 32 and sn_v <= 16)
                        or (sn_v <= 32 and sm_v <= 16)
                        or (sm_v <= 64 and (sm_v % 4 == 0) and sn_v <= 8)
                        or (sn_v <= 64 and (sn_v % 4 == 0) and sm_v <= 8)
                    )
                    if use_nr_s:
                        ctx.uses_dynk_gemm_tn_narrow = True
                        sw_nr = (sm_v < sn_v) and (
                            sn_v > 16 or (sn_v > 8 and sm_v <= 8)
                        )
                        nm_s, nn_s = (sn_v, sm_v) if sw_nr else (sm_v, sn_v)
                        na_s, nb_s = (sb_p, sa_p) if sw_nr else (sa_p, sb_p)
                        nta_s, ntb_s = (sb_ty, sa_ty) if sw_nr else (sa_ty, sb_ty)
                        ntr_s = 1 if sw_nr else 0
                        max_m_s = (
                            4
                            if nm_s <= 4
                            else (
                                8
                                if nm_s <= 8
                                else (16 if nm_s <= 16 else (32 if nm_s <= 32 else 64))
                            )
                        )
                        max_n_s = 4 if nn_s <= 4 else (8 if nn_s <= 8 else 16)
                        sk_mult_s = 1 if (sm_v * sn_v <= 1024) else 2
                        k_cta_s = 256 if (sm_v * sn_v <= 64) else 128
                        split_calls.append(
                            f"      {{ const int max_sk = std::max(1, ({sk_mult_s} * ctx->sm_count)); int split_k = static_cast<int>((K_g64 + {k_cta_s - 1}LL) / {k_cta_s}LL); if (split_k < 1) split_k = 1; if (split_k > max_sk) split_k = max_sk;\n"
                            f"        {prefix}dynk_gemm_tn_narrow<{nta_s}, {ntb_s}, {max_m_s}, {max_n_s}><<<static_cast<unsigned int>(split_k), 256, 0, stream>>>(\n"
                            f"            {nm_s}, {nn_s}, K_g64, {alpha_val:.9e}f, {na_s}, {nb_s}, {sc_p}, {n_g_val}, split_k, 0, {ntr_s}); }}"
                        )
                    elif use_wmma_s:
                        ctx.uses_dynk_gemm_tn_wmma = True
                        bm_s = 16 if sm_v <= 16 else (32 if sm_v <= 32 else 64)
                        bn_s = 16 if sn_v <= 16 else (32 if sn_v <= 32 else 64)
                        gx_s = (sn_v + bn_s - 1) // bn_s
                        gy_s = (sm_v + bm_s - 1) // bm_s
                        gxy_s = max(1, gx_s * gy_s)
                        el_s = sm_v * sn_v
                        sk_mult_s, kc_s = _dynk_splitk_params(
                            el_s, gxy_v=gxy_s, wmma_v=True
                        )
                        split_calls.append(
                            f"      {{ const int max_sk = std::max(1, ({sk_mult_s} * ctx->sm_count) / {gxy_s}); const int64_t k_cta = {kc_s}; int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta); if (split_k < 1) split_k = 1; if (split_k > max_sk) split_k = max_sk;\n"
                            f"        dim3 grid_dk({gx_s}u, {gy_s}u, static_cast<unsigned int>(split_k));\n"
                            f"        {prefix}dynk_gemm_tn_wmma<{lowp_ty}, {sa_ty}, {sb_ty}, {bm_s}, {bn_s}><<<grid_dk, 256, 0, stream>>>(\n"
                            f"            {sm_v}, {sn_v}, K_g64, {alpha_val:.9e}f, {sa_p}, {sb_p}, {sc_p}, {n_g_val}, split_k, 0); }}"
                        )
                    else:
                        bm_s = 16 if sm_v <= 16 else (32 if sm_v <= 32 else 64)
                        gx_s = (sn_v + 63) // 64
                        gy_s = (sm_v + bm_s - 1) // bm_s
                        gxy_s = max(1, gx_s * gy_s)
                        ctx.uses_dynk_gemm_tn_64 = True
                        el_s = sm_v * sn_v
                        sk_mult_s = 1 if el_s <= 4096 else 2
                        kc_s = (
                            "(K_g64 >= 16384LL ? 1024LL : 512LL)"
                            if el_s <= 512
                            else (
                                "(K_g64 >= 16384LL ? 512LL : 256LL)"
                                if el_s <= 2048
                                else "256LL"
                            )
                        )
                        split_calls.append(
                            f"      {{ const int max_sk = std::max(1, ({sk_mult_s} * ctx->sm_count) / {gxy_s}); const int64_t k_cta = {kc_s}; int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta); if (split_k < 1) split_k = 1; if (split_k > max_sk) split_k = max_sk;\n"
                            f"        dim3 grid_dk({gx_s}u, {gy_s}u, static_cast<unsigned int>(split_k));\n"
                            f"        {prefix}dynk_gemm_tn_64x64<{sa_ty}, {sb_ty}, {bm_s}><<<grid_dk, 256, 0, stream>>>(\n"
                            f"            {sm_v}, {sn_v}, K_g64, {alpha_val:.9e}f, {sa_p}, {sb_p}, {sc_p}, {n_g_val}, split_k, 0); }}"
                        )
                else:
                    any_cublas_sub = True
                    if (
                        use_lowp_step
                        and sub_a_s in dyn_slot_id
                        and sub_b_s in dyn_slot_id
                    ):
                        st_lines: list[str] = [
                            "      { const int K_g = static_cast<int>(K_g64); const float alpha = "
                            + f"{alpha_val:.9e}f, beta = {beta_val};"
                        ]
                        if sa_lowp:
                            st_lines.append(f"        const {lowp_ty}* a16 = {sa_p};")
                        else:
                            st_lines.append(
                                f"        const int64_t total_a = K_g64 * {sm_v}LL;"
                            )
                            st_lines.append(
                                f"        {lowp_ty}* a16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                            )
                            st_lines.append(
                                f"        {lowp_cast_kname}<<<static_cast<int>((total_a + 1023LL) / 1024LL), 256, 0, stream>>>({sa_p}, a16, total_a);"
                            )
                        if sb_lowp:
                            st_lines.append(f"        const {lowp_ty}* b16 = {sb_p};")
                        else:
                            st_lines.append(
                                f"        const int64_t total_b = K_g64 * {sn_v}LL;"
                            )
                            if sa_lowp:
                                st_lines.append(
                                    f"        {lowp_ty}* b16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                                )
                            else:
                                st_lines.append(
                                    "        const int64_t a16_al = (total_a + 127LL) & ~127LL;"
                                )
                                st_lines.append(
                                    f"        {lowp_ty}* b16 = a16 + a16_al;"
                                )
                            st_lines.append(
                                f"        {lowp_cast_kname}<<<static_cast<int>((total_b + 1023LL) / 1024LL), 256, 0, stream>>>({sb_p}, b16, total_b);"
                            )
                        if not (sa_lowp and sb_lowp):
                            gemm_writes_scratch = True
                            gemm_scratch_cache_action = ("clear", None)
                        st_lines.append(
                            f"        cublasGemmEx(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_T, {sn_v}, {sm_v}, K_g,\n"
                            f"                     &alpha, b16, {lowp_cuda_ty}, {sn_v}, a16, {lowp_cuda_ty}, {sm_v},\n"
                            f"                     &beta, {sc_p}, CUDA_R_32F, {n_g_val},\n"
                            f"                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP); }}"
                        )
                        split_calls.append("\n".join(st_lines))
                    else:
                        split_calls.append(
                            f"      {{ const int K_g = static_cast<int>(K_g64); const float alpha = {alpha_val:.9e}f, beta = {beta_val};\n"
                            f"        cublasGemmEx(ctx->cublas, CUBLAS_OP_N, CUBLAS_OP_T, {sn_v}, {sm_v}, K_g,\n"
                            f"                     &alpha, {sb_p}, CUDA_R_32F, {sn_v}, {sa_p}, CUDA_R_32F, {sm_v},\n"
                            f"                     &beta, {sc_p}, CUDA_R_32F, {n_g_val},\n"
                            f"                     {compute_t}, CUBLAS_GEMM_DEFAULT); }}"
                        )
            gemm_uses_cublas = any_cublas_sub
            gemm_stmt = (
                "  {\n"
                f"    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});\n"
                f"{zero_full_c}"
                "    if (K_g64 > 0) {\n" + "\n".join(split_calls) + "\n    }\n  }"
            )
        else:
            use_splitk_tn = (
                not step_is_f64
                and trans_a
                and not trans_b
                and i not in fp16_dyn_steps
                and _dynk_tn_size_ok(m_g_val, n_g_val)
            )
            a_is_lowp_dk = (not step_is_f64) and (a_step in fp16_dyn_steps)
            b_is_lowp_dk = (not step_is_f64) and (b_step in fp16_dyn_steps)
            ta_dk = lowp_ty if a_is_lowp_dk else "float"
            tb_dk = lowp_ty if b_is_lowp_dk else "float"
            a_ptr_dk = (
                f"reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}])"
                if a_is_lowp_dk
                else a_ptr
            )
            b_ptr_dk = (
                f"reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[b_step]}])"
                if b_is_lowp_dk
                else b_ptr
            )
            if i in dual_sum_dynk_partner:
                # Pass 3A-Dual: Emit fused Dual-Sum dynamic-K GEMM for (g0, i):
                # C += alpha0 * (A0^T @ B0) + alpha1 * (A1^T @ B1) in one CTA launch.
                g0_ds = dual_sum_dynk_partner[i]
                a0_ds, b0_ds, _, _, _ = _ds2_meta[g0_ds]
                alpha0_ds = float(
                    Fraction(*plan.steps[g0_ds].node.attrs["coefficient"])
                )
                if g0_ds in static_gemm_add_scale:
                    alpha0_ds *= static_gemm_add_scale[g0_ds]
                a0_lp_ds = a0_ds in fp16_dyn_steps
                b0_lp_ds = b0_ds in fp16_dyn_steps
                ta0_ds = lowp_ty if a0_lp_ds else "float"
                tb0_ds = lowp_ty if b0_lp_ds else "float"
                a0_ptr_ds = f"reinterpret_cast<const {ta0_ds}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a0_ds]}])"
                b0_ptr_ds = f"reinterpret_cast<const {tb0_ds}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[b0_ds]}])"
                gemm_dyn_reads.extend([dyn_slot_id[a0_ds], dyn_slot_id[b0_ds]])
                gemm_r_sl = tuple(
                    {
                        *gemm_r_sl,
                        dyn_slot_id[a0_ds],
                        dyn_slot_id[b0_ds],
                    }
                )
                gemm_uses_cublas = False
                # Always accumulate via atomicAdd (`write_direct = 0`):
                # Pass 3A pre-zeros every `static_gemm_add_elided` target
                # in `batched_static_zero_ranges`, and chunked E-axis
                # loops may hit `split_k == 1` on a short tail chunk,
                # where `write_direct = 1` would overwrite prior chunks.
                wd_ds = "0"
                shared_a_ds = (a0_ds == a_step) and (alpha0_ds == alpha_val)
                shared_a_lit = "true" if shared_a_ds else "false"
                use_wmma_ds = use_lowp_gemm and (
                    (m_g_val >= 16 and n_g_val >= 16)
                    or (
                        a0_lp_ds
                        and b0_lp_ds
                        and a_is_lowp_dk
                        and b_is_lowp_dk
                        and m_g_val >= 8
                        and n_g_val >= 16
                    )
                    or (
                        a0_lp_ds
                        and b0_lp_ds
                        and a_is_lowp_dk
                        and b_is_lowp_dk
                        and n_g_val >= 8
                        and m_g_val >= 16
                    )
                )
                use_narrow_ds = (not use_wmma_ds) and (
                    (m_g_val <= 32 and n_g_val <= 16)
                    or (n_g_val <= 32 and m_g_val <= 16)
                    or (m_g_val <= 64 and (m_g_val % 4 == 0) and n_g_val <= 8)
                    or (n_g_val <= 64 and (n_g_val % 4 == 0) and m_g_val <= 8)
                )
                if i in dynk_sum2_prologue:
                    pro_ds = dynk_sum2_prologue[i]
                    elided_ds_slots = set()
                    for role_ds, op_s_ds in (
                        ("A0", a0_ds),
                        ("B0", b0_ds),
                        ("A1", a_step),
                        ("B1", b_step),
                    ):
                        if role_ds in pro_ds:
                            elided_ds_slots.add(dyn_slot_id[op_s_ds])
                    pro_ext_slots_ds = sorted(
                        {sl for p in pro_ds.values() for sl in p["ext_slots"]}
                    )
                    pro_srk_ds: set[typing.Any] = set()
                    for p in pro_ds.values():
                        pro_srk_ds.update(p["static_read_keys"])
                    gemm_dyn_reads = [
                        *[sl for sl in gemm_dyn_reads if sl not in elided_ds_slots],
                        *pro_ext_slots_ds,
                    ]
                    gemm_r_sl = tuple(
                        {
                            *(sl for sl in gemm_r_sl if sl not in elided_ds_slots),
                            *pro_ext_slots_ds,
                            *pro_srk_ds,
                        }
                    )
                    bm_ds = 16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                    bn_ds = (
                        (16 if n_g_val <= 16 else (32 if n_g_val <= 32 else 64))
                        if use_wmma_ds
                        else 64
                    )
                    gx_ds = (n_g_val + bn_ds - 1) // bn_ds
                    gy_ds = (m_g_val + bm_ds - 1) // bm_ds
                    gxy_ds = max(1, gx_ds * gy_ds)
                    if use_wmma_ds:
                        ctx.uses_dynk_gemm_tn_wmma = True
                    else:
                        ctx.uses_dynk_gemm_tn_64 = True
                    pro_kname_ds = f"{prefix}dynk_gemm_tn_sum2_pro_{i}"
                    kernel_defs.append(
                        _emit_dynk_sum2_prologue_kernel(
                            pro_kname_ds,
                            pro_ds,
                            m_val=m_g_val,
                            n_val=n_g_val,
                            bm=bm_ds,
                            bn=bn_ds,
                            ta0=ta0_ds,
                            tb0=tb0_ds,
                            ta1=ta_dk,
                            tb1=tb_dk,
                            shared_a=shared_a_ds,
                            use_wmma=use_wmma_ds,
                        )
                    )
                    p_a0_ds = "nullptr" if "A0" in pro_ds else a0_ptr_ds
                    p_b0_ds = "nullptr" if "B0" in pro_ds else b0_ptr_ds
                    p_a1_ds = "nullptr" if "A1" in pro_ds else a_ptr_dk
                    p_b1_ds = "nullptr" if "B1" in pro_ds else b_ptr_dk
                    pro_sl_args_ds = "".join(
                        f", ctx->dyn_offsets[{sl}]" for sl in pro_ext_slots_ds
                    )
                    pro_sym_args_ds = "".join(
                        f", ctx->sym_extents[{k}]" for k in range(len(sym_order))
                    )
                    el_ds = m_g_val * n_g_val
                    sk_mult_ds, kc_ds = _dynk_splitk_params(
                        el_ds, gxy_v=gxy_ds, wmma_v=use_wmma_ds
                    )
                    gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_ds} * ctx->sm_count) / {gxy_ds});
      const int64_t k_cta = {kc_ds};
      int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
      dim3 grid_dk({gx_ds}u, {gy_ds}u, static_cast<unsigned int>(split_k));
      {pro_kname_ds}<<<grid_dk, 256, 0, stream>>>(
          K_g64, {alpha0_ds:.9e}f, {alpha_val:.9e}f, {p_a0_ds}, {p_b0_ds}, {p_a1_ds}, {p_b1_ds}, {c_ptr},
          split_k, {wd_ds}, ctx->static_arena, ctx->dynamic_arena{pro_sl_args_ds}{pro_sym_args_ds});
    }}
  }}"""
                elif use_narrow_ds:
                    ctx.uses_dynk_gemm_tn_narrow_sum2 = True
                    swap_nr = (m_g_val < n_g_val) and (
                        n_g_val > 16 or (n_g_val > 8 and m_g_val <= 8)
                    )
                    nr_m, nr_n = (n_g_val, m_g_val) if swap_nr else (m_g_val, n_g_val)
                    nr_a0, nr_b0 = (
                        (b0_ptr_ds, a0_ptr_ds) if swap_nr else (a0_ptr_ds, b0_ptr_ds)
                    )
                    nr_a1, nr_b1 = (
                        (b_ptr_dk, a_ptr_dk) if swap_nr else (a_ptr_dk, b_ptr_dk)
                    )
                    nr_ta0, nr_tb0 = (tb0_ds, ta0_ds) if swap_nr else (ta0_ds, tb0_ds)
                    nr_ta1, nr_tb1 = (tb_dk, ta_dk) if swap_nr else (ta_dk, tb_dk)
                    nr_shared_a = (
                        (nr_m <= 32)
                        and ((b0_ds == b_step) if swap_nr else (a0_ds == a_step))
                        and (alpha0_ds == alpha_val)
                    )
                    nr_sh_lit = "true" if nr_shared_a else "false"
                    nr_tr = 1 if swap_nr else 0
                    max_m_nr = (
                        4
                        if nr_m <= 4
                        else (
                            8
                            if nr_m <= 8
                            else (16 if nr_m <= 16 else (32 if nr_m <= 32 else 64))
                        )
                    )
                    max_n_nr = 4 if nr_n <= 4 else (8 if nr_n <= 8 else 16)
                    sk_mult_nr = 1 if (m_g_val * n_g_val <= 1024) else 2
                    k_cta_nr = 256 if (m_g_val * n_g_val <= 64) else 128
                    gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_nr} * ctx->sm_count));
      int split_k = static_cast<int>((K_g64 + {k_cta_nr - 1}LL) / {k_cta_nr}LL);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
      {prefix}dynk_gemm_tn_narrow_sum2<{nr_ta0}, {nr_tb0}, {nr_ta1}, {nr_tb1}, {max_m_nr}, {max_n_nr}, {nr_sh_lit}><<<static_cast<unsigned int>(split_k), 256, 0, stream>>>(
          {nr_m}, {nr_n}, K_g64, {alpha0_ds:.9e}f, {alpha_val:.9e}f, {nr_a0}, {nr_b0}, {nr_a1}, {nr_b1}, {c_ptr},
          {n_g_val}, split_k, {wd_ds}, {nr_tr});
    }}
  }}"""
                elif use_wmma_ds:
                    ctx.uses_dynk_gemm_tn_wmma_sum2 = True
                    bm_ds = 16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                    bn_ds = 16 if n_g_val <= 16 else (32 if n_g_val <= 32 else 64)
                    gx_ds = (n_g_val + bn_ds - 1) // bn_ds
                    gy_ds = (m_g_val + bm_ds - 1) // bm_ds
                    gxy_ds = max(1, gx_ds * gy_ds)
                    el_ds = m_g_val * n_g_val
                    sk_mult_ds, kc_ds = _dynk_splitk_params(
                        el_ds, gxy_v=gxy_ds, wmma_v=True
                    )
                    gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_ds} * ctx->sm_count) / {gxy_ds});
      const int64_t k_cta = {kc_ds};
      int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
      dim3 grid_dk({gx_ds}u, {gy_ds}u, static_cast<unsigned int>(split_k));
      {prefix}dynk_gemm_tn_wmma_sum2<{lowp_ty}, {ta0_ds}, {tb0_ds}, {ta_dk}, {tb_dk}, {bm_ds}, {bn_ds}, {shared_a_lit}><<<grid_dk, 256, 0, stream>>>(
          {m_g_val}, {n_g_val}, K_g64, {alpha0_ds:.9e}f, {alpha_val:.9e}f, {a0_ptr_ds}, {b0_ptr_ds}, {a_ptr_dk}, {b_ptr_dk}, {c_ptr},
          {n_g_val}, split_k, {wd_ds});
    }}
  }}"""
                else:
                    ctx.uses_dynk_gemm_tn_64_sum2 = True
                    bm_ds = 16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                    gx_ds = (n_g_val + 63) // 64
                    gy_ds = (m_g_val + bm_ds - 1) // bm_ds
                    gxy_ds = max(1, gx_ds * gy_ds)
                    el_ds = m_g_val * n_g_val
                    sk_mult_ds, kc_ds = _dynk_splitk_params(
                        el_ds, gxy_v=gxy_ds, wmma_v=False
                    )
                    gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_ds} * ctx->sm_count) / {gxy_ds});
      const int64_t k_cta = {kc_ds};
      int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
      dim3 grid_dk({gx_ds}u, {gy_ds}u, static_cast<unsigned int>(split_k));
      {prefix}dynk_gemm_tn_64x64_sum2<{ta0_ds}, {tb0_ds}, {ta_dk}, {tb_dk}, {bm_ds}, {shared_a_lit}><<<grid_dk, 256, 0, stream>>>(
          {m_g_val}, {n_g_val}, K_g64, {alpha0_ds:.9e}f, {alpha_val:.9e}f, {a0_ptr_ds}, {b0_ptr_ds}, {a_ptr_dk}, {b_ptr_dk}, {c_ptr},
          {n_g_val}, split_k, {wd_ds});
    }}
  }}"""
            elif i in shared_a_b2_partner:
                # Pass 3B: Emit fused shared-A dual-output dynamic-K GEMM for (i, g1).
                g1_b2 = shared_a_b2_partner[i]
                _, b1_s_b2, _, n1_b2, _, c1_out_s, _, _ = _sb2_meta[g1_b2]
                alpha1_b2 = float(
                    Fraction(*plan.steps[g1_b2].node.attrs["coefficient"])
                )
                if g1_b2 in static_gemm_add_scale:
                    alpha1_b2 *= static_gemm_add_scale[g1_b2]
                c1_ptr_b2 = f"reinterpret_cast<float*>(ctx->static_arena + {static_offsets[c1_out_s]}ULL)"
                b1_ptr_b2 = (
                    f"reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[b1_s_b2]}])"
                    if b_is_lowp_dk
                    else f"reinterpret_cast<const float*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[b1_s_b2]}])"
                )
                gemm_dyn_reads.append(dyn_slot_id[b1_s_b2])
                gemm_r_sl = tuple(
                    {
                        *gemm_r_sl,
                        dyn_slot_id[b1_s_b2],
                        *(
                            [_static_key(c1_out_s)]
                            if g1_b2 in static_gemm_add_read_target
                            else []
                        ),
                    }
                )
                gemm_w_sl = tuple({*gemm_w_sl, _static_key(c1_out_s)})
                gemm_uses_cublas = False
                beta0_one = is_beta1_gemm
                can_bz0 = (not beta0_one) and (c_out_step in disjoint_static_zero_steps)
                if can_bz0:
                    batched_static_zero_ranges[static_offsets[c_out_step]] = (
                        m_g_val * n_g_val * 4
                    )
                z0_pre = (
                    ""
                    if (beta0_one or can_bz0)
                    else f"      cudaMemsetAsync({c_ptr}, 0, {m_g_val * n_g_val}ULL * sizeof(float), stream);\n"
                )
                n_tot_b2 = n_g_val + n1_b2
                el_b2 = m_g_val * n_tot_b2
                sk_mult_p, kc_b2_wmma = _dynk_splitk_params(el_b2, gxy_v=1, wmma_v=True)
                _, kc_b2_f32 = _dynk_splitk_params(el_b2, gxy_v=1, wmma_v=False)
                is_narrow_pair = bool(_sb2_meta[i][7])
                if is_narrow_pair:
                    ctx.uses_dynk_gemm_tn_narrow_b2 = True
                    max_m_nb2 = (
                        4
                        if m_g_val <= 4
                        else (8 if m_g_val <= 8 else (16 if m_g_val <= 16 else 32))
                    )
                    max_n0_nb2 = 4 if n_g_val <= 4 else 8
                    max_n1_nb2 = 4 if n1_b2 <= 4 else 8
                    k_cta_nb2 = 256 if (m_g_val * n_tot_b2 <= 64) else 128
                    gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
{z0_pre}    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_p} * ctx->sm_count));
      int split_k = static_cast<int>((K_g64 + {k_cta_nb2 - 1}LL) / {k_cta_nb2}LL);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
      {prefix}dynk_gemm_tn_narrow_b2<{ta_dk}, {tb_dk}, {max_m_nb2}, {max_n0_nb2}, {max_n1_nb2}><<<static_cast<unsigned int>(split_k), 256, 0, stream>>>(
          {m_g_val}, {n_g_val}, {n1_b2}, K_g64, {alpha_val:.9e}f, {alpha1_b2:.9e}f, {a_ptr_dk}, {b_ptr_dk}, {b1_ptr_b2},
          {c_ptr}, {n_g_val}, {c1_ptr_b2}, {n1_b2}, split_k);
    }}
  }}"""
                elif i in dynk_b2_a_prologue:
                    pro_b2 = dynk_b2_a_prologue[i]
                    a_sl_el = dyn_slot_id[a_step]
                    gemm_dyn_reads = [
                        *[sl for sl in gemm_dyn_reads if sl != a_sl_el],
                        *pro_b2["ext_slots"],
                    ]
                    gemm_r_sl = tuple(
                        {
                            *(sl for sl in gemm_r_sl if sl != a_sl_el),
                            *pro_b2["ext_slots"],
                            *pro_b2["static_read_keys"],
                        }
                    )
                    bm_p = 16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                    bn_p = 32 if n_tot_b2 <= 32 else (64 if n_tot_b2 <= 64 else 128)
                    if use_lowp_gemm:
                        ctx.uses_dynk_gemm_tn_wmma = True
                    else:
                        ctx.uses_dynk_gemm_tn_64 = True
                    pro_kname = f"{prefix}dynk_gemm_tn_b2_pro_{i}"
                    kernel_defs.append(
                        _emit_dynk_prologue_kernel(
                            pro_kname,
                            pro_b2,
                            is_b2=True,
                            pro_side="A",
                            m_val=m_g_val,
                            n0_val=n_g_val,
                            n1_val=n1_b2,
                            bm=bm_p,
                            bn=bn_p,
                            other_ty=tb_dk,
                            use_wmma=use_lowp_gemm,
                        )
                    )
                    pro_sl_args = "".join(
                        f", ctx->dyn_offsets[{sl}]" for sl in pro_b2["ext_slots"]
                    )
                    pro_sym_args = "".join(
                        f", ctx->sym_extents[{k}]" for k in range(len(sym_order))
                    )
                    kc_pro_b2 = kc_b2_wmma if use_lowp_gemm else kc_b2_f32
                    gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
{z0_pre}    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_p} * ctx->sm_count));
      const int64_t k_cta = {kc_pro_b2};
      int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
      dim3 grid_dk(1u, 1u, static_cast<unsigned int>(split_k));
      {pro_kname}<<<grid_dk, 256, 0, stream>>>(
          K_g64, {alpha_val:.9e}f, {alpha1_b2:.9e}f, {b_ptr_dk}, {b1_ptr_b2},
          {c_ptr}, {c1_ptr_b2}, split_k, ctx->static_arena, ctx->dynamic_arena{pro_sl_args}{pro_sym_args});
    }}
  }}"""
                elif use_lowp_gemm:
                    ctx.uses_dynk_gemm_tn_wmma = True
                    ctx.uses_dynk_gemm_tn_wmma_b2 = True
                    bm_p = 16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                    bn_p = 32 if n_tot_b2 <= 32 else (64 if n_tot_b2 <= 64 else 128)
                    gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
{z0_pre}    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_p} * ctx->sm_count));
      const int64_t k_cta = {kc_b2_wmma};
      int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
      dim3 grid_dk(1u, 1u, static_cast<unsigned int>(split_k));
      {prefix}dynk_gemm_tn_wmma_b2<{lowp_ty}, {ta_dk}, {tb_dk}, {bm_p}, {bn_p}><<<grid_dk, 256, 0, stream>>>(
          {m_g_val}, {n_g_val}, {n1_b2}, K_g64, {alpha_val:.9e}f, {alpha1_b2:.9e}f, {a_ptr_dk}, {b_ptr_dk}, {b1_ptr_b2},
          {c_ptr}, {n_g_val}, {c1_ptr_b2}, {n1_b2}, split_k, 0, 0);
    }}
  }}"""
                else:
                    ctx.uses_dynk_gemm_tn_64 = True
                    ctx.uses_dynk_gemm_tn_64_b2 = True
                    bm_p = 16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                    gx_p = (n_tot_b2 + 63) // 64
                    gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
{z0_pre}    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_p} * ctx->sm_count) / {gx_p});
      const int64_t k_cta = {kc_b2_f32};
      int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
      dim3 grid_dk({gx_p}u, 1u, static_cast<unsigned int>(split_k));
      {prefix}dynk_gemm_tn_64x64_b2<{ta_dk}, {tb_dk}, {bm_p}><<<grid_dk, 256, 0, stream>>>(
          {m_g_val}, {n_g_val}, {n1_b2}, K_g64, {alpha_val:.9e}f, {alpha1_b2:.9e}f, {a_ptr_dk}, {b_ptr_dk}, {b1_ptr_b2},
          {c_ptr}, {n_g_val}, {c1_ptr_b2}, {n1_b2}, split_k, 0, 0);
    }}
  }}"""
            elif use_splitk_tn:
                # High-occupancy split-K dynamic-K GEMM for small/medium output
                # matrices (M, N <= 128): saturates all GPU SMs instead of cuBLAS's
                # low-CTA large-K path and reads BF16/FP16 activations directly
                # while accumulating into FP32.
                gemm_uses_cublas = False
                beta_is_one = is_beta1_gemm
                can_batch_zero_dk = (
                    (not beta_is_one)
                    and (i not in dyn_slot_id)
                    and (c_out_step in disjoint_static_zero_steps)
                )
                if can_batch_zero_dk:
                    batched_static_zero_ranges[static_offsets[c_out_step]] = (
                        m_g_val * n_g_val * 4
                    )
                zero_on_empty = (
                    ""
                    if (beta_is_one or can_batch_zero_dk)
                    else f"      cudaMemsetAsync({c_ptr}, 0, {m_g_val * n_g_val}ULL * sizeof(float), stream);\n"
                )
                zero_before_split = (
                    ""
                    if (beta_is_one or can_batch_zero_dk)
                    else f"      if (split_k > 1) cudaMemsetAsync({c_ptr}, 0, {m_g_val * n_g_val}ULL * sizeof(float), stream);\n"
                )
                wd_expr = "0" if beta_is_one else "(split_k == 1 ? 1 : 0)"
                use_wmma_dk = use_lowp_gemm and (
                    (m_g_val >= 16 and n_g_val >= 16)
                    or (
                        a_is_lowp_dk and b_is_lowp_dk and m_g_val >= 8 and n_g_val >= 16
                    )
                    or (
                        a_is_lowp_dk and b_is_lowp_dk and n_g_val >= 8 and m_g_val >= 16
                    )
                )
                use_narrow_dk = (not use_wmma_dk) and (
                    (m_g_val <= 32 and n_g_val <= 16)
                    or (n_g_val <= 32 and m_g_val <= 16)
                    or (m_g_val <= 64 and (m_g_val % 4 == 0) and n_g_val <= 8)
                    or (n_g_val <= 64 and (n_g_val % 4 == 0) and m_g_val <= 8)
                )
                if i in dynk_single_prologue:
                    pro_side, pro_s = dynk_single_prologue[i]
                    el_step = a_step if pro_side == "A" else b_step
                    el_sl = dyn_slot_id[el_step]
                    gemm_dyn_reads = [
                        *[sl for sl in gemm_dyn_reads if sl != el_sl],
                        *pro_s["ext_slots"],
                    ]
                    gemm_r_sl = tuple(
                        {
                            *(sl for sl in gemm_r_sl if sl != el_sl),
                            *pro_s["ext_slots"],
                            *pro_s["static_read_keys"],
                        }
                    )
                    bm_tk = 16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                    bn_tk = (
                        (16 if n_g_val <= 16 else (32 if n_g_val <= 32 else 64))
                        if use_wmma_dk
                        else 64
                    )
                    gx_tk = (n_g_val + bn_tk - 1) // bn_tk
                    gy_tk = (m_g_val + bm_tk - 1) // bm_tk
                    gxy_tk = max(1, gx_tk * gy_tk)
                    if use_wmma_dk:
                        ctx.uses_dynk_gemm_tn_wmma = True
                    else:
                        ctx.uses_dynk_gemm_tn_64 = True
                    pro_kname = f"{prefix}dynk_gemm_tn_pro_{i}"
                    other_ptr_dk = a_ptr_dk if pro_side == "B" else b_ptr_dk
                    other_ty_dk = ta_dk if pro_side == "B" else tb_dk
                    kernel_defs.append(
                        _emit_dynk_prologue_kernel(
                            pro_kname,
                            pro_s,
                            is_b2=False,
                            pro_side=pro_side,
                            m_val=m_g_val,
                            n0_val=n_g_val,
                            n1_val=0,
                            bm=bm_tk,
                            bn=bn_tk,
                            other_ty=other_ty_dk,
                            use_wmma=use_wmma_dk,
                        )
                    )
                    pro_sl_args = "".join(
                        f", ctx->dyn_offsets[{sl}]" for sl in pro_s["ext_slots"]
                    )
                    pro_sym_args = "".join(
                        f", ctx->sym_extents[{k}]" for k in range(len(sym_order))
                    )
                    el_tk = m_g_val * n_g_val
                    sk_mult_tk, kc_tk = _dynk_splitk_params(
                        el_tk, gxy_v=gxy_tk, wmma_v=use_wmma_dk
                    )
                    gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_tk} * ctx->sm_count) / {gxy_tk});
      const int64_t k_cta = {kc_tk};
      int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
{zero_before_split}      dim3 grid_dk({gx_tk}u, {gy_tk}u, static_cast<unsigned int>(split_k));
      {pro_kname}<<<grid_dk, 256, 0, stream>>>(
          K_g64, {alpha_val:.9e}f, {other_ptr_dk}, {c_ptr}, split_k, {wd_expr},
          ctx->static_arena, ctx->dynamic_arena{pro_sl_args}{pro_sym_args});
    }} else {{
{zero_on_empty}    }}
  }}"""
                elif use_narrow_dk:
                    ctx.uses_dynk_gemm_tn_narrow = True
                    swap_nr = (m_g_val < n_g_val) and (
                        n_g_val > 16 or (n_g_val > 8 and m_g_val <= 8)
                    )
                    nr_m, nr_n = (n_g_val, m_g_val) if swap_nr else (m_g_val, n_g_val)
                    nr_a, nr_b = (
                        (b_ptr_dk, a_ptr_dk) if swap_nr else (a_ptr_dk, b_ptr_dk)
                    )
                    nr_ta, nr_tb = (tb_dk, ta_dk) if swap_nr else (ta_dk, tb_dk)
                    nr_tr = 1 if swap_nr else 0
                    max_m_nr = (
                        4
                        if nr_m <= 4
                        else (
                            8
                            if nr_m <= 8
                            else (16 if nr_m <= 16 else (32 if nr_m <= 32 else 64))
                        )
                    )
                    max_n_nr = 4 if nr_n <= 4 else (8 if nr_n <= 8 else 16)
                    sk_mult_nr = 1 if (m_g_val * n_g_val <= 1024) else 2
                    k_cta_nr = 256 if (m_g_val * n_g_val <= 64) else 128
                    gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_nr} * ctx->sm_count));
      int split_k = static_cast<int>((K_g64 + {k_cta_nr - 1}LL) / {k_cta_nr}LL);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
{zero_before_split}      {prefix}dynk_gemm_tn_narrow<{nr_ta}, {nr_tb}, {max_m_nr}, {max_n_nr}><<<static_cast<unsigned int>(split_k), 256, 0, stream>>>(
          {nr_m}, {nr_n}, K_g64, {alpha_val:.9e}f, {nr_a}, {nr_b}, {c_ptr},
          {n_g_val}, split_k, {wd_expr}, {nr_tr});
    }} else {{
{zero_on_empty}    }}
  }}"""
                elif use_wmma_dk:
                    ctx.uses_dynk_gemm_tn_wmma = True
                    bm_tk = 16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                    bn_tk = 16 if n_g_val <= 16 else (32 if n_g_val <= 32 else 64)
                    gx_tk = (n_g_val + bn_tk - 1) // bn_tk
                    gy_tk = (m_g_val + bm_tk - 1) // bm_tk
                    gxy_tk = max(1, gx_tk * gy_tk)
                    el_tk = m_g_val * n_g_val
                    sk_mult_tk, kc_tk = _dynk_splitk_params(
                        el_tk, gxy_v=gxy_tk, wmma_v=True
                    )
                    gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_tk} * ctx->sm_count) / {gxy_tk});
      const int64_t k_cta = {kc_tk};
      int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
{zero_before_split}      dim3 grid_dk({gx_tk}u, {gy_tk}u, static_cast<unsigned int>(split_k));
      {prefix}dynk_gemm_tn_wmma<{lowp_ty}, {ta_dk}, {tb_dk}, {bm_tk}, {bn_tk}><<<grid_dk, 256, 0, stream>>>(
          {m_g_val}, {n_g_val}, K_g64, {alpha_val:.9e}f, {a_ptr_dk}, {b_ptr_dk}, {c_ptr},
          {n_g_val}, split_k, {wd_expr});
    }} else {{
{zero_on_empty}    }}
  }}"""
                else:
                    bm_tk = 16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                    gx_tk = (n_g_val + 63) // 64
                    gy_tk = (m_g_val + bm_tk - 1) // bm_tk
                    gxy_tk = max(1, gx_tk * gy_tk)
                    ctx.uses_dynk_gemm_tn_64 = True
                    el_tk = m_g_val * n_g_val
                    sk_mult_tk, kc_tk = _dynk_splitk_params(
                        el_tk, gxy_v=gxy_tk, wmma_v=False
                    )
                    gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_tk} * ctx->sm_count) / {gxy_tk});
      const int64_t k_cta = {kc_tk};
      int split_k = static_cast<int>((K_g64 + k_cta - 1LL) / k_cta);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
{zero_before_split}      dim3 grid_dk({gx_tk}u, {gy_tk}u, static_cast<unsigned int>(split_k));
      {prefix}dynk_gemm_tn_64x64<{ta_dk}, {tb_dk}, {bm_tk}><<<grid_dk, 256, 0, stream>>>(
          {m_g_val}, {n_g_val}, K_g64, {alpha_val:.9e}f, {a_ptr_dk}, {b_ptr_dk}, {c_ptr},
          {n_g_val}, split_k, {wd_expr});
    }} else {{
{zero_on_empty}    }}
  }}"""
            elif use_lowp_step and a_step in dyn_slot_id and b_step in dyn_slot_id:
                dk_setup_1b: list[str] = []
                if a_is_lowp_dk:
                    dk_setup_1b.append(f"      const {lowp_ty}* a16 = {a_ptr_dk};")
                else:
                    dk_setup_1b.append(
                        f"      const int64_t total_a = static_cast<int64_t>(K_g) * {m_g_val}LL;"
                    )
                    dk_setup_1b.append(
                        f"      {lowp_ty}* a16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                    )
                    dk_setup_1b.append(
                        f"      {lowp_cast_kname}<<<static_cast<int>((total_a + 1023LL) / 1024LL), 256, 0, stream>>>({a_ptr}, a16, total_a);"
                    )
                if b_is_lowp_dk:
                    dk_setup_1b.append(f"      const {lowp_ty}* b16 = {b_ptr_dk};")
                else:
                    dk_setup_1b.append(
                        f"      const int64_t total_b = static_cast<int64_t>(K_g) * {n_g_val}LL;"
                    )
                    if a_is_lowp_dk:
                        dk_setup_1b.append(
                            f"      {lowp_ty}* b16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                        )
                    else:
                        dk_setup_1b.append(
                            "      const int64_t a16_al = (total_a + 127LL) & ~127LL;"
                        )
                        dk_setup_1b.append(f"      {lowp_ty}* b16 = a16 + a16_al;")
                    dk_setup_1b.append(
                        f"      {lowp_cast_kname}<<<static_cast<int>((total_b + 1023LL) / 1024LL), 256, 0, stream>>>({b_ptr}, b16, total_b);"
                    )
                if not (a_is_lowp_dk and b_is_lowp_dk):
                    gemm_writes_scratch = True
                    gemm_scratch_cache_action = ("clear", None)
                dk_setup_1b_str = "\n".join(dk_setup_1b) + "\n"
                empty_zero_1b = (
                    ""
                    if is_beta1_gemm
                    else f"    }} else {{\n      cudaMemsetAsync({c_ptr}, 0, {m_g_val * n_g_val}ULL * sizeof(float), stream);\n"
                )
                gemm_stmt = f"""  {{
    const int K_g = static_cast<int>({k_host_expr});
    if (K_g > 0) {{
      const float alpha = {alpha_val:.9e}f, beta = {beta_val};
{dk_setup_1b_str}      cublasGemmEx(ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, {m_g_val}, K_g,
                   &alpha, b16, {lowp_cuda_ty}, {ldb_dynk}, a16, {lowp_cuda_ty}, {lda_dynk},
                   &beta, {c_ptr}, CUDA_R_32F, {ldc_cm},
                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
{empty_zero_1b}    }}
  }}"""
            else:
                empty_zero_1b_g = (
                    ""
                    if is_beta1_gemm
                    else f"    }} else {{\n      cudaMemsetAsync({c_ptr}, 0, {m_g_val * n_g_val}ULL * sizeof({g_cty}), stream);\n"
                )
                gemm_stmt = f"""  {{
    const int K_g = static_cast<int>({k_host_expr});
    if (K_g > 0) {{
      const {g_cty} alpha = {g_alpha_lit}, beta = {beta_val};
      cublasGemmEx(ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, {m_g_val}, K_g,
                   &alpha, {b_ptr}, {g_cuda_ty}, {ldb_dynk}, {a_ptr}, {g_cuda_ty}, {lda_dynk},
                   &beta, {c_ptr}, {g_cuda_ty}, {ldc_cm},
                   {compute_t}, CUBLAS_GEMM_DEFAULT);
{empty_zero_1b_g}    }}
  }}"""
    elif b_dim.is_static and b_dim.factor > 1 and not k_dim.is_static:
        # Case 2b: Static batch B > 1, dynamic-K strided batched GEMM.
        assert k_dim.sym is not None
        b_cnt = int(b_dim.factor)
        m_g_val = int(m_dim.factor)
        k_host_expr = (
            f"ctx->sym_extents[{sym_ids[k_dim.sym]}]"
            if k_dim.factor == 1
            else f"({k_dim.factor}LL * ctx->sym_extents[{sym_ids[k_dim.sym]}])"
        )
        lda_dynk = (
            f"{b_cnt * m_g_val}"
            if a_is_interleaved
            else (f"{m_g_val}" if trans_a else "K_g")
        )
        ldb_dynk = (
            f"{b_cnt * n_g_val}"
            if b_is_interleaved
            else ("K_g" if trans_b else f"{n_g_val}")
        )
        stride_a_2b = (
            f"{m_g_val}LL"
            if a_is_interleaved
            else f"static_cast<long long>(K_g) * {m_g_val}LL"
        )
        stride_b_2b = (
            f"{n_g_val}LL"
            if b_is_interleaved
            else f"static_cast<long long>(K_g) * {n_g_val}LL"
        )
        use_splitk_batched_tn = (
            not step_is_f64
            and not a_is_interleaved
            and not b_is_interleaved
            and trans_a
            and not trans_b
            and i not in fp16_dyn_steps
            and _dynk_tn_size_ok(m_g_val, n_g_val)
            and b_cnt * ((m_g_val + 63) // 64) * ((n_g_val + 63) // 64) <= 64
        )
        a_is_lowp_dkb = (not step_is_f64) and (a_step in fp16_dyn_steps)
        b_is_lowp_dkb = (not step_is_f64) and (b_step in fp16_dyn_steps)
        ta_dkb = lowp_ty if a_is_lowp_dkb else "float"
        tb_dkb = lowp_ty if b_is_lowp_dkb else "float"
        a_ptr_dkb = (
            f"reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}])"
            if a_is_lowp_dkb
            else a_ptr
        )
        b_ptr_dkb = (
            f"reinterpret_cast<const {lowp_ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[b_step]}])"
            if b_is_lowp_dkb
            else b_ptr
        )
        if use_splitk_batched_tn:
            # Low-batch strided dynamic-K GEMM: cuBLAS launches only B CTAs
            # (e.g. 4 or 9 CTAs on 170 SMs); split-K saturates the whole GPU
            # and reads BF16/FP16 activations directly while accumulating FP32.
            gemm_uses_cublas = False
            beta_is_one = is_beta1_gemm
            tot_c_b = b_cnt * m_g_val * n_g_val
            zero_on_empty = (
                ""
                if beta_is_one
                else f"      cudaMemsetAsync({c_ptr}, 0, {tot_c_b}ULL * sizeof(float), stream);\n"
            )
            zero_before_split = (
                ""
                if beta_is_one
                else f"      if (split_k > 1) cudaMemsetAsync({c_ptr}, 0, {tot_c_b}ULL * sizeof(float), stream);\n"
            )
            wd_expr = "0" if beta_is_one else "(split_k == 1 ? 1 : 0)"
            use_wmma_dkb = use_lowp_gemm and (
                (m_g_val >= 16 and n_g_val >= 16)
                or (a_is_lowp_dkb and b_is_lowp_dkb and m_g_val >= 8 and n_g_val >= 16)
                or (a_is_lowp_dkb and b_is_lowp_dkb and n_g_val >= 8 and m_g_val >= 16)
            )
            use_narrow_dk = (not use_wmma_dkb) and (
                (m_g_val <= 32 and n_g_val <= 16)
                or (n_g_val <= 32 and m_g_val <= 16)
                or (m_g_val <= 64 and (m_g_val % 4 == 0) and n_g_val <= 8)
                or (n_g_val <= 64 and (n_g_val % 4 == 0) and m_g_val <= 8)
            )
            if use_narrow_dk:
                ctx.uses_dynk_gemm_tn_narrow = True
                swap_nr = (m_g_val < n_g_val) and (
                    n_g_val > 16 or (n_g_val > 8 and m_g_val <= 8)
                )
                nr_m, nr_n = (n_g_val, m_g_val) if swap_nr else (m_g_val, n_g_val)
                nr_a, nr_b = (
                    (b_ptr_dkb, a_ptr_dkb) if swap_nr else (a_ptr_dkb, b_ptr_dkb)
                )
                nr_ta, nr_tb = (tb_dkb, ta_dkb) if swap_nr else (ta_dkb, tb_dkb)
                nr_tr = 1 if swap_nr else 0
                max_m_nrb = 32 if nr_m <= 32 else 64
                max_n_nrb = 4 if nr_n <= 4 else (8 if nr_n <= 8 else 16)
                gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, (2 * ctx->sm_count) / {b_cnt});
      int split_k = static_cast<int>((K_g64 + 255LL) / 256LL);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
{zero_before_split}      {prefix}dynk_gemm_tn_narrow<{nr_ta}, {nr_tb}, {max_m_nrb}, {max_n_nrb}><<<static_cast<unsigned int>({b_cnt} * split_k), 256, 0, stream>>>(
          {nr_m}, {nr_n}, K_g64, {alpha_val:.9e}f, {nr_a}, {nr_b}, {c_ptr},
          {n_g_val}, split_k, {wd_expr}, {nr_tr});
    }} else {{
{zero_on_empty}    }}
  }}"""
            elif use_wmma_dkb:
                ctx.uses_dynk_gemm_tn_wmma = True
                bm_tkb = 16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                bn_tkb = 16 if n_g_val <= 16 else (32 if n_g_val <= 32 else 64)
                gx_tk = (n_g_val + bn_tkb - 1) // bn_tkb
                gy_tk = (m_g_val + bm_tkb - 1) // bm_tkb
                gxy_tk = max(1, gx_tk * gy_tk * b_cnt)
                sk_mult_b = _dynk_target_ctas_per_sm if gxy_tk >= 4 else 2
                gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, ({sk_mult_b} * ctx->sm_count) / {gxy_tk});
      int split_k = static_cast<int>((K_g64 + 127LL) / 128LL);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
{zero_before_split}      dim3 grid_dk({gx_tk}u, {gy_tk}u, static_cast<unsigned int>({b_cnt} * split_k));
      {prefix}dynk_gemm_tn_wmma<{lowp_ty}, {ta_dkb}, {tb_dkb}, {bm_tkb}, {bn_tkb}><<<grid_dk, 256, 0, stream>>>(
          {m_g_val}, {n_g_val}, K_g64, {alpha_val:.9e}f, {a_ptr_dkb}, {b_ptr_dkb}, {c_ptr},
          {n_g_val}, split_k, {wd_expr});
    }} else {{
{zero_on_empty}    }}
  }}"""
            else:
                bm_tkb = 16 if m_g_val <= 16 else (32 if m_g_val <= 32 else 64)
                gx_tk = (n_g_val + 63) // 64
                gy_tk = (m_g_val + bm_tkb - 1) // bm_tkb
                gxy_tk = max(1, gx_tk * gy_tk * b_cnt)
                ctx.uses_dynk_gemm_tn_64 = True
                gemm_stmt = f"""  {{
    const int64_t K_g64 = static_cast<int64_t>({k_host_expr});
    if (K_g64 > 0) {{
      const int max_sk = std::max(1, (2 * ctx->sm_count) / {gxy_tk});
      int split_k = static_cast<int>((K_g64 + 127LL) / 128LL);
      if (split_k < 1) split_k = 1;
      if (split_k > max_sk) split_k = max_sk;
{zero_before_split}      dim3 grid_dk({gx_tk}u, {gy_tk}u, static_cast<unsigned int>({b_cnt} * split_k));
      {prefix}dynk_gemm_tn_64x64<{ta_dkb}, {tb_dkb}, {bm_tkb}><<<grid_dk, 256, 0, stream>>>(
          {m_g_val}, {n_g_val}, K_g64, {alpha_val:.9e}f, {a_ptr_dkb}, {b_ptr_dkb}, {c_ptr},
          {n_g_val}, split_k, {wd_expr});
    }} else {{
{zero_on_empty}    }}
  }}"""
        elif use_lowp_step and a_step in dyn_slot_id and b_step in dyn_slot_id:
            dk_setup_2b: list[str] = []
            if a_is_lowp_dkb:
                dk_setup_2b.append(f"      const {lowp_ty}* a16 = {a_ptr_dkb};")
            else:
                dk_setup_2b.append(
                    f"      const int64_t total_a = {b_cnt}LL * static_cast<int64_t>(K_g) * {m_g_val}LL;"
                )
                dk_setup_2b.append(
                    f"      {lowp_ty}* a16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                )
                dk_setup_2b.append(
                    f"      {lowp_cast_kname}<<<static_cast<int>((total_a + 1023LL) / 1024LL), 256, 0, stream>>>({a_ptr}, a16, total_a);"
                )
            if b_is_lowp_dkb:
                dk_setup_2b.append(f"      const {lowp_ty}* b16 = {b_ptr_dkb};")
            else:
                dk_setup_2b.append(
                    f"      const int64_t total_b = {b_cnt}LL * static_cast<int64_t>(K_g) * {n_g_val}LL;"
                )
                if a_is_lowp_dkb:
                    dk_setup_2b.append(
                        f"      {lowp_ty}* b16 = reinterpret_cast<{lowp_ty}*>(ctx->dynamic_arena + ctx->fp16_scratch_offset);"
                    )
                else:
                    dk_setup_2b.append(
                        "      const int64_t a16_al = (total_a + 127LL) & ~127LL;"
                    )
                    dk_setup_2b.append(f"      {lowp_ty}* b16 = a16 + a16_al;")
                dk_setup_2b.append(
                    f"      {lowp_cast_kname}<<<static_cast<int>((total_b + 1023LL) / 1024LL), 256, 0, stream>>>({b_ptr}, b16, total_b);"
                )
            if not (a_is_lowp_dkb and b_is_lowp_dkb):
                gemm_writes_scratch = True
                gemm_scratch_cache_action = ("clear", None)
            dk_setup_2b_str = "\n".join(dk_setup_2b) + "\n"
            empty_zero_2b = (
                ""
                if is_beta1_gemm
                else f"    }} else {{\n      cudaMemsetAsync({c_ptr}, 0, {b_cnt * m_g_val * n_g_val}ULL * sizeof(float), stream);\n"
            )
            gemm_stmt = f"""  {{
    const int K_g = static_cast<int>({k_host_expr});
    if (K_g > 0) {{
      const float alpha = {alpha_val:.9e}f, beta = {beta_val};
{dk_setup_2b_str}      cublasGemmStridedBatchedEx(
          ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, {m_g_val}, K_g,
          &alpha,
          b16, {lowp_cuda_ty}, {ldb_dynk}, {stride_b_2b},
          a16, {lowp_cuda_ty}, {lda_dynk}, {stride_a_2b},
          &beta,
          {c_ptr}, CUDA_R_32F, {ldc_cm}, {m_g_val * n_g_val}LL,
          {b_cnt}, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
{empty_zero_2b}    }}
  }}"""
        else:
            empty_zero_2b_g = (
                ""
                if is_beta1_gemm
                else f"    }} else {{\n      cudaMemsetAsync({c_ptr}, 0, {b_cnt * m_g_val * n_g_val}ULL * sizeof({g_cty}), stream);\n"
            )
            gemm_stmt = f"""  {{
    const int K_g = static_cast<int>({k_host_expr});
    if (K_g > 0) {{
      const {g_cty} alpha = {g_alpha_lit}, beta = {beta_val};
      cublasGemmStridedBatchedEx(
          ctx->cublas, {op_b_cm}, {op_a_cm}, {n_g_val}, {m_g_val}, K_g,
          &alpha,
          {b_ptr}, {g_cuda_ty}, {ldb_dynk}, {stride_b_2b},
          {a_ptr}, {g_cuda_ty}, {lda_dynk}, {stride_a_2b},
          &beta,
          {c_ptr}, {g_cuda_ty}, {ldc_cm}, {m_g_val * n_g_val}LL,
          {b_cnt}, {compute_t}, CUBLAS_GEMM_DEFAULT);
{empty_zero_2b_g}    }}
  }}"""
    return GemmBranchResult(
        gemm_stmt=gemm_stmt,
        gemm_uses_cublas=gemm_uses_cublas,
        gemm_writes_scratch=gemm_writes_scratch,
        gemm_scratch_cache_action=gemm_scratch_cache_action,
        gemm_w_sl=gemm_w_sl,
        gemm_r_sl=gemm_r_sl,
    )
