"""Compensated 3xFP16/TF32 Tensor Core FP32 fused MLP emitter and implementation selector."""

from __future__ import annotations

from dataclasses import dataclass

from .mlp_match import FusedFp32MlpMatch
from .mlp_simt_fp32 import can_emit_fused_fp32_mlp
from .mlp_tc_lowp import can_emit_fused_fp8_mlp, can_emit_fused_fp16_mlp


def required_smem_fused_fp32_tc_mlp(match: FusedFp32MlpMatch) -> int:
    """Return the minimum per-block SMEM bytes required by the 3xFP16 compensated TC MLP."""
    H_PAD = ((match.hidden_width + 63) // 64) * 64
    D_IN_SWZ = ((match.d_in + 63) // 64) * 64
    ACT_STRIDE = max(H_PAD, D_IN_SWZ)
    return (32 * ACT_STRIDE * 4) + (4 * 16 * H_PAD * 2) + (32 * 2 * 4)


def can_emit_fused_fp32_tc_mlp(
    match: FusedFp32MlpMatch,
    *,
    max_smem_per_block: int = 101376,
) -> bool:
    """Return True if ``match`` can lower to the compensated 3xFP16 Tensor Core MMA MLP.

    Uses power-of-2 dynamic scaling with 2-slice FP16 splitting
    (``x * s = x_hi + 2^-11 * x_lo``) and 3 ``mma.sync.aligned.m16n8k16.f32.f16``
    products per GEMM tile (accumulated in FP32; omits the ``lo_A * lo_B / 2048^2``
    cross-term, achieving ~22-bit mantissa / ~2 FP32 ULP accuracy) while
    supporting non-multiple-of-64 hidden widths (e.g. ``H = 240``), wide inputs
    ``D_IN <= 512`` (including ``D_IN > H``), and ``2 <= L <= 6`` layers on ``sm_80+``.
    """
    if not match.layers or match.layers[0].has_residual:
        return False
    H = match.hidden_width
    D_IN = match.d_in
    H_PAD = ((H + 63) // 64) * 64
    L = len(match.layers)
    if not (1 <= H <= 256 and 1 <= D_IN <= 512 and 64 <= H_PAD <= 256 and 2 <= L <= 6):
        return False
    # 4-buffer double-staged (sm_whi0, sm_wlo0, sm_whi1, sm_wlo1) for BK=16 plus
    # (sm_act_hi, sm_act_lo) and per-row metadata tail (sm_inv_sa, sm_rmax_u).
    # Must match _smem_bytes(32, sm_ds0=False) in emit_fused_fp32_tc_mlp_kernels.
    return required_smem_fused_fp32_tc_mlp(match) <= max_smem_per_block


@dataclass(frozen=True)
class FusedMlpSelectionDecision:
    """Pure policy/legality/cost decision for selecting a fused CUDA MLP kernel."""

    selected: str | None
    operand_precision: str
    accum_precision: str
    required_smem_bytes: int
    declined_candidates: tuple[tuple[str, str], ...]
    rationale: str


def select_fused_mlp_implementation(
    match: FusedFp32MlpMatch,
    *,
    gemm_precision: str,
    target_sm_major: int,
    target_sm_minor: int = 0,
    max_smem_per_block: int = 101376,
    fp32_tc_policy: str = "auto",
) -> FusedMlpSelectionDecision:
    """Pure decision function selecting a fused CUDA MLP implementation (Issues #33, #36).

    Separates precision policy, architecture capability, and shared-memory resource
    admission from kernel code emission.

    Policy mapping:
    - ``gemm_precision == "fp32_native"``: strictly requires native IEEE-754 FP32
      SIMT operands; never selects the 3xFP16 compensated Tensor Core path regardless
      of ``fp32_tc_policy`` / ``GQC_FP32_TC_MLP``.
    - ``gemm_precision == "fp32"``: respects ``fp32_tc_policy`` (``"auto"``, ``"1"``/
      ``"true"``, or ``"0"``/``"false"``). ``"auto"`` prefers 3xFP16 compensated TC
      on ``sm_89+`` / ``sm_90+`` and native FP32 SIMT on ``sm_80``/``sm_86``; ``"0"``
      disables 3xFP16 compensated TC completely.
    - ``gemm_precision == "fp8"`` / ``"fp16"`` / ``"fp16_fast"`` / ``"bf16"``: selects
      the matching Tensor Core fused MLP when supported by the target SM and SMEM limit.
    """
    policy = fp32_tc_policy.strip().lower()
    declined: list[tuple[str, str]] = []
    sm = (int(target_sm_major), int(target_sm_minor))
    H = match.hidden_width
    D_IN = match.d_in

    if gemm_precision == "fp8":
        if sm < (8, 9):
            declined.append(("fp8_tc", f"target sm_{sm[0]}{sm[1]} < sm_89"))
        elif not can_emit_fused_fp8_mlp(match, max_smem_per_block=max_smem_per_block):
            declined.append(
                (
                    "fp8_tc",
                    f"inadmissible shape/SMEM (H={H}, D_IN={D_IN}, smem_limit={max_smem_per_block})",
                )
            )
        else:
            return FusedMlpSelectionDecision(
                selected="fp8_tc",
                operand_precision="fp8",
                accum_precision="fp32",
                required_smem_bytes=0,
                declined_candidates=tuple(declined),
                rationale=f"Selected FP8 Tensor Core fused MLP on sm_{sm[0]}{sm[1]}.",
            )
        # Fall back to BF16 TC when FP8 cannot emit (matches existing emit policy).
        if sm[0] >= 8 and can_emit_fused_fp16_mlp(
            match, max_smem_per_block=max_smem_per_block
        ):
            return FusedMlpSelectionDecision(
                selected="bf16_tc",
                operand_precision="bf16",
                accum_precision="fp32",
                required_smem_bytes=0,
                declined_candidates=tuple(declined),
                rationale=f"Fell back to BF16 Tensor Core fused MLP on sm_{sm[0]}{sm[1]}.",
            )
        declined.append(
            ("bf16_tc", f"inadmissible shape/SMEM or sm_{sm[0]}{sm[1]} < sm_80")
        )
        return FusedMlpSelectionDecision(
            selected=None,
            operand_precision="none",
            accum_precision="none",
            required_smem_bytes=0,
            declined_candidates=tuple(declined),
            rationale="No admissible FP8/BF16 fused MLP implementation.",
        )

    if gemm_precision == "fp32_native":
        declined.append(
            ("fp32_3xfp16_compensated_tc", "disallowed by gemm_precision='fp32_native'")
        )
        if can_emit_fused_fp32_mlp(match, max_smem_per_block=max_smem_per_block):
            return FusedMlpSelectionDecision(
                selected="fp32_simt",
                operand_precision="fp32_native",
                accum_precision="fp32",
                required_smem_bytes=0,
                declined_candidates=tuple(declined),
                rationale="Selected strict native IEEE FP32 SIMT fused MLP (gemm_precision='fp32_native').",
            )
        declined.append(
            (
                "fp32_simt",
                f"inadmissible shape/SMEM (H={H}, D_IN={D_IN}, smem_limit={max_smem_per_block})",
            )
        )
        return FusedMlpSelectionDecision(
            selected=None,
            operand_precision="none",
            accum_precision="none",
            required_smem_bytes=0,
            declined_candidates=tuple(declined),
            rationale="Strict native FP32 SIMT fused MLP not admissible; falling back to cuBLAS FP32 GEMMs.",
        )

    if gemm_precision == "fp32":
        prefer_fp32_tc = policy in ("1", "true", "yes", "on") or (
            policy == "auto" and (sm[0] >= 9 or sm == (8, 9))
        )
        allow_fp32_tc = policy not in ("0", "false", "no", "off")
        req_tc_smem = required_smem_fused_fp32_tc_mlp(match)

        def _try_tc() -> FusedMlpSelectionDecision | None:
            if not allow_fp32_tc:
                declined.append(
                    ("fp32_3xfp16_compensated_tc", f"disabled by policy={policy!r}")
                )
                return None
            if sm[0] < 8:
                declined.append(
                    ("fp32_3xfp16_compensated_tc", f"target sm_{sm[0]}{sm[1]} < sm_80")
                )
                return None
            if not can_emit_fused_fp32_tc_mlp(
                match, max_smem_per_block=max_smem_per_block
            ):
                declined.append(
                    (
                        "fp32_3xfp16_compensated_tc",
                        f"inadmissible shape/SMEM (H={H}, D_IN={D_IN}, req_smem={req_tc_smem} > {max_smem_per_block})",
                    )
                )
                return None
            return FusedMlpSelectionDecision(
                selected="fp32_3xfp16_compensated_tc",
                operand_precision="fp32_3xfp16_compensated",
                accum_precision="fp32",
                required_smem_bytes=req_tc_smem,
                declined_candidates=tuple(declined),
                rationale=(
                    f"Selected compensated 3xFP16 Tensor Core fused MLP on sm_{sm[0]}{sm[1]} "
                    f"(policy={policy!r}, req_smem={req_tc_smem}B)."
                ),
            )

        def _try_simt() -> FusedMlpSelectionDecision | None:
            if can_emit_fused_fp32_mlp(match, max_smem_per_block=max_smem_per_block):
                return FusedMlpSelectionDecision(
                    selected="fp32_simt",
                    operand_precision="fp32_native",
                    accum_precision="fp32",
                    required_smem_bytes=0,
                    declined_candidates=tuple(declined),
                    rationale=f"Selected native FP32 SIMT fused MLP on sm_{sm[0]}{sm[1]} (policy={policy!r}).",
                )
            declined.append(
                (
                    "fp32_simt",
                    f"inadmissible shape/SMEM (H={H}, D_IN={D_IN}, smem_limit={max_smem_per_block})",
                )
            )
            return None

        if prefer_fp32_tc:
            res = _try_tc() or _try_simt()
        else:
            res = _try_simt() or _try_tc()
        if res is not None:
            return res
        return FusedMlpSelectionDecision(
            selected=None,
            operand_precision="none",
            accum_precision="none",
            required_smem_bytes=0,
            declined_candidates=tuple(declined),
            rationale="No admissible FP32 fused MLP implementation; using cuBLAS GEMMs.",
        )

    if gemm_precision in ("fp16", "fp16_fast", "bf16"):
        cand_name = "bf16_tc" if gemm_precision == "bf16" else "fp16_tc"
        acc_prec = "fp16" if gemm_precision == "fp16_fast" else "fp32"
        if sm[0] < 8:
            declined.append((cand_name, f"target sm_{sm[0]}{sm[1]} < sm_80"))
        elif can_emit_fused_fp16_mlp(match, max_smem_per_block=max_smem_per_block):
            return FusedMlpSelectionDecision(
                selected=cand_name,
                operand_precision="bf16" if gemm_precision == "bf16" else "fp16",
                accum_precision=acc_prec,
                required_smem_bytes=0,
                declined_candidates=tuple(declined),
                rationale=f"Selected {cand_name} fused MLP (accum={acc_prec}) on sm_{sm[0]}{sm[1]}.",
            )
        else:
            declined.append(
                (cand_name, f"inadmissible shape/SMEM (H={H}, D_IN={D_IN})")
            )
        return FusedMlpSelectionDecision(
            selected=None,
            operand_precision="none",
            accum_precision="none",
            required_smem_bytes=0,
            declined_candidates=tuple(declined),
            rationale=f"No admissible {cand_name} fused MLP implementation.",
        )

    declined.append(
        ("fused_mlp", f"gemm_precision={gemm_precision!r} does not enable fused MLP")
    )
    return FusedMlpSelectionDecision(
        selected=None,
        operand_precision="none",
        accum_precision="none",
        required_smem_bytes=0,
        declined_candidates=tuple(declined),
        rationale=f"Fused MLP skipped for gemm_precision={gemm_precision!r}.",
    )


def emit_fused_fp32_tc_mlp_kernels(
    match: FusedFp32MlpMatch,
    *,
    prefix: str,
    static_offsets: dict[int, int],
    dyn_slot_id: dict[int, int],
    n_sym_id: int,
    max_smem_per_block: int = 101376,
) -> tuple[str, str, str, str, int, int, int]:
    """Emit load-time 2-slice FP16 weight packing + compensated 3xFP16 Tensor Core MLP.

    Computes each GEMM via power-of-2 per-row activation scaling and per-layer
    weight scaling into ``[128, 256)`` followed by 2-slice splitting
    ``v = hi + 2^-11 * lo`` (zero FP16 subnormal loss and zero overflow across the
    entire FP32 normal range ``[2^-119, 2^123]``) and three
    ``mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`` instructions
    (``A_hi*W_hi + 2^-11 * (A_lo*W_hi + A_hi*W_lo)``, omitting ``lo_A*lo_B/2048^2``).
    A 3-stage ``cp.async`` ring overlaps ``W_hi`` and ``W_lo`` tiles while reusing
    ``A_hi`` and ``W_hi`` register fragments across the paired MMAs.
    """
    H = match.hidden_width
    H_PAD = ((H + 63) // 64) * 64
    H_IS_PADDED = H < H_PAD
    D_IN = match.d_in
    L = len(match.layers)
    D_IN_PAD = ((D_IN + 15) // 16) * 16
    D_IN_SWZ = ((D_IN + 63) // 64) * 64
    ACT_STRIDE = max(H_PAD, D_IN_SWZ)
    N_CHUNKS_DX = (D_IN + H_PAD - 1) // H_PAD
    # Use 32 columns per warp (4 m16n8 tiles instead of 8) so acc_hi[4][4] + acc_lo[4][4]
    # + ds_reg[L-1][4][4] fits in <=128 registers/thread with zero local-memory spills at BM=32.
    WARPS_N = H_PAD // 32
    ea_ctype = "double" if match.atom_energy_dtype == "float64" else "float"

    # Plan mlp_wt_arena layout:
    #   [0]: float2 w_scales[L]  (x = s_w, y = inv_sw)
    #   For each layer l:
    #     w_hi[l]  ([K_pad, H_PAD] half), w_lo[l]  ([K_pad, H_PAD] half)
    #     wt_hi[l] ([n_chunks, H_PAD, H_PAD] half), wt_lo[l] ([n_chunks, H_PAD, H_PAD] half)
    w_scale_off = 0
    wt_cursor = (L * 8 + 255) & ~255
    w_hi_offsets: list[int] = []
    w_lo_offsets: list[int] = []
    wt_hi_offsets: list[int] = []
    wt_lo_offsets: list[int] = []
    wt_tile_bytes = H_PAD * H_PAD * 2
    for l_idx, _ly in enumerate(match.layers):
        k_pad = D_IN_PAD if l_idx == 0 else H_PAD
        w_bytes = k_pad * H_PAD * 2
        n_chunks = N_CHUNKS_DX if l_idx == 0 else 1
        wt_cursor = (wt_cursor + 255) & ~255
        w_hi_offsets.append(wt_cursor)
        wt_cursor += w_bytes
        wt_cursor = (wt_cursor + 255) & ~255
        w_lo_offsets.append(wt_cursor)
        wt_cursor += w_bytes
        wt_cursor = (wt_cursor + 255) & ~255
        wt_hi_offsets.append(wt_cursor)
        wt_cursor += n_chunks * wt_tile_bytes
        wt_cursor = (wt_cursor + 255) & ~255
        wt_lo_offsets.append(wt_cursor)
        wt_cursor += n_chunks * wt_tile_bytes
    wt_arena_bytes = (wt_cursor + 255) & ~255

    # Hybrid small-N split-K fast path (n_nodes <= 512): when H is 32-aligned and
    # D_IN_PAD <= H, launching 1-row/4-row split-K SIMT blocks fills all 170 SMs at
    # tiny atom counts (N = 96..384) where BM=16 Tensor Core tiles only launch 6..24 blocks!
    use_tc_splitk_small = (
        (64 <= H <= 256) and (H % 32 == 0) and (D_IN_PAD <= H) and (2 <= L <= 4)
    )
    sk_wt_offsets: list[int] = []
    if use_tc_splitk_small:
        for l_idx, _ly in enumerate(match.layers):
            cols_pad = D_IN_PAD if l_idx == 0 else H
            wt_cursor = (wt_cursor + 255) & ~255
            sk_wt_offsets.append(wt_cursor)
            wt_cursor += H * cols_pad * 4
        wt_arena_bytes = (wt_cursor + 255) & ~255

    find_scale_kname = f"{prefix}mlp_fp32tc_find_w_scale"
    pack_w_kname = f"{prefix}mlp_fp32tc_pack_w"
    pack_wt_kname = f"{prefix}mlp_fp32tc_pack_wt"
    sk_tr_kname = f"{prefix}mlp_fp32tc_transpose_wt"
    sk_kname = f"{prefix}fused_mlp_fp32tc_splitk"
    load_stmts: list[str] = []
    for l_idx, ly in enumerate(match.layers):
        k_in = ly.in_width
        k_pad = D_IN_PAD if l_idx == 0 else H_PAD
        tot_w = k_pad * H_PAD
        tot_wt = H_PAD * H_PAD
        src_w_expr = f"reinterpret_cast<const float*>(ctx->static_arena + {static_offsets[ly.weight_step]}ULL)"
        scale_ptr_expr = f"reinterpret_cast<float2*>(ctx->mlp_wt_arena + {w_scale_off + l_idx * 8}ULL)"
        load_stmts.append(
            f"  {find_scale_kname}<<<1, 256>>>({src_w_expr}, {k_in * H}, {scale_ptr_expr});"
        )
        load_stmts.append(
            f"  {pack_w_kname}<<<static_cast<int>(({tot_w} + 255) / 256), 256>>>("
            f"{src_w_expr}, {scale_ptr_expr}, "
            f"reinterpret_cast<__half*>(ctx->mlp_wt_arena + {w_hi_offsets[l_idx]}ULL), "
            f"reinterpret_cast<__half*>(ctx->mlp_wt_arena + {w_lo_offsets[l_idx]}ULL), "
            f"{k_in}, {k_pad}, {H}, {H_PAD});"
        )
        n_chunks = N_CHUNKS_DX if l_idx == 0 else 1
        for nc in range(n_chunks):
            tile_hi_off = wt_hi_offsets[l_idx] + nc * wt_tile_bytes
            tile_lo_off = wt_lo_offsets[l_idx] + nc * wt_tile_bytes
            load_stmts.append(
                f"  {pack_wt_kname}<<<static_cast<int>(({tot_wt} + 255) / 256), 256>>>("
                f"{src_w_expr}, {scale_ptr_expr}, "
                f"reinterpret_cast<__half*>(ctx->mlp_wt_arena + {tile_hi_off}ULL), "
                f"reinterpret_cast<__half*>(ctx->mlp_wt_arena + {tile_lo_off}ULL), "
                f"{k_in}, {H}, {H_PAD}, {nc * H_PAD});"
            )
        if use_tc_splitk_small:
            cols_pad = D_IN_PAD if l_idx == 0 else H
            tot_sk = H * cols_pad
            load_stmts.append(
                f"  {sk_tr_kname}<<<static_cast<int>(({tot_sk} + 255) / 256), 256>>>("
                f"{src_w_expr}, reinterpret_cast<float*>(ctx->mlp_wt_arena + {sk_wt_offsets[l_idx]}ULL), "
                f"{k_in}, {H}, {cols_pad});"
            )

    b_out_expr = (
        f"__ldg(reinterpret_cast<const float*>(static_arena + {static_offsets[match.b_out_step]}ULL))"
        if match.b_out_step is not None
        else "0.0f"
    )
    e_bias_param = (
        f", const {ea_ctype}* __restrict__ e_bias"
        if match.e_bias_step is not None
        else ""
    )
    e_bias_ptr = (
        f", reinterpret_cast<const {ea_ctype}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[match.e_bias_step]}])"
        if match.e_bias_step is not None
        else ""
    )
    e_bias_add = (
        " + static_cast<double>(e_bias[node_i])"
        if match.e_bias_step is not None
        else ""
    )

    has_eatom = (
        match.atom_energy_step is not None and match.atom_energy_step in dyn_slot_id
    )
    eatom_param = f", {ea_ctype}* __restrict__ out_eatom" if has_eatom else ""
    eatom_ptr = (
        f", reinterpret_cast<{ea_ctype}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[match.atom_energy_step]}])"
        if has_eatom
        else ""
    )

    has_etot = (
        match.total_energy_step is not None
        and match.total_energy_step in static_offsets
    )
    etot_param = f", {ea_ctype}* __restrict__ out_etotal" if has_etot else ""
    etot_ptr = (
        f"reinterpret_cast<{ea_ctype}*>(ctx->static_arena + {static_offsets[match.total_energy_step]}ULL)"
        if has_etot
        else ""
    )

    ptx_helpers = f"""
__device__ __forceinline__ void {prefix}fp32tc_pow2_scale(float rmax, float& s, float& inv_s) {{
  // Pick exact power-of-2 scale s = 2^(134 - exp) so max(|v * s|) lies in [128, 256).
  // Clamp exp >= 8 so both s and inv_s remain normal IEEE-754 floats across the entire
  // finite normal range [FLT_MIN, FLT_MAX] (exp in 1..254), preventing FP16 Inf/NaN on
  // large inputs and underflow on tiny inputs while propagating 0/Inf/NaN unchanged.
  const uint32_t exp = (__float_as_uint(rmax) >> 23) & 0xffu;
  if (exp == 0u || exp == 255u) {{
    s = 1.0f;
    inv_s = 1.0f;
    return;
  }}
  const uint32_t e_clamped = (exp < 8u) ? 8u : exp;
  s = __uint_as_float((261u - e_clamped) << 23);
  inv_s = __uint_as_float((e_clamped - 7u) << 23);
}}
__device__ __forceinline__ void {prefix}fp32tc_cp_async_ca_16(void* smem_ptr, const void* glob_ptr) {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
  *reinterpret_cast<float4*>(smem_ptr) = __ldg(reinterpret_cast<const float4*>(glob_ptr));
#endif
}}
__device__ __forceinline__ void {prefix}fp32tc_cp_async_commit() {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\\n" ::);
#endif
}}
template <int N>
__device__ __forceinline__ void {prefix}fp32tc_cp_async_wait() {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\\n" :: "n"(N));
#endif
}}
__device__ __forceinline__ void {prefix}fp32tc_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%0, %1, %2, %3}}, [%4];\\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
#else
  r0 = r1 = r2 = r3 = 0u;
#endif
}}
__device__ __forceinline__ void {prefix}fp32tc_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%0, %1, %2, %3}}, [%4];\\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(addr));
#else
  r0 = r1 = r2 = r3 = 0u;
#endif
}}
__device__ __forceinline__ void {prefix}fp32tc_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}}

__global__ void __launch_bounds__(256) {find_scale_kname}(
    const float* __restrict__ src_w, int total, float2* __restrict__ dst_scale) {{
  __shared__ float sm_w[8];
  const int tid = threadIdx.x;
  float mx = 0.0f;
  for (int i = tid; i < total; i += 256) {{
    mx = fmaxf(mx, fabsf(src_w[i]));
  }}
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {{
    mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
  }}
  if ((tid & 31) == 0) sm_w[tid >> 5] = mx;
  __syncthreads();
  if (tid < 8) {{
    float v = sm_w[tid];
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {{
      v = fmaxf(v, __shfl_down_sync(0xffu, v, off));
    }}
    if (tid == 0) {{
      float s, inv_s;
      {prefix}fp32tc_pow2_scale(v, s, inv_s);
      dst_scale[0] = make_float2(s, inv_s);
    }}
  }}
}}

__global__ void __launch_bounds__(256) {pack_w_kname}(
    const float* __restrict__ src_w, const float2* __restrict__ scale_p,
    __half* __restrict__ dst_hi, __half* __restrict__ dst_lo,
    int k_in, int k_pad, int h_real, int h_pad) {{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = k_pad * h_pad;
  if (idx >= total) return;
  const int r = idx / h_pad;
  const int c = idx - r * h_pad;
  if (r < k_in && c < h_real) {{
    const float v = src_w[static_cast<size_t>(r) * h_real + c] * scale_p[0].x;
    const __half h = __float2half_rn(v);
    dst_hi[idx] = h;
    dst_lo[idx] = __float2half_rn((v - __half2float(h)) * 2048.0f);
  }} else {{
    dst_hi[idx] = __float2half_rn(0.0f);
    dst_lo[idx] = __float2half_rn(0.0f);
  }}
}}

__global__ void __launch_bounds__(256) {pack_wt_kname}(
    const float* __restrict__ src_w, const float2* __restrict__ scale_p,
    __half* __restrict__ dst_hi, __half* __restrict__ dst_lo,
    int k_in, int h_real, int h_pad, int col_off) {{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = h_pad * h_pad;
  if (idx >= total) return;
  const int r = idx / h_pad;
  const int c = idx - r * h_pad;
  const int gc = col_off + c;
  if (r < h_real && gc < k_in) {{
    const float v = src_w[static_cast<size_t>(gc) * h_real + r] * scale_p[0].x;
    const __half h = __float2half_rn(v);
    dst_hi[idx] = h;
    dst_lo[idx] = __float2half_rn((v - __half2float(h)) * 2048.0f);
  }} else {{
    dst_hi[idx] = __float2half_rn(0.0f);
    dst_lo[idx] = __float2half_rn(0.0f);
  }}
}}
"""

    def _load_vec2_stmt(
        ptr_name: str, off: int, out_var: str, indent: str = "      "
    ) -> tuple[str, str]:
        if not H_IS_PADDED:
            decl = f"    const float2* __restrict__ {ptr_name} = reinterpret_cast<const float2*>(static_arena + {off}ULL);\n"
            load = f"{indent}const float2 {out_var} = __ldg({ptr_name} + ((wn0 + nt * 8) >> 1) + t);\n"
        else:
            decl = f"    const float* __restrict__ {ptr_name} = reinterpret_cast<const float*>(static_arena + {off}ULL);\n"
            load = (
                f"{indent}const int {out_var}_c = wn0 + nt * 8 + t * 2;\n"
                f"{indent}const float2 {out_var} = make_float2("
                f"({out_var}_c < {H}) ? __ldg({ptr_name} + {out_var}_c) : 0.0f, "
                f"({out_var}_c + 1 < {H}) ? __ldg({ptr_name} + {out_var}_c + 1) : 0.0f);\n"
            )
        return decl, load

    # Helper snippet: quantize acc_hi[MT][4][4] into sm_act_hi/sm_act_lo using per-row
    # power-of-2 scaling computed from sm_rmax_u, then update sm_inv_sa and reset sm_rmax_u.
    def _quantize_act_block(include_sm_e_reduce: bool = False) -> str:
        e_red_code = ""
        if include_sm_e_reduce:
            e_red_code = (
                "    if (tid < ((BM + 31) & ~31)) {\n"
                "      double ea_d = 0.0;\n"
                "      if (tid < valid_m) {\n"
                "        const int64_t node_i = blk_m0 + tid;\n"
                f"        double sm_sum = static_cast<double>({b_out_expr});\n"
                "        #pragma unroll\n"
                f"        for (int w = 0; w < {WARPS_N}; ++w) sm_sum += sm_e[tid * {WARPS_N} + w];\n"
                f"        ea_d = sm_sum{e_bias_add};\n"
                + (
                    f"        out_eatom[node_i] = static_cast<{ea_ctype}>(ea_d);\n"
                    if has_eatom
                    else ""
                )
                + "      }\n"
                + (
                    "      #pragma unroll\n"
                    "      for (int off = 16; off > 0; off >>= 1) ea_d += __shfl_down_sync(0xffffffffu, ea_d, off);\n"
                    f"      if ((tid & 31) == 0) atomicAdd(out_etotal, static_cast<{ea_ctype}>(ea_d));\n"
                    if has_etot
                    else ""
                )
                + "    }\n"
            )
        return (
            "    __syncthreads();\n"
            + e_red_code
            + "    #pragma unroll\n"
            + "    for (int mt = 0; mt < MT; ++mt) {\n"
            + "      const int row0 = row0_base + mt * 16;\n"
            + "      const int row1 = row1_base + mt * 16;\n"
            + "      float sa0, inv_sa0, sa1, inv_sa1;\n"
            + f"      {prefix}fp32tc_pow2_scale(__uint_as_float(sm_rmax_u[row0]), sa0, inv_sa0);\n"
            + f"      {prefix}fp32tc_pow2_scale(__uint_as_float(sm_rmax_u[row1]), sa1, inv_sa1);\n"
            + "      if (warp_n == 0 && t == 0) {\n"
            + "        sm_inv_sa[row0] = inv_sa0;\n"
            + "        sm_inv_sa[row1] = inv_sa1;\n"
            + "      }\n"
            + "      #pragma unroll\n"
            + "      for (int nt = 0; nt < 4; ++nt) {\n"
            + "        const int col0 = wn0 + nt * 8 + t * 2;\n"
            + "        const float a0 = acc_hi[mt][nt][0] * sa0, a1 = acc_hi[mt][nt][1] * sa0;\n"
            + "        const float a2 = acc_hi[mt][nt][2] * sa1, a3 = acc_hi[mt][nt][3] * sa1;\n"
            + "        const __half2 h01 = __float22half2_rn(make_float2(a0, a1));\n"
            + "        const __half2 h23 = __float22half2_rn(make_float2(a2, a3));\n"
            + "        const float2 f01 = __half22float2(h01);\n"
            + "        const float2 f23 = __half22float2(h23);\n"
            + "        const __half2 l01 = __float22half2_rn(make_float2((a0 - f01.x) * 2048.0f, (a1 - f01.y) * 2048.0f));\n"
            + "        const __half2 l23 = __float22half2_rn(make_float2((a2 - f23.x) * 2048.0f, (a3 - f23.y) * 2048.0f));\n"
            + f"        const int idx0 = row0 * {ACT_STRIDE} + swz_h(row0, col0);\n"
            + f"        const int idx1 = row1 * {ACT_STRIDE} + swz_h(row1, col0);\n"
            + "        *reinterpret_cast<__half2*>(&sm_act_hi[idx0]) = h01;\n"
            + "        *reinterpret_cast<__half2*>(&sm_act_lo[idx0]) = l01;\n"
            + "        *reinterpret_cast<__half2*>(&sm_act_hi[idx1]) = h23;\n"
            + "        *reinterpret_cast<__half2*>(&sm_act_lo[idx1]) = l23;\n"
            + "      }\n"
            + "    }\n"
            + "    __syncthreads();\n"
            + "    if (tid < BM) sm_rmax_u[tid] = 0u;\n"
        )

    fwd_blocks: list[str] = []
    for l_idx, ly in enumerate(match.layers):
        k_pad = D_IN_PAD if l_idx == 0 else H_PAD
        b_off = static_offsets[ly.bias_step]
        w_hi_off = w_hi_offsets[l_idx]
        w_lo_off = w_lo_offsets[l_idx]
        is_last = l_idx == L - 1
        b_decl, b_load = _load_vec2_stmt("b_p", b_off, "bv", indent="        ")
        fwd_blocks.append(
            f"  {{ // Exact-FP32 3xFP16 TC Fwd Layer {l_idx} ({k_pad} -> {H} [pad {H_PAD}])\n"
            f"    float acc_hi[MT][4][4], acc_lo[MT][4][4];\n"
            f"    #pragma unroll\n"
            f"    for (int mt = 0; mt < MT; ++mt) {{\n"
            f"      #pragma unroll\n"
            f"      for (int nt = 0; nt < 4; ++nt) {{\n"
            f"        acc_hi[mt][nt][0] = 0.0f; acc_hi[mt][nt][1] = 0.0f; acc_hi[mt][nt][2] = 0.0f; acc_hi[mt][nt][3] = 0.0f;\n"
            f"        acc_lo[mt][nt][0] = 0.0f; acc_lo[mt][nt][1] = 0.0f; acc_lo[mt][nt][2] = 0.0f; acc_lo[mt][nt][3] = 0.0f;\n"
            f"      }}\n"
            f"    }}\n"
            f"    run_gemm(\n"
            f"        reinterpret_cast<const __half*>(mlp_wt_arena + {w_hi_off}ULL),\n"
            f"        reinterpret_cast<const __half*>(mlp_wt_arena + {w_lo_off}ULL),\n"
            f"        {k_pad}, acc_hi, acc_lo);\n"
            f"    __syncthreads();\n"
            f"    const float inv_sw = __ldg(&w_scales[{l_idx}].y);\n"
            f"{b_decl}"
        )
        res_load = (
            f"        const int col0 = wn0 + nt * 8 + t * 2;\n"
            f"        const int pidx0 = row0 * {ACT_STRIDE} + swz_h(row0, col0);\n"
            f"        const int pidx1 = row1 * {ACT_STRIDE} + swz_h(row1, col0);\n"
            f"        const float2 ph0 = __half22float2(*reinterpret_cast<const __half2*>(&sm_act_hi[pidx0]));\n"
            f"        const float2 pl0 = __half22float2(*reinterpret_cast<const __half2*>(&sm_act_lo[pidx0]));\n"
            f"        const float2 ph1 = __half22float2(*reinterpret_cast<const __half2*>(&sm_act_hi[pidx1]));\n"
            f"        const float2 pl1 = __half22float2(*reinterpret_cast<const __half2*>(&sm_act_lo[pidx1]));\n"
            f"        const float p0x = fmaf(pl0.x, 1.0f / 2048.0f, ph0.x) * prev_inv0;\n"
            f"        const float p0y = fmaf(pl0.y, 1.0f / 2048.0f, ph0.y) * prev_inv0;\n"
            f"        const float p1x = fmaf(pl1.x, 1.0f / 2048.0f, ph1.x) * prev_inv1;\n"
            f"        const float p1y = fmaf(pl1.y, 1.0f / 2048.0f, ph1.y) * prev_inv1;\n"
            if ly.has_residual
            else "        const int col0 = wn0 + nt * 8 + t * 2;\n"
        )
        r0x = " + p0x" if ly.has_residual else ""
        r0y = " + p0y" if ly.has_residual else ""
        r1x = " + p1x" if ly.has_residual else ""
        r1y = " + p1y" if ly.has_residual else ""

        if not is_last:
            if H_IS_PADDED:
                mask_lines = (
                    f"        const float m0 = (col0 < {H}) ? 1.0f : 0.0f;\n"
                    f"        const float m1 = (col0 + 1 < {H}) ? 1.0f : 0.0f;\n"
                )
                ds0 = "m0 * fmaf(y0, 1.0f - s0, s0)"
                ds1 = "m1 * fmaf(y1, 1.0f - s1, s1)"
                ds2 = "m0 * fmaf(y2, 1.0f - s2, s2)"
                ds3 = "m1 * fmaf(y3, 1.0f - s3, s3)"
                o0 = f"m0 * (y0{r0x})"
                o1 = f"m1 * (y1{r0y})"
                o2 = f"m0 * (y2{r1x})"
                o3 = f"m1 * (y3{r1y})"
            else:
                mask_lines = ""
                ds0 = "fmaf(y0, 1.0f - s0, s0)"
                ds1 = "fmaf(y1, 1.0f - s1, s1)"
                ds2 = "fmaf(y2, 1.0f - s2, s2)"
                ds3 = "fmaf(y3, 1.0f - s3, s3)"
                o0 = f"(y0{r0x})"
                o1 = f"(y1{r0y})"
                o2 = f"(y2{r1x})"
                o3 = f"(y3{r1y})"
            fwd_blocks.append(
                f"    float* __restrict__ ds_g = DS_IN_HBM ? (ds_scratch + {l_idx}ULL * ds_stride) : nullptr;\n"
                f"    #pragma unroll\n"
                f"    for (int mt = 0; mt < MT; ++mt) {{\n"
                f"      const int row0 = row0_base + mt * 16;\n"
                f"      const int row1 = row1_base + mt * 16;\n"
                f"      const float prev_inv0 = sm_inv_sa[row0];\n"
                f"      const float prev_inv1 = sm_inv_sa[row1];\n"
                f"      const float sc0 = prev_inv0 * inv_sw;\n"
                f"      const float sc1 = prev_inv1 * inv_sw;\n"
                f"      float rm0 = 0.0f, rm1 = 0.0f;\n"
                f"      #pragma unroll\n"
                f"      for (int nt = 0; nt < 4; ++nt) {{\n"
                f"{res_load}"
                f"{b_load}"
                f"        const float z0 = fmaf(fmaf(acc_lo[mt][nt][0], 1.0f / 2048.0f, acc_hi[mt][nt][0]), sc0, bv.x);\n"
                f"        const float z1 = fmaf(fmaf(acc_lo[mt][nt][1], 1.0f / 2048.0f, acc_hi[mt][nt][1]), sc0, bv.y);\n"
                f"        const float z2 = fmaf(fmaf(acc_lo[mt][nt][2], 1.0f / 2048.0f, acc_hi[mt][nt][2]), sc1, bv.x);\n"
                f"        const float z3 = fmaf(fmaf(acc_lo[mt][nt][3], 1.0f / 2048.0f, acc_hi[mt][nt][3]), sc1, bv.y);\n"
                f"        const float s0 = __fdividef(1.0f, 1.0f + __expf(-z0));\n"
                f"        const float s1 = __fdividef(1.0f, 1.0f + __expf(-z1));\n"
                f"        const float s2 = __fdividef(1.0f, 1.0f + __expf(-z2));\n"
                f"        const float s3 = __fdividef(1.0f, 1.0f + __expf(-z3));\n"
                f"        const float y0 = z0 * s0, y1 = z1 * s1, y2 = z2 * s2, y3 = z3 * s3;\n"
                f"{mask_lines}"
                f"        const float d0 = {ds0}, d1 = {ds1}, d2 = {ds2}, d3 = {ds3};\n"
                f"        if constexpr (!DS_IN_HBM) {{\n"
                f"          if constexpr (SM_DS0 && {l_idx} == 0) {{\n"
                f"            const int s_base = (mt * 4 + nt) * 4;\n"
                f"            sm_ds0[(s_base + 0) * THREADS + tid] = d0;\n"
                f"            sm_ds0[(s_base + 1) * THREADS + tid] = d1;\n"
                f"            sm_ds0[(s_base + 2) * THREADS + tid] = d2;\n"
                f"            sm_ds0[(s_base + 3) * THREADS + tid] = d3;\n"
                f"          }} else {{\n"
                f"            ds_reg[{l_idx} - (SM_DS0 ? 1 : 0)][mt][nt][0] = d0;\n"
                f"            ds_reg[{l_idx} - (SM_DS0 ? 1 : 0)][mt][nt][1] = d1;\n"
                f"            ds_reg[{l_idx} - (SM_DS0 ? 1 : 0)][mt][nt][2] = d2;\n"
                f"            ds_reg[{l_idx} - (SM_DS0 ? 1 : 0)][mt][nt][3] = d3;\n"
                f"          }}\n"
                f"        }} else {{\n"
                f"          if (row0 < valid_m) *reinterpret_cast<float2*>(ds_g + static_cast<size_t>(blk_m0 + row0) * {H_PAD}ULL + col0) = make_float2(d0, d1);\n"
                f"          if (row1 < valid_m) *reinterpret_cast<float2*>(ds_g + static_cast<size_t>(blk_m0 + row1) * {H_PAD}ULL + col0) = make_float2(d2, d3);\n"
                f"        }}\n"
                f"        const float out0 = {o0}, out1 = {o1}, out2 = {o2}, out3 = {o3};\n"
                f"        acc_hi[mt][nt][0] = out0; acc_hi[mt][nt][1] = out1; acc_hi[mt][nt][2] = out2; acc_hi[mt][nt][3] = out3;\n"
                f"        rm0 = fmaxf(rm0, fmaxf(fabsf(out0), fabsf(out1)));\n"
                f"        rm1 = fmaxf(rm1, fmaxf(fabsf(out2), fabsf(out3)));\n"
                f"      }}\n"
                f"      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2, 4));\n"
                f"      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1, 4));\n"
                f"      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2, 4));\n"
                f"      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1, 4));\n"
                f"      if (t == 0) {{\n"
                f"        if (rm0 > 0.0f) atomicMax(&sm_rmax_u[row0], __float_as_uint(rm0));\n"
                f"        if (rm1 > 0.0f) atomicMax(&sm_rmax_u[row1], __float_as_uint(rm1));\n"
                f"      }}\n"
                f"    }}\n" + _quantize_act_block(include_sm_e_reduce=False) + "  }"
            )
        else:
            wout_off = static_offsets[match.w_out_step]
            wbwd_off = static_offsets[match.w_out_bwd_step]
            wo_decl, wo_load = _load_vec2_stmt(
                "wo_p", wout_off, "wo", indent="        "
            )
            wb_decl, wb_load = _load_vec2_stmt(
                "wb_p", wbwd_off, "wb", indent="        "
            )
            if H_IS_PADDED:
                dz0 = f"(col0 < {H}) ? (wb.x * fmaf(y0, 1.0f - s0, s0)) : 0.0f"
                dz1 = f"(col0 + 1 < {H}) ? (wb.y * fmaf(y1, 1.0f - s1, s1)) : 0.0f"
                dz2 = f"(col0 < {H}) ? (wb.x * fmaf(y2, 1.0f - s2, s2)) : 0.0f"
                dz3 = f"(col0 + 1 < {H}) ? (wb.y * fmaf(y3, 1.0f - s3, s3)) : 0.0f"
            else:
                dz0 = "wb.x * fmaf(y0, 1.0f - s0, s0)"
                dz1 = "wb.y * fmaf(y1, 1.0f - s1, s1)"
                dz2 = "wb.x * fmaf(y2, 1.0f - s2, s2)"
                dz3 = "wb.y * fmaf(y3, 1.0f - s3, s3)"
            fwd_blocks.append(
                f"{wo_decl}"
                f"{wb_decl}"
                f"    double* sm_e = reinterpret_cast<double*>(sm_whi0);\n"
                f"    #pragma unroll\n"
                f"    for (int mt = 0; mt < MT; ++mt) {{\n"
                f"      const int row0 = row0_base + mt * 16;\n"
                f"      const int row1 = row1_base + mt * 16;\n"
                f"      const float prev_inv0 = sm_inv_sa[row0];\n"
                f"      const float prev_inv1 = sm_inv_sa[row1];\n"
                f"      const float sc0 = prev_inv0 * inv_sw;\n"
                f"      const float sc1 = prev_inv1 * inv_sw;\n"
                f"      float dot0 = 0.0f, dot1 = 0.0f;\n"
                f"      float rm0 = 0.0f, rm1 = 0.0f;\n"
                f"      #pragma unroll\n"
                f"      for (int nt = 0; nt < 4; ++nt) {{\n"
                f"{res_load}"
                f"{b_load}"
                f"{wo_load}"
                f"{wb_load}"
                f"        const float z0 = fmaf(fmaf(acc_lo[mt][nt][0], 1.0f / 2048.0f, acc_hi[mt][nt][0]), sc0, bv.x);\n"
                f"        const float z1 = fmaf(fmaf(acc_lo[mt][nt][1], 1.0f / 2048.0f, acc_hi[mt][nt][1]), sc0, bv.y);\n"
                f"        const float z2 = fmaf(fmaf(acc_lo[mt][nt][2], 1.0f / 2048.0f, acc_hi[mt][nt][2]), sc1, bv.x);\n"
                f"        const float z3 = fmaf(fmaf(acc_lo[mt][nt][3], 1.0f / 2048.0f, acc_hi[mt][nt][3]), sc1, bv.y);\n"
                f"        const float s0 = __fdividef(1.0f, 1.0f + __expf(-z0));\n"
                f"        const float s1 = __fdividef(1.0f, 1.0f + __expf(-z1));\n"
                f"        const float s2 = __fdividef(1.0f, 1.0f + __expf(-z2));\n"
                f"        const float s3 = __fdividef(1.0f, 1.0f + __expf(-z3));\n"
                f"        const float y0 = z0 * s0, y1 = z1 * s1, y2 = z2 * s2, y3 = z3 * s3;\n"
                f"        dot0 = fmaf(y0{r0x}, wo.x, fmaf(y1{r0y}, wo.y, dot0));\n"
                f"        dot1 = fmaf(y2{r1x}, wo.x, fmaf(y3{r1y}, wo.y, dot1));\n"
                f"        const float out0 = {dz0}, out1 = {dz1}, out2 = {dz2}, out3 = {dz3};\n"
                f"        acc_hi[mt][nt][0] = out0; acc_hi[mt][nt][1] = out1; acc_hi[mt][nt][2] = out2; acc_hi[mt][nt][3] = out3;\n"
                f"        rm0 = fmaxf(rm0, fmaxf(fabsf(out0), fabsf(out1)));\n"
                f"        rm1 = fmaxf(rm1, fmaxf(fabsf(out2), fabsf(out3)));\n"
                f"      }}\n"
                f"      dot0 += __shfl_down_sync(0xffffffffu, dot0, 2, 4);\n"
                f"      dot0 += __shfl_down_sync(0xffffffffu, dot0, 1, 4);\n"
                f"      dot1 += __shfl_down_sync(0xffffffffu, dot1, 2, 4);\n"
                f"      dot1 += __shfl_down_sync(0xffffffffu, dot1, 1, 4);\n"
                f"      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2, 4));\n"
                f"      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1, 4));\n"
                f"      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2, 4));\n"
                f"      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1, 4));\n"
                f"      if (t == 0) {{\n"
                f"        sm_e[row0 * {WARPS_N} + warp_n] = static_cast<double>(dot0);\n"
                f"        sm_e[row1 * {WARPS_N} + warp_n] = static_cast<double>(dot1);\n"
                f"        if (rm0 > 0.0f) atomicMax(&sm_rmax_u[row0], __float_as_uint(rm0));\n"
                f"        if (rm1 > 0.0f) atomicMax(&sm_rmax_u[row1], __float_as_uint(rm1));\n"
                f"      }}\n"
                f"    }}\n" + _quantize_act_block(include_sm_e_reduce=True) + "  }"
            )

    bwd_blocks: list[str] = []
    for l_idx in range(L - 1, 0, -1):
        ly = match.layers[l_idx]
        prev_ly = match.layers[l_idx - 1]
        wt_hi_off = wt_hi_offsets[l_idx]
        wt_lo_off = wt_lo_offsets[l_idx]
        if ly.has_residual:
            if l_idx == L - 1:
                wbwd_off = static_offsets[match.w_out_bwd_step]
                wb_decl, wb_load = _load_vec2_stmt(
                    "wb_p", wbwd_off, "wb", indent="        "
                )
                skip_decl = wb_decl
                skip_load = wb_load
                sk0, sk1, sk2, sk3 = "wb.x", "wb.y", "wb.x", "wb.y"
            else:
                skip_decl = f"    const float* __restrict__ sk_g = DS_IN_HBM ? (ds_scratch + {l_idx}ULL * ds_stride) : nullptr;\n"
                skip_load = (
                    f"        float2 skv0 = make_float2(0.0f, 0.0f), skv1 = make_float2(0.0f, 0.0f);\n"
                    f"        if constexpr (DS_IN_HBM) {{\n"
                    f"          if (row0 < valid_m) skv0 = *reinterpret_cast<const float2*>(sk_g + static_cast<size_t>(blk_m0 + row0) * {H_PAD}ULL + col0);\n"
                    f"          if (row1 < valid_m) skv1 = *reinterpret_cast<const float2*>(sk_g + static_cast<size_t>(blk_m0 + row1) * {H_PAD}ULL + col0);\n"
                    f"        }} else if constexpr (SM_DS0 && {l_idx} == 0) {{\n"
                    f"          const int s_base = (mt * 4 + nt) * 4;\n"
                    f"          skv0 = make_float2(sm_ds0[(s_base + 0) * THREADS + tid], sm_ds0[(s_base + 1) * THREADS + tid]);\n"
                    f"          skv1 = make_float2(sm_ds0[(s_base + 2) * THREADS + tid], sm_ds0[(s_base + 3) * THREADS + tid]);\n"
                    f"        }} else {{\n"
                    f"          skv0 = make_float2(ds_reg[{l_idx} - (SM_DS0 ? 1 : 0)][mt][nt][0], ds_reg[{l_idx} - (SM_DS0 ? 1 : 0)][mt][nt][1]);\n"
                    f"          skv1 = make_float2(ds_reg[{l_idx} - (SM_DS0 ? 1 : 0)][mt][nt][2], ds_reg[{l_idx} - (SM_DS0 ? 1 : 0)][mt][nt][3]);\n"
                    f"        }}\n"
                )
                sk0, sk1, sk2, sk3 = "skv0.x", "skv0.y", "skv1.x", "skv1.y"
        else:
            skip_decl = ""
            skip_load = ""
            sk0 = sk1 = sk2 = sk3 = "0.0f"

        if prev_ly.has_residual:
            if H_IS_PADDED:
                save_skip = (
                    f"        const float sv0 = (col0 < {H}) ? dh0 : 0.0f;\n"
                    f"        const float sv1 = (col0 + 1 < {H}) ? dh1 : 0.0f;\n"
                    f"        const float sv2 = (col0 < {H}) ? dh2 : 0.0f;\n"
                    f"        const float sv3 = (col0 + 1 < {H}) ? dh3 : 0.0f;\n"
                    f"        if constexpr (DS_IN_HBM) {{\n"
                    f"          if (row0 < valid_m) *reinterpret_cast<float2*>(ds_p + static_cast<size_t>(blk_m0 + row0) * {H_PAD}ULL + col0) = make_float2(sv0, sv1);\n"
                    f"          if (row1 < valid_m) *reinterpret_cast<float2*>(ds_p + static_cast<size_t>(blk_m0 + row1) * {H_PAD}ULL + col0) = make_float2(sv2, sv3);\n"
                    f"        }} else if constexpr (SM_DS0 && {l_idx - 1} == 0) {{\n"
                    f"          const int s_base = (mt * 4 + nt) * 4;\n"
                    f"          sm_ds0[(s_base + 0) * THREADS + tid] = sv0; sm_ds0[(s_base + 1) * THREADS + tid] = sv1;\n"
                    f"          sm_ds0[(s_base + 2) * THREADS + tid] = sv2; sm_ds0[(s_base + 3) * THREADS + tid] = sv3;\n"
                    f"        }} else {{\n"
                    f"          ds_reg[{l_idx - 1} - (SM_DS0 ? 1 : 0)][mt][nt][0] = sv0; ds_reg[{l_idx - 1} - (SM_DS0 ? 1 : 0)][mt][nt][1] = sv1;\n"
                    f"          ds_reg[{l_idx - 1} - (SM_DS0 ? 1 : 0)][mt][nt][2] = sv2; ds_reg[{l_idx - 1} - (SM_DS0 ? 1 : 0)][mt][nt][3] = sv3;\n"
                    f"        }}\n"
                )
            else:
                save_skip = (
                    f"        if constexpr (DS_IN_HBM) {{\n"
                    f"          if (row0 < valid_m) *reinterpret_cast<float2*>(ds_p + static_cast<size_t>(blk_m0 + row0) * {H_PAD}ULL + col0) = make_float2(dh0, dh1);\n"
                    f"          if (row1 < valid_m) *reinterpret_cast<float2*>(ds_p + static_cast<size_t>(blk_m0 + row1) * {H_PAD}ULL + col0) = make_float2(dh2, dh3);\n"
                    f"        }} else if constexpr (SM_DS0 && {l_idx - 1} == 0) {{\n"
                    f"          const int s_base = (mt * 4 + nt) * 4;\n"
                    f"          sm_ds0[(s_base + 0) * THREADS + tid] = dh0; sm_ds0[(s_base + 1) * THREADS + tid] = dh1;\n"
                    f"          sm_ds0[(s_base + 2) * THREADS + tid] = dh2; sm_ds0[(s_base + 3) * THREADS + tid] = dh3;\n"
                    f"        }} else {{\n"
                    f"          ds_reg[{l_idx - 1} - (SM_DS0 ? 1 : 0)][mt][nt][0] = dh0; ds_reg[{l_idx - 1} - (SM_DS0 ? 1 : 0)][mt][nt][1] = dh1;\n"
                    f"          ds_reg[{l_idx - 1} - (SM_DS0 ? 1 : 0)][mt][nt][2] = dh2; ds_reg[{l_idx - 1} - (SM_DS0 ? 1 : 0)][mt][nt][3] = dh3;\n"
                    f"        }}\n"
                )
        else:
            save_skip = ""

        bwd_blocks.append(
            f"  {{ // Exact-FP32 3xFP16 TC Bwd Layer {l_idx} ({H_PAD} -> {H_PAD})\n"
            f"    float acc_hi[MT][4][4], acc_lo[MT][4][4];\n"
            f"    #pragma unroll\n"
            f"    for (int mt = 0; mt < MT; ++mt) {{\n"
            f"      #pragma unroll\n"
            f"      for (int nt = 0; nt < 4; ++nt) {{\n"
            f"        acc_hi[mt][nt][0] = 0.0f; acc_hi[mt][nt][1] = 0.0f; acc_hi[mt][nt][2] = 0.0f; acc_hi[mt][nt][3] = 0.0f;\n"
            f"        acc_lo[mt][nt][0] = 0.0f; acc_lo[mt][nt][1] = 0.0f; acc_lo[mt][nt][2] = 0.0f; acc_lo[mt][nt][3] = 0.0f;\n"
            f"      }}\n"
            f"    }}\n"
            f"    run_gemm(\n"
            f"        reinterpret_cast<const __half*>(mlp_wt_arena + {wt_hi_off}ULL),\n"
            f"        reinterpret_cast<const __half*>(mlp_wt_arena + {wt_lo_off}ULL),\n"
            f"        {H_PAD}, acc_hi, acc_lo);\n"
            f"    __syncthreads();\n"
            f"    const float inv_sw = __ldg(&w_scales[{l_idx}].y);\n"
            f"    float* __restrict__ ds_p = DS_IN_HBM ? (ds_scratch + {l_idx - 1}ULL * ds_stride) : nullptr;\n"
            f"{skip_decl}"
            f"    #pragma unroll\n"
            f"    for (int mt = 0; mt < MT; ++mt) {{\n"
            f"      const int row0 = row0_base + mt * 16;\n"
            f"      const int row1 = row1_base + mt * 16;\n"
            f"      const float sc0 = sm_inv_sa[row0] * inv_sw;\n"
            f"      const float sc1 = sm_inv_sa[row1] * inv_sw;\n"
            f"      float rm0 = 0.0f, rm1 = 0.0f;\n"
            f"      #pragma unroll\n"
            f"      for (int nt = 0; nt < 4; ++nt) {{\n"
            f"        const int col0 = wn0 + nt * 8 + t * 2;\n"
            f"{skip_load}"
            f"        float2 dv0 = make_float2(0.0f, 0.0f), dv1 = make_float2(0.0f, 0.0f);\n"
            f"        if constexpr (DS_IN_HBM) {{\n"
            f"          if (row0 < valid_m) dv0 = *reinterpret_cast<const float2*>(ds_p + static_cast<size_t>(blk_m0 + row0) * {H_PAD}ULL + col0);\n"
            f"          if (row1 < valid_m) dv1 = *reinterpret_cast<const float2*>(ds_p + static_cast<size_t>(blk_m0 + row1) * {H_PAD}ULL + col0);\n"
            f"        }} else if constexpr (SM_DS0 && {l_idx - 1} == 0) {{\n"
            f"          const int s_base = (mt * 4 + nt) * 4;\n"
            f"          dv0 = make_float2(sm_ds0[(s_base + 0) * THREADS + tid], sm_ds0[(s_base + 1) * THREADS + tid]);\n"
            f"          dv1 = make_float2(sm_ds0[(s_base + 2) * THREADS + tid], sm_ds0[(s_base + 3) * THREADS + tid]);\n"
            f"        }} else {{\n"
            f"          dv0 = make_float2(ds_reg[{l_idx - 1} - (SM_DS0 ? 1 : 0)][mt][nt][0], ds_reg[{l_idx - 1} - (SM_DS0 ? 1 : 0)][mt][nt][1]);\n"
            f"          dv1 = make_float2(ds_reg[{l_idx - 1} - (SM_DS0 ? 1 : 0)][mt][nt][2], ds_reg[{l_idx - 1} - (SM_DS0 ? 1 : 0)][mt][nt][3]);\n"
            f"        }}\n"
            f"        const float dh0 = fmaf(fmaf(acc_lo[mt][nt][0], 1.0f / 2048.0f, acc_hi[mt][nt][0]), sc0, {sk0});\n"
            f"        const float dh1 = fmaf(fmaf(acc_lo[mt][nt][1], 1.0f / 2048.0f, acc_hi[mt][nt][1]), sc0, {sk1});\n"
            f"        const float dh2 = fmaf(fmaf(acc_lo[mt][nt][2], 1.0f / 2048.0f, acc_hi[mt][nt][2]), sc1, {sk2});\n"
            f"        const float dh3 = fmaf(fmaf(acc_lo[mt][nt][3], 1.0f / 2048.0f, acc_hi[mt][nt][3]), sc1, {sk3});\n"
            f"        const float out0 = dh0 * dv0.x;\n"
            f"        const float out1 = dh1 * dv0.y;\n"
            f"        const float out2 = dh2 * dv1.x;\n"
            f"        const float out3 = dh3 * dv1.y;\n"
            f"{save_skip}"
            f"        acc_hi[mt][nt][0] = out0; acc_hi[mt][nt][1] = out1; acc_hi[mt][nt][2] = out2; acc_hi[mt][nt][3] = out3;\n"
            f"        rm0 = fmaxf(rm0, fmaxf(fabsf(out0), fabsf(out1)));\n"
            f"        rm1 = fmaxf(rm1, fmaxf(fabsf(out2), fabsf(out3)));\n"
            f"      }}\n"
            f"      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2, 4));\n"
            f"      rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1, 4));\n"
            f"      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2, 4));\n"
            f"      rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1, 4));\n"
            f"      if (t == 0) {{\n"
            f"        if (rm0 > 0.0f) atomicMax(&sm_rmax_u[row0], __float_as_uint(rm0));\n"
            f"        if (rm1 > 0.0f) atomicMax(&sm_rmax_u[row1], __float_as_uint(rm1));\n"
            f"      }}\n"
            f"    }}\n" + _quantize_act_block(include_sm_e_reduce=False) + "  }"
        )

    bwd0_chunks: list[str] = []
    for nc in range(N_CHUNKS_DX):
        tile_hi_off = wt_hi_offsets[0] + nc * wt_tile_bytes
        tile_lo_off = wt_lo_offsets[0] + nc * wt_tile_bytes
        col_base = nc * H_PAD
        sync_after = "    __syncthreads();\n" if nc + 1 < N_CHUNKS_DX else ""
        bwd0_chunks.append(
            f"""  {{ // Exact-FP32 3xFP16 TC Bwd Layer 0 chunk {nc}/{N_CHUNKS_DX} ({H_PAD} -> {D_IN})
    float acc_hi[MT][4][4], acc_lo[MT][4][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {{
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {{
        acc_hi[mt][nt][0] = 0.0f; acc_hi[mt][nt][1] = 0.0f; acc_hi[mt][nt][2] = 0.0f; acc_hi[mt][nt][3] = 0.0f;
        acc_lo[mt][nt][0] = 0.0f; acc_lo[mt][nt][1] = 0.0f; acc_lo[mt][nt][2] = 0.0f; acc_lo[mt][nt][3] = 0.0f;
      }}
    }}
    run_gemm(
        reinterpret_cast<const __half*>(mlp_wt_arena + {tile_hi_off}ULL),
        reinterpret_cast<const __half*>(mlp_wt_arena + {tile_lo_off}ULL),
        {H_PAD}, acc_hi, acc_lo);
    const float inv_sw = __ldg(&w_scales[0].y);
    float* __restrict__ dx_out = reinterpret_cast<float*>(dyn_arena + dyn_off_dx);
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {{
      const int row0 = row0_base + mt * 16;
      const int row1 = row1_base + mt * 16;
      const float sc0 = sm_inv_sa[row0] * inv_sw;
      const float sc1 = sm_inv_sa[row1] * inv_sw;
      #pragma unroll
      for (int nt = 0; nt < 4; ++nt) {{
        const int col0 = {col_base} + wn0 + nt * 8 + t * 2;
        if (col0 < {D_IN}) {{
          if (row0 < valid_m) {{
            dx_out[(blk_m0 + row0) * {D_IN}LL + col0] = fmaf(acc_lo[mt][nt][0], 1.0f / 2048.0f, acc_hi[mt][nt][0]) * sc0;
            if (col0 + 1 < {D_IN}) dx_out[(blk_m0 + row0) * {D_IN}LL + col0 + 1] = fmaf(acc_lo[mt][nt][1], 1.0f / 2048.0f, acc_hi[mt][nt][1]) * sc0;
          }}
          if (row1 < valid_m) {{
            dx_out[(blk_m0 + row1) * {D_IN}LL + col0] = fmaf(acc_lo[mt][nt][2], 1.0f / 2048.0f, acc_hi[mt][nt][2]) * sc1;
            if (col0 + 1 < {D_IN}) dx_out[(blk_m0 + row1) * {D_IN}LL + col0 + 1] = fmaf(acc_lo[mt][nt][3], 1.0f / 2048.0f, acc_hi[mt][nt][3]) * sc1;
          }}
        }}
      }}
    }}
{sync_after}  }}"""
        )
    bwd0_block = "\n".join(bwd0_chunks)

    tc_splitk_src = ""
    if use_tc_splitk_small:
        sk_nt_n = H // 4
        sk_h_max = max(H, D_IN_PAD)
        sk_fwd: list[str] = []
        for l_idx, ly in enumerate(match.layers):
            k_in = ly.in_width
            w_off = static_offsets[ly.weight_step]
            b_off = static_offsets[ly.bias_step]
            is_last = l_idx == L - 1
            sk_fwd.append(
                f"  {{ // Hybrid Small-N Split-K Fwd Layer {l_idx} ({k_in} -> {H})\n"
                f"    float acc[BM][4];\n"
                f"    if (tk == 0) {{\n"
                f"      const float4 bv = __ldg(reinterpret_cast<const float4*>(static_arena + {b_off}ULL) + tn);\n"
                f"      #pragma unroll\n"
                f"      for (int r = 0; r < BM; ++r) {{ acc[r][0] = bv.x; acc[r][1] = bv.y; acc[r][2] = bv.z; acc[r][3] = bv.w; }}\n"
                f"    }} else {{\n"
                f"      #pragma unroll\n"
                f"      for (int r = 0; r < BM; ++r) {{ acc[r][0] = 0.0f; acc[r][1] = 0.0f; acc[r][2] = 0.0f; acc[r][3] = 0.0f; }}\n"
                f"    }}\n"
                f"    const float4* __restrict__ W4 = reinterpret_cast<const float4*>(static_arena + {w_off}ULL);\n"
                f"    #pragma unroll 4\n"
                f"    for (int k = tk; k < {k_in}; k += NK) {{\n"
                f"      const float4 wv = __ldg(W4 + static_cast<size_t>(k) * {sk_nt_n} + tn);\n"
                f"      #pragma unroll\n"
                f"      for (int r = 0; r < BM; ++r) {{\n"
                f"        const float a = sm_act[r][k];\n"
                f"        acc[r][0] = fmaf(a, wv.x, acc[r][0]); acc[r][1] = fmaf(a, wv.y, acc[r][1]);\n"
                f"        acc[r][2] = fmaf(a, wv.z, acc[r][2]); acc[r][3] = fmaf(a, wv.w, acc[r][3]);\n"
                f"      }}\n"
                f"    }}\n"
                f"    #pragma unroll\n"
                f"    for (int r = 0; r < BM; ++r) *reinterpret_cast<float4*>(&sm_part[tk][r][c0]) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);\n"
                f"    __syncthreads();"
            )
            res_ld = (
                "        const float4 pv = *reinterpret_cast<const float4*>(&sm_act[r][c0]);\n"
                "        const float prev[4] = {pv.x, pv.y, pv.z, pv.w};\n"
                if ly.has_residual
                else ""
            )
            res_ad = " + prev[i]" if ly.has_residual else ""
            if not is_last:
                sk_fwd.append(
                    f"    if (tk == 0) {{\n"
                    f"      #pragma unroll\n"
                    f"      for (int r = 0; r < BM; ++r) {{\n"
                    f"        float z4[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n"
                    f"        #pragma unroll\n"
                    f"        for (int s_k = 0; s_k < NK; ++s_k) {{\n"
                    f"          const float4 p = *reinterpret_cast<const float4*>(&sm_part[s_k][r][c0]);\n"
                    f"          z4[0] += p.x; z4[1] += p.y; z4[2] += p.z; z4[3] += p.w;\n"
                    f"        }}\n"
                    f"{res_ld}"
                    f"        float yv[4];\n"
                    f"        #pragma unroll\n"
                    f"        for (int i = 0; i < 4; ++i) {{\n"
                    f"          const float z = z4[i];\n"
                    f"          const float sg = __fdividef(1.0f, 1.0f + __expf(-z));\n"
                    f"          const float y = z * sg;\n"
                    f"          yv[i] = y{res_ad};\n"
                    f"          ds_reg[{l_idx}][r][i] = fmaf(y, 1.0f - sg, sg);\n"
                    f"        }}\n"
                    f"        *reinterpret_cast<float4*>(&sm_act[r][c0]) = make_float4(yv[0], yv[1], yv[2], yv[3]);\n"
                    f"      }}\n"
                    f"    }}\n"
                    f"    __syncthreads();\n  }}"
                )
            else:
                wout_off = static_offsets[match.w_out_step]
                wbwd_off = static_offsets[match.w_out_bwd_step]
                sk_fwd.append(
                    f"    if (tk == 0) {{\n"
                    f"      const float4 wo4 = __ldg(reinterpret_cast<const float4*>(static_arena + {wout_off}ULL) + tn);\n"
                    f"      const float4 wb4 = __ldg(reinterpret_cast<const float4*>(static_arena + {wbwd_off}ULL) + tn);\n"
                    f"      const float wo[4] = {{wo4.x, wo4.y, wo4.z, wo4.w}};\n"
                    f"      const float wb[4] = {{wb4.x, wb4.y, wb4.z, wb4.w}};\n"
                    f"      #pragma unroll\n"
                    f"      for (int r = 0; r < BM; ++r) {{\n"
                    f"        float z4[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n"
                    f"        #pragma unroll\n"
                    f"        for (int s_k = 0; s_k < NK; ++s_k) {{\n"
                    f"          const float4 p = *reinterpret_cast<const float4*>(&sm_part[s_k][r][c0]);\n"
                    f"          z4[0] += p.x; z4[1] += p.y; z4[2] += p.z; z4[3] += p.w;\n"
                    f"        }}\n"
                    f"{res_ld}"
                    f"        float dot = 0.0f, dzv[4];\n"
                    f"        #pragma unroll\n"
                    f"        for (int i = 0; i < 4; ++i) {{\n"
                    f"          const float z = z4[i];\n"
                    f"          const float sg = __fdividef(1.0f, 1.0f + __expf(-z));\n"
                    f"          const float y = z * sg;\n"
                    f"          dot = fmaf(y{res_ad}, wo[i], dot);\n"
                    f"          dzv[i] = wb[i] * fmaf(y, 1.0f - sg, sg);\n"
                    f"        }}\n"
                    f"        *reinterpret_cast<float4*>(&sm_act[r][c0]) = make_float4(dzv[0], dzv[1], dzv[2], dzv[3]);\n"
                    f"        sm_red[r][tn] = dot;\n"
                    f"      }}\n"
                    f"    }}\n"
                    f"    __syncthreads();\n"
                    f"    if (tid < valid_m) {{\n"
                    f"      const int64_t node_i = blk_m0 + tid;\n"
                    f"      double sm_sum = static_cast<double>({b_out_expr});\n"
                    f"      #pragma unroll\n"
                    f"      for (int j = 0; j < {sk_nt_n}; ++j) sm_sum += static_cast<double>(sm_red[tid][j]);\n"
                    f"      const {ea_ctype} ea = static_cast<{ea_ctype}>(sm_sum){e_bias_add};\n"
                    + ("      out_eatom[node_i] = ea;\n" if has_eatom else "")
                    + (
                        "      sm_eb[tid] = static_cast<double>(ea);\n"
                        if has_etot
                        else ""
                    )
                    + "    }\n"
                    + (
                        "    __syncthreads();\n"
                        "    if (tid == 0) {\n"
                        "      double bs = 0.0;\n"
                        "      for (int m = 0; m < valid_m; ++m) bs += sm_eb[m];\n"
                        f"      atomicAdd(out_etotal, static_cast<{ea_ctype}>(bs));\n"
                        "    }\n"
                        if has_etot
                        else ""
                    )
                    + "  }"
                )
        sk_bwd: list[str] = []
        for l_idx in range(L - 1, 0, -1):
            ly = match.layers[l_idx]
            prev_ly = match.layers[l_idx - 1]
            if ly.has_residual:
                if l_idx == L - 1:
                    wbwd_off = static_offsets[match.w_out_bwd_step]
                    init_tk0 = (
                        f"      const float4 wb4 = __ldg(reinterpret_cast<const float4*>(static_arena + {wbwd_off}ULL) + tn);\n"
                        f"      #pragma unroll\n"
                        f"      for (int r = 0; r < BM; ++r) {{ acc[r][0] = wb4.x; acc[r][1] = wb4.y; acc[r][2] = wb4.z; acc[r][3] = wb4.w; }}\n"
                    )
                else:
                    init_tk0 = (
                        f"      #pragma unroll\n"
                        f"      for (int r = 0; r < BM; ++r) {{\n"
                        f"        acc[r][0] = ds_reg[{l_idx}][r][0]; acc[r][1] = ds_reg[{l_idx}][r][1];\n"
                        f"        acc[r][2] = ds_reg[{l_idx}][r][2]; acc[r][3] = ds_reg[{l_idx}][r][3];\n"
                        f"      }}\n"
                    )
                init_blk = (
                    f"    float acc[BM][4];\n"
                    f"    if (tk == 0) {{\n{init_tk0}    }} else {{\n"
                    f"      #pragma unroll\n"
                    f"      for (int r = 0; r < BM; ++r) {{ acc[r][0] = 0.0f; acc[r][1] = 0.0f; acc[r][2] = 0.0f; acc[r][3] = 0.0f; }}\n"
                    f"    }}"
                )
            else:
                init_blk = (
                    "    float acc[BM][4];\n"
                    "    #pragma unroll\n"
                    "    for (int r = 0; r < BM; ++r) { acc[r][0] = 0.0f; acc[r][1] = 0.0f; acc[r][2] = 0.0f; acc[r][3] = 0.0f; }"
                )
            sk_bwd.append(
                f"  {{ // Hybrid Small-N Split-K Bwd Layer {l_idx} ({H} -> {H})\n"
                f"{init_blk}\n"
                f"    const float4* __restrict__ WT4 = reinterpret_cast<const float4*>(mlp_wt_arena + {sk_wt_offsets[l_idx]}ULL);\n"
                f"    #pragma unroll 4\n"
                f"    for (int k = tk; k < {H}; k += NK) {{\n"
                f"      const float4 wv = __ldg(WT4 + static_cast<size_t>(k) * {sk_nt_n} + tn);\n"
                f"      #pragma unroll\n"
                f"      for (int r = 0; r < BM; ++r) {{\n"
                f"        const float a = sm_act[r][k];\n"
                f"        acc[r][0] = fmaf(a, wv.x, acc[r][0]); acc[r][1] = fmaf(a, wv.y, acc[r][1]);\n"
                f"        acc[r][2] = fmaf(a, wv.z, acc[r][2]); acc[r][3] = fmaf(a, wv.w, acc[r][3]);\n"
                f"      }}\n"
                f"    }}\n"
                f"    #pragma unroll\n"
                f"    for (int r = 0; r < BM; ++r) *reinterpret_cast<float4*>(&sm_part[tk][r][c0]) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);\n"
                f"    __syncthreads();\n"
                f"    if (tk == 0) {{\n"
                f"      #pragma unroll\n"
                f"      for (int r = 0; r < BM; ++r) {{\n"
                f"        float dh[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n"
                f"        #pragma unroll\n"
                f"        for (int s_k = 0; s_k < NK; ++s_k) {{\n"
                f"          const float4 p = *reinterpret_cast<const float4*>(&sm_part[s_k][r][c0]);\n"
                f"          dh[0] += p.x; dh[1] += p.y; dh[2] += p.z; dh[3] += p.w;\n"
                f"        }}\n"
                f"        float dzv[4];\n"
                f"        #pragma unroll\n"
                f"        for (int i = 0; i < 4; ++i) {{\n"
                f"          dzv[i] = dh[i] * ds_reg[{l_idx - 1}][r][i];\n"
                + (
                    f"          ds_reg[{l_idx - 1}][r][i] = dh[i];\n"
                    if prev_ly.has_residual
                    else ""
                )
                + "        }\n"
                + "        *reinterpret_cast<float4*>(&sm_act[r][c0]) = make_float4(dzv[0], dzv[1], dzv[2], dzv[3]);\n"
                + "      }\n"
                + "    }\n"
                + "    __syncthreads();\n  }"
            )
        sk_dx_wr = (
            f"        *reinterpret_cast<float4*>(dx_out + (blk_m0 + r) * {D_IN}LL + c0) = make_float4(tot[0], tot[1], tot[2], tot[3]);"
            if (D_IN % 4 == 0)
            else f"        #pragma unroll\n        for (int i = 0; i < 4; ++i) if (c0 + i < {D_IN}) dx_out[(blk_m0 + r) * {D_IN}LL + c0 + i] = tot[i];"
        )
        tc_splitk_src = f"""
__global__ void __launch_bounds__(256) {sk_tr_kname}(
    const float* __restrict__ src_w, float* __restrict__ dst_wt,
    int k_in, int n_out, int cols_pad) {{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = n_out * cols_pad;
  if (idx >= total) return;
  const int r = idx / cols_pad;
  const int c = idx - r * cols_pad;
  dst_wt[idx] = (c < k_in) ? src_w[c * n_out + r] : 0.0f;
}}

template <int BM, int NK>
__global__ void __launch_bounds__(NK * {sk_nt_n}) {sk_kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    const uint8_t* __restrict__ mlp_wt_arena,
    uint8_t* __restrict__ dyn_arena,
    size_t dyn_off_x,
    size_t dyn_off_dx{e_bias_param}{eatom_param}{etot_param}) {{
  __shared__ float sm_act[BM][{sk_h_max}];
  __shared__ float sm_part[NK][BM][{H}];
  __shared__ float sm_red[BM][{sk_nt_n}];
  {"__shared__ double sm_eb[BM];" if has_etot else ""}
  const int tid = threadIdx.x;
  const int tk = tid / {sk_nt_n};
  const int tn = tid - tk * {sk_nt_n};
  const int c0 = tn * 4;
  const int64_t blk_m0 = static_cast<int64_t>(blockIdx.x) * BM;
  const int valid_m = static_cast<int>(min(static_cast<int64_t>(BM), n_nodes - blk_m0));
  if (valid_m <= 0) return;

  const float* __restrict__ x_in = reinterpret_cast<const float*>(dyn_arena + dyn_off_x);
  constexpr int THREADS_SK = NK * {sk_nt_n};
  for (int idx = tid; idx < BM * {D_IN}; idx += THREADS_SK) {{
    const int r = idx / {D_IN};
    const int k = idx - r * {D_IN};
    sm_act[r][k] = (r < valid_m) ? __ldg(x_in + (blk_m0 + r) * {D_IN}LL + k) : 0.0f;
  }}
  __syncthreads();

  float ds_reg[{L - 1}][BM][4];
{chr(10).join(sk_fwd)}
{chr(10).join(sk_bwd)}
  {{ // Hybrid Small-N Split-K Bwd Layer 0 ({H} -> {D_IN}, padded {D_IN_PAD})
    if (c0 < {D_IN_PAD}) {{
      float acc[BM][4];
      #pragma unroll
      for (int r = 0; r < BM; ++r) {{ acc[r][0] = 0.0f; acc[r][1] = 0.0f; acc[r][2] = 0.0f; acc[r][3] = 0.0f; }}
      const float4* __restrict__ WT0_4 = reinterpret_cast<const float4*>(mlp_wt_arena + {sk_wt_offsets[0]}ULL);
      #pragma unroll 4
      for (int k = tk; k < {H}; k += NK) {{
        const float4 wv = __ldg(WT0_4 + static_cast<size_t>(k) * {D_IN_PAD // 4} + tn);
        #pragma unroll
        for (int r = 0; r < BM; ++r) {{
          const float a = sm_act[r][k];
          acc[r][0] = fmaf(a, wv.x, acc[r][0]); acc[r][1] = fmaf(a, wv.y, acc[r][1]);
          acc[r][2] = fmaf(a, wv.z, acc[r][2]); acc[r][3] = fmaf(a, wv.w, acc[r][3]);
        }}
      }}
      #pragma unroll
      for (int r = 0; r < BM; ++r) *reinterpret_cast<float4*>(&sm_part[tk][r][c0]) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
    }}
    __syncthreads();
    if (tk == 0 && c0 < {D_IN}) {{
      float* __restrict__ dx_out = reinterpret_cast<float*>(dyn_arena + dyn_off_dx);
      #pragma unroll
      for (int r = 0; r < BM; ++r) {{
        if (r < valid_m) {{
          float tot[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
          #pragma unroll
          for (int s_k = 0; s_k < NK; ++s_k) {{
            const float4 p = *reinterpret_cast<const float4*>(&sm_part[s_k][r][c0]);
            tot[0] += p.x; tot[1] += p.y; tot[2] += p.z; tot[3] += p.w;
          }}
{sk_dx_wr}
        }}
      }}
    }}
  }}
}}
"""

    kname = f"{prefix}fused_mlp_fp32tc_mma"
    kernel_src = (
        tc_splitk_src
        + f"""
template <int BM, int WARPS_M, int MT = 1, bool DS_IN_HBM = false, bool SM_DS0 = false>
__global__ void __launch_bounds__(WARPS_M * {WARPS_N} * 32) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    const uint8_t* __restrict__ mlp_wt_arena,
    uint8_t* __restrict__ dyn_arena,
    size_t dyn_off_x,
    size_t dyn_off_dx{e_bias_param}{eatom_param}{etot_param},
    float* __restrict__ ds_scratch = nullptr,
    size_t ds_stride = 0) {{
  constexpr int THREADS = WARPS_M * {WARPS_N} * 32;
  extern __shared__ __half sm_16[];
  __half* sm_act_hi = sm_16;
  __half* sm_act_lo = sm_act_hi + BM * {ACT_STRIDE};
  __half* sm_whi0 = sm_act_lo + BM * {ACT_STRIDE};
  __half* sm_wlo0 = sm_whi0 + 16 * {H_PAD};
  __half* sm_whi1 = sm_wlo0 + 16 * {H_PAD};
  __half* sm_wlo1 = sm_whi1 + 16 * {H_PAD};
  float* sm_inv_sa = reinterpret_cast<float*>(sm_wlo1 + 16 * {H_PAD});
  uint32_t* sm_rmax_u = reinterpret_cast<uint32_t*>(sm_inv_sa + BM);
  float* sm_ds0 = reinterpret_cast<float*>(sm_rmax_u + BM);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp / {WARPS_N};
  const int warp_n = warp - warp_m * {WARPS_N};
  const int wm0 = warp_m * (16 * MT);
  const int wn0 = warp_n * 32;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row0_base = wm0 + g;
  const int row1_base = wm0 + g + 8;
  const int64_t blk_m0 = static_cast<int64_t>(blockIdx.x) * BM;
  const int valid_m = static_cast<int>(min(static_cast<int64_t>(BM), n_nodes - blk_m0));
  if (valid_m <= 0) return;

  const float2* __restrict__ w_scales = reinterpret_cast<const float2*>(mlp_wt_arena + {w_scale_off}ULL);

  auto swz_h = [](int row, int col) -> int {{
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
  }};

  // Two-pass L1-cached X load: find per-row power-of-2 scale, then split into (sm_act_hi, sm_act_lo).
  for (int i = tid; i < BM; i += THREADS) sm_rmax_u[i] = 0u;
  __syncthreads();
  const float* __restrict__ x_in = reinterpret_cast<const float*>(dyn_arena + dyn_off_x);
  constexpr int X_H2 = (BM * {D_IN_PAD}) / 2;
  for (int i = tid; i < X_H2; i += THREADS) {{
    const int m = i / ({D_IN_PAD} / 2);
    const int k2 = (i - m * ({D_IN_PAD} / 2)) * 2;
    float rm = 0.0f;
    if (m < valid_m) {{
      if (k2 < {D_IN}) rm = fmaxf(rm, fabsf(__ldg(x_in + (blk_m0 + m) * {D_IN}LL + k2)));
      if (k2 + 1 < {D_IN}) rm = fmaxf(rm, fabsf(__ldg(x_in + (blk_m0 + m) * {D_IN}LL + k2 + 1)));
    }}
    if (rm > 0.0f) atomicMax(&sm_rmax_u[m], __float_as_uint(rm));
  }}
  __syncthreads();
  for (int i = tid; i < X_H2; i += THREADS) {{
    const int m = i / ({D_IN_PAD} / 2);
    const int k2 = (i - m * ({D_IN_PAD} / 2)) * 2;
    float s, inv_s;
    {prefix}fp32tc_pow2_scale(__uint_as_float(sm_rmax_u[m]), s, inv_s);
    if (k2 == 0) sm_inv_sa[m] = inv_s;
    float v0 = 0.0f, v1 = 0.0f;
    if (m < valid_m) {{
      if (k2 < {D_IN}) v0 = __ldg(x_in + (blk_m0 + m) * {D_IN}LL + k2) * s;
      if (k2 + 1 < {D_IN}) v1 = __ldg(x_in + (blk_m0 + m) * {D_IN}LL + k2 + 1) * s;
    }}
    const __half2 h2 = __float22half2_rn(make_float2(v0, v1));
    const float2 hf = __half22float2(h2);
    const __half2 l2 = __float22half2_rn(make_float2((v0 - hf.x) * 2048.0f, (v1 - hf.y) * 2048.0f));
    const int idx = m * {ACT_STRIDE} + swz_h(m, k2);
    *reinterpret_cast<__half2*>(&sm_act_hi[idx]) = h2;
    *reinterpret_cast<__half2*>(&sm_act_lo[idx]) = l2;
  }}
  __syncthreads();
  if (tid < BM) sm_rmax_u[tid] = 0u;

  // 4-buffer double-staged (W_hi, W_lo) Tensor Core GEMM: streams 8-reg (bh, bl) per
  // N-pair across MT M-tiles (zero register spills!) with a SINGLE __syncthreads() per K-tile.
  auto run_gemm = [&](const __half* __restrict__ W_hi, const __half* __restrict__ W_lo, int K_pad,
                      float acc_hi[MT][4][4], float acc_lo[MT][4][4]) {{
    constexpr int W_C8 = (16 * {H_PAD}) / 8;
    auto issue_w_pair = [&](int kb, __half* dst_hi, __half* dst_lo) {{
      for (int i = tid; i < W_C8; i += THREADS) {{
        const int kk = i / {H_PAD // 8};
        const int c8 = i - kk * {H_PAD // 8};
        const int gk = kb + kk;
        const size_t src_off = static_cast<size_t>(gk) * {H_PAD} + c8 * 8;
        const int dst_off = kk * {H_PAD} + ((c8 ^ (kk & 7)) << 3);
        {prefix}fp32tc_cp_async_ca_16(dst_hi + dst_off, W_hi + src_off);
        {prefix}fp32tc_cp_async_ca_16(dst_lo + dst_off, W_lo + src_off);
      }}
      {prefix}fp32tc_cp_async_commit();
    }};

    __half* whi_buf[2] = {{ sm_whi0, sm_whi1 }};
    __half* wlo_buf[2] = {{ sm_wlo0, sm_wlo1 }};
    issue_w_pair(0, whi_buf[0], wlo_buf[0]);
    {prefix}fp32tc_cp_async_wait<0>();
    __syncthreads();

    const int a_r = wm0 + (lane & 15);
    const int a_c_off = (lane >> 4) << 3;
    const int b_m_idx = lane >> 3;
    const int b_k = ((b_m_idx & 1) << 3) + (lane & 7);
    const int b_n_off = (b_m_idx >> 1) << 3;

    int cur = 0;
    for (int kb = 0; kb < K_pad; kb += 16) {{
      const bool has_next = (kb + 16 < K_pad);
      if (has_next) issue_w_pair(kb + 16, whi_buf[cur ^ 1], wlo_buf[cur ^ 1]);

      uint32_t ah[MT][4], al[MT][4];
      #pragma unroll
      for (int mt = 0; mt < MT; ++mt) {{
        const int ar = a_r + mt * 16;
        const int a_idx = ar * {ACT_STRIDE} + swz_h(ar, kb + a_c_off);
        {prefix}fp32tc_ldmatrix_x4(ah[mt][0], ah[mt][1], ah[mt][2], ah[mt][3], &sm_act_hi[a_idx]);
        {prefix}fp32tc_ldmatrix_x4(al[mt][0], al[mt][1], al[mt][2], al[mt][3], &sm_act_lo[a_idx]);
      }}

      __half* sw_hi = whi_buf[cur];
      __half* sw_lo = wlo_buf[cur];
      #pragma unroll
      for (int np = 0; np < 2; ++np) {{
        uint32_t bh0, bh1, bh2, bh3, bl0, bl1, bl2, bl3;
        const int b_idx = b_k * {H_PAD} + swz_h(b_k, wn0 + np * 16 + b_n_off);
        {prefix}fp32tc_ldmatrix_x4_trans(bh0, bh1, bh2, bh3, &sw_hi[b_idx]);
        {prefix}fp32tc_ldmatrix_x4_trans(bl0, bl1, bl2, bl3, &sw_lo[b_idx]);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {{
          {prefix}fp32tc_mma_m16n8k16(acc_hi[mt][np * 2 + 0][0], acc_hi[mt][np * 2 + 0][1], acc_hi[mt][np * 2 + 0][2], acc_hi[mt][np * 2 + 0][3], ah[mt][0], ah[mt][1], ah[mt][2], ah[mt][3], bh0, bh1);
          {prefix}fp32tc_mma_m16n8k16(acc_hi[mt][np * 2 + 1][0], acc_hi[mt][np * 2 + 1][1], acc_hi[mt][np * 2 + 1][2], acc_hi[mt][np * 2 + 1][3], ah[mt][0], ah[mt][1], ah[mt][2], ah[mt][3], bh2, bh3);
          {prefix}fp32tc_mma_m16n8k16(acc_lo[mt][np * 2 + 0][0], acc_lo[mt][np * 2 + 0][1], acc_lo[mt][np * 2 + 0][2], acc_lo[mt][np * 2 + 0][3], al[mt][0], al[mt][1], al[mt][2], al[mt][3], bh0, bh1);
          {prefix}fp32tc_mma_m16n8k16(acc_lo[mt][np * 2 + 1][0], acc_lo[mt][np * 2 + 1][1], acc_lo[mt][np * 2 + 1][2], acc_lo[mt][np * 2 + 1][3], al[mt][0], al[mt][1], al[mt][2], al[mt][3], bh2, bh3);
          {prefix}fp32tc_mma_m16n8k16(acc_lo[mt][np * 2 + 0][0], acc_lo[mt][np * 2 + 0][1], acc_lo[mt][np * 2 + 0][2], acc_lo[mt][np * 2 + 0][3], ah[mt][0], ah[mt][1], ah[mt][2], ah[mt][3], bl0, bl1);
          {prefix}fp32tc_mma_m16n8k16(acc_lo[mt][np * 2 + 1][0], acc_lo[mt][np * 2 + 1][1], acc_lo[mt][np * 2 + 1][2], acc_lo[mt][np * 2 + 1][3], ah[mt][0], ah[mt][1], ah[mt][2], ah[mt][3], bl2, bl3);
        }}
      }}
      if (has_next) {{
        {prefix}fp32tc_cp_async_wait<0>();
        __syncthreads();
        cur ^= 1;
      }}
    }}
  }};

  constexpr int kDsRegL = DS_IN_HBM ? 1 : (SM_DS0 ? ({max(1, L - 2)}) : ({L - 1}));
  float ds_reg[kDsRegL][DS_IN_HBM ? 1 : MT][4][4];
{chr(10).join(fwd_blocks)}
{chr(10).join(bwd_blocks)}
{bwd0_block}
}}
"""
    )

    def _smem_bytes(bm: int, sm_ds0: bool = False) -> int:
        extra = (bm * H_PAD * 4) if sm_ds0 else 0
        return (bm * ACT_STRIDE * 4) + (4 * 16 * H_PAD * 2) + (bm * 2 * 4) + extra

    thr_16 = 1 * WARPS_N * 32
    thr_32 = 2 * WARPS_N * 32
    sm_ds0_32 = (
        (thr_32 >= 512) and (L >= 3) and (_smem_bytes(32, True) <= max_smem_per_block)
    )
    sm_ds0_32_s = "true" if sm_ds0_32 else "false"
    smem_16 = _smem_bytes(16, False)
    smem_32 = _smem_bytes(32, sm_ds0_32)
    # Cap large-tier block threads at <=512 with MT=1 so every thread stays <=128 registers
    # with zero local-memory spills (when WARPS_N==8, <32, 2, 1, false, true> offloads
    # Layer-0 ds to unused on-chip SMEM -> 122 regs, 0 spills, 0 HBM ds_scratch!).
    if 4 * WARPS_N * 32 <= 512 and _smem_bytes(64, False) <= max_smem_per_block:
        bm_lg, wm_lg, mt_lg, ds_hbm_lg, sm_ds0_lg = 64, 4, 1, False, False
    elif 3 * WARPS_N * 32 <= 512 and _smem_bytes(48, False) <= max_smem_per_block:
        bm_lg, wm_lg, mt_lg, ds_hbm_lg, sm_ds0_lg = 48, 3, 1, False, False
    else:
        bm_lg, wm_lg, mt_lg, ds_hbm_lg, sm_ds0_lg = 32, 2, 1, False, sm_ds0_32
    smem_lg = _smem_bytes(bm_lg, sm_ds0_lg)
    thr_lg = wm_lg * WARPS_N * 32
    ds_hbm_lg_s = "true" if ds_hbm_lg else "false"
    sm_ds0_lg_s = "true" if sm_ds0_lg else "false"

    setup_lines = [
        f"  cudaFuncSetAttribute({kname}<16, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem_16});",
        f"  cudaFuncSetAttribute({kname}<32, 2, 1, false, {sm_ds0_32_s}>, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem_32});",
    ]
    if (bm_lg, wm_lg, mt_lg, sm_ds0_lg) != (32, 2, 1, sm_ds0_32):
        setup_lines.append(
            f"  cudaFuncSetAttribute({kname}<{bm_lg}, {wm_lg}, {mt_lg}, {ds_hbm_lg_s}, {sm_ds0_lg_s}>, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem_lg});"
        )
    create_setup = "\n".join(setup_lines)

    k_args = (
        f"n_nodes, ctx->static_arena, ctx->mlp_wt_arena, ctx->dynamic_arena, "
        f"ctx->dyn_offsets[{dyn_slot_id[match.x_step]}], "
        f"ctx->dyn_offsets[{dyn_slot_id[match.dx_step]}]"
        f"{e_bias_ptr}{eatom_ptr}" + (f", {etot_ptr}" if has_etot else "")
    )
    etot_zero_stmt = (
        f"    cudaMemsetAsync({etot_ptr}, 0, sizeof({ea_ctype}), stream);\n"
        if has_etot
        else ""
    )
    lg_ds_setup = (
        f"        const size_t ds_stride = ((static_cast<size_t>(n_nodes) * {H_PAD}ULL) + 63ULL) & ~63ULL;\n"
        f"        float* ds_scr = reinterpret_cast<float*>(ctx->dynamic_arena + ctx->mlp_scratch_offset);\n"
        if ds_hbm_lg
        else ""
    )
    lg_ds_args = ", ds_scr, ds_stride" if ds_hbm_lg else ""
    small_prefix = (
        f"      if (n_nodes <= 192) {{\n"
        f"        {sk_kname}<1, 8><<<static_cast<int>(n_nodes), {8 * (H // 4)}, 0, stream>>>({k_args});\n"
        f"      }} else if (n_nodes <= 512) {{\n"
        f"        {sk_kname}<4, 4><<<static_cast<int>((n_nodes + 3LL) / 4LL), {4 * (H // 4)}, 0, stream>>>({k_args});\n"
        f"      }} else if (n_nodes <= 1536) {{\n"
        if use_tc_splitk_small
        else "      if (n_nodes <= 1536) {\n"
    )
    eval_launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{n_sym_id}];
{etot_zero_stmt}    if (n_nodes > 0) {{
{small_prefix}        {kname}<16, 1><<<static_cast<int>((n_nodes + 15LL) / 16LL), {thr_16}, {smem_16}, stream>>>({k_args});
      }} else if (n_nodes <= 6144) {{
        {kname}<32, 2, 1, false, {sm_ds0_32_s}><<<static_cast<int>((n_nodes + 31LL) / 32LL), {thr_32}, {smem_32}, stream>>>({k_args});
      }} else {{
{lg_ds_setup}        {kname}<{bm_lg}, {wm_lg}, {mt_lg}, {ds_hbm_lg_s}, {sm_ds0_lg_s}><<<static_cast<int>((n_nodes + {bm_lg - 1}LL) / {bm_lg}LL), {thr_lg}, {smem_lg}, stream>>>({k_args}{lg_ds_args});
      }}
    }}
  }}"""

    scratch_bufs = (L - 1) if ds_hbm_lg else 0
    return (
        ptx_helpers + kernel_src,
        create_setup,
        "\n".join(load_stmts),
        eval_launch,
        wt_arena_bytes,
        scratch_bufs,
        H_PAD,
    )
