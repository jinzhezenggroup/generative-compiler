"""FP16/BF16 and FP8 Tensor Core fused residual-MLP CUDA kernel emitters."""

from __future__ import annotations

from .mlp_match import FusedFp32MlpMatch, emit_mlp_act_cuda_expr


def can_emit_fused_fp16_mlp(
    match: FusedFp32MlpMatch,
    *,
    max_smem_per_block: int = 101376,
) -> bool:
    """Return True if ``match`` can lower to the single-kernel FP16/BF16 Tensor Core MMA MLP.

    Supports non-multiple-of-64 hidden widths (such as DeePMD's ``H = 240``, padded to
    ``H_PAD = ((H + 63) // 64) * 64`` with zero-masked padded columns) and wide inputs
    ``D_IN_PAD > H_PAD`` (up to ``512``) whenever shared memory fits ``max_smem_per_block``.
    """
    H = match.hidden_width
    D_IN = match.d_in
    H_PAD = ((H + 63) // 64) * 64
    D_IN_SWZ = ((D_IN + 63) // 64) * 64
    ACT_STRIDE = max(H_PAD, D_IN_SWZ)
    L = len(match.layers)
    if not (1 <= H <= 384 and 1 <= D_IN <= 768 and 64 <= H_PAD <= 384 and 2 <= L <= 6):
        return False
    # Small/medium tiers use (BM=16, BK=32) and (BM=32, BK=32); large tier uses
    # BM in {128, 80, 64, 48} with BK in {32, 16}, so verify both fit opt-in SMEM.
    req_smem_32 = (32 * ACT_STRIDE + 2 * 32 * H_PAD) * 2
    req_smem_48_16 = (48 * ACT_STRIDE + 2 * 16 * H_PAD) * 2
    return max(req_smem_32, req_smem_48_16) <= max_smem_per_block


def emit_fused_fp16_mlp_kernels(
    match: FusedFp32MlpMatch,
    *,
    prefix: str,
    static_offsets: dict[int, int],
    dyn_slot_id: dict[int, int],
    n_sym_id: int,
    max_smem_per_block: int = 101376,
    x_is_fp16: bool = False,
    fp16_acc: bool = False,
    use_bf16: bool = False,
) -> tuple[str, str, str, str, int, int, int]:
    """Emit load-time FP16/BF16 weight packing + single-kernel Tensor Core MMA residual-MLP.

    Uses ``ldmatrix.sync.aligned.m8n8.x4[.trans]`` + ``mma.sync.aligned.m16n8k16``
    (FP32-accumulate for ``fp16`` and ``bf16``, or FP16-accumulate when
    ``fp16_acc=True`` and ``not use_bf16``) with XOR-swizzled bank-conflict-free
    SMEM and ``cp.async`` double-buffered weights to fuse all ``2L`` forward+backward
    GEMMs, SiLU activations, residual connections, and the scalar output head + energy
    reduction into ONE kernel with ZERO intermediate HBM traffic and ZERO cuBLAS
    calls (requires ``sm_80+``).

    Non-multiple-of-64 hidden widths ``H`` are padded to ``H_PAD = ((H + 63) // 64) * 64``
    with padded weights, biases, activations, and backward derivatives strictly zeroed
    so non-linear activations on padded columns never leak into valid outputs or
    gradients. Wide inputs ``D_IN_PAD > H_PAD`` are supported via
    ``ACT_STRIDE = max(H_PAD, ((D_IN + 63) // 64) * 64)`` (64-aligned for bijection
    under XOR swizzling) and chunked layer-0 backward GEMM tiles.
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
    WARPS_N = H_PAD // 64
    ea_ctype = "double" if match.atom_energy_dtype == "float64" else "float"

    # BF16 mma.sync.aligned.m16n8k16 always accumulates in FP32.
    use_f16_acc = fp16_acc and not use_bf16
    el_ty = "__nv_bfloat16" if use_bf16 else "__half"
    el2_ty = "__nv_bfloat162" if use_bf16 else "__half2"
    f_to_el = "__float2bfloat16" if use_bf16 else "__float2half_rn"
    f2_to_el2 = "__float22bfloat162_rn" if use_bf16 else "__float22half2_rn"
    el2_to_f2 = "__bfloat1622float2" if use_bf16 else "__half22float2"
    halves_to_el2 = "__halves2bfloat162" if use_bf16 else "__halves2half2"
    prec_tag = "bf16" if use_bf16 else "f16"
    mma_f32_fn = (
        f"{prefix}mma_m16n8k16_f32_bf16"
        if use_bf16
        else f"{prefix}mma_m16n8k16_f32_f16"
    )

    # Plan mlp_wt_arena layout: W_l ([K_pad_l, H_PAD]) and W_l^T ([H_PAD, H_PAD],
    # or N_CHUNKS_DX contiguous [H_PAD, H_PAD] tiles for layer 0 when D_IN > H_PAD).
    w_f16_offsets: list[int] = []
    wt_f16_offsets: list[int] = []
    wt_tile_bytes = H_PAD * H_PAD * 2
    wt_cursor = 0
    for l_idx, _ly in enumerate(match.layers):
        k_pad = D_IN_PAD if l_idx == 0 else H_PAD
        wt_cursor = (wt_cursor + 255) & ~255
        w_f16_offsets.append(wt_cursor)
        wt_cursor += k_pad * H_PAD * 2
        wt_cursor = (wt_cursor + 255) & ~255
        wt_f16_offsets.append(wt_cursor)
        wt_cursor += (N_CHUNKS_DX if l_idx == 0 else 1) * wt_tile_bytes
    wt_arena_bytes = (wt_cursor + 255) & ~255

    pack_w_kname = f"{prefix}mlp_pack_{prec_tag}_w"
    pack_wt_kname = f"{prefix}mlp_pack_{prec_tag}_wt"
    load_stmts: list[str] = []
    for l_idx, ly in enumerate(match.layers):
        k_in = ly.in_width
        k_pad = D_IN_PAD if l_idx == 0 else H_PAD
        tot_w = k_pad * H_PAD
        tot_wt = H_PAD * H_PAD
        load_stmts.append(
            f"  {pack_w_kname}<<<static_cast<int>(({tot_w} + 255) / 256), 256>>>("
            f"reinterpret_cast<const float*>(ctx->static_arena + {static_offsets[ly.weight_step]}ULL), "
            f"reinterpret_cast<{el_ty}*>(ctx->mlp_wt_arena + {w_f16_offsets[l_idx]}ULL), "
            f"{k_in}, {k_pad}, {H}, {H_PAD});"
        )
        n_chunks = N_CHUNKS_DX if l_idx == 0 else 1
        for nc in range(n_chunks):
            tile_off = wt_f16_offsets[l_idx] + nc * wt_tile_bytes
            load_stmts.append(
                f"  {pack_wt_kname}<<<static_cast<int>(({tot_wt} + 255) / 256), 256>>>("
                f"reinterpret_cast<const float*>(ctx->static_arena + {static_offsets[ly.weight_step]}ULL), "
                f"reinterpret_cast<{el_ty}*>(ctx->mlp_wt_arena + {tile_off}ULL), "
                f"{k_in}, {H}, {H_PAD}, {nc * H_PAD});"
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

    eatom_step = match.atom_energy_step
    has_eatom = eatom_step is not None and eatom_step in dyn_slot_id
    eatom_param = f", {ea_ctype}* __restrict__ out_eatom" if has_eatom else ""
    eatom_ptr = (
        f", reinterpret_cast<{ea_ctype}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[eatom_step]}])"
        if eatom_step is not None and eatom_step in dyn_slot_id
        else ""
    )

    etot_step = match.total_energy_step
    has_etot = etot_step is not None and etot_step in static_offsets
    etot_param = f", {ea_ctype}* __restrict__ out_etotal" if has_etot else ""
    etot_ptr = (
        f"reinterpret_cast<{ea_ctype}*>(ctx->static_arena + {static_offsets[etot_step]}ULL)"
        if etot_step is not None and etot_step in static_offsets
        else ""
    )

    mma_def_code = (
        f"""__device__ __forceinline__ void {prefix}mma_m16n8k16_f32_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}}"""
        if use_bf16
        else f"""__device__ __forceinline__ void {prefix}mma_m16n8k16_f32_f16(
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
__device__ __forceinline__ void {prefix}mma_m16n8k16_f16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{{%0, %1}}, {{%2, %3, %4, %5}}, {{%6, %7}}, {{%0, %1}};\\n"
      : "+r"(d0), "+r"(d1)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}}"""
    )

    ptx_helpers = f"""
__device__ __forceinline__ void {prefix}f16_cp_async_ca_16(void* smem_ptr, const void* glob_ptr) {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
  *reinterpret_cast<float4*>(smem_ptr) = __ldg(reinterpret_cast<const float4*>(glob_ptr));
#endif
}}
__device__ __forceinline__ void {prefix}f16_cp_async_commit() {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\\n" ::);
#endif
}}
template <int N>
__device__ __forceinline__ void {prefix}f16_cp_async_wait() {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\\n" :: "n"(N));
#endif
}}
__device__ __forceinline__ void {prefix}ldmatrix_x4(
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
__device__ __forceinline__ void {prefix}ldmatrix_x4_trans(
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
{mma_def_code}

__global__ void __launch_bounds__(256) {pack_w_kname}(
    const float* __restrict__ src_w, {el_ty}* __restrict__ dst_w, int k_in, int k_pad, int h_real, int h_pad) {{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = k_pad * h_pad;
  if (idx >= total) return;
  const int r = idx / h_pad;
  const int c = idx - r * h_pad;
  dst_w[idx] = (r < k_in && c < h_real)
      ? {f_to_el}(src_w[static_cast<size_t>(r) * h_real + c])
      : {f_to_el}(0.0f);
}}

__global__ void __launch_bounds__(256) {pack_wt_kname}(
    const float* __restrict__ src_w, {el_ty}* __restrict__ dst_wt, int k_in, int h_real, int h_pad, int col_off) {{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = h_pad * h_pad;
  if (idx >= total) return;
  const int r = idx / h_pad;
  const int c = idx - r * h_pad;
  const int gc = col_off + c;
  dst_wt[idx] = (r < h_real && gc < k_in)
      ? {f_to_el}(src_w[static_cast<size_t>(gc) * h_real + r])
      : {f_to_el}(0.0f);
}}
"""

    def _load_vec2_stmt(
        ptr_name: str, off: int, out_var: str, indent: str = "      "
    ) -> tuple[str, str]:
        """Emit safe float2 load for hidden-width static vectors (bounds-checked when H < H_PAD)."""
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

    fwd_blocks: list[str] = []
    for l_idx, ly in enumerate(match.layers):
        k_pad = D_IN_PAD if l_idx == 0 else H_PAD
        b_off = static_offsets[ly.bias_step]
        w_off = w_f16_offsets[l_idx]
        is_last = l_idx == L - 1
        b_decl, b_load = _load_vec2_stmt("b_p", b_off, "bv")
        if use_f16_acc:
            fwd_blocks.append(
                f"  {{ // Fused FP16-acc TC Fwd Layer {l_idx} ({k_pad} -> {H} [pad {H_PAD}])"
            )
            fwd_blocks.append(
                f"    uint32_t acc[MTILES][8][2];\n"
                f"{b_decl}"
                f"    #pragma unroll\n"
                f"    for (int nt = 0; nt < 8; ++nt) {{\n"
                f"{b_load}"
                f"      const uint32_t bh = h2_to_u32({f2_to_el2}(bv));\n"
                f"      #pragma unroll\n"
                f"      for (int mt = 0; mt < MTILES; ++mt) {{ acc[mt][nt][0] = bh; acc[mt][nt][1] = bh; }}\n"
                f"    }}\n"
                f"    run_gemm(reinterpret_cast<const {el_ty}*>(mlp_wt_arena + {w_off}ULL), {k_pad}, acc);"
            )
            z_unpack = (
                "        const float2 z01 = u32_to_f2(acc[mt][nt][0]);\n"
                "        const float2 z23 = u32_to_f2(acc[mt][nt][1]);\n"
                "        const float z0 = z01.x, z1 = z01.y, z2 = z23.x, z3 = z23.y;\n"
            )
        else:
            fwd_blocks.append(
                f"  {{ // Fused {prec_tag.upper()} TC Fwd Layer {l_idx} ({k_pad} -> {H} [pad {H_PAD}])"
            )
            fwd_blocks.append(
                f"    float acc[MTILES][8][4];\n"
                f"{b_decl}"
                f"    #pragma unroll\n"
                f"    for (int nt = 0; nt < 8; ++nt) {{\n"
                f"{b_load}"
                f"      #pragma unroll\n"
                f"      for (int mt = 0; mt < MTILES; ++mt) {{\n"
                f"        acc[mt][nt][0] = bv.x; acc[mt][nt][1] = bv.y; acc[mt][nt][2] = bv.x; acc[mt][nt][3] = bv.y;\n"
                f"      }}\n"
                f"    }}\n"
                f"    run_gemm(reinterpret_cast<const {el_ty}*>(mlp_wt_arena + {w_off}ULL), {k_pad}, acc);"
            )
            z_unpack = "        const float z0 = acc[mt][nt][0], z1 = acc[mt][nt][1], z2 = acc[mt][nt][2], z3 = acc[mt][nt][3];\n"
        fwd_blocks.append("    __syncthreads();")
        if not is_last:
            res_body = (
                f"        const int col0 = wn0 + nt * 8 + t * 2;\n"
                f"        const float2 p0 = {el2_to_f2}(*reinterpret_cast<const {el2_ty}*>(&sm_act[r0_m * {ACT_STRIDE} + swz_h(r0_m, col0)]));\n"
                f"        const float2 p1 = {el2_to_f2}(*reinterpret_cast<const {el2_ty}*>(&sm_act[r1_m * {ACT_STRIDE} + swz_h(r1_m, col0)]));\n"
                if ly.has_residual
                else "        const int col0 = wn0 + nt * 8 + t * 2;\n"
            )
            r0x = " + p0.x" if ly.has_residual else ""
            r0y = " + p0.y" if ly.has_residual else ""
            r1x = " + p1.x" if ly.has_residual else ""
            r1y = " + p1.y" if ly.has_residual else ""
            act4_lowp = (
                emit_mlp_act_cuda_expr(
                    ly.activation, "z0", "y0", "da0", indent="        "
                )
                + emit_mlp_act_cuda_expr(
                    ly.activation, "z1", "y1", "da1", indent="        "
                )
                + emit_mlp_act_cuda_expr(
                    ly.activation, "z2", "y2", "da2", indent="        "
                )
                + emit_mlp_act_cuda_expr(
                    ly.activation, "z3", "y3", "da3", indent="        "
                )
            )
            if H_IS_PADDED:
                # Zero padded columns strictly in both activations and derivatives so non-zero
                # derivatives at z=0 (e.g. dsilu(0)=0.5, dtanh(0)=1.0) never leak into valid columns.
                pad_mask_lines = (
                    f"        const float m0 = (col0 < {H}) ? 1.0f : 0.0f;\n"
                    f"        const float m1 = (col0 + 1 < {H}) ? 1.0f : 0.0f;\n"
                )
                ds_pair0 = "make_float2(m0 * da0, m1 * da1)"
                ds_pair1 = "make_float2(m0 * da2, m1 * da3)"
                act_pair0 = f"make_float2(m0 * (y0{r0x}), m1 * (y1{r0y}))"
                act_pair1 = f"make_float2(m0 * (y2{r1x}), m1 * (y3{r1y}))"
            else:
                pad_mask_lines = ""
                ds_pair0 = "make_float2(da0, da1)"
                ds_pair1 = "make_float2(da2, da3)"
                act_pair0 = f"make_float2(y0{r0x}, y1{r0y})"
                act_pair1 = f"make_float2(y2{r1x}, y3{r1y})"
            fwd_blocks.append(
                f"    #pragma unroll\n"
                f"    for (int mt = 0; mt < MTILES; ++mt) {{\n"
                f"      const int r0_m = row0 + mt * 16;\n"
                f"      const int r1_m = row1 + mt * 16;\n"
                f"      #pragma unroll\n"
                f"      for (int nt = 0; nt < 8; ++nt) {{\n"
                f"{res_body}"
                f"{z_unpack}"
                f"{act4_lowp}"
                f"{pad_mask_lines}"
                f"        ds_reg[{l_idx}][mt][nt][0] = {f2_to_el2}({ds_pair0});\n"
                f"        ds_reg[{l_idx}][mt][nt][1] = {f2_to_el2}({ds_pair1});\n"
                f"        *reinterpret_cast<{el2_ty}*>(&sm_act[r0_m * {ACT_STRIDE} + swz_h(r0_m, col0)]) = {f2_to_el2}({act_pair0});\n"
                f"        *reinterpret_cast<{el2_ty}*>(&sm_act[r1_m * {ACT_STRIDE} + swz_h(r1_m, col0)]) = {f2_to_el2}({act_pair1});\n"
                f"      }}\n"
                f"    }}\n"
                f"    __syncthreads();"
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
            res_body = (
                f"        const int col0 = wn0 + nt * 8 + t * 2;\n"
                f"        const float2 p0 = {el2_to_f2}(*reinterpret_cast<const {el2_ty}*>(&sm_act[r0_m * {ACT_STRIDE} + swz_h(r0_m, col0)]));\n"
                f"        const float2 p1 = {el2_to_f2}(*reinterpret_cast<const {el2_ty}*>(&sm_act[r1_m * {ACT_STRIDE} + swz_h(r1_m, col0)]));\n"
                if ly.has_residual
                else "        const int col0 = wn0 + nt * 8 + t * 2;\n"
            )
            r0x = " + p0.x" if ly.has_residual else ""
            r0y = " + p0.y" if ly.has_residual else ""
            r1x = " + p1.x" if ly.has_residual else ""
            r1y = " + p1.y" if ly.has_residual else ""
            act4_lowp = (
                emit_mlp_act_cuda_expr(
                    ly.activation, "z0", "y0", "da0", indent="        "
                )
                + emit_mlp_act_cuda_expr(
                    ly.activation, "z1", "y1", "da1", indent="        "
                )
                + emit_mlp_act_cuda_expr(
                    ly.activation, "z2", "y2", "da2", indent="        "
                )
                + emit_mlp_act_cuda_expr(
                    ly.activation, "z3", "y3", "da3", indent="        "
                )
            )
            if H_IS_PADDED:
                dz0_expr = f"make_float2((col0 < {H}) ? (wb.x * da0) : 0.0f, (col0 + 1 < {H}) ? (wb.y * da1) : 0.0f)"
                dz1_expr = f"make_float2((col0 < {H}) ? (wb.x * da2) : 0.0f, (col0 + 1 < {H}) ? (wb.y * da3) : 0.0f)"
            else:
                dz0_expr = "make_float2(wb.x * da0, wb.y * da1)"
                dz1_expr = "make_float2(wb.x * da2, wb.y * da3)"
            fwd_blocks.append(
                f"{wo_decl}"
                f"{wb_decl}"
                f"    double* sm_e = reinterpret_cast<double*>(sm_w0);\n"
                f"    #pragma unroll\n"
                f"    for (int mt = 0; mt < MTILES; ++mt) {{\n"
                f"      const int r0_m = row0 + mt * 16;\n"
                f"      const int r1_m = row1 + mt * 16;\n"
                f"      float dot0 = 0.0f, dot1 = 0.0f;\n"
                f"      #pragma unroll\n"
                f"      for (int nt = 0; nt < 8; ++nt) {{\n"
                f"{res_body}"
                f"{wo_load}"
                f"{wb_load}"
                f"{z_unpack}"
                f"{act4_lowp}"
                f"        dot0 = fmaf(y0{r0x}, wo.x, fmaf(y1{r0y}, wo.y, dot0));\n"
                f"        dot1 = fmaf(y2{r1x}, wo.x, fmaf(y3{r1y}, wo.y, dot1));\n"
                f"        *reinterpret_cast<{el2_ty}*>(&sm_act[r0_m * {ACT_STRIDE} + swz_h(r0_m, col0)]) = {f2_to_el2}({dz0_expr});\n"
                f"        *reinterpret_cast<{el2_ty}*>(&sm_act[r1_m * {ACT_STRIDE} + swz_h(r1_m, col0)]) = {f2_to_el2}({dz1_expr});\n"
                f"      }}\n"
                f"      dot0 += __shfl_down_sync(0xffffffffu, dot0, 2, 4);\n"
                f"      dot0 += __shfl_down_sync(0xffffffffu, dot0, 1, 4);\n"
                f"      dot1 += __shfl_down_sync(0xffffffffu, dot1, 2, 4);\n"
                f"      dot1 += __shfl_down_sync(0xffffffffu, dot1, 1, 4);\n"
                f"      if (t == 0) {{\n"
                f"        sm_e[r0_m * {WARPS_N} + warp_n] = static_cast<double>(dot0);\n"
                f"        sm_e[r1_m * {WARPS_N} + warp_n] = static_cast<double>(dot1);\n"
                f"      }}\n"
                f"    }}\n"
                f"    __syncthreads();\n"
                f"    if (tid < ((BM + 31) & ~31)) {{\n"
                f"      double ea_d = 0.0;\n"
                f"      if (tid < valid_m) {{\n"
                f"        const int64_t node_i = blk_m0 + tid;\n"
                f"        double sm_sum = static_cast<double>({b_out_expr});\n"
                f"        #pragma unroll\n"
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
                + "    __syncthreads();"
            )
        fwd_blocks.append("  }")

    bwd_blocks: list[str] = []
    for l_idx in range(L - 1, 0, -1):
        ly = match.layers[l_idx]
        prev_ly = match.layers[l_idx - 1]
        wt_off = wt_f16_offsets[l_idx]
        if use_f16_acc:
            bwd_blocks.append(
                f"  {{ // Fused FP16-acc TC Bwd Layer {l_idx} ({H_PAD} -> {H_PAD})"
            )
            bwd_blocks.append("    uint32_t acc[MTILES][8][2];")
            if ly.has_residual:
                if l_idx == L - 1:
                    wbwd_off = static_offsets[match.w_out_bwd_step]
                    wb_decl, wb_load = _load_vec2_stmt("wb_p", wbwd_off, "wb")
                    bwd_blocks.append(
                        f"{wb_decl}"
                        f"    #pragma unroll\n"
                        f"    for (int nt = 0; nt < 8; ++nt) {{\n"
                        f"{wb_load}"
                        f"      const uint32_t wbh = h2_to_u32({f2_to_el2}(wb));\n"
                        f"      #pragma unroll\n"
                        f"      for (int mt = 0; mt < MTILES; ++mt) {{ acc[mt][nt][0] = wbh; acc[mt][nt][1] = wbh; }}\n"
                        f"    }}"
                    )
                else:
                    bwd_blocks.append(
                        f"    #pragma unroll\n"
                        f"    for (int mt = 0; mt < MTILES; ++mt)\n"
                        f"      #pragma unroll\n"
                        f"      for (int nt = 0; nt < 8; ++nt) {{\n"
                        f"        acc[mt][nt][0] = h2_to_u32(ds_reg[{l_idx}][mt][nt][0]);\n"
                        f"        acc[mt][nt][1] = h2_to_u32(ds_reg[{l_idx}][mt][nt][1]);\n"
                        f"      }}"
                    )
            else:
                bwd_blocks.append(
                    "    #pragma unroll\n"
                    "    for (int mt = 0; mt < MTILES; ++mt)\n"
                    "      #pragma unroll\n"
                    "      for (int nt = 0; nt < 8; ++nt) { acc[mt][nt][0] = 0u; acc[mt][nt][1] = 0u; }"
                )
            if prev_ly.has_residual:
                if H_IS_PADDED:
                    save_skip = (
                        f"        const float2 sk0_f = u32_to_f2(acc[mt][nt][0]);\n"
                        f"        const float2 sk1_f = u32_to_f2(acc[mt][nt][1]);\n"
                        f"        ds_reg[{l_idx - 1}][mt][nt][0] = {f2_to_el2}(make_float2((col0 < {H}) ? sk0_f.x : 0.0f, (col0 + 1 < {H}) ? sk0_f.y : 0.0f));\n"
                        f"        ds_reg[{l_idx - 1}][mt][nt][1] = {f2_to_el2}(make_float2((col0 < {H}) ? sk1_f.x : 0.0f, (col0 + 1 < {H}) ? sk1_f.y : 0.0f));\n"
                    )
                else:
                    save_skip = (
                        f"        ds_reg[{l_idx - 1}][mt][nt][0] = h01;\n"
                        f"        ds_reg[{l_idx - 1}][mt][nt][1] = h23;\n"
                    )
            else:
                save_skip = ""
            bwd_blocks.append(
                f"    run_gemm(reinterpret_cast<const {el_ty}*>(mlp_wt_arena + {wt_off}ULL), {H_PAD}, acc);\n"
                f"    __syncthreads();\n"
                f"    #pragma unroll\n"
                f"    for (int mt = 0; mt < MTILES; ++mt) {{\n"
                f"      const int r0_m = row0 + mt * 16;\n"
                f"      const int r1_m = row1 + mt * 16;\n"
                f"      #pragma unroll\n"
                f"      for (int nt = 0; nt < 8; ++nt) {{\n"
                f"        const __half2 h01 = *reinterpret_cast<const __half2*>(&acc[mt][nt][0]);\n"
                f"        const __half2 h23 = *reinterpret_cast<const __half2*>(&acc[mt][nt][1]);\n"
                f"        const int col0 = wn0 + nt * 8 + t * 2;\n"
                f"        *reinterpret_cast<__half2*>(&sm_act[r0_m * {ACT_STRIDE} + swz_h(r0_m, col0)]) = __hmul2(h01, ds_reg[{l_idx - 1}][mt][nt][0]);\n"
                f"        *reinterpret_cast<__half2*>(&sm_act[r1_m * {ACT_STRIDE} + swz_h(r1_m, col0)]) = __hmul2(h23, ds_reg[{l_idx - 1}][mt][nt][1]);\n"
                f"{save_skip}"
                f"      }}\n"
                f"    }}\n"
                f"    __syncthreads();"
            )
            bwd_blocks.append("  }")
            continue
        bwd_blocks.append(
            f"  {{ // Fused {prec_tag.upper()} TC Bwd Layer {l_idx} ({H_PAD} -> {H_PAD})"
        )
        bwd_blocks.append("    float acc[MTILES][8][4];")
        if ly.has_residual:
            if l_idx == L - 1:
                wbwd_off = static_offsets[match.w_out_bwd_step]
                wb_decl, wb_load = _load_vec2_stmt("wb_p", wbwd_off, "wb")
                bwd_blocks.append(
                    f"{wb_decl}"
                    f"    #pragma unroll\n"
                    f"    for (int nt = 0; nt < 8; ++nt) {{\n"
                    f"{wb_load}"
                    f"      #pragma unroll\n"
                    f"      for (int mt = 0; mt < MTILES; ++mt) {{\n"
                    f"        acc[mt][nt][0] = wb.x; acc[mt][nt][1] = wb.y; acc[mt][nt][2] = wb.x; acc[mt][nt][3] = wb.y;\n"
                    f"      }}\n"
                    f"    }}"
                )
            else:
                bwd_blocks.append(
                    f"    #pragma unroll\n"
                    f"    for (int mt = 0; mt < MTILES; ++mt) {{\n"
                    f"      #pragma unroll\n"
                    f"      for (int nt = 0; nt < 8; ++nt) {{\n"
                    f"        const float2 sk0 = {el2_to_f2}(ds_reg[{l_idx}][mt][nt][0]);\n"
                    f"        const float2 sk1 = {el2_to_f2}(ds_reg[{l_idx}][mt][nt][1]);\n"
                    f"        acc[mt][nt][0] = sk0.x; acc[mt][nt][1] = sk0.y; acc[mt][nt][2] = sk1.x; acc[mt][nt][3] = sk1.y;\n"
                    f"      }}\n"
                    f"    }}"
                )
        else:
            bwd_blocks.append(
                "    #pragma unroll\n"
                "    for (int mt = 0; mt < MTILES; ++mt)\n"
                "      #pragma unroll\n"
                "      for (int nt = 0; nt < 8; ++nt) { acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f; acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f; }"
            )
        if prev_ly.has_residual:
            if H_IS_PADDED:
                save_skip = (
                    f"        ds_reg[{l_idx - 1}][mt][nt][0] = {f2_to_el2}(make_float2((col0 < {H}) ? acc[mt][nt][0] : 0.0f, (col0 + 1 < {H}) ? acc[mt][nt][1] : 0.0f));\n"
                    f"        ds_reg[{l_idx - 1}][mt][nt][1] = {f2_to_el2}(make_float2((col0 < {H}) ? acc[mt][nt][2] : 0.0f, (col0 + 1 < {H}) ? acc[mt][nt][3] : 0.0f));\n"
                )
            else:
                save_skip = (
                    f"        ds_reg[{l_idx - 1}][mt][nt][0] = {f2_to_el2}(make_float2(acc[mt][nt][0], acc[mt][nt][1]));\n"
                    f"        ds_reg[{l_idx - 1}][mt][nt][1] = {f2_to_el2}(make_float2(acc[mt][nt][2], acc[mt][nt][3]));\n"
                )
        else:
            save_skip = ""
        bwd_blocks.append(
            f"    run_gemm(reinterpret_cast<const {el_ty}*>(mlp_wt_arena + {wt_off}ULL), {H_PAD}, acc);\n"
            f"    __syncthreads();\n"
            f"    #pragma unroll\n"
            f"    for (int mt = 0; mt < MTILES; ++mt) {{\n"
            f"      const int r0_m = row0 + mt * 16;\n"
            f"      const int r1_m = row1 + mt * 16;\n"
            f"      #pragma unroll\n"
            f"      for (int nt = 0; nt < 8; ++nt) {{\n"
            f"        const float2 d01 = {el2_to_f2}(ds_reg[{l_idx - 1}][mt][nt][0]);\n"
            f"        const float2 d23 = {el2_to_f2}(ds_reg[{l_idx - 1}][mt][nt][1]);\n"
            f"        const int col0 = wn0 + nt * 8 + t * 2;\n"
            f"        *reinterpret_cast<{el2_ty}*>(&sm_act[r0_m * {ACT_STRIDE} + swz_h(r0_m, col0)]) = "
            f"{f2_to_el2}(make_float2(acc[mt][nt][0] * d01.x, acc[mt][nt][1] * d01.y));\n"
            f"        *reinterpret_cast<{el2_ty}*>(&sm_act[r1_m * {ACT_STRIDE} + swz_h(r1_m, col0)]) = "
            f"{f2_to_el2}(make_float2(acc[mt][nt][2] * d23.x, acc[mt][nt][3] * d23.y));\n"
            f"{save_skip}"
            f"      }}\n"
            f"    }}\n"
            f"    __syncthreads();"
        )
        bwd_blocks.append("  }")

    fp16_kname = (
        f"{prefix}fused_mlp_bf16_mma" if use_bf16 else f"{prefix}fused_mlp_fp16_mma"
    )
    x_load_code = (
        f"""  // Load X[valid_m, D_IN] {prec_tag.upper()} -> sm_act[BM, ACT_STRIDE] with zero-padding to D_IN_PAD.
  const {el_ty}* __restrict__ x_in = reinterpret_cast<const {el_ty}*>(dyn_arena + dyn_off_x);
  constexpr int X_H2 = (BM * {D_IN_PAD}) / 2;
  for (int i = tid; i < X_H2; i += THREADS) {{
    const int m = i / ({D_IN_PAD} / 2);
    const int k2 = (i - m * ({D_IN_PAD} / 2)) * 2;
    {el_ty} h0 = {f_to_el}(0.0f), h1 = {f_to_el}(0.0f);
    if (m < valid_m) {{
      if (k2 < {D_IN}) h0 = __ldg(x_in + (blk_m0 + m) * {D_IN}LL + k2);
      if (k2 + 1 < {D_IN}) h1 = __ldg(x_in + (blk_m0 + m) * {D_IN}LL + k2 + 1);
    }}
    *reinterpret_cast<{el2_ty}*>(&sm_act[m * {ACT_STRIDE} + swz_h(m, k2)]) = {halves_to_el2}(h0, h1);
  }}"""
        if x_is_fp16
        else f"""  // Load X[valid_m, D_IN] FP32 -> sm_act[BM, ACT_STRIDE] {prec_tag.upper()} with zero-padding to D_IN_PAD.
  const float* __restrict__ x_in = reinterpret_cast<const float*>(dyn_arena + dyn_off_x);
  constexpr int X_H2 = (BM * {D_IN_PAD}) / 2;
  for (int i = tid; i < X_H2; i += THREADS) {{
    const int m = i / ({D_IN_PAD} / 2);
    const int k2 = (i - m * ({D_IN_PAD} / 2)) * 2;
    float v0 = 0.0f, v1 = 0.0f;
    if (m < valid_m) {{
      if (k2 < {D_IN}) v0 = __ldg(x_in + (blk_m0 + m) * {D_IN}LL + k2);
      if (k2 + 1 < {D_IN}) v1 = __ldg(x_in + (blk_m0 + m) * {D_IN}LL + k2 + 1);
    }}
    *reinterpret_cast<{el2_ty}*>(&sm_act[m * {ACT_STRIDE} + swz_h(m, k2)]) = {f2_to_el2}(make_float2(v0, v1));
  }}"""
    )
    run_gemm_sig = (
        f"auto run_gemm = [&](const {el_ty}* __restrict__ W, int K_pad, uint32_t acc[MTILES][8][2]) {{"
        if use_f16_acc
        else f"auto run_gemm = [&](const {el_ty}* __restrict__ W, int K_pad, float acc[MTILES][8][4]) {{"
    )
    mma_pair_code = (
        f"""              {prefix}mma_m16n8k16_f16_f16(
                  acc[mt][np * 2 + 0][0], acc[mt][np * 2 + 0][1],
                  a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3], b_buf[bc][0], b_buf[bc][1]);
              {prefix}mma_m16n8k16_f16_f16(
                  acc[mt][np * 2 + 1][0], acc[mt][np * 2 + 1][1],
                  a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3], b_buf[bc][2], b_buf[bc][3]);"""
        if use_f16_acc
        else f"""              {mma_f32_fn}(
                  acc[mt][np * 2 + 0][0], acc[mt][np * 2 + 0][1], acc[mt][np * 2 + 0][2], acc[mt][np * 2 + 0][3],
                  a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3], b_buf[bc][0], b_buf[bc][1]);
              {mma_f32_fn}(
                  acc[mt][np * 2 + 1][0], acc[mt][np * 2 + 1][1], acc[mt][np * 2 + 1][2], acc[mt][np * 2 + 1][3],
                  a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3], b_buf[bc][2], b_buf[bc][3]);"""
    )
    acc_helpers = (
        "  auto h2_to_u32 = [](__half2 h) -> uint32_t { return *reinterpret_cast<uint32_t*>(&h); };\n"
        "  auto u32_to_f2 = [](uint32_t u) -> float2 { return __half22float2(*reinterpret_cast<__half2*>(&u)); };\n"
        if use_f16_acc
        else ""
    )

    # Layer-0 backward: iterate over N_CHUNKS_DX tiles of H_PAD columns so wide inputs
    # D_IN > H_PAD emit complete exact gradients across all D_IN columns.
    bwd0_chunks: list[str] = []
    for nc in range(N_CHUNKS_DX):
        tile_off = wt_f16_offsets[0] + nc * wt_tile_bytes
        col_base = nc * H_PAD
        sync_after = "    __syncthreads();\n" if nc + 1 < N_CHUNKS_DX else ""
        if use_f16_acc:
            bwd0_chunks.append(
                f"""  {{ // Fused FP16-acc TC Bwd Layer 0 chunk {nc}/{N_CHUNKS_DX} ({H_PAD} -> {D_IN})
    uint32_t acc[MTILES][8][2];
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt)
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt) {{ acc[mt][nt][0] = 0u; acc[mt][nt][1] = 0u; }}
    run_gemm(reinterpret_cast<const {el_ty}*>(mlp_wt_arena + {tile_off}ULL), {H_PAD}, acc);
    float* __restrict__ dx_out = reinterpret_cast<float*>(dyn_arena + dyn_off_dx);
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {{
      const int r0_m = row0 + mt * 16;
      const int r1_m = row1 + mt * 16;
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt) {{
        const int col0 = {col_base} + wn0 + nt * 8 + t * 2;
        if (col0 < {D_IN}) {{
          const float2 v01 = u32_to_f2(acc[mt][nt][0]);
          const float2 v23 = u32_to_f2(acc[mt][nt][1]);
          if (r0_m < valid_m) {{
            dx_out[(blk_m0 + r0_m) * {D_IN}LL + col0] = v01.x;
            if (col0 + 1 < {D_IN}) dx_out[(blk_m0 + r0_m) * {D_IN}LL + col0 + 1] = v01.y;
          }}
          if (r1_m < valid_m) {{
            dx_out[(blk_m0 + r1_m) * {D_IN}LL + col0] = v23.x;
            if (col0 + 1 < {D_IN}) dx_out[(blk_m0 + r1_m) * {D_IN}LL + col0 + 1] = v23.y;
          }}
        }}
      }}
    }}
{sync_after}  }}"""
            )
        else:
            bwd0_chunks.append(
                f"""  {{ // Fused {prec_tag.upper()} TC Bwd Layer 0 chunk {nc}/{N_CHUNKS_DX} ({H_PAD} -> {D_IN})
    float acc[MTILES][8][4];
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt)
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt) {{ acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f; acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f; }}
    run_gemm(reinterpret_cast<const {el_ty}*>(mlp_wt_arena + {tile_off}ULL), {H_PAD}, acc);
    float* __restrict__ dx_out = reinterpret_cast<float*>(dyn_arena + dyn_off_dx);
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {{
      const int r0_m = row0 + mt * 16;
      const int r1_m = row1 + mt * 16;
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt) {{
        const int col0 = {col_base} + wn0 + nt * 8 + t * 2;
        if (col0 < {D_IN}) {{
          if (r0_m < valid_m) {{
            dx_out[(blk_m0 + r0_m) * {D_IN}LL + col0] = acc[mt][nt][0];
            if (col0 + 1 < {D_IN}) dx_out[(blk_m0 + r0_m) * {D_IN}LL + col0 + 1] = acc[mt][nt][1];
          }}
          if (r1_m < valid_m) {{
            dx_out[(blk_m0 + r1_m) * {D_IN}LL + col0] = acc[mt][nt][2];
            if (col0 + 1 < {D_IN}) dx_out[(blk_m0 + r1_m) * {D_IN}LL + col0 + 1] = acc[mt][nt][3];
          }}
        }}
      }}
    }}
{sync_after}  }}"""
            )
    bwd0_block = "\n".join(bwd0_chunks)

    fp16_kernel_src = f"""
template <int BM, int WARPS_M, int BK, int MTILES = 1>
__global__ void __launch_bounds__(WARPS_M * {WARPS_N} * 32) {fp16_kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    const uint8_t* __restrict__ mlp_wt_arena,
    uint8_t* __restrict__ dyn_arena,
    size_t dyn_off_x,
    size_t dyn_off_dx{e_bias_param}{eatom_param}{etot_param}) {{
  constexpr int THREADS = WARPS_M * {WARPS_N} * 32;
  extern __shared__ {el_ty} sm_16[];
  {el_ty}* sm_act = sm_16;
  {el_ty}* sm_w0 = sm_act + BM * {ACT_STRIDE};
  {el_ty}* sm_w1 = sm_w0 + BK * {H_PAD};

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp / {WARPS_N};
  const int warp_n = warp - warp_m * {WARPS_N};
  const int wm0 = warp_m * (MTILES * 16);
  const int wn0 = warp_n * 64;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row0 = wm0 + g;
  const int row1 = wm0 + g + 8;
  const int64_t blk_m0 = static_cast<int64_t>(blockIdx.x) * BM;
  const int valid_m = static_cast<int>(min(static_cast<int64_t>(BM), n_nodes - blk_m0));
  if (valid_m <= 0) return;

  auto swz_h = [](int row, int col) -> int {{
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
  }};

{x_load_code}
  __syncthreads();

  {run_gemm_sig}
    constexpr int W_C8 = (BK * {H_PAD}) / 8;
    auto issue_w = [&](int kb, {el_ty}* dst) {{
      for (int i = tid; i < W_C8; i += THREADS) {{
        const int kk = i / {H_PAD // 8};
        const int c8 = i - kk * {H_PAD // 8};
        const int gk = kb + kk;
        {el_ty}* dp = dst + kk * {H_PAD} + ((c8 ^ (kk & 7)) << 3);
        if (gk < K_pad) {{
          {prefix}f16_cp_async_ca_16(dp, W + static_cast<size_t>(gk) * {H_PAD} + c8 * 8);
        }} else {{
          *reinterpret_cast<float4*>(dp) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }}
      }}
      {prefix}f16_cp_async_commit();
    }};

    issue_w(0, sm_w0);
    {prefix}f16_cp_async_wait<0>();
    __syncthreads();

    const int a_r_base = wm0 + (lane & 15);
    const int a_c_off = (lane >> 4) << 3;
    const int b_m_idx = lane >> 3;
    const int b_k_off = ((b_m_idx & 1) << 3) + (lane & 7);
    const int b_n_off = (b_m_idx >> 1) << 3;

    int cur = 0;
    for (int kb = 0; kb < K_pad; kb += BK) {{
      {el_ty}* sw_cur = cur ? sm_w1 : sm_w0;
      {el_ty}* sw_nxt = cur ? sm_w0 : sm_w1;
      if (kb + BK < K_pad) issue_w(kb + BK, sw_nxt);

      #pragma unroll
      for (int kk = 0; kk < BK; kk += 16) {{
        if (kb + kk < K_pad) {{
          uint32_t a_reg[MTILES][4];
          #pragma unroll
          for (int mt = 0; mt < MTILES; ++mt) {{
            const int a_r = a_r_base + mt * 16;
            {prefix}ldmatrix_x4(a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3], &sm_act[a_r * {ACT_STRIDE} + swz_h(a_r, kb + kk + a_c_off)]);
          }}
          uint32_t b_buf[2][4];
          const int b_k = kk + b_k_off;
          {prefix}ldmatrix_x4_trans(b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3], &sw_cur[b_k * {H_PAD} + swz_h(b_k, wn0 + b_n_off)]);
          #pragma unroll
          for (int np = 0; np < 4; ++np) {{
            const int bc = np & 1;
            const int bn = bc ^ 1;
            if (np + 1 < 4) {{
              const int b_n_nxt = wn0 + (np + 1) * 16 + b_n_off;
              {prefix}ldmatrix_x4_trans(b_buf[bn][0], b_buf[bn][1], b_buf[bn][2], b_buf[bn][3], &sw_cur[b_k * {H_PAD} + swz_h(b_k, b_n_nxt)]);
            }}
            #pragma unroll
            for (int mt = 0; mt < MTILES; ++mt) {{
{mma_pair_code}
            }}
          }}
        }}
      }}
      if (kb + BK < K_pad) {{
        {prefix}f16_cp_async_wait<0>();
        __syncthreads();
        cur ^= 1;
      }}
    }}
  }};

{acc_helpers}  {el2_ty} ds_reg[{L - 1}][MTILES][8][2];
{chr(10).join(fwd_blocks)}
{chr(10).join(bwd_blocks)}
{bwd0_block}
}}
"""

    def _smem_bytes(bm: int, bk: int) -> int:
        return (bm * ACT_STRIDE + 2 * bk * H_PAD) * 2

    # Multi-M-tile / wave-balanced Tensor Core dispatch for large N (>6144),
    # sizing SMEM dynamically for ACT_STRIDE = max(H_PAD, D_IN_SWZ).
    smem_16 = _smem_bytes(16, 32)
    smem_32 = _smem_bytes(32, 32)
    thr_16 = 1 * WARPS_N * 32
    thr_32 = 2 * WARPS_N * 32
    if 4 * WARPS_N * 32 <= 384 and _smem_bytes(128, 32) <= max_smem_per_block:
        bm_lg, wm_lg, bk_lg, mt_lg = 128, 4, 32, 2
    elif 5 * WARPS_N * 32 <= 1024 and (
        _smem_bytes(80, 32 if use_f16_acc else 16) <= max_smem_per_block
    ):
        bm_lg, wm_lg, bk_lg, mt_lg = 80, 5, (32 if use_f16_acc else 16), 1
    elif _smem_bytes(64, 32) <= max_smem_per_block:
        bm_lg, wm_lg, bk_lg, mt_lg = 64, 4, 32, 1
    elif _smem_bytes(64, 16) <= max_smem_per_block:
        bm_lg, wm_lg, bk_lg, mt_lg = 64, 4, 16, 1
    else:
        bm_lg, wm_lg, bk_lg, mt_lg = 48, 3, 16, 1
    smem_lg = _smem_bytes(bm_lg, bk_lg)
    thr_lg = wm_lg * WARPS_N * 32

    create_setup = "\n".join(
        [
            f"  cudaFuncSetAttribute({fp16_kname}<16, 1, 32, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem_16});",
            f"  cudaFuncSetAttribute({fp16_kname}<32, 2, 32, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem_32});",
            f"  cudaFuncSetAttribute({fp16_kname}<{bm_lg}, {wm_lg}, {bk_lg}, {mt_lg}>, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem_lg});",
        ]
    )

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
    eval_launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{n_sym_id}];
{etot_zero_stmt}    if (n_nodes > 0) {{
      if (n_nodes <= 1536) {{
        {fp16_kname}<16, 1, 32, 1><<<static_cast<int>((n_nodes + 15LL) / 16LL), {thr_16}, {smem_16}, stream>>>({k_args});
      }} else if (n_nodes <= 6144) {{
        {fp16_kname}<32, 2, 32, 1><<<static_cast<int>((n_nodes + 31LL) / 32LL), {thr_32}, {smem_32}, stream>>>({k_args});
      }} else {{
        {fp16_kname}<{bm_lg}, {wm_lg}, {bk_lg}, {mt_lg}><<<static_cast<int>((n_nodes + {bm_lg - 1}LL) / {bm_lg}LL), {thr_lg}, {smem_lg}, stream>>>({k_args});
      }}
    }}
  }}"""

    return (
        ptx_helpers + fp16_kernel_src,
        create_setup,
        "\n".join(load_stmts),
        eval_launch,
        wt_arena_bytes,
        0,
        H_PAD,
    )


def can_emit_fused_fp8_mlp(
    match: FusedFp32MlpMatch,
    *,
    max_smem_per_block: int = 101376,
) -> bool:
    """Return True if ``match`` can lower to the single-kernel FP8 (e4m3) Tensor Core MMA MLP.

    Requires Ada / Hopper / Blackwell (``sm_89+``) for
    ``mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32``. Supports arbitrary
    hidden widths ``1 <= H <= 256`` (padded to 64), wide inputs up to 512, and
    ``2 <= L <= 6`` layers with conservative FP32 accumulation and dynamic
    per-block FP8 activation scaling.
    """
    H = match.hidden_width
    L = len(match.layers)
    H_PAD = ((H + 63) // 64) * 64
    D_IN_SWZ = ((match.d_in + 63) // 64) * 64
    ACT_STRIDE = max(H_PAD, D_IN_SWZ)
    if not (1 <= H <= 256 and 2 <= L <= 6 and D_IN_SWZ <= 512):
        return False
    # 1 byte per FP8 element: sm_act[BM, ACT_STRIDE] + 2 * sm_w[H_PAD, BK=64]
    # plus 64 bytes reserved for static __shared__ sm_amax_bits (sm_e aliases sm_w0).
    smem_need = 64 * ACT_STRIDE + 2 * H_PAD * 64 + 64
    return smem_need <= max_smem_per_block


def emit_fused_fp8_mlp_kernels(
    match: FusedFp32MlpMatch,
    *,
    prefix: str,
    static_offsets: dict[int, int],
    dyn_slot_id: dict[int, int],
    n_sym_id: int,
    max_smem_per_block: int = 101376,
    x_is_bf16: bool = False,
) -> tuple[str, str, str, str, int, int, int]:
    """Emit load-time FP8 (e4m3) N-major weight packing + single-kernel FP8 TC MMA residual-MLP.

    Uses ``ldmatrix.sync.aligned.m8n8.x4.shared.b16`` (no transpose needed because
    weights are packed N-major) + ``mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32``
    (FP32 accumulation) with per-layer weight scaling and dynamic per-block activation
    scaling to achieve 2x Tensor Core K-throughput and 2x lower weight/SMEM bandwidth
    on Ada (``sm_89``), Hopper (``sm_90``), and Blackwell (``sm_120``) GPUs.
    """
    H = match.hidden_width
    H_PAD = ((H + 63) // 64) * 64
    H_IS_PADDED = H != H_PAD
    L = len(match.layers)
    D_IN = match.d_in
    D_IN_PAD = ((D_IN + 31) // 32) * 32
    D_IN_SWZ = ((D_IN + 63) // 64) * 64
    ACT_STRIDE = max(H_PAD, D_IN_SWZ)
    N_CHUNKS_DX = (D_IN + H_PAD - 1) // H_PAD
    WARPS_N = H_PAD // 64
    ea_ctype = "double" if match.atom_energy_dtype == "float64" else "float"

    # Plan mlp_wt_arena layout:
    # - Per-layer N-major FP8 weights W_l ([H_PAD, K_pad_l])
    # - Per-layer N-major FP8 backward weights W_l^T ([H_PAD, H_PAD], or N_CHUNKS_DX tiles for l=0)
    # - Trailing float[L] per-layer weight scale table (256-byte aligned)
    w_fp8_offsets: list[int] = []
    wt_fp8_offsets: list[int] = []
    wt_arena_bytes = 0
    for l_idx in range(L):
        k_pad = D_IN_PAD if l_idx == 0 else H_PAD
        wt_arena_bytes = (wt_arena_bytes + 255) & ~255
        w_fp8_offsets.append(wt_arena_bytes)
        wt_arena_bytes += H_PAD * k_pad
    for l_idx in range(L):
        wt_arena_bytes = (wt_arena_bytes + 255) & ~255
        wt_fp8_offsets.append(wt_arena_bytes)
        n_tiles = N_CHUNKS_DX if l_idx == 0 else 1
        wt_arena_bytes += n_tiles * H_PAD * H_PAD
    wt_arena_bytes = (wt_arena_bytes + 255) & ~255
    w_scales_off = wt_arena_bytes
    wt_arena_bytes += L * 4

    wscale_kname = f"{prefix}fp8_compute_wscale"
    pack_w_kname = f"{prefix}pack_mlp_w_fp8_nmajor"
    pack_wt_kname = f"{prefix}pack_mlp_wt_fp8_nmajor"
    fp8_kname = f"{prefix}fused_mlp_fp8_mma"

    load_stmts: list[str] = []
    for l_idx, ly in enumerate(match.layers):
        src_off = static_offsets[ly.weight_step]
        k_in = ly.in_width
        k_pad = D_IN_PAD if l_idx == 0 else H_PAD
        n_src = k_in * H
        load_stmts.append(
            f"  {wscale_kname}<<<1, 256>>>("
            f"reinterpret_cast<const float*>(ctx->static_arena + {src_off}ULL), "
            f"{n_src}, reinterpret_cast<float*>(ctx->mlp_wt_arena + {w_scales_off + l_idx * 4}ULL));"
        )
        n_w = H_PAD * k_pad
        load_stmts.append(
            f"  {pack_w_kname}<<<{(n_w + 255) // 256}, 256>>>("
            f"reinterpret_cast<const float*>(ctx->static_arena + {src_off}ULL), "
            f"reinterpret_cast<const float*>(ctx->mlp_wt_arena + {w_scales_off + l_idx * 4}ULL), "
            f"reinterpret_cast<uint8_t*>(ctx->mlp_wt_arena + {w_fp8_offsets[l_idx]}ULL), "
            f"{k_in}, {k_pad}, {H}, {H_PAD});"
        )
        n_tiles = N_CHUNKS_DX if l_idx == 0 else 1
        n_wt = H_PAD * H_PAD
        for nc in range(n_tiles):
            tile_off = wt_fp8_offsets[l_idx] + nc * H_PAD * H_PAD
            load_stmts.append(
                f"  {pack_wt_kname}<<<{(n_wt + 255) // 256}, 256>>>("
                f"reinterpret_cast<const float*>(ctx->static_arena + {src_off}ULL), "
                f"reinterpret_cast<const float*>(ctx->mlp_wt_arena + {w_scales_off + l_idx * 4}ULL), "
                f"reinterpret_cast<uint8_t*>(ctx->mlp_wt_arena + {tile_off}ULL), "
                f"{k_in}, {H}, {H_PAD}, {nc * H_PAD});"
            )

    b_out_expr = (
        f"__ldg(reinterpret_cast<const float*>(static_arena + {static_offsets[match.b_out_step]}ULL))"
        if match.b_out_step is not None
        else "0.0f"
    )
    e_bias_step = match.e_bias_step
    eatom_step = match.atom_energy_step
    etot_step = match.total_energy_step
    has_e_bias = e_bias_step is not None
    has_eatom = eatom_step is not None and eatom_step in dyn_slot_id
    has_etot = etot_step is not None and etot_step in static_offsets
    e_bias_param = f", const {ea_ctype}* __restrict__ e_bias" if has_e_bias else ""
    e_bias_ptr = (
        f", reinterpret_cast<const {ea_ctype}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[e_bias_step]}])"
        if e_bias_step is not None
        else ""
    )
    eatom_param = f", {ea_ctype}* __restrict__ out_eatom" if has_eatom else ""
    eatom_ptr = (
        f", reinterpret_cast<{ea_ctype}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[eatom_step]}])"
        if eatom_step is not None and eatom_step in dyn_slot_id
        else ""
    )
    etot_param = f", {ea_ctype}* __restrict__ out_etot" if has_etot else ""
    etot_ptr = (
        f"reinterpret_cast<{ea_ctype}*>(ctx->static_arena + {static_offsets[etot_step]}ULL)"
        if etot_step is not None and etot_step in static_offsets
        else ""
    )
    w_out_off = static_offsets[match.w_out_step]
    w_out_bwd_off = static_offsets[match.w_out_bwd_step]

    ptx_helpers = f"""
__device__ __forceinline__ void {prefix}fp8_cp_async_ca_16(void* smem_ptr, const void* glob_ptr) {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
  *reinterpret_cast<float4*>(smem_ptr) = __ldg(reinterpret_cast<const float4*>(glob_ptr));
#endif
}}
__device__ __forceinline__ void {prefix}fp8_cp_async_commit() {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\\n" ::);
#endif
}}
template <int N>
__device__ __forceinline__ void {prefix}fp8_cp_async_wait() {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\\n" :: "n"(N));
#endif
}}
__device__ __forceinline__ void {prefix}fp8_ldmatrix_x4(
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
__device__ __forceinline__ void {prefix}mma_m16n8k32_f32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__)
#error "FP8 e4m3 MMA requires sm_89 or newer; compile fatbins targeting < sm_89 with bf16/fp16"
#endif
}}
__device__ __forceinline__ uint8_t {prefix}f32_to_fp8_e4m3(float v) {{
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}}
__device__ __forceinline__ float {prefix}fp8_e4m3_to_f32(uint8_t b) {{
  return static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(&b));
}}

__global__ void __launch_bounds__(256) {wscale_kname}(
    const float* __restrict__ src_w, int n_elems, float* __restrict__ out_scale) {{
  __shared__ float sm_max[256];
  float mx = 0.0f;
  for (int i = threadIdx.x; i < n_elems; i += 256) {{
    mx = fmaxf(mx, fabsf(src_w[i]));
  }}
  sm_max[threadIdx.x] = mx;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {{
    if (threadIdx.x < s) sm_max[threadIdx.x] = fmaxf(sm_max[threadIdx.x], sm_max[threadIdx.x + s]);
    __syncthreads();
  }}
  if (threadIdx.x == 0) {{
    out_scale[0] = fmaxf(sm_max[0], 1e-6f) * (1.0f / 240.0f);
  }}
}}

// Pack W[k_in, h_real] row-major FP32 -> N-major [h_pad, k_pad] FP8 (e4m3).
__global__ void __launch_bounds__(256) {pack_w_kname}(
    const float* __restrict__ src_w,
    const float* __restrict__ scale_p,
    uint8_t* __restrict__ dst_w,
    int k_in, int k_pad, int h_real, int h_pad) {{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = h_pad * k_pad;
  if (idx >= total) return;
  const int n = idx / k_pad;
  const int k = idx - n * k_pad;
  const float inv_s = 1.0f / scale_p[0];
  dst_w[idx] = (k < k_in && n < h_real)
      ? {prefix}f32_to_fp8_e4m3(src_w[static_cast<size_t>(k) * h_real + n] * inv_s)
      : static_cast<uint8_t>(0);
}}

// Pack W^T[h_real, k_in] -> N-major [h_pad, h_pad] FP8 chunk at column offset col_off.
__global__ void __launch_bounds__(256) {pack_wt_kname}(
    const float* __restrict__ src_w,
    const float* __restrict__ scale_p,
    uint8_t* __restrict__ dst_wt,
    int k_in, int h_real, int h_pad, int col_off) {{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = h_pad * h_pad;
  if (idx >= total) return;
  const int n = idx / h_pad;
  const int k = idx - n * h_pad;
  const int gn = col_off + n;
  const float inv_s = 1.0f / scale_p[0];
  dst_wt[idx] = (k < h_real && gn < k_in)
      ? {prefix}f32_to_fp8_e4m3(src_w[static_cast<size_t>(gn) * h_real + k] * inv_s)
      : static_cast<uint8_t>(0);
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

    fwd_blocks: list[str] = []
    for l_idx, ly in enumerate(match.layers):
        k_pad = D_IN_PAD if l_idx == 0 else H_PAD
        b_off = static_offsets[ly.bias_step]
        w_off = w_fp8_offsets[l_idx]
        is_last = l_idx == L - 1
        b_decl, b_load = _load_vec2_stmt("b_p", b_off, "bv")
        fwd_blocks.append(
            f"  {{ // Fused FP8 (e4m3) TC Fwd Layer {l_idx} ({k_pad} -> {H} [pad {H_PAD}])"
        )
        fwd_blocks.append(
            f"    float acc[MTILES][8][4];\n"
            f"    #pragma unroll\n"
            f"    for (int mt = 0; mt < MTILES; ++mt)\n"
            f"      #pragma unroll\n"
            f"      for (int nt = 0; nt < 8; ++nt) {{ acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f; acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f; }}\n"
            f"    run_gemm(reinterpret_cast<const uint8_t*>(mlp_wt_arena + {w_off}ULL), {k_pad}, acc);\n"
            f"    const float sc_l = a_scale * __ldg(w_scales + {l_idx});\n"
            f"    __syncthreads();"
        )
        if not is_last:
            res_body = (
                f"        const int col0 = wn0 + nt * 8 + t * 2;\n"
                f"        const float p0x = a_scale * {prefix}fp8_e4m3_to_f32(sm_act[r0_m * {ACT_STRIDE} + swz_b(r0_m, col0)]);\n"
                f"        const float p0y = a_scale * {prefix}fp8_e4m3_to_f32(sm_act[r0_m * {ACT_STRIDE} + swz_b(r0_m, col0 + 1)]);\n"
                f"        const float p1x = a_scale * {prefix}fp8_e4m3_to_f32(sm_act[r1_m * {ACT_STRIDE} + swz_b(r1_m, col0)]);\n"
                f"        const float p1y = a_scale * {prefix}fp8_e4m3_to_f32(sm_act[r1_m * {ACT_STRIDE} + swz_b(r1_m, col0 + 1)]);\n"
                if ly.has_residual
                else "        const int col0 = wn0 + nt * 8 + t * 2;\n"
            )
            r0x = " + p0x" if ly.has_residual else ""
            r0y = " + p0y" if ly.has_residual else ""
            r1x = " + p1x" if ly.has_residual else ""
            r1y = " + p1y" if ly.has_residual else ""
            m_decl = (
                f"        const float m0 = (col0 < {H}) ? 1.0f : 0.0f;\n"
                f"        const float m1 = (col0 + 1 < {H}) ? 1.0f : 0.0f;\n"
                if H_IS_PADDED
                else "        constexpr float m0 = 1.0f, m1 = 1.0f;\n"
            )
            act4_fp8 = (
                emit_mlp_act_cuda_expr(
                    ly.activation, "z0", "y0", "da0", indent="        ", fast_rcp=True
                )
                + emit_mlp_act_cuda_expr(
                    ly.activation, "z1", "y1", "da1", indent="        ", fast_rcp=True
                )
                + emit_mlp_act_cuda_expr(
                    ly.activation, "z2", "y2", "da2", indent="        ", fast_rcp=True
                )
                + emit_mlp_act_cuda_expr(
                    ly.activation, "z3", "y3", "da3", indent="        ", fast_rcp=True
                )
            )
            fwd_blocks.append(
                f"{b_decl}"
                f"    float local_amax = 0.0f;\n"
                f"    #pragma unroll\n"
                f"    for (int mt = 0; mt < MTILES; ++mt) {{\n"
                f"      const int r0_m = row0 + mt * 16;\n"
                f"      const int r1_m = row1 + mt * 16;\n"
                f"      #pragma unroll\n"
                f"      for (int nt = 0; nt < 8; ++nt) {{\n"
                f"{b_load}"
                f"        const float z0 = fmaf(acc[mt][nt][0], sc_l, bv.x);\n"
                f"        const float z1 = fmaf(acc[mt][nt][1], sc_l, bv.y);\n"
                f"        const float z2 = fmaf(acc[mt][nt][2], sc_l, bv.x);\n"
                f"        const float z3 = fmaf(acc[mt][nt][3], sc_l, bv.y);\n"
                f"{act4_fp8}"
                f"{res_body}"
                f"{m_decl}"
                f"        ds_reg[{l_idx}][mt][nt][0] = __float22half2_rn(make_float2(m0 * da0, m1 * da1));\n"
                f"        ds_reg[{l_idx}][mt][nt][1] = __float22half2_rn(make_float2(m0 * da2, m1 * da3));\n"
                f"        const float o0 = (r0_m < valid_m) ? (m0 * (y0{r0x})) : 0.0f;\n"
                f"        const float o1 = (r0_m < valid_m) ? (m1 * (y1{r0y})) : 0.0f;\n"
                f"        const float o2 = (r1_m < valid_m) ? (m0 * (y2{r1x})) : 0.0f;\n"
                f"        const float o3 = (r1_m < valid_m) ? (m1 * (y3{r1y})) : 0.0f;\n"
                f"        acc[mt][nt][0] = o0; acc[mt][nt][1] = o1; acc[mt][nt][2] = o2; acc[mt][nt][3] = o3;\n"
                f"        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3))));\n"
                f"      }}\n"
                f"    }}\n"
                f"    a_scale = reduce_blk_scale(local_amax);\n"
                f"    const float inv_a = 1.0f / a_scale;\n"
                f"    #pragma unroll\n"
                f"    for (int mt = 0; mt < MTILES; ++mt) {{\n"
                f"      const int r0_m = row0 + mt * 16;\n"
                f"      const int r1_m = row1 + mt * 16;\n"
                f"      #pragma unroll\n"
                f"      for (int nt = 0; nt < 8; ++nt) {{\n"
                f"        const int col0 = wn0 + nt * 8 + t * 2;\n"
                f"        sm_act[r0_m * {ACT_STRIDE} + swz_b(r0_m, col0)] = {prefix}f32_to_fp8_e4m3(acc[mt][nt][0] * inv_a);\n"
                f"        sm_act[r0_m * {ACT_STRIDE} + swz_b(r0_m, col0 + 1)] = {prefix}f32_to_fp8_e4m3(acc[mt][nt][1] * inv_a);\n"
                f"        sm_act[r1_m * {ACT_STRIDE} + swz_b(r1_m, col0)] = {prefix}f32_to_fp8_e4m3(acc[mt][nt][2] * inv_a);\n"
                f"        sm_act[r1_m * {ACT_STRIDE} + swz_b(r1_m, col0 + 1)] = {prefix}f32_to_fp8_e4m3(acc[mt][nt][3] * inv_a);\n"
                f"      }}\n"
                f"    }}\n"
                f"    __syncthreads();"
            )
        else:
            res_tail = (
                f"        const int col0 = wn0 + nt * 8 + t * 2;\n"
                f"        const float p0x = a_scale * {prefix}fp8_e4m3_to_f32(sm_act[r0_m * {ACT_STRIDE} + swz_b(r0_m, col0)]);\n"
                f"        const float p0y = a_scale * {prefix}fp8_e4m3_to_f32(sm_act[r0_m * {ACT_STRIDE} + swz_b(r0_m, col0 + 1)]);\n"
                f"        const float p1x = a_scale * {prefix}fp8_e4m3_to_f32(sm_act[r1_m * {ACT_STRIDE} + swz_b(r1_m, col0)]);\n"
                f"        const float p1y = a_scale * {prefix}fp8_e4m3_to_f32(sm_act[r1_m * {ACT_STRIDE} + swz_b(r1_m, col0 + 1)]);\n"
                if ly.has_residual
                else "        const int col0 = wn0 + nt * 8 + t * 2;\n"
            )
            r0x = " + p0x" if ly.has_residual else ""
            r0y = " + p0y" if ly.has_residual else ""
            r1x = " + p1x" if ly.has_residual else ""
            r1y = " + p1y" if ly.has_residual else ""
            m_decl = (
                f"        const float m0 = (col0 < {H}) ? 1.0f : 0.0f;\n"
                f"        const float m1 = (col0 + 1 < {H}) ? 1.0f : 0.0f;\n"
                if H_IS_PADDED
                else "        constexpr float m0 = 1.0f, m1 = 1.0f;\n"
            )
            wo_decl, wo_load = _load_vec2_stmt("wo_p", w_out_off, "wov")
            wb_decl, wb_load = _load_vec2_stmt("wb_p", w_out_bwd_off, "wbv")
            b_add_r0 = (
                f"          if (r0_m < valid_m) e0 += static_cast<{ea_ctype}>({b_out_expr}) + e_bias[blk_m0 + r0_m];\n"
                if has_e_bias
                else f"          if (r0_m < valid_m) e0 += static_cast<{ea_ctype}>({b_out_expr});\n"
            )
            b_add_r1 = (
                f"          if (r1_m < valid_m) e1 += static_cast<{ea_ctype}>({b_out_expr}) + e_bias[blk_m0 + r1_m];\n"
                if has_e_bias
                else f"          if (r1_m < valid_m) e1 += static_cast<{ea_ctype}>({b_out_expr});\n"
            )
            store_ea_r0 = (
                "          if (r0_m < valid_m) out_eatom[blk_m0 + r0_m] = e0;\n"
                if has_eatom
                else ""
            )
            store_ea_r1 = (
                "          if (r1_m < valid_m) out_eatom[blk_m0 + r1_m] = e1;\n"
                if has_eatom
                else ""
            )
            store_et_r0 = (
                "          if (r0_m < valid_m) atomicAdd(out_etot, e0);\n"
                if has_etot
                else ""
            )
            store_et_r1 = (
                "          if (r1_m < valid_m) atomicAdd(out_etot, e1);\n"
                if has_etot
                else ""
            )
            sm_e_block = (
                f"    {ea_ctype}* sm_e = reinterpret_cast<{ea_ctype}*>(sm_w0);\n"
                if WARPS_N > 1
                else ""
            )
            e_reduce_code = (
                f"      if (t == 0) {{\n"
                f"        sm_e[r0_m * {WARPS_N} + warp_n] = static_cast<{ea_ctype}>(ep0);\n"
                f"        sm_e[r1_m * {WARPS_N} + warp_n] = static_cast<{ea_ctype}>(ep1);\n"
                f"      }}\n"
                if WARPS_N > 1
                else f"      if (t == 0) {{\n"
                f"        {ea_ctype} e0 = static_cast<{ea_ctype}>(ep0);\n"
                f"        {ea_ctype} e1 = static_cast<{ea_ctype}>(ep1);\n"
                f"{b_add_r0}{b_add_r1}{store_ea_r0}{store_ea_r1}{store_et_r0}{store_et_r1}"
                f"      }}\n"
            )
            e_finish_code = (
                f"    __syncthreads();\n"
                f"    if (warp_n == 0 && t == 0) {{\n"
                f"      #pragma unroll\n"
                f"      for (int mt = 0; mt < MTILES; ++mt) {{\n"
                f"        const int r0_m = row0 + mt * 16;\n"
                f"        const int r1_m = row1 + mt * 16;\n"
                f"        {ea_ctype} e0 = static_cast<{ea_ctype}>(0), e1 = static_cast<{ea_ctype}>(0);\n"
                f"        #pragma unroll\n"
                f"        for (int wn = 0; wn < {WARPS_N}; ++wn) {{ e0 += sm_e[r0_m * {WARPS_N} + wn]; e1 += sm_e[r1_m * {WARPS_N} + wn]; }}\n"
                f"{b_add_r0}{b_add_r1}{store_ea_r0}{store_ea_r1}{store_et_r0}{store_et_r1}"
                f"      }}\n"
                f"    }}\n"
                if WARPS_N > 1
                else ""
            )
            act4_fp8 = (
                emit_mlp_act_cuda_expr(
                    ly.activation, "z0", "y0", "da0", indent="        ", fast_rcp=True
                )
                + emit_mlp_act_cuda_expr(
                    ly.activation, "z1", "y1", "da1", indent="        ", fast_rcp=True
                )
                + emit_mlp_act_cuda_expr(
                    ly.activation, "z2", "y2", "da2", indent="        ", fast_rcp=True
                )
                + emit_mlp_act_cuda_expr(
                    ly.activation, "z3", "y3", "da3", indent="        ", fast_rcp=True
                )
            )
            fwd_blocks.append(
                f"{b_decl}{wo_decl}{wb_decl}{sm_e_block}"
                f"    float local_amax = 0.0f;\n"
                f"    #pragma unroll\n"
                f"    for (int mt = 0; mt < MTILES; ++mt) {{\n"
                f"      const int r0_m = row0 + mt * 16;\n"
                f"      const int r1_m = row1 + mt * 16;\n"
                f"      float ep0 = 0.0f, ep1 = 0.0f;\n"
                f"      #pragma unroll\n"
                f"      for (int nt = 0; nt < 8; ++nt) {{\n"
                f"{b_load}{wo_load}{wb_load}"
                f"        const float z0 = fmaf(acc[mt][nt][0], sc_l, bv.x);\n"
                f"        const float z1 = fmaf(acc[mt][nt][1], sc_l, bv.y);\n"
                f"        const float z2 = fmaf(acc[mt][nt][2], sc_l, bv.x);\n"
                f"        const float z3 = fmaf(acc[mt][nt][3], sc_l, bv.y);\n"
                f"{act4_fp8}"
                f"{res_tail}"
                f"{m_decl}"
                f"        ep0 = fmaf(m0 * (y0{r0x}), wov.x, fmaf(m1 * (y1{r0y}), wov.y, ep0));\n"
                f"        ep1 = fmaf(m0 * (y2{r1x}), wov.x, fmaf(m1 * (y3{r1y}), wov.y, ep1));\n"
                f"        const float dz0 = (r0_m < valid_m) ? (m0 * wbv.x * da0) : 0.0f;\n"
                f"        const float dz1 = (r0_m < valid_m) ? (m1 * wbv.y * da1) : 0.0f;\n"
                f"        const float dz2 = (r1_m < valid_m) ? (m0 * wbv.x * da2) : 0.0f;\n"
                f"        const float dz3 = (r1_m < valid_m) ? (m1 * wbv.y * da3) : 0.0f;\n"
                f"        acc[mt][nt][0] = dz0; acc[mt][nt][1] = dz1; acc[mt][nt][2] = dz2; acc[mt][nt][3] = dz3;\n"
                f"        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(dz0), fabsf(dz1)), fmaxf(fabsf(dz2), fabsf(dz3))));\n"
                f"      }}\n"
                f"      ep0 += __shfl_xor_sync(0xffffffffu, ep0, 1);\n"
                f"      ep0 += __shfl_xor_sync(0xffffffffu, ep0, 2);\n"
                f"      ep1 += __shfl_xor_sync(0xffffffffu, ep1, 1);\n"
                f"      ep1 += __shfl_xor_sync(0xffffffffu, ep1, 2);\n"
                f"{e_reduce_code}"
                f"    }}\n"
                f"{e_finish_code}"
                f"    a_scale = reduce_blk_scale(local_amax);\n"
                f"    const float inv_a = 1.0f / a_scale;\n"
                f"    #pragma unroll\n"
                f"    for (int mt = 0; mt < MTILES; ++mt) {{\n"
                f"      const int r0_m = row0 + mt * 16;\n"
                f"      const int r1_m = row1 + mt * 16;\n"
                f"      #pragma unroll\n"
                f"      for (int nt = 0; nt < 8; ++nt) {{\n"
                f"        const int col0 = wn0 + nt * 8 + t * 2;\n"
                f"        sm_act[r0_m * {ACT_STRIDE} + swz_b(r0_m, col0)] = {prefix}f32_to_fp8_e4m3(acc[mt][nt][0] * inv_a);\n"
                f"        sm_act[r0_m * {ACT_STRIDE} + swz_b(r0_m, col0 + 1)] = {prefix}f32_to_fp8_e4m3(acc[mt][nt][1] * inv_a);\n"
                f"        sm_act[r1_m * {ACT_STRIDE} + swz_b(r1_m, col0)] = {prefix}f32_to_fp8_e4m3(acc[mt][nt][2] * inv_a);\n"
                f"        sm_act[r1_m * {ACT_STRIDE} + swz_b(r1_m, col0 + 1)] = {prefix}f32_to_fp8_e4m3(acc[mt][nt][3] * inv_a);\n"
                f"      }}\n"
                f"    }}\n"
                f"    __syncthreads();"
            )
        fwd_blocks.append("  }")

    bwd_blocks: list[str] = []
    has_skip = any(ly.has_residual for ly in match.layers[1:])
    if has_skip:
        bwd_blocks.append("  float skip_reg[MTILES][8][4];")
        if match.layers[-1].has_residual:
            wb_decl, wb_load = _load_vec2_stmt(
                "wb_p", w_out_bwd_off, "wbv", indent="      "
            )
            bwd_blocks.append(
                f"  {{\n"
                f"{wb_decl}"
                f"    #pragma unroll\n"
                f"    for (int nt = 0; nt < 8; ++nt) {{\n"
                f"{wb_load}"
                f"      #pragma unroll\n"
                f"      for (int mt = 0; mt < MTILES; ++mt) {{\n"
                f"        skip_reg[mt][nt][0] = wbv.x; skip_reg[mt][nt][1] = wbv.y; skip_reg[mt][nt][2] = wbv.x; skip_reg[mt][nt][3] = wbv.y;\n"
                f"      }}\n"
                f"    }}\n"
                f"  }}"
            )
    for l_idx in range(L - 1, 0, -1):
        ly = match.layers[l_idx]
        wt_off = wt_fp8_offsets[l_idx]
        bwd_blocks.append(
            f"  {{ // Fused FP8 (e4m3) TC Bwd Layer {l_idx} ({H_PAD} -> {H_PAD})"
        )
        bwd_blocks.append(
            f"    float acc[MTILES][8][4];\n"
            f"    #pragma unroll\n"
            f"    for (int mt = 0; mt < MTILES; ++mt)\n"
            f"      #pragma unroll\n"
            f"      for (int nt = 0; nt < 8; ++nt) {{ acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f; acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f; }}\n"
            f"    run_gemm(reinterpret_cast<const uint8_t*>(mlp_wt_arena + {wt_off}ULL), {H_PAD}, acc);\n"
            f"    const float sc_l = a_scale * __ldg(w_scales + {l_idx});\n"
            f"    __syncthreads();"
        )
        m_decl = (
            f"        const float m0 = (col0 < {H}) ? 1.0f : 0.0f;\n"
            f"        const float m1 = (col0 + 1 < {H}) ? 1.0f : 0.0f;\n"
            if H_IS_PADDED
            else "        constexpr float m0 = 1.0f, m1 = 1.0f;\n"
        )
        if ly.has_residual:
            add_skip = (
                "        const float g0 = m0 * (fmaf(acc[mt][nt][0], sc_l, skip_reg[mt][nt][0]));\n"
                "        const float g1 = m1 * (fmaf(acc[mt][nt][1], sc_l, skip_reg[mt][nt][1]));\n"
                "        const float g2 = m0 * (fmaf(acc[mt][nt][2], sc_l, skip_reg[mt][nt][2]));\n"
                "        const float g3 = m1 * (fmaf(acc[mt][nt][3], sc_l, skip_reg[mt][nt][3]));\n"
            )
        else:
            add_skip = (
                "        const float g0 = m0 * (acc[mt][nt][0] * sc_l);\n"
                "        const float g1 = m1 * (acc[mt][nt][1] * sc_l);\n"
                "        const float g2 = m0 * (acc[mt][nt][2] * sc_l);\n"
                "        const float g3 = m1 * (acc[mt][nt][3] * sc_l);\n"
            )
        # Always propagate g0..g3 into skip_reg whenever the preceding layer has a residual,
        # regardless of whether the current layer itself has a residual.
        upd_skip = (
            "        skip_reg[mt][nt][0] = g0; skip_reg[mt][nt][1] = g1;\n"
            "        skip_reg[mt][nt][2] = g2; skip_reg[mt][nt][3] = g3;\n"
            if match.layers[l_idx - 1].has_residual
            else ""
        )
        bwd_blocks.append(
            f"    float local_amax = 0.0f;\n"
            f"    #pragma unroll\n"
            f"    for (int mt = 0; mt < MTILES; ++mt) {{\n"
            f"      const int r0_m = row0 + mt * 16;\n"
            f"      const int r1_m = row1 + mt * 16;\n"
            f"      #pragma unroll\n"
            f"      for (int nt = 0; nt < 8; ++nt) {{\n"
            f"        const int col0 = wn0 + nt * 8 + t * 2;\n"
            f"{m_decl}"
            f"{add_skip}{upd_skip}"
            f"        const float2 ds01 = __half22float2(ds_reg[{l_idx - 1}][mt][nt][0]);\n"
            f"        const float2 ds23 = __half22float2(ds_reg[{l_idx - 1}][mt][nt][1]);\n"
            f"        const float dz0 = (r0_m < valid_m) ? (g0 * ds01.x) : 0.0f;\n"
            f"        const float dz1 = (r0_m < valid_m) ? (g1 * ds01.y) : 0.0f;\n"
            f"        const float dz2 = (r1_m < valid_m) ? (g2 * ds23.x) : 0.0f;\n"
            f"        const float dz3 = (r1_m < valid_m) ? (g3 * ds23.y) : 0.0f;\n"
            f"        acc[mt][nt][0] = dz0; acc[mt][nt][1] = dz1; acc[mt][nt][2] = dz2; acc[mt][nt][3] = dz3;\n"
            f"        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(dz0), fabsf(dz1)), fmaxf(fabsf(dz2), fabsf(dz3))));\n"
            f"      }}\n"
            f"    }}\n"
            f"    a_scale = reduce_blk_scale(local_amax);\n"
            f"    const float inv_a = 1.0f / a_scale;\n"
            f"    #pragma unroll\n"
            f"    for (int mt = 0; mt < MTILES; ++mt) {{\n"
            f"      const int r0_m = row0 + mt * 16;\n"
            f"      const int r1_m = row1 + mt * 16;\n"
            f"      #pragma unroll\n"
            f"      for (int nt = 0; nt < 8; ++nt) {{\n"
            f"        const int col0 = wn0 + nt * 8 + t * 2;\n"
            f"        sm_act[r0_m * {ACT_STRIDE} + swz_b(r0_m, col0)] = {prefix}f32_to_fp8_e4m3(acc[mt][nt][0] * inv_a);\n"
            f"        sm_act[r0_m * {ACT_STRIDE} + swz_b(r0_m, col0 + 1)] = {prefix}f32_to_fp8_e4m3(acc[mt][nt][1] * inv_a);\n"
            f"        sm_act[r1_m * {ACT_STRIDE} + swz_b(r1_m, col0)] = {prefix}f32_to_fp8_e4m3(acc[mt][nt][2] * inv_a);\n"
            f"        sm_act[r1_m * {ACT_STRIDE} + swz_b(r1_m, col0 + 1)] = {prefix}f32_to_fp8_e4m3(acc[mt][nt][3] * inv_a);\n"
            f"      }}\n"
            f"    }}\n"
            f"    __syncthreads();"
        )
        bwd_blocks.append("  }")

    bwd0_chunks: list[str] = []
    for nc in range(N_CHUNKS_DX):
        tile_off = wt_fp8_offsets[0] + nc * H_PAD * H_PAD
        col_base = nc * H_PAD
        sync_after = "    __syncthreads();\n" if nc + 1 < N_CHUNKS_DX else ""
        bwd0_chunks.append(
            f"""  {{ // Fused FP8 (e4m3) TC Bwd Layer 0 chunk {nc}/{N_CHUNKS_DX} ({H_PAD} -> {D_IN})
    float acc[MTILES][8][4];
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt)
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt) {{ acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f; acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f; }}
    run_gemm(reinterpret_cast<const uint8_t*>(mlp_wt_arena + {tile_off}ULL), {H_PAD}, acc);
    const float sc_0 = a_scale * __ldg(w_scales + 0);
    float* __restrict__ dx_out = reinterpret_cast<float*>(dyn_arena + dyn_off_dx);
    #pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {{
      const int r0_m = row0 + mt * 16;
      const int r1_m = row1 + mt * 16;
      #pragma unroll
      for (int nt = 0; nt < 8; ++nt) {{
        const int col0 = {col_base} + wn0 + nt * 8 + t * 2;
        if (col0 < {D_IN}) {{
          if (r0_m < valid_m) {{
            dx_out[(blk_m0 + r0_m) * {D_IN}LL + col0] = acc[mt][nt][0] * sc_0;
            if (col0 + 1 < {D_IN}) dx_out[(blk_m0 + r0_m) * {D_IN}LL + col0 + 1] = acc[mt][nt][1] * sc_0;
          }}
          if (r1_m < valid_m) {{
            dx_out[(blk_m0 + r1_m) * {D_IN}LL + col0] = acc[mt][nt][2] * sc_0;
            if (col0 + 1 < {D_IN}) dx_out[(blk_m0 + r1_m) * {D_IN}LL + col0 + 1] = acc[mt][nt][3] * sc_0;
          }}
        }}
      }}
    }}
{sync_after}  }}"""
        )
    bwd0_block = "\n".join(bwd0_chunks)

    x_load_code = (
        f"""  // Load X[valid_m, D_IN] BF16 -> sm_act[BM, ACT_STRIDE] FP8 with dynamic block scaling.
  const __nv_bfloat16* __restrict__ x_in = reinterpret_cast<const __nv_bfloat16*>(dyn_arena + dyn_off_x);
  float x_amax = 0.0f;
  for (int i = tid; i < valid_m * {D_IN}; i += THREADS) {{
    const int m = i / {D_IN};
    const int k = i - m * {D_IN};
    x_amax = fmaxf(x_amax, fabsf(__bfloat162float(__ldg(x_in + (blk_m0 + m) * {D_IN}LL + k))));
  }}
  float a_scale = reduce_blk_scale(x_amax);
  const float inv_x_scale = 1.0f / a_scale;
  for (int i = tid; i < BM * {D_IN_PAD}; i += THREADS) {{
    const int m = i / {D_IN_PAD};
    const int k = i - m * {D_IN_PAD};
    float v = (m < valid_m && k < {D_IN}) ? __bfloat162float(__ldg(x_in + (blk_m0 + m) * {D_IN}LL + k)) : 0.0f;
    sm_act[m * {ACT_STRIDE} + swz_b(m, k)] = {prefix}f32_to_fp8_e4m3(v * inv_x_scale);
  }}"""
        if x_is_bf16
        else f"""  // Load X[valid_m, D_IN] FP32 -> sm_act[BM, ACT_STRIDE] FP8 with dynamic block scaling.
  const float* __restrict__ x_in = reinterpret_cast<const float*>(dyn_arena + dyn_off_x);
  float x_amax = 0.0f;
  for (int i = tid; i < valid_m * {D_IN}; i += THREADS) {{
    const int m = i / {D_IN};
    const int k = i - m * {D_IN};
    x_amax = fmaxf(x_amax, fabsf(__ldg(x_in + (blk_m0 + m) * {D_IN}LL + k)));
  }}
  float a_scale = reduce_blk_scale(x_amax);
  const float inv_x_scale = 1.0f / a_scale;
  for (int i = tid; i < BM * {D_IN_PAD}; i += THREADS) {{
    const int m = i / {D_IN_PAD};
    const int k = i - m * {D_IN_PAD};
    float v = (m < valid_m && k < {D_IN}) ? __ldg(x_in + (blk_m0 + m) * {D_IN}LL + k) : 0.0f;
    sm_act[m * {ACT_STRIDE} + swz_b(m, k)] = {prefix}f32_to_fp8_e4m3(v * inv_x_scale);
  }}"""
    )

    fp8_kernel_src = f"""
template <int BM, int WARPS_M, int MTILES = 1>
__global__ void __launch_bounds__(WARPS_M * {WARPS_N} * 32) {fp8_kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    const uint8_t* __restrict__ mlp_wt_arena,
    uint8_t* __restrict__ dyn_arena,
    size_t dyn_off_x,
    size_t dyn_off_dx{e_bias_param}{eatom_param}{etot_param}) {{
  constexpr int THREADS = WARPS_M * {WARPS_N} * 32;
  constexpr int BK = 64;
  extern __shared__ uint8_t sm_8[];
  uint8_t* sm_act = sm_8;
  uint8_t* sm_w0 = sm_act + BM * {ACT_STRIDE};
  uint8_t* sm_w1 = sm_w0 + {H_PAD} * BK;
  __shared__ int sm_amax_bits;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp / {WARPS_N};
  const int warp_n = warp - warp_m * {WARPS_N};
  const int wm0 = warp_m * (MTILES * 16);
  const int wn0 = warp_n * 64;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row0 = wm0 + g;
  const int row1 = wm0 + g + 8;
  const int64_t blk_m0 = static_cast<int64_t>(blockIdx.x) * BM;
  const int valid_m = static_cast<int>(min(static_cast<int64_t>(BM), n_nodes - blk_m0));
  if (valid_m <= 0) return;

  const float* __restrict__ w_scales = reinterpret_cast<const float*>(mlp_wt_arena + {w_scales_off}ULL);

  auto swz_b = [](int row, int col) -> int {{
    return (((col >> 4) ^ (row & 3)) << 4) | (col & 15);
  }};

  auto reduce_blk_scale = [&](float local_max) -> float {{
    if (tid == 0) sm_amax_bits = 0;
    __syncthreads();
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {{
      local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }}
    if (lane == 0) atomicMax(&sm_amax_bits, __float_as_int(local_max));
    __syncthreads();
    return fmaxf(__int_as_float(sm_amax_bits), 1e-6f) * (1.0f / 240.0f);
  }};

{x_load_code}
  __syncthreads();

  auto run_gemm = [&](const uint8_t* __restrict__ W_nmajor, int K_pad, float (&acc)[MTILES][8][4]) {{
    constexpr int W_C16 = ({H_PAD} * BK) / 16;
    auto issue_w = [&](int kb, uint8_t* dst) {{
      for (int i = tid; i < W_C16; i += THREADS) {{
        const int n = i >> 2;
        const int c16 = i & 3;
        const int gk = kb + (c16 << 4);
        uint8_t* dp = dst + n * BK + (((c16 ^ (n & 3)) << 4));
        if (gk < K_pad) {{
          {prefix}fp8_cp_async_ca_16(dp, W_nmajor + static_cast<size_t>(n) * K_pad + gk);
        }} else {{
          *reinterpret_cast<float4*>(dp) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }}
      }}
      {prefix}fp8_cp_async_commit();
    }};

    issue_w(0, sm_w0);
    {prefix}fp8_cp_async_wait<0>();
    __syncthreads();

    const int a_r_base = wm0 + (lane & 15);
    const int k_c_off = (lane >> 4) << 4;
    const int b_n_lane = lane & 15;

    int cur = 0;
    for (int kb = 0; kb < K_pad; kb += BK) {{
      uint8_t* sw_cur = cur ? sm_w1 : sm_w0;
      uint8_t* sw_nxt = cur ? sm_w0 : sm_w1;
      if (kb + BK < K_pad) issue_w(kb + BK, sw_nxt);

      #pragma unroll
      for (int kk = 0; kk < BK; kk += 32) {{
        if (kb + kk < K_pad) {{
          uint32_t a_reg[MTILES][4];
          #pragma unroll
          for (int mt = 0; mt < MTILES; ++mt) {{
            const int a_r = a_r_base + mt * 16;
            {prefix}fp8_ldmatrix_x4(
                a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                &sm_act[a_r * {ACT_STRIDE} + swz_b(a_r, kb + kk + k_c_off)]);
          }}
          uint32_t b_buf[2][4];
          const int b_c = kk + k_c_off;
          {{
            const int b_r0 = wn0 + b_n_lane;
            {prefix}fp8_ldmatrix_x4(
                b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3],
                &sw_cur[b_r0 * BK + swz_b(b_r0, b_c)]);
          }}
          #pragma unroll
          for (int np = 0; np < 4; ++np) {{
            const int bc = np & 1;
            const int bn = bc ^ 1;
            if (np + 1 < 4) {{
              const int b_r_nxt = wn0 + (np + 1) * 16 + b_n_lane;
              {prefix}fp8_ldmatrix_x4(
                  b_buf[bn][0], b_buf[bn][1], b_buf[bn][2], b_buf[bn][3],
                  &sw_cur[b_r_nxt * BK + swz_b(b_r_nxt, b_c)]);
            }}
            #pragma unroll
            for (int mt = 0; mt < MTILES; ++mt) {{
              {prefix}mma_m16n8k32_f32_e4m3(
                  acc[mt][np * 2 + 0][0], acc[mt][np * 2 + 0][1],
                  acc[mt][np * 2 + 0][2], acc[mt][np * 2 + 0][3],
                  a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                  b_buf[bc][0], b_buf[bc][2]);
              {prefix}mma_m16n8k32_f32_e4m3(
                  acc[mt][np * 2 + 1][0], acc[mt][np * 2 + 1][1],
                  acc[mt][np * 2 + 1][2], acc[mt][np * 2 + 1][3],
                  a_reg[mt][0], a_reg[mt][1], a_reg[mt][2], a_reg[mt][3],
                  b_buf[bc][1], b_buf[bc][3]);
            }}
          }}
        }}
      }}
      if (kb + BK < K_pad) {{
        {prefix}fp8_cp_async_wait<0>();
        __syncthreads();
        cur ^= 1;
      }}
    }}
  }};

  __half2 ds_reg[{L - 1}][MTILES][8][2];
{chr(10).join(fwd_blocks)}
{chr(10).join(bwd_blocks)}
{bwd0_block}
}}
"""

    def _smem_bytes(bm: int) -> int:
        return bm * ACT_STRIDE + 2 * H_PAD * 64

    smem_16 = _smem_bytes(16)
    smem_32 = _smem_bytes(32)
    thr_16 = 1 * WARPS_N * 32
    thr_32 = 2 * WARPS_N * 32
    if 4 * WARPS_N * 32 <= 512 and _smem_bytes(128) + 64 <= max_smem_per_block:
        bm_lg, wm_lg, mt_lg = 128, 4, 2
    else:
        bm_lg, wm_lg, mt_lg = 64, 4, 1
    smem_lg = _smem_bytes(bm_lg)
    thr_lg = wm_lg * WARPS_N * 32

    create_setup = "\n".join(
        [
            f"  cudaFuncSetAttribute({fp8_kname}<16, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem_16});",
            f"  cudaFuncSetAttribute({fp8_kname}<32, 2, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem_32});",
            f"  cudaFuncSetAttribute({fp8_kname}<{bm_lg}, {wm_lg}, {mt_lg}>, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem_lg});",
        ]
    )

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
    eval_launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{n_sym_id}];
{etot_zero_stmt}    if (n_nodes > 0) {{
      if (n_nodes <= 1536) {{
        {fp8_kname}<16, 1, 1><<<static_cast<int>((n_nodes + 15LL) / 16LL), {thr_16}, {smem_16}, stream>>>({k_args});
      }} else if (n_nodes <= 6144) {{
        {fp8_kname}<32, 2, 1><<<static_cast<int>((n_nodes + 31LL) / 32LL), {thr_32}, {smem_32}, stream>>>({k_args});
      }} else {{
        {fp8_kname}<{bm_lg}, {wm_lg}, {mt_lg}><<<static_cast<int>((n_nodes + {bm_lg - 1}LL) / {bm_lg}LL), {thr_lg}, {smem_lg}, stream>>>({k_args});
      }}
    }}
  }}"""

    return (
        ptx_helpers + fp8_kernel_src,
        create_setup,
        "\n".join(load_stmts),
        eval_launch,
        wt_arena_bytes,
        0,
        H_PAD,
    )
