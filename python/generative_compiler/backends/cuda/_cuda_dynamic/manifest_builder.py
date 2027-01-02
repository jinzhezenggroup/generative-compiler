"""Final CUDA source rendering, workspace layout, and manifest assembly.

Extracted from :mod:`generative_compiler.tensor.cuda_resident_dynamic_emit` to
isolate static/weight upload table generation, batched mutable lowp casts,
chunk/band scratch codegen, template prepending, host API rendering, and
``workspace_layout`` / ``manifest`` construction.
"""

from __future__ import annotations

import dataclasses
import typing

from ....tensor.scaled_arithmetic import emit_scaled_bilinear
from ..cuda_plan import ALIGNMENT
from .auto_transpose_csr import emit_auto_transpose_csr_infra
from .dynk_gemm_templates import prepend_dynk_and_auto_csr_templates
from .host_api_template import render_cuda_dynamic_source
from .low_ir_emitters import emit_zero_static_batch_via_low_ir


@dataclasses.dataclass
class ManifestBuildContext:
    """Explicit inputs for :func:`assemble_cuda_source_and_manifest`."""

    _macro_tile_on: typing.Any
    auto_csr_dst_idx_slot: typing.Any
    band_staging_min_cap: typing.Any
    band_staging_slot_maps: typing.Any
    band_staging_total_bytes: typing.Any
    batched_static_zero_ranges: typing.Any
    best_chunk_segs: typing.Any
    blob_cursor: typing.Any
    bss_inline_match: typing.Any
    bss_matches: typing.Any
    chunk_size: typing.Any
    chunk_slot_caps: typing.Any
    chunk_sym_id: typing.Any
    computed_fp16_weight_steps: typing.Any
    csr_match: typing.Any
    csr_spline_bytes: typing.Any
    dag_create_code: typing.Any
    dag_ctx_fields: typing.Any
    dag_destroy_code: typing.Any
    dyn_slot_specs: typing.Any
    dyn_slot_step: typing.Any
    dynamic_inputs: typing.Any
    edge_demat_match: typing.Any
    edge_gemm_csr_diag: typing.Any
    edge_gemm_csr_match: typing.Any
    edge_sym: typing.Any
    emitted_computed_fp16_casts: typing.Any
    extra_cuda: typing.Any
    final_eval_stmts: typing.Any
    fp16_dyn_steps: typing.Any
    fp16_scratch_by_sym: typing.Any
    fp16_scratch_pad: typing.Any
    fp16_scratch_static: typing.Any
    fp16_weight_map: typing.Any
    fp16_weights_bytes: typing.Any
    fusion_pipeline_manifest: typing.Any
    fwd_mlp_match: typing.Any
    gemm_precision: typing.Any
    gemm_steps: typing.Any
    has_dag_lanes: typing.Any
    kernel_defs: typing.Any
    load_time_stmts: typing.Any
    lowp_1_to_f: typing.Any
    lowp_2_to_f2: typing.Any
    lowp_cast_kname: typing.Any
    lowp_f2_to_2: typing.Any
    lowp_ty: typing.Any
    lowp_ty2: typing.Any
    macro_tile_band_capped_slots: typing.Any
    macro_tile_collapsed_reds: typing.Any
    macro_tile_rb_count: typing.Any
    max_dag_lanes: typing.Any
    mlp_create_setup: typing.Any
    mlp_decision: typing.Any
    mlp_match: typing.Any
    mlp_scratch_bufs: typing.Any
    mlp_scratch_width: typing.Any
    mlp_wt_bytes: typing.Any
    mutable_fp16_weight_steps: typing.Any
    n_parameters: typing.Any
    node_regions: typing.Any
    outputs_meta: typing.Any
    pinned_full_slots: typing.Any
    plan: typing.Any
    prefix: typing.Any
    public_dyn_slots: typing.Any
    public_slots: typing.Any
    rc_moment_match: typing.Any
    csr_tile_match: typing.Any
    rgg_simt_budget: typing.Any
    row_sym: typing.Any
    sparse_gemm_specs: typing.Any
    static_arena_bytes: typing.Any
    static_entries: typing.Any
    static_offsets: typing.Any
    sym_ids: typing.Any
    sym_order: typing.Any
    tcsr_maps: typing.Any
    topo_dyn_slots: typing.Any
    topo_eval_stmts: typing.Any
    trace_extents: typing.Any
    use_bf16_gemm: typing.Any
    use_fp8_fused_mlp: typing.Any
    use_lowp_gemm: typing.Any
    uses_auto_csr: typing.Any
    uses_conv_gemm: typing.Any
    uses_cusolver: typing.Any
    uses_dynk_gemm_tn_64: typing.Any
    uses_dynk_gemm_tn_64_b2: typing.Any
    uses_dynk_gemm_tn_64_sum2: typing.Any
    uses_dynk_gemm_tn_narrow: typing.Any
    uses_dynk_gemm_tn_narrow_b2: typing.Any
    uses_dynk_gemm_tn_narrow_sum2: typing.Any
    uses_dynk_gemm_tn_wmma: typing.Any
    uses_dynk_gemm_tn_wmma_b2: typing.Any
    uses_dynk_gemm_tn_wmma_sum2: typing.Any
    uses_lowp_bcast_a_gemm: typing.Any
    uses_lowp_bcast_a_tiled_gemm: typing.Any
    uses_simt_fp32_grouped_gemm: typing.Any
    weight_entries: typing.Any
    weight_storage_dtype: typing.Any
    ext_symbols: typing.Any = ()
    low_ir_kernels: typing.Any = ()


def assemble_cuda_source_and_manifest(
    ctx: ManifestBuildContext,
) -> tuple[str, dict[str, typing.Any]]:
    """Assemble the final standalone CUDA C++ source and JSON layout manifest."""
    _macro_tile_on = ctx._macro_tile_on
    auto_csr_dst_idx_slot = ctx.auto_csr_dst_idx_slot
    band_staging_min_cap = ctx.band_staging_min_cap
    band_staging_slot_maps = ctx.band_staging_slot_maps
    band_staging_total_bytes = ctx.band_staging_total_bytes
    batched_static_zero_ranges = ctx.batched_static_zero_ranges
    best_chunk_segs = ctx.best_chunk_segs
    blob_cursor = ctx.blob_cursor
    bss_inline_match = ctx.bss_inline_match
    bss_matches = ctx.bss_matches
    chunk_size = ctx.chunk_size
    chunk_slot_caps = ctx.chunk_slot_caps
    chunk_sym_id = ctx.chunk_sym_id
    computed_fp16_weight_steps = ctx.computed_fp16_weight_steps
    csr_match = ctx.csr_match
    csr_spline_bytes = ctx.csr_spline_bytes
    dag_create_code = ctx.dag_create_code
    dag_ctx_fields = ctx.dag_ctx_fields
    dag_destroy_code = ctx.dag_destroy_code
    dyn_slot_specs = ctx.dyn_slot_specs
    dyn_slot_step = ctx.dyn_slot_step
    dynamic_inputs = ctx.dynamic_inputs
    edge_demat_match = ctx.edge_demat_match
    edge_gemm_csr_diag = ctx.edge_gemm_csr_diag
    edge_gemm_csr_match = ctx.edge_gemm_csr_match
    edge_sym = ctx.edge_sym
    emitted_computed_fp16_casts = ctx.emitted_computed_fp16_casts
    extra_cuda = ctx.extra_cuda
    final_eval_stmts = ctx.final_eval_stmts
    fp16_dyn_steps = ctx.fp16_dyn_steps
    fp16_scratch_by_sym = ctx.fp16_scratch_by_sym
    fp16_scratch_pad = ctx.fp16_scratch_pad
    fp16_scratch_static = ctx.fp16_scratch_static
    fp16_weight_map = ctx.fp16_weight_map
    fp16_weights_bytes = ctx.fp16_weights_bytes
    fusion_pipeline_manifest = ctx.fusion_pipeline_manifest
    fwd_mlp_match = ctx.fwd_mlp_match
    gemm_precision = ctx.gemm_precision
    gemm_steps = ctx.gemm_steps
    has_dag_lanes = ctx.has_dag_lanes
    kernel_defs = ctx.kernel_defs
    load_time_stmts = ctx.load_time_stmts
    lowp_1_to_f = ctx.lowp_1_to_f
    lowp_2_to_f2 = ctx.lowp_2_to_f2
    lowp_cast_kname = ctx.lowp_cast_kname
    lowp_f2_to_2 = ctx.lowp_f2_to_2
    lowp_ty = ctx.lowp_ty
    lowp_ty2 = ctx.lowp_ty2
    macro_tile_band_capped_slots = ctx.macro_tile_band_capped_slots
    macro_tile_collapsed_reds = ctx.macro_tile_collapsed_reds
    macro_tile_rb_count = ctx.macro_tile_rb_count
    max_dag_lanes = ctx.max_dag_lanes
    mlp_create_setup = ctx.mlp_create_setup
    mlp_decision = ctx.mlp_decision
    mlp_match = ctx.mlp_match
    mlp_scratch_bufs = ctx.mlp_scratch_bufs
    mlp_scratch_width = ctx.mlp_scratch_width
    mlp_wt_bytes = ctx.mlp_wt_bytes
    mutable_fp16_weight_steps = ctx.mutable_fp16_weight_steps
    n_parameters = ctx.n_parameters
    node_regions = ctx.node_regions
    outputs_meta = ctx.outputs_meta
    pinned_full_slots = ctx.pinned_full_slots
    plan = ctx.plan
    prefix = ctx.prefix
    public_dyn_slots = ctx.public_dyn_slots
    public_slots = ctx.public_slots
    rc_moment_match = ctx.rc_moment_match
    rgg_simt_budget = ctx.rgg_simt_budget
    row_sym = ctx.row_sym
    sparse_gemm_specs = ctx.sparse_gemm_specs
    static_arena_bytes = ctx.static_arena_bytes
    static_entries = ctx.static_entries
    static_offsets = ctx.static_offsets
    sym_ids = ctx.sym_ids
    sym_order = ctx.sym_order
    tcsr_maps = ctx.tcsr_maps
    topo_dyn_slots = ctx.topo_dyn_slots
    topo_eval_stmts = ctx.topo_eval_stmts
    trace_extents = ctx.trace_extents
    use_bf16_gemm = ctx.use_bf16_gemm
    use_fp8_fused_mlp = ctx.use_fp8_fused_mlp
    use_lowp_gemm = ctx.use_lowp_gemm
    uses_auto_csr = ctx.uses_auto_csr
    uses_conv_gemm = ctx.uses_conv_gemm
    uses_cusolver = ctx.uses_cusolver
    uses_dynk_gemm_tn_64 = ctx.uses_dynk_gemm_tn_64
    uses_dynk_gemm_tn_64_b2 = ctx.uses_dynk_gemm_tn_64_b2
    uses_dynk_gemm_tn_64_sum2 = ctx.uses_dynk_gemm_tn_64_sum2
    uses_dynk_gemm_tn_narrow = ctx.uses_dynk_gemm_tn_narrow
    uses_dynk_gemm_tn_narrow_b2 = ctx.uses_dynk_gemm_tn_narrow_b2
    uses_dynk_gemm_tn_narrow_sum2 = ctx.uses_dynk_gemm_tn_narrow_sum2
    uses_dynk_gemm_tn_wmma = ctx.uses_dynk_gemm_tn_wmma
    uses_dynk_gemm_tn_wmma_b2 = ctx.uses_dynk_gemm_tn_wmma_b2
    uses_dynk_gemm_tn_wmma_sum2 = ctx.uses_dynk_gemm_tn_wmma_sum2
    uses_lowp_bcast_a_gemm = ctx.uses_lowp_bcast_a_gemm
    uses_lowp_bcast_a_tiled_gemm = ctx.uses_lowp_bcast_a_tiled_gemm
    uses_simt_fp32_grouped_gemm = ctx.uses_simt_fp32_grouped_gemm
    weight_entries = ctx.weight_entries
    weight_storage_dtype = ctx.weight_storage_dtype
    low_ir_kernel_set: set[str] = set(ctx.low_ir_kernels)
    static_copy_init = ",\n  ".join(
        f"{{{e['arena_offset']}ULL, {e['blob_offset']}ULL, {e['nbytes']}ULL, 0}}"
        for e in static_entries
    )
    weight_copy_init = ",\n  ".join(
        f"{{{e['arena_offset']}ULL, {e['blob_offset']}ULL, {e['blob_nbytes']}ULL, {1 if e['storage_dtype'] == 'float16' else 0}}}"
        for e in weight_entries
    )
    all_copy_inits = ",\n  ".join(x for x in (static_copy_init, weight_copy_init) if x)
    n_copy_entries = len(static_entries) + len(weight_entries)

    fp16_conv_stmts = []
    mutable_fp16_eval_stmts = []
    mut_fp16_specs: list[tuple[int, int, int]] = []
    assert computed_fp16_weight_steps <= emitted_computed_fp16_casts, (
        f"Unemitted computed lowp weights: {computed_fp16_weight_steps - emitted_computed_fp16_casts}"
    )
    for ch, (off16, elems) in sorted(fp16_weight_map.items()):
        if ch in computed_fp16_weight_steps:
            continue
        if ch in mutable_fp16_weight_steps:
            mut_fp16_specs.append((static_offsets[ch], off16, elems))
        else:
            fp16_conv_stmts.append(
                f"  {lowp_cast_kname}<<<static_cast<int>(({elems}LL + 1023LL) / 1024LL), 256>>>("
                f"reinterpret_cast<const float*>(ctx->static_arena + {static_offsets[ch]}ULL), "
                f"reinterpret_cast<{lowp_ty}*>(ctx->fp16_weights_arena + {off16}ULL), {elems}LL);"
            )
    if len(mut_fp16_specs) >= 2:
        # Fuse all mutable FP32->BF16/FP16 weight conversions into a single
        # batched kernel launch (eliminates 16..200+ tiny cast launches/step).
        conv_op_b = "__float2bfloat16" if lowp_ty == "__nv_bfloat16" else "__float2half"
        mut_tbl = ",\n  ".join(
            f"{{{s_off}ULL, {d_off}ULL, {el}LL}}" for s_off, d_off, el in mut_fp16_specs
        )
        kernel_defs.append(
            f"""
struct {prefix}MutLowpSpec {{
  size_t src_off;
  size_t dst_off;
  int64_t elems;
}};
static __constant__ {prefix}MutLowpSpec {prefix}kMutLowpSpecs[{len(mut_fp16_specs)}] = {{
  {mut_tbl}
}};
__global__ void {prefix}cast_f32_to_lowp_batch(
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ fp16_weights_arena) {{
  const int item = static_cast<int>(blockIdx.x);
  const {prefix}MutLowpSpec sp = {prefix}kMutLowpSpecs[item];
  const float* __restrict__ src = reinterpret_cast<const float*>(static_arena + sp.src_off);
  {lowp_ty}* __restrict__ dst = reinterpret_cast<{lowp_ty}*>(fp16_weights_arena + sp.dst_off);
  const int64_t n = sp.elems;
  const int64_t n4 = n >> 2;
  for (int64_t i = static_cast<int64_t>(threadIdx.x); i < n4; i += 256LL) {{
    const float4 v = reinterpret_cast<const float4*>(src)[i];
    {lowp_ty} out4[4];
    out4[0] = {conv_op_b}(v.x);
    out4[1] = {conv_op_b}(v.y);
    out4[2] = {conv_op_b}(v.z);
    out4[3] = {conv_op_b}(v.w);
    reinterpret_cast<uint2*>(dst)[i] = *reinterpret_cast<const uint2*>(out4);
  }}
  for (int64_t i = (n4 << 2) + static_cast<int64_t>(threadIdx.x); i < n; i += 256LL) {{
    dst[i] = {conv_op_b}(src[i]);
  }}
}}
"""
        )
        mutable_fp16_eval_stmts.append(
            f"  {prefix}cast_f32_to_lowp_batch<<<{len(mut_fp16_specs)}, 256, 0, stream>>>("
            f"ctx->static_arena, ctx->fp16_weights_arena);"
        )
    elif len(mut_fp16_specs) == 1:
        s_off, d_off, el = mut_fp16_specs[0]
        mutable_fp16_eval_stmts.append(
            f"  {lowp_cast_kname}<<<static_cast<int>(({el}LL + 1023LL) / 1024LL), 256, 0, stream>>>("
            f"reinterpret_cast<const float*>(ctx->static_arena + {s_off}ULL), "
            f"reinterpret_cast<{lowp_ty}*>(ctx->fp16_weights_arena + {d_off}ULL), {el}LL);"
        )

    if batched_static_zero_ranges:
        z_items = sorted(batched_static_zero_ranges.items())
        if len(z_items) >= 2:
            low_ir_z = emit_zero_static_batch_via_low_ir(prefix, z_items)
            if low_ir_z is not None:
                z_src, z_kname = low_ir_z
                kernel_defs.append(z_src)
                low_ir_kernel_set.add(z_kname)
                mutable_fp16_eval_stmts.append(
                    f"  {z_kname}<<<{len(z_items)}, 128, 0, stream>>>(reinterpret_cast<uint32_t*>(ctx->static_arena));"
                )
            else:
                z_tbl = ",\n  ".join(
                    f"{{{z_off}ULL, {z_nb}ULL}}" for z_off, z_nb in z_items
                )
                kernel_defs.append(
                    f"""
struct {prefix}StaticZeroSpec {{
  size_t off;
  size_t nbytes;
}};
static __constant__ {prefix}StaticZeroSpec {prefix}kStaticZeroSpecs[{len(z_items)}] = {{
  {z_tbl}
}};
__global__ void {prefix}zero_static_batch(uint8_t* __restrict__ static_arena) {{
  const int item = static_cast<int>(blockIdx.x);
  const {prefix}StaticZeroSpec sp = {prefix}kStaticZeroSpecs[item];
  uint8_t* __restrict__ dst = static_arena + sp.off;
  const size_t nb = sp.nbytes;
  const size_t n16 = nb >> 4;
  uint4* dst16 = reinterpret_cast<uint4*>(dst);
  const uint4 z16 = make_uint4(0u, 0u, 0u, 0u);
  for (size_t i = static_cast<size_t>(threadIdx.x); i < n16; i += 128ULL) dst16[i] = z16;
  for (size_t i = (n16 << 4) + static_cast<size_t>(threadIdx.x); i < nb; i += 128ULL) dst[i] = 0;
}}
"""
                )
                mutable_fp16_eval_stmts.append(
                    f"  {prefix}zero_static_batch<<<{len(z_items)}, 128, 0, stream>>>(ctx->static_arena);"
                )
        else:
            z_off, z_nb = z_items[0]
            mutable_fp16_eval_stmts.append(
                f"  cudaMemsetAsync(ctx->static_arena + {z_off}ULL, 0, {z_nb}ULL, stream);"
            )

    dyn_spec_init = ",\n  ".join(
        f"{{{sid}, {bpu}ULL, {first}, {last}, {chunk_slot_caps.get(sl_idx, 0)}LL}}"
        for sl_idx, (sid, bpu, first, last) in enumerate(dyn_slot_specs)
    )
    pub_slot_init = ",\n  ".join(
        f"{{{1 if is_d else 0}, {val}ULL, {nb}ULL}}" for is_d, val, nb in public_slots
    )

    n_sym_id = sym_ids.get("N", -1)
    if use_lowp_gemm and (fp16_scratch_by_sym or fp16_scratch_static > 0):
        need_lines = [
            f"  size_t fp16_need = {fp16_scratch_static}ULL * sizeof({lowp_ty});"
        ]
        for m_sid, factor in sorted(fp16_scratch_by_sym.items()):
            need_lines.append(
                f"  {{\n"
                f"    const size_t _ext_m = static_cast<size_t>(next_extents[{m_sid}]);\n"
                f"    const size_t _fac_m = static_cast<size_t>({factor}ULL);\n"
                f"    const size_t _pad_m = static_cast<size_t>({fp16_scratch_pad}ULL);\n"
                f"    const size_t _max_el = std::numeric_limits<size_t>::max() / sizeof({lowp_ty});\n"
                f"    if (_pad_m > _max_el || (_fac_m > 0 && _ext_m > (_max_el - _pad_m) / _fac_m)) return -5;\n"
                f"    const size_t _cand_m = (_ext_m * _fac_m + _pad_m) * sizeof({lowp_ty});\n"
                f"    fp16_need = std::max(fp16_need, _cand_m);\n"
                f"  }}"
            )
        need_lines.extend(
            [
                f"  if (peak > std::numeric_limits<size_t>::max() - {ALIGNMENT - 1}ULL) return -5;",
                f"  peak = (peak + {ALIGNMENT - 1}ULL) & ~{ALIGNMENT - 1}ULL;",
                "  next_fp16_scratch_offset = peak;",
                "  if (fp16_need > std::numeric_limits<size_t>::max() - peak) return -5;",
                "  peak += fp16_need;",
            ]
        )
        fp16_scratch_code = "\n".join(need_lines)
    else:
        fp16_scratch_code = "  next_fp16_scratch_offset = 0ULL;"

    mlp_scratch_code = (
        f"  if (next_extents[{n_sym_id}] > 0) {{\n"
        f"    const size_t _n_mlp = static_cast<size_t>(next_extents[{n_sym_id}]);\n"
        f"    const size_t _row_b = {mlp_scratch_width}ULL * sizeof(float);\n"
        f"    if (_row_b > 0 && _n_mlp > (std::numeric_limits<size_t>::max() - 255ULL) / _row_b) return -5;\n"
        f"    const size_t bstr = (_n_mlp * _row_b + 255ULL) & ~255ULL;\n"
        f"    if (bstr > std::numeric_limits<size_t>::max() / {mlp_scratch_bufs}ULL) return -5;\n"
        f"    const size_t _mlp_tot = {mlp_scratch_bufs}ULL * bstr;\n"
        f"    if (peak > std::numeric_limits<size_t>::max() - {ALIGNMENT - 1}ULL) return -5;\n"
        f"    peak = (peak + {ALIGNMENT - 1}ULL) & ~{ALIGNMENT - 1}ULL;\n"
        f"    next_mlp_scratch_offset = peak;\n"
        f"    if (_mlp_tot > std::numeric_limits<size_t>::max() - peak) return -5;\n"
        f"    peak += _mlp_tot;\n"
        f"  }} else {{\n"
        f"    next_mlp_scratch_offset = 0ULL;\n"
        f"  }}"
        if (mlp_match is not None and mlp_scratch_bufs > 0 and n_sym_id >= 0)
        else "  next_mlp_scratch_offset = 0ULL;"
    )

    auto_csr_scratch_code, auto_csr_eval_code = prepend_dynk_and_auto_csr_templates(
        kernel_defs,
        prefix=prefix,
        lowp_ty=lowp_ty,
        lowp_ty2=lowp_ty2,
        lowp_1_to_f=lowp_1_to_f,
        lowp_2_to_f2=lowp_2_to_f2,
        lowp_f2_to_2=lowp_f2_to_2,
        use_bf16_gemm=use_bf16_gemm,
        sym_ids=sym_ids,
        row_sym=row_sym,
        edge_sym=edge_sym,
        rgg_simt_budget=rgg_simt_budget,
        uses_lowp_bcast_a_tiled_gemm=uses_lowp_bcast_a_tiled_gemm,
        uses_lowp_bcast_a_gemm=uses_lowp_bcast_a_gemm,
        uses_simt_fp32_grouped_gemm=uses_simt_fp32_grouped_gemm,
        uses_dynk_gemm_tn_wmma=uses_dynk_gemm_tn_wmma,
        uses_dynk_gemm_tn_64=uses_dynk_gemm_tn_64,
        uses_dynk_gemm_tn_wmma_b2=uses_dynk_gemm_tn_wmma_b2,
        uses_dynk_gemm_tn_64_b2=uses_dynk_gemm_tn_64_b2,
        uses_dynk_gemm_tn_wmma_sum2=uses_dynk_gemm_tn_wmma_sum2,
        uses_dynk_gemm_tn_64_sum2=uses_dynk_gemm_tn_64_sum2,
        uses_dynk_gemm_tn_narrow_sum2=uses_dynk_gemm_tn_narrow_sum2,
        uses_dynk_gemm_tn_narrow=uses_dynk_gemm_tn_narrow,
        uses_dynk_gemm_tn_narrow_b2=uses_dynk_gemm_tn_narrow_b2,
        uses_auto_csr=uses_auto_csr,
        auto_csr_dst_idx_slot=auto_csr_dst_idx_slot,
        low_ir_kernels=low_ir_kernel_set,
    )

    if mutable_fp16_eval_stmts:
        mut_cast_block = "\n".join(mutable_fp16_eval_stmts)
        auto_csr_eval_code = (
            f"{mut_cast_block}\n{auto_csr_eval_code}"
            if auto_csr_eval_code
            else mut_cast_block
        )

    scaled_bilinear_defs = emit_scaled_bilinear(
        "gqc_sb_f32_", dtype="float32", atomic_error=False
    ) + emit_scaled_bilinear("gqc_sb_f64_", dtype="float64", atomic_error=False)

    if chunk_size > 0 and chunk_sym_id >= 0:
        chunk_scratch_code = f"""  if (next_extents[{chunk_sym_id}] > {chunk_size}LL) {{
    const size_t _c_ext = static_cast<size_t>(next_extents[{chunk_sym_id}]);
    if (_c_ext > std::numeric_limits<size_t>::max() - {chunk_size - 1}ULL) return -5;
    const size_t _n_chunks = (_c_ext + {chunk_size - 1}ULL) / {chunk_size}ULL;
    const size_t _n_slots = static_cast<size_t>({prefix}kNumDynSlots);
    if (_n_slots > 0 && _n_chunks > std::numeric_limits<size_t>::max() / _n_slots) return -5;
    const size_t _n_entries = _n_chunks * _n_slots;
    if (_n_entries > (std::numeric_limits<size_t>::max() - 255ULL) / sizeof(size_t)) return -5;
    next_host_chunk_offsets.resize(_n_entries);
    for (size_t _c = 0; _c < _n_chunks; ++_c) {{
      const size_t _s0 = _c * static_cast<size_t>({chunk_size}ULL);
      for (int _sl = 0; _sl < {prefix}kNumDynSlots; ++_sl) {{
        const auto& _sp = {prefix}kDynSpecs[_sl];
        const size_t _shift = (_sp.sym_id == {chunk_sym_id} && _sp.max_extent_cap == 0) ? (_s0 * _sp.bytes_per_unit) : 0ULL;
        next_host_chunk_offsets[_c * _n_slots + static_cast<size_t>(_sl)] = next_offs[_sl] + _shift;
      }}
    }}
    next_chunk_offsets_arena_off = 0ULL;
  }} else {{
    next_host_chunk_offsets.clear();
    next_chunk_offsets_arena_off = 0ULL;
  }}"""
        chunk_upload_code = f"""  if (!ctx->host_chunk_offsets.empty() && (offs_changed || ctx->chunk_prepared_extent != next_extents[{chunk_sym_id}] || ctx->chunk_offsets_dev == nullptr)) {{
    const size_t _cu_bytes = ctx->host_chunk_offsets.size() * sizeof(size_t);
    if (_cu_bytes > ctx->chunk_offsets_capacity || ctx->chunk_offsets_dev == nullptr) {{
      if (ctx->chunk_offsets_dev) {{
        cudaFree(ctx->chunk_offsets_dev);
        ctx->chunk_offsets_dev = nullptr;
        ctx->chunk_offsets_capacity = 0;
      }}
      cudaError_t _cm_err = cudaMalloc(&ctx->chunk_offsets_dev, _cu_bytes);
      if (_cm_err != cudaSuccess) {{
        (void)cudaGetLastError();
        ctx->last_prepare_cuda_err = _cm_err;
        ctx->prepared = false;
        ctx->chunk_prepared_extent = -1;
        return -3;
      }}
      ctx->chunk_offsets_capacity = _cu_bytes;
    }}
    cudaError_t _cu_err = cudaMemcpy(ctx->chunk_offsets_dev, ctx->host_chunk_offsets.data(),
                   _cu_bytes, cudaMemcpyHostToDevice);
    if (_cu_err != cudaSuccess) {{
      (void)cudaGetLastError();
      ctx->last_prepare_cuda_err = _cu_err;
      ctx->prepared = false;
      ctx->chunk_prepared_extent = -1;
      return -4;
    }}
    ctx->chunk_prepared_extent = next_extents[{chunk_sym_id}];
  }} else if (ctx->host_chunk_offsets.empty()) {{
    ctx->chunk_prepared_extent = next_extents[{chunk_sym_id}];
  }}"""
    else:
        chunk_scratch_code = ""
        chunk_upload_code = ""

    if band_staging_total_bytes > 0 and chunk_sym_id >= 0:
        d_offs_row_elems = (
            (max(1, len(dyn_slot_specs)) * 8 + (ALIGNMENT - 1)) & ~(ALIGNMENT - 1)
        ) // 8
        fill_staged_lines: list[str] = []
        for rb_ord, smap in band_staging_slot_maps:
            row_base = rb_ord * d_offs_row_elems
            fill_staged_lines.append(
                f"    for (int _sl = 0; _sl < {prefix}kNumDynSlots; ++_sl) "
                f"next_host_band_staged_offsets[{row_base}ULL + static_cast<size_t>(_sl)] = next_offs[_sl];"
            )
            for k_sl, rel_off in smap.items():
                if isinstance(k_sl, int):
                    fill_staged_lines.append(
                        f"    next_host_band_staged_offsets[{row_base + k_sl}ULL] = _bs_off + {int(rel_off)}ULL;"
                    )
        tot_staged_elems = len(band_staging_slot_maps) * d_offs_row_elems
        band_scratch_code = f"""  if (next_extents[{chunk_sym_id}] > {band_staging_min_cap}LL) {{
    if (peak > std::numeric_limits<size_t>::max() - 255ULL) return -5;
    const size_t _bs_off = (peak + 255ULL) & ~255ULL;
    const size_t _bs_bytes = {band_staging_total_bytes}ULL;
    if (_bs_bytes > std::numeric_limits<size_t>::max() - _bs_off) return -5;
    if (enforce_budget && _bs_off + _bs_bytes > max_workspace_bytes) return -6;
    next_host_band_staged_offsets.assign({tot_staged_elems}ULL, 0ULL);
{chr(10).join(fill_staged_lines)}
    next_band_staging_offset = _bs_off;
    peak = _bs_off + _bs_bytes;
  }} else {{
    next_host_band_staged_offsets.clear();
    next_band_staging_offset = 0ULL;
  }}"""
        band_upload_code = """  if (!ctx->host_band_staged_offsets.empty()) {
    if (cudaMemcpy(ctx->dynamic_arena + ctx->band_staging_offset, ctx->host_band_staged_offsets.data(),
                   ctx->host_band_staged_offsets.size() * sizeof(size_t), cudaMemcpyHostToDevice) != cudaSuccess) {
      ctx->prepared = false;
      return -4;
    }
  }"""
    else:
        band_scratch_code = ""
        band_upload_code = ""

    (
        tcsr_builder_kernels,
        tcsr_ctx_fields,
        tcsr_prepare_decls,
        tcsr_scratch_code,
        tcsr_commit_code,
        tcsr_eval_code,
    ) = emit_auto_transpose_csr_infra(
        tcsr_maps,
        prefix=prefix,
        alignment=ALIGNMENT,
        chunk_sym_id=chunk_sym_id,
        chunk_size=chunk_size,
    )
    if tcsr_builder_kernels:
        kernel_defs.insert(0, tcsr_builder_kernels)

    cuda_source = render_cuda_dynamic_source(
        prefix=prefix,
        uses_cusolver=uses_cusolver,
        uses_conv_gemm=uses_conv_gemm,
        use_bf16_gemm=use_bf16_gemm,
        use_wmma_dynk=(uses_dynk_gemm_tn_wmma or uses_dynk_gemm_tn_wmma_sum2),
        use_fp8_fused_mlp=use_fp8_fused_mlp,
        scaled_bilinear_defs=scaled_bilinear_defs,
        static_arena_bytes=static_arena_bytes,
        blob_cursor=blob_cursor,
        fp16_weights_bytes=fp16_weights_bytes,
        mlp_wt_bytes=mlp_wt_bytes,
        csr_spline_bytes=csr_spline_bytes,
        sym_order=sym_order,
        dyn_slot_specs=dyn_slot_specs,
        public_slots=public_slots,
        n_copy_entries=n_copy_entries,
        all_copy_inits=all_copy_inits,
        dyn_spec_init=dyn_spec_init,
        pub_slot_init=pub_slot_init,
        kernel_defs=kernel_defs,
        dag_ctx_fields=dag_ctx_fields,
        mlp_create_setup=mlp_create_setup,
        dag_create_code=dag_create_code,
        dag_destroy_code=dag_destroy_code,
        load_time_stmts=load_time_stmts,
        fp16_conv_stmts=fp16_conv_stmts,
        fp16_scratch_code=fp16_scratch_code,
        mlp_scratch_code=mlp_scratch_code,
        auto_csr_scratch_code=auto_csr_scratch_code,
        auto_csr_eval_code=auto_csr_eval_code,
        tcsr_ctx_fields=tcsr_ctx_fields,
        tcsr_prepare_decls=tcsr_prepare_decls,
        tcsr_scratch_code=tcsr_scratch_code,
        tcsr_commit_code=tcsr_commit_code,
        tcsr_eval_code=tcsr_eval_code,
        chunk_scratch_code=chunk_scratch_code,
        chunk_upload_code=chunk_upload_code,
        band_scratch_code=band_scratch_code,
        band_upload_code=band_upload_code,
        chunk_sym_id=chunk_sym_id,
        chunk_size=chunk_size,
        topo_eval_stmts=topo_eval_stmts,
        final_eval_stmts=final_eval_stmts,
        extra_cuda=extra_cuda,
        ext_symbols=ctx.ext_symbols,
    )

    auto_csr_active = bool(
        uses_auto_csr
        and auto_csr_dst_idx_slot is not None
        and row_sym is not None
        and edge_sym is not None
        and row_sym in sym_ids
        and edge_sym in sym_ids
    )
    lowp_dtype_name = (
        "bfloat16" if use_bf16_gemm else ("float16" if use_lowp_gemm else "none")
    )
    workspace_layout_slots: list[dict[str, typing.Any]] = []
    for sl_idx, (sid, bpu, first, last) in enumerate(dyn_slot_specs):
        step_i = dyn_slot_step[sl_idx]
        logical_dt = str(plan.steps[step_i].node.spec.dtype)
        is_lowp_sl = step_i in fp16_dyn_steps
        storage_dt = lowp_dtype_name if is_lowp_sl else logical_dt
        workspace_layout_slots.append(
            {
                "slot_id": int(sl_idx),
                "sym_id": int(sid),
                "sym": sym_order[sid],
                "bytes_per_unit": int(bpu),
                "first_step": int(first),
                "last_step": int(last),
                "max_extent_cap": int(chunk_slot_caps.get(sl_idx, 0)),
                "storage_dtype": storage_dt,
                "logical_dtype": logical_dt,
                "pinned": bool(sl_idx in pinned_full_slots),
                "is_public_io": bool(sl_idx in public_dyn_slots),
                "is_topo_invariant": bool(sl_idx in topo_dyn_slots),
                "is_auto_csr_dst": bool(
                    auto_csr_dst_idx_slot is not None
                    and sl_idx == auto_csr_dst_idx_slot
                ),
                "lowp_lowered": bool(is_lowp_sl),
            }
        )

    workspace_layout = {
        "version": 1,
        "alignment": int(ALIGNMENT),
        "symbol_order": list(sym_order),
        "storage_precision": str(gemm_precision).lower(),
        "use_lowp_gemm": bool(use_lowp_gemm),
        "lowp_dtype": lowp_dtype_name,
        "dyn_slots": workspace_layout_slots,
        "fp16_scratch": {
            "enabled": bool(
                use_lowp_gemm and (fp16_scratch_by_sym or fp16_scratch_static > 0)
            ),
            "element_bytes": 2,
            "static_elements": int(fp16_scratch_static),
            "pad_elements": int(fp16_scratch_pad),
            "by_sym": {
                sym_order[m_sid]: int(fac)
                for m_sid, fac in sorted(fp16_scratch_by_sym.items())
            },
        },
        "mlp_scratch": {
            "enabled": bool(
                mlp_match is not None and mlp_scratch_bufs > 0 and n_sym_id >= 0
            ),
            "sym": sym_order[n_sym_id] if n_sym_id >= 0 else None,
            "num_bufs": int(mlp_scratch_bufs),
            "width": int(mlp_scratch_width),
            "element_bytes": 4,
        },
        "auto_csr_scratch": {
            "enabled": auto_csr_active,
            "sym": row_sym if auto_csr_active else None,
        },
        "tcsr_scratch": {
            "enabled": bool(tcsr_maps),
            "maps": [
                {"src_sym": tm.src_sym, "dst_sym": tm.dst_sym} for tm in tcsr_maps
            ],
        },
        "chunk_offsets_scratch": {
            "enabled": bool(chunk_size > 0 and chunk_sym_id >= 0),
            "sym": (
                sym_order[chunk_sym_id]
                if (chunk_size > 0 and chunk_sym_id >= 0)
                else None
            ),
            "chunk_size": int(chunk_size),
            "num_dyn_slots": len(dyn_slot_specs),
            "entry_bytes": 8,
        },
        "band_staging_scratch": {
            "enabled": bool(band_staging_total_bytes > 0 and chunk_sym_id >= 0),
            "sym": (
                sym_order[chunk_sym_id]
                if (band_staging_total_bytes > 0 and chunk_sym_id >= 0)
                else None
            ),
            "min_cap": int(band_staging_min_cap),
            "bytes": int(band_staging_total_bytes),
        },
        "persistent": {
            "static_arena_bytes": int(static_arena_bytes),
            "fp16_weights_bytes": int(fp16_weights_bytes),
            "mlp_wt_bytes": int(mlp_wt_bytes),
            "csr_spline_bytes": int(csr_spline_bytes),
            "weight_entries_arena_bytes": int(
                sum(int(e["nbytes"]) for e in weight_entries)
            ),
            "static_constants_and_tables_bytes": int(
                sum(int(e["nbytes"]) for e in static_entries)
            ),
            "static_io_bytes": int(
                sum(int(nb) for is_d, _, nb in public_slots if not is_d)
            ),
        },
    }

    manifest = {
        "format": "gqc-tensor-cuda-dynamic-v1",
        "fusion_pipeline": fusion_pipeline_manifest,
        "prefix": prefix,
        "gemm_precision": gemm_precision,
        "symbol_order": list(sym_order),
        "trace_extents": dict(trace_extents),
        "static_arena_bytes": int(static_arena_bytes),
        "fp16_weights_bytes": int(fp16_weights_bytes),
        "dyn_slot_count": len(dyn_slot_specs),
        "workspace_layout": workspace_layout,
        "cublas_gemm_count": len(gemm_steps),
        "sparse_static_gemm_count": len(sparse_gemm_specs),
        "auto_transpose_csr_maps": len(tcsr_maps),
        "node_local_region_count": len(node_regions),
        "low_ir_kernels": sorted(low_ir_kernel_set),
        "low_ir_kernel_count": len(low_ir_kernel_set),
        "dag_parallel_lanes": int(max_dag_lanes if has_dag_lanes else 1),
        "chunked_segments": len(best_chunk_segs),
        "chunked_capped_slots": len(chunk_slot_caps),
        "chunk_size": int(chunk_size),
        "macro_tile_enabled": bool(_macro_tile_on),
        "macro_tile_receiver_band_segments": int(macro_tile_rb_count),
        "macro_tile_collapsed_reductions": int(macro_tile_collapsed_reds),
        "macro_tile_band_capped_slots": int(macro_tile_band_capped_slots),
        "csr_edge_fused": (
            (csr_match is not None)
            or (bss_inline_match is not None)
            or (edge_demat_match is not None)
            or (
                edge_gemm_csr_match is not None
                and edge_gemm_csr_match.supports_csr_x4_bridge
            )
        ),
        "bilinear_spline_scatter_count": len(bss_matches),
        "csr_tile_loop_count": len(ctx.csr_tile_match.matches),
        "receiver_moment_fwd_groups": len(rc_moment_match.fwd_groups),
        "receiver_moment_bwd_groups": len(rc_moment_match.bwd_groups),
        "bss_inline_edge_fused": bss_inline_match is not None,
        "edge_demat_fused": (
            (edge_demat_match is not None) or (edge_gemm_csr_match is not None)
        ),
        "edge_demat_saved_e_slots": (
            edge_demat_match.cost.saved_e_slots
            if edge_demat_match is not None
            else (
                edge_gemm_csr_match.cost.saved_e_slots
                if edge_gemm_csr_match is not None
                else 0
            )
        ),
        "edge_demat_saved_bytes_per_edge": (
            edge_demat_match.cost.saved_bytes_per_edge
            if edge_demat_match is not None
            else (
                edge_gemm_csr_match.cost.saved_bytes_per_edge
                if edge_gemm_csr_match is not None
                else 0
            )
        ),
        "edge_gemm_csr_fused": edge_gemm_csr_match is not None,
        "edge_gemm_csr_rejection_reason": (
            edge_gemm_csr_diag.rejection_reason
            if edge_gemm_csr_diag is not None
            else None
        ),
        "edge_gemm_csr_cost": (
            edge_gemm_csr_match.cost.to_manifest_dict()
            if edge_gemm_csr_match is not None
            else (
                edge_gemm_csr_diag.cost.to_manifest_dict()
                if (
                    edge_gemm_csr_diag is not None
                    and edge_gemm_csr_diag.cost is not None
                )
                else None
            )
        ),
        "fused_fp32_mlp": (mlp_match is not None or fwd_mlp_match is not None),
        "fused_mlp_implementation": (
            mlp_decision.selected
            if mlp_decision is not None
            else (
                (
                    "fp64_forward_smem"
                    if fwd_mlp_match.compute_dtype == "float64"
                    else "fp32_forward_smem"
                )
                if fwd_mlp_match is not None
                else None
            )
        ),
        "fused_mlp_operand_precision": (
            mlp_decision.operand_precision
            if mlp_decision is not None
            else (
                ("fp64" if fwd_mlp_match.compute_dtype == "float64" else "fp32")
                if fwd_mlp_match is not None
                else "none"
            )
        ),
        "fused_mlp_accum_precision": (
            mlp_decision.accum_precision
            if mlp_decision is not None
            else (
                ("fp64" if fwd_mlp_match.compute_dtype == "float64" else "fp32")
                if fwd_mlp_match is not None
                else "none"
            )
        ),
        "fused_mlp_declined_candidates": (
            [[k, v] for k, v in mlp_decision.declined_candidates]
            if mlp_decision is not None
            else []
        ),
        "uses_cusolver": uses_cusolver,
        "uses_conv_gemm": uses_conv_gemm,
        "external_call_symbols": list(ctx.ext_symbols),
        "dynamic_inputs": dynamic_inputs,
        "outputs": outputs_meta,
        "weights_bin": {
            "nbytes": int(blob_cursor),
            "n_parameters": int(n_parameters),
            "weight_storage_dtype": weight_storage_dtype,
            "static_entries": static_entries,
            "weights": weight_entries,
        },
    }

    return cuda_source, manifest
