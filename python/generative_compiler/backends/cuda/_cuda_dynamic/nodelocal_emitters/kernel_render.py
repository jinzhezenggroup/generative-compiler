"""Final CUDA kernel and launch statement rendering for warp-cooperative NodeLocal regions."""

from __future__ import annotations

import typing

from ..nodelocal_inline_simt import InlineSimtBudget
from ..nodelocal_receiver_csr import (
    emit_receiver_csr_kernel_and_launches,
)

if typing.TYPE_CHECKING:
    from .state import NodeLocalRegionState


def render_warp_region_kernel(rs: NodeLocalRegionState) -> tuple[str, str]:
    """Final CUDA kernel and launch statement rendering for warp-cooperative NodeLocal regions."""
    ctx = rs.ctx
    reg = rs.reg
    dyn_slot_id = ctx.dyn_slot_id
    inline_mma_budget = ctx.inline_mma_budget
    inline_simt_budget = ctx.inline_simt_budget
    lowp_1_to_f = ctx.lowp_1_to_f
    lowp_ty = ctx.lowp_ty
    nl_receiver_csr_budget = ctx.nl_receiver_csr_budget
    nl_receiver_csr_launches = ctx.nl_receiver_csr_launches
    plan = ctx.plan
    prefix = ctx.prefix
    _sc_blk_red_maps = rs._sc_blk_red_maps
    _sc_extra_smem_fixed = rs._sc_extra_smem_fixed
    _sc_extra_smem_per_node = rs._sc_extra_smem_per_node
    _sc_sm_red_rows = rs._sc_sm_red_rows
    _sc_unique_maps = rs._sc_unique_maps
    body_lines = rs.body_lines
    eff_smem_offsets = rs.eff_smem_offsets
    eff_use_offs_ptr = rs.eff_use_offs_ptr
    has_inline_mma = rs.has_inline_mma
    has_inline_simt = rs.has_inline_simt
    hoisted_offs = rs.hoisted_offs
    kname = rs.kname
    nl_reg_decls = rs.nl_reg_decls
    node_w = rs.node_w
    nodes_per_blk = rs.nodes_per_blk
    rc_spec = rs.rc_spec
    rc_used_direct_atomic = rs.rc_used_direct_atomic
    reg_mma_specs = rs.reg_mma_specs
    reg_scatters = rs.reg_scatters
    reg_sid = rs.reg_sid
    reg_simt_specs = rs.reg_simt_specs
    simt_smem_f_pad = rs.simt_smem_f_pad
    smem_f = rs.smem_f
    smem_per_sm_nl = rs.smem_per_sm_nl
    smem_slot_args = rs.smem_slot_args
    smem_slot_params = rs.smem_slot_params
    sym_args = rs.sym_args
    sym_params = rs.sym_params
    threads_per_blk = rs.threads_per_blk
    if has_inline_mma:
        _max_r_im = max(sp.r_sub for sp in reg_mma_specs)
        _max_np_im = max(sp.n_pad for sp in reg_mma_specs)
        _mma_a_elems = _max_r_im * 16 * 40
        _mma_w_elems = 32 * (_max_np_im + 8)
        _im_total_smem_b = 16 * smem_f * 4 + (_mma_a_elems + _mma_w_elems) * 2
        _im_min_ctas = max(
            2,
            min(
                inline_mma_budget.target_ctas,
                smem_per_sm_nl // max(1, _im_total_smem_b),
            ),
        )
        ksrc = f"""
__global__ void __launch_bounds__(256, {_im_min_ctas}) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    const uint8_t* __restrict__ fp16_weights_arena,
    uint8_t* __restrict__ dyn_arena{smem_slot_params}{sym_params}) {{
  constexpr int kNodeW = 32;
  __shared__ float sm_all[16][{smem_f}];
  __shared__ {lowp_ty} sm_mma_a[{_mma_a_elems}];
  __shared__ {lowp_ty} sm_mma_w[{_mma_w_elems}];
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int l_lane = tid & 31;
  const unsigned node_mask = 0xffffffffu;
  const int64_t blk_m0 = static_cast<int64_t>(blockIdx.x) * 16LL;
  const int valid_m = static_cast<int>(min(static_cast<int64_t>(16), n_nodes - blk_m0));
  if (valid_m <= 0) return;
{hoisted_offs}{chr(10).join(body_lines)}
}}
"""
        launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
      const int blocks = static_cast<int>((n_nodes + 15LL) / 16LL);
      {kname}<<<blocks, 256, 0, stream>>>(n_nodes, ctx->static_arena, ctx->fp16_weights_arena, ctx->dynamic_arena{smem_slot_args}{sym_args});
    }}
  }}"""
        return ksrc, launch
    if has_inline_simt:
        _is_bm = inline_simt_budget.bm
        _is_bk = inline_simt_budget.bk
        _is_max_w_stride = max(
            InlineSimtBudget.w_stride_for(sp.n_dim) for sp in reg_simt_specs
        )
        _is_ext_a_specs = [
            sp for sp in reg_simt_specs if eff_smem_offsets.get(sp.a_base_step) is None
        ]
        _is_w_elems = _is_bk * _is_max_w_stride
        _is_a_elems = (
            max(sp.r_sub for sp in _is_ext_a_specs) * _is_bm * (_is_bk + 4)
            if _is_ext_a_specs
            else 0
        )
        _is_total_smem_b = (_is_bm * simt_smem_f_pad + _is_w_elems + _is_a_elems) * 4
        _is_min_ctas = max(
            2,
            min(
                inline_simt_budget.target_ctas,
                smem_per_sm_nl // max(1, _is_total_smem_b),
            ),
        )
        _is_a_decl = (
            f"  alignas(16) __shared__ float sm_simt_a[{_is_a_elems}];\n"
            if _is_a_elems > 0
            else ""
        )
        ksrc = f"""
__global__ void __launch_bounds__(256, {_is_min_ctas}) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{smem_slot_params}{sym_params}) {{
  constexpr int kNodeW = 32;
  alignas(16) __shared__ float sm_all[{_is_bm}][{simt_smem_f_pad}];
  alignas(16) __shared__ float sm_simt_w[{_is_w_elems}];
{_is_a_decl}  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int l_lane = tid & 31;
  const unsigned node_mask = 0xffffffffu;
  const int64_t blk_m0 = static_cast<int64_t>(blockIdx.x) * {_is_bm}LL;
  const int valid_m = static_cast<int>(min(static_cast<int64_t>({_is_bm}), n_nodes - blk_m0));
  if (valid_m <= 0) return;
{hoisted_offs}{chr(10).join(body_lines)}
}}
"""
        launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
      const int blocks = static_cast<int>((n_nodes + {_is_bm - 1}LL) / {_is_bm}LL);
      {kname}<<<blocks, 256, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args});
    }}
  }}"""
        return ksrc, launch
    if rc_spec is not None:
        (
            rc_ksrc,
            rc_full,
            rc_pre_zero,
            rc_chunk,
            rc_m1_band,
            rc_m2_chunk,
            rc_m1_skip_pz,
        ) = emit_receiver_csr_kernel_and_launches(
            rc_spec,
            kname=kname,
            prefix=prefix,
            reg_sid=reg_sid,
            smem_f=smem_f,
            smem_slot_params=smem_slot_params,
            smem_slot_args=smem_slot_args,
            sym_params=sym_params,
            sym_args=sym_args,
            hoisted_offs=hoisted_offs,
            nl_reg_decls=nl_reg_decls,
            body_lines=body_lines,
            dyn_slot_id=dyn_slot_id,
            eff_use_offs_ptr=eff_use_offs_ptr,
            lowp_ty=lowp_ty,
            lowp_1_to_f=lowp_1_to_f,
            budget=nl_receiver_csr_budget,
            used_direct_atomic_on_primary=rc_used_direct_atomic[0],
        )
        nl_receiver_csr_launches[reg.region_id] = (
            rc_full,
            rc_pre_zero,
            rc_chunk,
            rc_m1_band,
            rc_m2_chunk,
            rc_m1_skip_pz,
        )
        return rc_ksrc, rc_full
    sc_smem_decl_nl = ""
    sc_init_nl = ""
    if reg_scatters:
        _sc_sm_lines: list[str] = []
        if _sc_blk_red_maps:
            if _sc_sm_red_rows > 1:
                _sc_sm_lines.append(
                    f"  __shared__ float sm_sc_red[kNodesPerBlk][{_sc_sm_red_rows}][33];"
                )
            elif _sc_sm_red_rows == 1:
                _sc_sm_lines.append("  __shared__ float sm_sc_red[kNodesPerBlk][33];")
        _sc_d_loads: list[str] = []
        _sc_sm_stores: list[str] = []
        _sc_chk_lines: list[str] = []
        _sc_blk_reads: list[str] = []
        for _mi_s, (_ms_s, _ds_s) in enumerate(_sc_unique_maps):
            _m_sl_s = dyn_slot_id[_ms_s]
            _m_off_s = (
                f"__ldg(dyn_offs + {_m_sl_s})"
                if eff_use_offs_ptr
                else f"dyn_off_{_m_sl_s}"
            )
            _m_cty_s = (
                "std::int64_t"
                if plan.steps[_ms_s].node.spec.dtype == "int64"
                else "std::int32_t"
            )
            if _mi_s in _sc_blk_red_maps:
                _sc_sm_lines.append(
                    f"  __shared__ int64_t sm_sc_d_{_mi_s}[kNodesPerBlk];"
                )
                _sc_sm_lines.append(f"  __shared__ int sm_sc_single_{_mi_s};")
                _sc_d_loads.append(
                    f"  const int64_t sc_d_{_mi_s} = static_cast<int64_t>(__ldg(reinterpret_cast<const {_m_cty_s}*>(dyn_arena + {_m_off_s}) + static_cast<size_t>(node_i)));\n"
                    f"  bool blk_single_{_mi_s} = false;"
                )
                _sc_sm_stores.append(
                    f"      if (l_lane == 0) sm_sc_d_{_mi_s}[node_in_blk] = sc_d_{_mi_s};"
                )
                _sc_chk_lines.append(
                    f"        {{ const int64_t _d0 = sm_sc_d_{_mi_s}[0]; int _ok = (_d0 >= 0LL && _d0 < sym{_ds_s}) ? 1 : 0;\n"
                    f"        for (int _k = 1; _k < kNodesPerBlk; ++_k) {{ if (sm_sc_d_{_mi_s}[_k] != _d0) _ok = 0; }}\n"
                    f"        sm_sc_single_{_mi_s} = _ok; }}"
                )
                _sc_blk_reads.append(
                    f"      blk_single_{_mi_s} = (sm_sc_single_{_mi_s} != 0);"
                )
            else:
                _sc_d_loads.append(
                    f"  const int64_t sc_d_{_mi_s} = static_cast<int64_t>(__ldg(reinterpret_cast<const {_m_cty_s}*>(dyn_arena + {_m_off_s}) + static_cast<size_t>(node_i)));"
                )
        sc_smem_decl_nl = ("\n".join(_sc_sm_lines) + "\n") if _sc_sm_lines else ""
        if _sc_blk_red_maps:
            sc_init_nl = (
                "  const bool full_blk = (static_cast<int64_t>(blockIdx.x) * kNodesPerBlk + kNodesPerBlk <= n_nodes);\n"
                + "\n".join(_sc_d_loads)
                + "\n  if constexpr (kNodesPerBlk > 1) {\n"
                "    if (full_blk) {\n"
                + "\n".join(_sc_sm_stores)
                + "\n      __syncthreads();\n"
                "      if (threadIdx.x == 0) {\n"
                + "\n".join(_sc_chk_lines)
                + "\n      }\n"
                "      __syncthreads();\n" + "\n".join(_sc_blk_reads) + "\n    }\n  }\n"
            )
        else:
            sc_init_nl = "\n".join(_sc_d_loads) + "\n"
    smem_decl_nl = (
        f"  __shared__ float sm_all[kNodesPerBlk][{smem_f}];\n" if smem_f > 0 else ""
    ) + sc_smem_decl_nl
    smem_ptr_nl = (
        "  float* __restrict__ sm_node = sm_all[node_in_blk];\n" if smem_f > 0 else ""
    )
    reg_decls_nl = ("\n".join(nl_reg_decls) + "\n") if nl_reg_decls else ""
    # Derive minBlocksPerMultiprocessor from CudaTargetInfo SMEM and 64-reg
    # occupancy budgets so kernels just above 64 regs (e.g. 66..74 regs) do
    # not drop a full CTA/SM occupancy wave.
    _regs_sm_lb = int(getattr(plan.target, "registers_per_sm", 65536))
    _max_blk_lb = max(1, int(getattr(plan.target, "maximum_blocks_per_sm", 16)))
    _smem_blk_lb = max(
        1,
        nodes_per_blk * (smem_f * 4 + _sc_extra_smem_per_node) + _sc_extra_smem_fixed,
    )
    _ctas_smem_lb = smem_per_sm_nl // _smem_blk_lb
    _ctas_64r_lb = _regs_sm_lb // (64 * threads_per_blk)
    nl_min_ctas_main = max(2, min(_max_blk_lb, _ctas_smem_lb, _ctas_64r_lb))
    _sc_band_params = (
        ",\n    const int32_t* __restrict__ d_band_rptr = nullptr,\n"
        "    int32_t band_n0 = 0,\n"
        "    int32_t band_n1 = 0"
        if reg_scatters
        else ""
    )
    _sc_band_clamp = (
        "  if (d_band_rptr != nullptr) {\n"
        "    const int64_t _be = static_cast<int64_t>(__ldg(d_band_rptr + band_n1) - __ldg(d_band_rptr + band_n0));\n"
        "    if (_be < n_nodes) n_nodes = (_be > 0LL ? _be : 0LL);\n"
        "  }\n"
        if reg_scatters
        else ""
    )
    ksrc = f"""
template <int kNodeW, int kNodesPerBlk>
__global__ void __launch_bounds__(kNodeW * kNodesPerBlk, (kNodesPerBlk == 1 ? 4 : {nl_min_ctas_main})) {kname}(
    int64_t n_nodes,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena{smem_slot_params}{sym_params}{_sc_band_params}) {{
{smem_decl_nl}{_sc_band_clamp}  constexpr int kNodeShift = (kNodeW == 8) ? 3 : ((kNodeW == 16) ? 4 : 5);
  const int node_in_blk = (kNodesPerBlk == 1) ? 0 : (threadIdx.x >> kNodeShift);
  const int l_lane = threadIdx.x & (kNodeW - 1);
  const unsigned node_mask = (kNodeW == 8)
      ? (0xffu << ((node_in_blk & 3) * 8))
      : ((kNodeW == 16) ? ((node_in_blk & 1) ? 0xffff0000u : 0x0000ffffu) : 0xffffffffu);
  const int64_t node_i = static_cast<int64_t>(blockIdx.x) * kNodesPerBlk + node_in_blk;
  if (node_i >= n_nodes) return;
{hoisted_offs}{sc_init_nl}{smem_ptr_nl}{reg_decls_nl}{chr(10).join(body_lines)}
}}
"""
    launch = f"""  {{
    const int64_t n_nodes = ctx->sym_extents[{reg_sid}];
    if (n_nodes > 0) {{
      if (n_nodes <= 1536) {{
        {kname}<32, 1><<<static_cast<int>(n_nodes), 32, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args});
      }} else {{
        const int blocks = static_cast<int>((n_nodes + {nodes_per_blk - 1}LL) / {nodes_per_blk}LL);
        {kname}<{node_w}, {nodes_per_blk}><<<blocks, {threads_per_blk}, 0, stream>>>(n_nodes, ctx->static_arena, ctx->dynamic_arena{smem_slot_args}{sym_args});
      }}
    }}
  }}"""
    return ksrc, launch
