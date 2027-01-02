"""Warp-cooperative 2D matmul, sampled contraction, and structural sparsity emitters.

Extracted from :mod:`generative_compiler.tensor.cuda_resident_dynamic_emit` so
warp-level NodeLocal contraction lowering and structural sparsity analysis live
in a dedicated, self-contained module.
"""

from __future__ import annotations

import math
import typing

from ....ir.dynamic_symbolic import SymDim, _sym_product
from ....opt.static_support import (
    SP_ONE as _SP_ONE,
)
from ....opt.static_support import (
    SP_ZERO as _SP_ZERO,
)
from ....opt.static_support import (
    AffineEntry,
    StaticSupport,
    analyze_plan_static_support,
)
from ..cuda_resident_dynamic_plan import (
    _cuda_lit,
)
from .nodelocal_opt import (
    WeightedFoldConsumer,
    emit_batched_nt_matmul_k32,
    emit_batched_scatter_epilogue_chunk,
    emit_opt_warp_sampled_contract,
)


def _compute_structural_sparsity_masks(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    depends_on_runtime_input: list[bool],
    weight_feeds: typing.Mapping[str, typing.Any] | None,
    output_step_set: typing.AbstractSet[int] = frozenset(),
) -> tuple[
    dict[int, tuple[str | None, int | None, tuple[int, ...], list[int]]],
    dict[int, tuple[str | None, int | None, tuple[int, ...], list[int]]],
]:
    """Propagate compile-time structural zero/one masks (forward) and live demand masks (backward)."""
    _, struct_masks, demand_masks = analyze_plan_static_support(
        plan,
        sym_shapes,
        depends_on_runtime_input,
        weight_feeds,
        output_step_set,
    )
    return struct_masks, demand_masks


def _try_emit_warp_sampled_contract(
    *,
    s: int,
    st_s: typing.Any,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    reg: typing.Any,
    reg_sym: str,
    eff_smem_offsets: typing.Mapping[int, int],
    dyn_slot_id: typing.Mapping[int, int],
    fp16_dyn_steps: typing.AbstractSet[int],
    eff_use_offs_ptr: bool,
    fp16_step: int | None,
    fp16_skip_f32: bool,
    lowp_ty: str,
    lowp_f_to_1: str,
    lowp_1_to_f: str,
    nl_reg_promoted: typing.Mapping[int, int] | None = None,
    nl_reg_var_names: typing.Mapping[int, str] | None = None,
    nl_virtual_row_loads: typing.Mapping[int, typing.Callable[[str, str], str]]
    | None = None,
    smem_stage_off: int | None = None,
) -> str | None:
    """Emit a zero-dense-buffer warp-cooperative (kNodeW=32) kernel for ``sampled_contract``.

    Delegates to :func:`emit_opt_warp_sampled_contract` for 16-way warp
    butterfly reductions, virtualized row-operand loading, and coalesced
    register/SMEM-staged HBM stores.
    """
    return emit_opt_warp_sampled_contract(
        s=s,
        st_s=st_s,
        plan=plan,
        sym_shapes=sym_shapes,
        reg=reg,
        reg_sym=reg_sym,
        eff_smem_offsets=eff_smem_offsets,
        dyn_slot_id=dyn_slot_id,
        fp16_dyn_steps=fp16_dyn_steps,
        eff_use_offs_ptr=eff_use_offs_ptr,
        fp16_step=fp16_step,
        fp16_skip_f32=fp16_skip_f32,
        lowp_ty=lowp_ty,
        lowp_f_to_1=lowp_f_to_1,
        lowp_1_to_f=lowp_1_to_f,
        cuda_lit_fn=_cuda_lit,
        nl_reg_promoted=nl_reg_promoted,
        nl_reg_var_names=nl_reg_var_names,
        nl_virtual_row_loads=nl_virtual_row_loads,
        smem_stage_off=smem_stage_off,
    )


def _try_emit_warp_2d_matmul(
    *,
    s: int,
    st_s: typing.Any,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    reg: typing.Any,
    reg_sym: str,
    eff_smem_offsets: typing.Mapping[int, int],
    dyn_slot_id: typing.Mapping[int, int],
    fp16_dyn_steps: typing.AbstractSet[int],
    eff_use_offs_ptr: bool,
    fp16_step: int | None,
    fp16_skip_f32: bool,
    lowp_ty: str,
    lowp_f_to_1: str,
    lowp_1_to_f: str,
    struct_masks: typing.Mapping[
        int, tuple[str | None, int | None, tuple[int, ...], list[int]]
    ]
    | None = None,
    demand_masks: typing.Mapping[
        int, tuple[str | None, int | None, tuple[int, ...], list[int]]
    ]
    | None = None,
    is_small_region: bool = False,
    direct_sparse_a: tuple[int, bool, StaticSupport, tuple[int, ...]] | None = None,
    static_offsets: typing.Mapping[int, int] | None = None,
    uniform_constants: typing.Mapping[int, typing.Any] | None = None,
    nl_reg_promoted: typing.Mapping[int, int] | None = None,
    nl_reg_var_names: typing.Mapping[int, str] | None = None,
    nl_scatter_store_fn: typing.Callable[[int, str, bool], list[str]] | None = None,
    nl_virtual_row_loads: typing.Mapping[int, typing.Callable[[str, str], str]]
    | None = None,
    nl_scatter_batch_ctx: tuple[
        typing.Sequence[tuple[int, int, int, int]],
        typing.Mapping[tuple[int, int], int],
        int | None,
        int,
        bool,
        typing.AbstractSet[int],
    ]
    | None = None,
    nl_weighted_fold: WeightedFoldConsumer | None = None,
) -> str | None:
    """Emit a warp-cooperative register-tiled 2D batched matmul (NT / NN / TN) inside NodeLocal.

    Handles arbitrary static inner dimensions ``(M, N, K)`` by tiling ``N`` (or ``K`` for NT)
    across 32-lane warp strips while capping per-lane register arrays so occupancy stays high.
    Returns the CUDA block statement or ``None`` if the step does not match a 3D batched matmul.
    """
    a_mm = st_s.node.attrs
    out_lbls_mm = tuple(a_mm["output"])
    sh_mm = sym_shapes[s]
    if not (
        len(st_s.inputs) == 2
        and len(out_lbls_mm) == 3
        and sh_mm
        and sh_mm[0].sym == reg_sym
        and sh_mm[0].factor == 1
        and len(sh_mm) == 3
        and sh_mm[1].is_static
        and sh_mm[2].is_static
    ):
        return None
    m_mm, n_mm = int(sh_mm[1].factor), int(sh_mm[2].factor)
    m_lbl_mm, n_lbl_mm = out_lbls_mm[1], out_lbls_mm[2]
    in0_mm, in1_mm = st_s.inputs
    l0_mm, l1_mm = tuple(a_mm["labels"][0]), tuple(a_mm["labels"][1])
    sh0_mm, sh1_mm = sym_shapes[in0_mm], sym_shapes[in1_mm]

    def _unwrap_mm_operand(ch_raw: int, expected_elems: int) -> int | None:
        """Unwrap contiguous virtual reshape/stop_gradient views to a materialized SMEM/HBM source."""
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
        if not (
            sh_c
            and sh_c[0].sym == reg_sym
            and sh_c[0].factor == 1
            and all(d.is_static for d in sh_c[1:])
            and math.prod(int(d.factor) for d in sh_c[1:]) == expected_elems
            and plan.steps[cur].node.spec.dtype == "float32"
        ):
            return None
        if (
            cur not in eff_smem_offsets
            and cur not in dyn_slot_id
            and (nl_reg_promoted is None or cur not in nl_reg_promoted)
            and (nl_virtual_row_loads is None or cur not in nl_virtual_row_loads)
        ):
            return None
        return cur

    if not (
        len(l0_mm) == 3
        and len(l1_mm) == 3
        and l0_mm[0] == out_lbls_mm[0]
        and l1_mm[0] == out_lbls_mm[0]
        and sh0_mm[0].sym == reg_sym
        and sh0_mm[0].factor == 1
        and sh1_mm[0].sym == reg_sym
        and sh1_mm[0].factor == 1
        and sh0_mm[1].is_static
        and sh0_mm[2].is_static
        and sh1_mm[1].is_static
        and sh1_mm[2].is_static
        and plan.steps[in0_mm].node.spec.dtype == "float32"
        and plan.steps[in1_mm].node.spec.dtype == "float32"
    ):
        return None
    in0_src = (
        -1
        if (direct_sparse_a is not None and direct_sparse_a[0] == 0)
        else _unwrap_mm_operand(in0_mm, int(sh0_mm[1].factor) * int(sh0_mm[2].factor))
    )
    in1_src = (
        -1
        if (direct_sparse_a is not None and direct_sparse_a[0] == 1)
        else _unwrap_mm_operand(in1_mm, int(sh1_mm[1].factor) * int(sh1_mm[2].factor))
    )
    if in0_src is None or in1_src is None:
        return None

    def _in_fast_local(ch_x: int) -> bool:
        return ch_x in eff_smem_offsets or (
            nl_reg_promoted is not None and ch_x in nl_reg_promoted
        )

    def _mm_load_2d(
        ch_x: int, r_expr: str, c_expr: str, n_rows_x: int, n_cols_x: int
    ) -> str | None:
        if nl_virtual_row_loads and ch_x in nl_virtual_row_loads:
            if n_cols_x == 32 and c_expr in (
                "col",
                "l_lane",
                "static_cast<unsigned int>(l_lane)",
            ):
                return nl_virtual_row_loads[ch_x](r_expr, c_expr)
            return None
        if nl_reg_promoted and ch_x in nl_reg_promoted:
            if (
                n_cols_x == 32
                and nl_reg_promoted[ch_x] == n_rows_x * 32
                and c_expr in ("col", "l_lane", "static_cast<unsigned int>(l_lane)")
            ):
                _rv_x = (
                    nl_reg_var_names.get(ch_x, f"reg_s{ch_x}")
                    if nl_reg_var_names
                    else f"reg_s{ch_x}"
                )
                return f"{_rv_x}[{r_expr}]"
            return None
        flat_x = f"{r_expr} * {n_cols_x}u + {c_expr}"
        if ch_x in eff_smem_offsets:
            return f"sm_node[{eff_smem_offsets[ch_x]} + {flat_x}]"
        if ch_x in dyn_slot_id:
            sl_x = dyn_slot_id[ch_x]
            off_x = (
                f"__ldg(dyn_offs + {sl_x})" if eff_use_offs_ptr else f"dyn_off_{sl_x}"
            )
            if ch_x in fp16_dyn_steps:
                return (
                    f"{lowp_1_to_f}(gqc_ldg_lowp(reinterpret_cast<const {lowp_ty}*>(dyn_arena + {off_x}) "
                    f"+ static_cast<size_t>(node_i) * {n_rows_x * n_cols_x}ULL + {flat_x}))"
                )
            return (
                f"__ldg(reinterpret_cast<const float*>(dyn_arena + {off_x}) "
                f"+ static_cast<size_t>(node_i) * {n_rows_x * n_cols_x}ULL + {flat_x})"
            )
        return None

    def _mm_stores(col_expr: str, row_expr: str = "am") -> list[str]:
        out_s = nl_weighted_fold.fold_step if nl_weighted_fold is not None else s
        out_m = nl_weighted_fold.r_out if nl_weighted_fold is not None else m_mm
        stores: list[str] = []
        if (
            nl_reg_promoted
            and out_s in nl_reg_promoted
            and n_mm == 32
            and nl_reg_promoted[out_s] == out_m * 32
            and col_expr in ("col", "l_lane", "static_cast<unsigned int>(l_lane)")
        ):
            _rv_s = (
                nl_reg_var_names.get(out_s, f"reg_s{out_s}")
                if nl_reg_var_names
                else f"reg_s{out_s}"
            )
            stores.append(f"{_rv_s}[{row_expr}] = val_s;")
        elif out_s in eff_smem_offsets and out_s in reg.smem_offsets:
            stores.append(
                f"sm_node[{eff_smem_offsets[out_s]} + {row_expr} * {n_mm}u + {col_expr}] = val_s;"
            )
        if nl_scatter_store_fn is not None:
            _sc_blk_ok = bool(
                n_mm == 32
                and col_expr in ("col", "l_lane", "static_cast<unsigned int>(l_lane)")
            )
            _sc_ep = nl_scatter_store_fn(
                out_s, f"{row_expr} * {n_mm}u + {col_expr}", _sc_blk_ok
            )
            if _sc_ep:
                stores.extend(_sc_ep)
        if out_s in reg.external_outputs and out_s in dyn_slot_id:
            sl_o = dyn_slot_id[out_s]
            off_o = (
                f"__ldg(dyn_offs + {sl_o})" if eff_use_offs_ptr else f"dyn_off_{sl_o}"
            )
            if not (out_s == fp16_step and fp16_skip_f32):
                if out_s in fp16_dyn_steps:
                    stores.append(
                        f"reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_o})"
                        f"[static_cast<size_t>(node_i) * {out_m * n_mm}ULL + {row_expr} * {n_mm}u + {col_expr}] = {lowp_f_to_1}(val_s);"
                    )
                else:
                    stores.append(
                        f"reinterpret_cast<float*>(dyn_arena + {off_o})"
                        f"[static_cast<size_t>(node_i) * {out_m * n_mm}ULL + {row_expr} * {n_mm}u + {col_expr}] = val_s;"
                    )
            if out_s == fp16_step:
                stores.append(
                    f"fp16_out[static_cast<size_t>(node_i) * {out_m * n_mm}ULL + {row_expr} * {n_mm}u + {col_expr}] = {lowp_f_to_1}(val_s);"
                )
        return stores

    coeff = a_mm["coefficient"]
    # Path A: NT (K innermost on both operands, K >= 16, M >= 4, N >= 4).
    if (
        4 <= m_mm
        and 4 <= n_mm
        and l0_mm[2] == l1_mm[2]
        and l0_mm[2] not in out_lbls_mm
        and int(sh0_mm[2].factor) >= 16
        and int(sh0_mm[2].factor) == int(sh1_mm[2].factor)
        and (
            (l0_mm[1] == m_lbl_mm and l1_mm[1] == n_lbl_mm)
            or (l0_mm[1] == n_lbl_mm and l1_mm[1] == m_lbl_mm)
        )
    ):
        k_nt = int(sh0_mm[2].factor)
        a_ch_nt, b_ch_nt = (
            (in0_src, in1_src) if l0_mm[1] == m_lbl_mm else (in1_src, in0_src)
        )
        scaled_nt = (
            "row_out"
            if coeff == (1, 1)
            else f"({_cuda_lit('float32', coeff)} * row_out)"
        )
        if k_nt <= 32:
            # Resolve optional backward output demand mask (M, N) to skip dead dot products.
            nt_dmask: list[list[int]] | None = None
            if demand_masks and s in demand_masks and m_mm <= 32 and n_mm <= 32:
                _dsym, _dax, _dsh, _dvals = demand_masks[s]
                if (
                    (_dsym is None or (_dsym == reg_sym and _dax == 0))
                    and len(_dvals) == m_mm * n_mm
                    and sum(_dvals) <= int(0.75 * m_mm * n_mm)
                ):
                    nt_dmask = [_dvals[r * n_mm : (r + 1) * n_mm] for r in range(m_mm)]
            a_ld_raw = _mm_load_2d(
                a_ch_nt, "am", "static_cast<unsigned int>(l_lane)", m_mm, k_nt
            )
            b_ld_raw = _mm_load_2d(
                b_ch_nt, "bn", "static_cast<unsigned int>(l_lane)", n_mm, k_nt
            )
            if a_ld_raw is not None and b_ld_raw is not None:
                a_ld = (
                    a_ld_raw
                    if k_nt == 32
                    else f"((l_lane < {k_nt}) ? ({a_ld_raw}) : 0.0f)"
                )
                b_ld = (
                    b_ld_raw
                    if k_nt == 32
                    else f"((l_lane < {k_nt}) ? ({b_ld_raw}) : 0.0f)"
                )
                if nt_dmask is not None and (
                    (_in_fast_local(b_ch_nt) and n_mm <= 32)
                    or (_in_fast_local(a_ch_nt) and m_mm <= 48 and n_mm <= 32)
                ):
                    # Block-grouped demand-masked NT contraction:
                    # Partition active rows by their identical live-column masks.
                    # Chunk wide column groups (>8 live columns) into <=8-col slices
                    # so each slice stays within the <=8-way butterfly shuffle budget.
                    # Load each slice's B columns ONCE into registers, interleave the
                    # warp shuffle butterfly across live columns, and emit coalesced
                    # row-major stores.
                    _grp_rows: dict[tuple[int, ...], list[int]] = {}
                    _zero_rows: list[int] = []
                    for am_i in range(m_mm):
                        cols_i = tuple(
                            bn_i for bn_i in range(n_mm) if bool(nt_dmask[am_i][bn_i])
                        )
                        if not cols_i:
                            _zero_rows.append(am_i)
                        else:
                            _grp_rows.setdefault(cols_i, []).append(am_i)
                    if _grp_rows and all(len(cols_g) <= 16 for cols_g in _grp_rows):
                        _internal_only_nt = (
                            s not in reg.external_outputs and s in eff_smem_offsets
                        )
                        _reg_coal_hbm = (
                            (not _internal_only_nt)
                            and (s in reg.external_outputs)
                            and (s in dyn_slot_id)
                            and (s not in eff_smem_offsets)
                            and (s != fp16_step)
                            and (m_mm * n_mm <= 384)
                        )
                        blk_blocks: list[str] = []
                        if _reg_coal_hbm:
                            n_flat_nt = m_mm * n_mm
                            n_slots_nt = (n_flat_nt + 31) // 32
                            for sk_i in range(n_slots_nt):
                                blk_blocks.append(f"    float nt_out_{sk_i} = 0.0f;")
                        elif not _internal_only_nt:
                            for am_z in _zero_rows:
                                stores_z = _mm_stores(
                                    "static_cast<unsigned int>(l_lane)",
                                    row_expr=f"{am_z}u",
                                )
                                blk_blocks.append(
                                    f"    if (l_lane < {n_mm}) {{ const float val_s = 0.0f; {' '.join(stores_z)} }}"
                                )

                        def _emit_butterfly_reduce_lines(
                            acc_vars: list[str],
                        ) -> tuple[list[str], str]:
                            """Emit butterfly warp reduce-scatter for 2..8 accumulators.

                            Halves the active accumulator count at each power-of-2
                            stride (bit = 1, 2, ...), then finishes the remaining
                            XOR shuffles on a single scalar ``rs`` so lane ``m``
                            (and ``m + k*p2``) holds ``sum(acc_vars[m])``.
                            """
                            n_a = len(acc_vars)
                            p2 = 1 << (n_a - 1).bit_length()
                            cur: list[str | None] = list(acc_vars) + [None] * (p2 - n_a)
                            out_l: list[str] = []
                            st_i = 0
                            bit = 1
                            while len(cur) > 1:
                                nxt: list[str | None] = []
                                for k_i in range(0, len(cur), 2):
                                    lo_v, hi_v = cur[k_i], cur[k_i + 1]
                                    if lo_v is None and hi_v is None:
                                        nxt.append(None)
                                        continue
                                    lo_e = lo_v if lo_v is not None else "0.0f"
                                    hi_e = hi_v if hi_v is not None else "0.0f"
                                    vn = f"br_{st_i}_{k_i // 2}"
                                    out_l.append(
                                        f"        float {vn} = ((l_lane & {bit}) ? ({lo_e}) : ({hi_e}));"
                                    )
                                    out_l.append(
                                        f"        {vn} = ((l_lane & {bit}) ? ({hi_e}) : ({lo_e})) + __shfl_xor_sync(node_mask, {vn}, {bit}, 32);"
                                    )
                                    nxt.append(vn)
                                cur = nxt
                                bit <<= 1
                                st_i += 1
                            rs_v = cur[0]
                            assert rs_v is not None
                            sh_off = p2
                            while sh_off <= 16:
                                out_l.append(
                                    f"        {rs_v} += __shfl_xor_sync(node_mask, {rs_v}, {sh_off}, 32);"
                                )
                                sh_off <<= 1
                            return out_l, rs_v

                        for cols_g_full, rows_g in _grp_rows.items():
                            cols_chunks = [
                                cols_g_full[c0 : c0 + 8]
                                for c0 in range(0, len(cols_g_full), 8)
                            ]
                            if (
                                len(cols_chunks) > 1
                                and not _reg_coal_hbm
                                and not _internal_only_nt
                                and len(cols_g_full) < n_mm
                            ):
                                live_all_cond = " || ".join(
                                    f"(l_lane == {c_g})" for c_g in cols_g_full
                                )
                                z_lines = [
                                    f"    if (l_lane < {n_mm} && !({live_all_cond})) {{",
                                    "      const float val_s = 0.0f;",
                                ]
                                for am_z in rows_g:
                                    stores_z = _mm_stores(
                                        "static_cast<unsigned int>(l_lane)",
                                        row_expr=f"{am_z}u",
                                    )
                                    z_lines.append(f"      {' '.join(stores_z)}")
                                z_lines.append("    }")
                                blk_blocks.append("\n".join(z_lines))
                            for cols_g in cols_chunks:
                                g_lines: list[str] = ["    {"]
                                for ci_g, bn_g in enumerate(cols_g):
                                    b_ld_g = _mm_load_2d(
                                        b_ch_nt,
                                        f"{bn_g}u",
                                        "static_cast<unsigned int>(l_lane)",
                                        n_mm,
                                        k_nt,
                                    )
                                    assert b_ld_g is not None
                                    b_ld_ge = (
                                        b_ld_g
                                        if k_nt == 32
                                        else f"((l_lane < {k_nt}) ? ({b_ld_g}) : 0.0f)"
                                    )
                                    g_lines.append(
                                        f"      const float bg_{ci_g} = {b_ld_ge};"
                                    )
                                live_col_cond = (
                                    " || ".join(f"(l_lane == {c_g})" for c_g in cols_g)
                                    if (_internal_only_nt or len(cols_chunks) > 1)
                                    else f"l_lane < {n_mm}"
                                )
                                # Batch pairs of rows into a single <=8-way butterfly
                                # warp reduce-scatter when writing register-buffered
                                # outputs, cutting __shfl_xor_sync counts by ~3x.
                                row_batches: list[list[int]] = []
                                if _reg_coal_hbm and 2 <= len(cols_g) <= 4:
                                    r_pos = 0
                                    while r_pos < len(rows_g):
                                        if r_pos + 1 < len(rows_g):
                                            row_batches.append(
                                                [rows_g[r_pos], rows_g[r_pos + 1]]
                                            )
                                            r_pos += 2
                                        else:
                                            row_batches.append([rows_g[r_pos]])
                                            r_pos += 1
                                else:
                                    row_batches = [[am_i] for am_i in rows_g]

                                for r_batch in row_batches:
                                    g_lines.append("      {")
                                    acc_vars: list[str] = []
                                    batch_meta: list[tuple[int, int]] = []
                                    for rb_i, am_i in enumerate(r_batch):
                                        a_ld_c = _mm_load_2d(
                                            a_ch_nt,
                                            f"{am_i}u",
                                            "static_cast<unsigned int>(l_lane)",
                                            m_mm,
                                            k_nt,
                                        )
                                        assert a_ld_c is not None
                                        a_ld_ce = (
                                            a_ld_c
                                            if k_nt == 32
                                            else f"((l_lane < {k_nt}) ? ({a_ld_c}) : 0.0f)"
                                        )
                                        a_vn = (
                                            "a_val"
                                            if len(r_batch) == 1
                                            else f"a_val_{rb_i}"
                                        )
                                        g_lines.append(
                                            f"        const float {a_vn} = {a_ld_ce};"
                                        )
                                        for ci_g, bn_g in enumerate(cols_g):
                                            av_name = f"acc_{len(acc_vars)}"
                                            g_lines.append(
                                                f"        float {av_name} = {a_vn} * bg_{ci_g};"
                                            )
                                            acc_vars.append(av_name)
                                            batch_meta.append((am_i, bn_g))

                                    if len(acc_vars) >= 2:
                                        bf_lines, rs_var = _emit_butterfly_reduce_lines(
                                            acc_vars
                                        )
                                        g_lines.extend(bf_lines)
                                        if _reg_coal_hbm:
                                            sk_groups: dict[
                                                int, list[tuple[int, int]]
                                            ] = {}
                                            for m_idx, (am_i, bn_g) in enumerate(
                                                batch_meta
                                            ):
                                                flat_i = am_i * n_mm + bn_g
                                                sk_groups.setdefault(
                                                    flat_i // 32, []
                                                ).append((flat_i % 32, m_idx))
                                            for sk_i, items in sk_groups.items():
                                                g_lines.append("        {")
                                                g_lines.append(
                                                    "          int src_l = 0;"
                                                )
                                                for it_k, (ow_l, m_idx) in enumerate(
                                                    items
                                                ):
                                                    kw_s = (
                                                        "if" if it_k == 0 else "else if"
                                                    )
                                                    g_lines.append(
                                                        f"          {kw_s} (l_lane == {ow_l}) src_l = {m_idx};"
                                                    )
                                                g_lines.append(
                                                    f"          const float v_r = __shfl_sync(node_mask, {rs_var}, src_l, 32);"
                                                )
                                                v_out = (
                                                    "v_r"
                                                    if coeff == (1, 1)
                                                    else f"({_cuda_lit('float32', coeff)} * v_r)"
                                                )
                                                ow_cond = " || ".join(
                                                    f"(l_lane == {ow_l})"
                                                    for ow_l, _ in items
                                                )
                                                g_lines.append(
                                                    f"          if ({ow_cond}) nt_out_{sk_i} = {v_out};"
                                                )
                                                g_lines.append("        }")
                                        else:
                                            am_i = r_batch[0]
                                            stores_am = _mm_stores(
                                                "static_cast<unsigned int>(l_lane)",
                                                row_expr=f"{am_i}u",
                                            )
                                            g_lines.append("        int src_l = 0;")
                                            for ci_g, bn_g in enumerate(cols_g):
                                                kw_s = "if" if ci_g == 0 else "else if"
                                                g_lines.append(
                                                    f"        {kw_s} (l_lane == {bn_g}) src_l = {ci_g};"
                                                )
                                            g_lines.append(
                                                f"        const float v_r = __shfl_sync(node_mask, {rs_var}, src_l, 32);"
                                            )
                                            col_hit = " || ".join(
                                                f"(l_lane == {bn_g})" for bn_g in cols_g
                                            )
                                            g_lines.append(
                                                f"        const float row_out = ({col_hit}) ? v_r : 0.0f;"
                                            )
                                            g_lines.append(
                                                f"        if ({live_col_cond}) {{"
                                            )
                                            g_lines.append(
                                                f"          const float val_s = {scaled_nt};"
                                            )
                                            g_lines.append(
                                                f"          {' '.join(stores_am)}"
                                            )
                                            g_lines.append("        }")
                                    else:
                                        for sh_off in (16, 8, 4, 2, 1):
                                            g_lines.append(
                                                f"        acc_0 += __shfl_xor_sync(node_mask, acc_0, {sh_off}, 32);"
                                            )
                                        am_i, bn_g = batch_meta[0]
                                        if _reg_coal_hbm:
                                            flat_i = am_i * n_mm + bn_g
                                            sk_i = flat_i // 32
                                            ow_l = flat_i % 32
                                            v_acc = (
                                                "acc_0"
                                                if coeff == (1, 1)
                                                else f"({_cuda_lit('float32', coeff)} * acc_0)"
                                            )
                                            g_lines.append(
                                                f"        if (l_lane == {ow_l}) nt_out_{sk_i} = {v_acc};"
                                            )
                                        else:
                                            stores_am = _mm_stores(
                                                "static_cast<unsigned int>(l_lane)",
                                                row_expr=f"{am_i}u",
                                            )
                                            g_lines.append(
                                                f"        const float row_out = (l_lane == {bn_g}) ? acc_0 : 0.0f;"
                                            )
                                            g_lines.append(
                                                f"        if ({live_col_cond}) {{"
                                            )
                                            g_lines.append(
                                                f"          const float val_s = {scaled_nt};"
                                            )
                                            g_lines.append(
                                                f"          {' '.join(stores_am)}"
                                            )
                                            g_lines.append("        }")
                                    g_lines.append("      }")
                                g_lines.append("    }")
                                blk_blocks.append("\n".join(g_lines))
                        if _reg_coal_hbm:
                            sl_nt = dyn_slot_id[s]
                            off_nt = (
                                f"__ldg(dyn_offs + {sl_nt})"
                                if eff_use_offs_ptr
                                else f"dyn_off_{sl_nt}"
                            )
                            n_flat_nt = m_mm * n_mm
                            n_slots_nt = (n_flat_nt + 31) // 32
                            for sk_i in range(n_slots_nt):
                                base_nt = sk_i * 32
                                rem_nt = n_flat_nt - base_nt
                                if s in fp16_dyn_steps:
                                    st_nt = (
                                        f"reinterpret_cast<{lowp_ty}*>(dyn_arena + {off_nt})"
                                        f"[static_cast<size_t>(node_i) * {n_flat_nt}ULL + {base_nt}u + static_cast<unsigned int>(l_lane)]"
                                        f" = {lowp_f_to_1}(nt_out_{sk_i});"
                                    )
                                else:
                                    st_nt = (
                                        f"reinterpret_cast<float*>(dyn_arena + {off_nt})"
                                        f"[static_cast<size_t>(node_i) * {n_flat_nt}ULL + {base_nt}u + static_cast<unsigned int>(l_lane)]"
                                        f" = nt_out_{sk_i};"
                                    )
                                if rem_nt >= 32:
                                    blk_blocks.append(f"    {st_nt}")
                                else:
                                    blk_blocks.append(
                                        f"    if (l_lane < {rem_nt}) {{ {st_nt} }}"
                                    )
                        return "  {\n" + "\n".join(blk_blocks) + "\n  }"
                if nt_dmask is not None and _in_fast_local(b_ch_nt) and n_mm <= 32:
                    # Demand-masked streaming SMEM-B NT contraction: skip all provably
                    # dead (am, bn) dot products (zero b_reg, 0 SMEM bank conflicts).
                    row_blocks: list[str] = []
                    for am_i in range(m_mm):
                        live_bns = [
                            bn_i for bn_i in range(n_mm) if bool(nt_dmask[am_i][bn_i])
                        ]
                        stores_am = _mm_stores(
                            "static_cast<unsigned int>(l_lane)", row_expr=f"{am_i}u"
                        )
                        if not live_bns:
                            row_blocks.append(
                                f"    if (l_lane < {n_mm}) {{ const float val_s = 0.0f; {' '.join(stores_am)} }}"
                            )
                            continue
                        a_ld_c = _mm_load_2d(
                            a_ch_nt,
                            f"{am_i}u",
                            "static_cast<unsigned int>(l_lane)",
                            m_mm,
                            k_nt,
                        )
                        assert a_ld_c is not None
                        a_ld_ce = (
                            a_ld_c
                            if k_nt == 32
                            else f"((l_lane < {k_nt}) ? ({a_ld_c}) : 0.0f)"
                        )
                        bns_lit = ", ".join(str(x) for x in live_bns)
                        row_blocks.append(
                            f"    {{\n"
                            f"      static constexpr uint8_t kBns[{len(live_bns)}] = {{{bns_lit}}};\n"
                            f"      const float a_val = {a_ld_ce};\n"
                            f"      float row_out = 0.0f;\n"
                            f"#pragma unroll 1\n"
                            f"      for (unsigned int bi = 0; bi < {len(live_bns)}u; ++bi) {{\n"
                            f"        const unsigned int bn = static_cast<unsigned int>(kBns[bi]);\n"
                            f"        float acc = a_val * ({b_ld});\n"
                            f"        acc += __shfl_xor_sync(node_mask, acc, 16, 32);\n"
                            f"        acc += __shfl_xor_sync(node_mask, acc, 8, 32);\n"
                            f"        acc += __shfl_xor_sync(node_mask, acc, 4, 32);\n"
                            f"        acc += __shfl_xor_sync(node_mask, acc, 2, 32);\n"
                            f"        acc += __shfl_xor_sync(node_mask, acc, 1, 32);\n"
                            f"        if (l_lane == static_cast<int>(bn)) row_out = acc;\n"
                            f"      }}\n"
                            f"      if (l_lane < {n_mm}) {{\n"
                            f"        const float val_s = {scaled_nt};\n"
                            f"        {' '.join(stores_am)}\n"
                            f"      }}\n"
                            f"    }}"
                        )
                    return "  {\n" + "\n".join(row_blocks) + "\n  }"
                if nt_dmask is not None and _in_fast_local(a_ch_nt) and m_mm <= 32:
                    # Demand-masked streaming SMEM-A / HBM-B NT contraction: coalesced
                    # once-per-live-column HBM load + skip all dead (am, bn) dot products.
                    scaled_col = (
                        "col_out"
                        if coeff == (1, 1)
                        else f"({_cuda_lit('float32', coeff)} * col_out)"
                    )
                    col_blocks: list[str] = []
                    for bn_i in range(n_mm):
                        live_ams = [
                            am_i for am_i in range(m_mm) if bool(nt_dmask[am_i][bn_i])
                        ]
                        stores_bn = _mm_stores(
                            f"{bn_i}u", row_expr="static_cast<unsigned int>(l_lane)"
                        )
                        if not live_ams:
                            col_blocks.append(
                                f"    if (l_lane < {m_mm}) {{ const float val_s = 0.0f; {' '.join(stores_bn)} }}"
                            )
                            continue
                        b_ld_c = _mm_load_2d(
                            b_ch_nt,
                            f"{bn_i}u",
                            "static_cast<unsigned int>(l_lane)",
                            n_mm,
                            k_nt,
                        )
                        assert b_ld_c is not None
                        b_ld_ce = (
                            b_ld_c
                            if k_nt == 32
                            else f"((l_lane < {k_nt}) ? ({b_ld_c}) : 0.0f)"
                        )
                        ams_lit = ", ".join(str(x) for x in live_ams)
                        col_blocks.append(
                            f"    {{\n"
                            f"      static constexpr uint8_t kAms[{len(live_ams)}] = {{{ams_lit}}};\n"
                            f"      const float b_val = {b_ld_ce};\n"
                            f"      float col_out = 0.0f;\n"
                            f"#pragma unroll 1\n"
                            f"      for (unsigned int ai = 0; ai < {len(live_ams)}u; ++ai) {{\n"
                            f"        const unsigned int am = static_cast<unsigned int>(kAms[ai]);\n"
                            f"        float acc = ({a_ld}) * b_val;\n"
                            f"        acc += __shfl_xor_sync(node_mask, acc, 16, 32);\n"
                            f"        acc += __shfl_xor_sync(node_mask, acc, 8, 32);\n"
                            f"        acc += __shfl_xor_sync(node_mask, acc, 4, 32);\n"
                            f"        acc += __shfl_xor_sync(node_mask, acc, 2, 32);\n"
                            f"        acc += __shfl_xor_sync(node_mask, acc, 1, 32);\n"
                            f"        if (l_lane == static_cast<int>(am)) col_out = acc;\n"
                            f"      }}\n"
                            f"      if (l_lane < {m_mm}) {{\n"
                            f"        const float val_s = {scaled_col};\n"
                            f"        {' '.join(stores_bn)}\n"
                            f"      }}\n"
                            f"    }}"
                        )
                    return "  {\n" + "\n".join(col_blocks) + "\n  }"
                if (
                    nt_dmask is None
                    and k_nt == 32
                    and 4 <= m_mm <= 32
                    and 4 <= n_mm <= 32
                    and nl_scatter_store_fn is None
                    and (
                        _in_fast_local(b_ch_nt)
                        or _in_fast_local(a_ch_nt)
                        or is_small_region
                    )
                ):

                    def _a_row_ld(am_s: str) -> str:
                        res = _mm_load_2d(
                            a_ch_nt, am_s, "static_cast<unsigned int>(l_lane)", m_mm, 32
                        )
                        assert res is not None
                        return res

                    def _b_row_ld(bn_s: str) -> str:
                        res = _mm_load_2d(
                            b_ch_nt, bn_s, "static_cast<unsigned int>(l_lane)", n_mm, 32
                        )
                        assert res is not None
                        return res

                    return emit_batched_nt_matmul_k32(
                        m_mm=m_mm,
                        n_mm=n_mm,
                        a_load_fn=_a_row_ld,
                        b_load_fn=_b_row_ld,
                        stores_fn=lambda am_s, col_s: _mm_stores(col_s, row_expr=am_s),
                        coeff=coeff,
                        cuda_lit_fn=_cuda_lit,
                        b_is_fast=_in_fast_local(b_ch_nt),
                    )
                if (is_small_region and n_mm <= 16) or (
                    _in_fast_local(b_ch_nt) and n_mm <= 4
                ):
                    # Sub-case A1: Register-cached b_reg[N] for tiny regions or N <= 4.
                    stores_nt = _mm_stores("static_cast<unsigned int>(l_lane)")
                    return (
                        f"  {{\n"
                        f"    float b_reg[{n_mm}];\n"
                        f"#pragma unroll\n"
                        f"    for (unsigned int bn = 0; bn < {n_mm}u; ++bn) {{ b_reg[bn] = {b_ld}; }}\n"
                        f"    for (unsigned int am = 0; am < {m_mm}u; ++am) {{\n"
                        f"      const float a_val = {a_ld};\n"
                        f"      float row_out = 0.0f;\n"
                        f"#pragma unroll\n"
                        f"      for (unsigned int bn = 0; bn < {n_mm}u; ++bn) {{\n"
                        f"        float acc = a_val * b_reg[bn];\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 16, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 8, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 4, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 2, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 1, 32);\n"
                        f"        if (l_lane == static_cast<int>(bn)) row_out = acc;\n"
                        f"      }}\n"
                        f"      if (l_lane < {n_mm}) {{\n"
                        f"        const float val_s = {scaled_nt};\n"
                        f"        {' '.join(stores_nt)}\n"
                        f"      }}\n"
                        f"    }}\n"
                        f"  }}"
                    )
                if _in_fast_local(b_ch_nt) and n_mm <= 32:
                    # Sub-case A2: Zero-b_reg streaming SMEM-B NT contraction.
                    # Keeps register footprint minimal in large regions while achieving
                    # 100% coalesced reads and 0 SMEM bank conflicts across k = l_lane.
                    stores_nt = _mm_stores("static_cast<unsigned int>(l_lane)")
                    return (
                        f"  {{\n"
                        f"#pragma unroll 1\n"
                        f"    for (unsigned int am = 0; am < {m_mm}u; ++am) {{\n"
                        f"      const float a_val = {a_ld};\n"
                        f"      float row_out = 0.0f;\n"
                        f"#pragma unroll 1\n"
                        f"      for (unsigned int bn = 0; bn < {n_mm}u; ++bn) {{\n"
                        f"        float acc = a_val * ({b_ld});\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 16, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 8, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 4, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 2, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 1, 32);\n"
                        f"        if (l_lane == static_cast<int>(bn)) row_out = acc;\n"
                        f"      }}\n"
                        f"      if (l_lane < {n_mm}) {{\n"
                        f"        const float val_s = {scaled_nt};\n"
                        f"        {' '.join(stores_nt)}\n"
                        f"      }}\n"
                        f"    }}\n"
                        f"  }}"
                    )
                if _in_fast_local(a_ch_nt) and m_mm <= 32:
                    # Sub-case A3: Zero-b_reg streaming SMEM-A / HBM-B NT contraction.
                    # Outer loop loads each HBM row B[bn, l_lane] once (100% coalesced)
                    # and streams SMEM rows A[am, l_lane] conflict-free with 0 register array.
                    scaled_col = (
                        "col_out"
                        if coeff == (1, 1)
                        else f"({_cuda_lit('float32', coeff)} * col_out)"
                    )
                    stores_nt_c = _mm_stores(
                        "bn", row_expr="static_cast<unsigned int>(l_lane)"
                    )
                    return (
                        f"  {{\n"
                        f"#pragma unroll 1\n"
                        f"    for (unsigned int bn = 0; bn < {n_mm}u; ++bn) {{\n"
                        f"      const float b_val = {b_ld};\n"
                        f"      float col_out = 0.0f;\n"
                        f"#pragma unroll 1\n"
                        f"      for (unsigned int am = 0; am < {m_mm}u; ++am) {{\n"
                        f"        float acc = ({a_ld}) * b_val;\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 16, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 8, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 4, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 2, 32);\n"
                        f"        acc += __shfl_xor_sync(node_mask, acc, 1, 32);\n"
                        f"        if (l_lane == static_cast<int>(am)) col_out = acc;\n"
                        f"      }}\n"
                        f"      if (l_lane < {m_mm}) {{\n"
                        f"        const float val_s = {scaled_col};\n"
                        f"        {' '.join(stores_nt_c)}\n"
                        f"      }}\n"
                        f"    }}\n"
                        f"  }}"
                    )
        elif 32 < k_nt <= 256 and (b_ch_nt in eff_smem_offsets or is_small_region):
            k_chunks = (k_nt + 31) // 32
            n_blk = min(n_mm, 16 if k_chunks == 1 else (8 if k_chunks <= 2 else 4))
            a_ld_t = _mm_load_2d(a_ch_nt, "am", "kk", m_mm, k_nt)
            b_ld_t = _mm_load_2d(b_ch_nt, "bn_g", "kk", n_mm, k_nt)
            if a_ld_t is not None and b_ld_t is not None:
                k_exact = (k_nt % 32) == 0
                a_expr_t = (
                    a_ld_t if k_exact else f"((kk < {k_nt}u) ? ({a_ld_t}) : 0.0f)"
                )
                b_cond_t = (
                    f"bn_g < {n_mm}u"
                    if k_exact
                    else f"(bn_g < {n_mm}u && kk < {k_nt}u)"
                )
                stores_nt_t = _mm_stores("out_col")
                return (
                    f"  {{\n"
                    f"    for (unsigned int bn_base = 0; bn_base < {n_mm}u; bn_base += {n_blk}u) {{\n"
                    f"      float b_reg[{n_blk}][{k_chunks}];\n"
                    f"#pragma unroll\n"
                    f"      for (unsigned int bn = 0; bn < {n_blk}u; ++bn) {{\n"
                    f"        const unsigned int bn_g = bn_base + bn;\n"
                    f"#pragma unroll\n"
                    f"        for (unsigned int kc = 0; kc < {k_chunks}u; ++kc) {{\n"
                    f"          const unsigned int kk = kc * 32u + static_cast<unsigned int>(l_lane);\n"
                    f"          b_reg[bn][kc] = ({b_cond_t}) ? ({b_ld_t}) : 0.0f;\n"
                    f"        }}\n"
                    f"      }}\n"
                    f"      for (unsigned int am = 0; am < {m_mm}u; ++am) {{\n"
                    f"        float a_reg[{k_chunks}];\n"
                    f"#pragma unroll\n"
                    f"        for (unsigned int kc = 0; kc < {k_chunks}u; ++kc) {{\n"
                    f"          const unsigned int kk = kc * 32u + static_cast<unsigned int>(l_lane);\n"
                    f"          a_reg[kc] = {a_expr_t};\n"
                    f"        }}\n"
                    f"        float row_out = 0.0f;\n"
                    f"#pragma unroll\n"
                    f"        for (unsigned int bn = 0; bn < {n_blk}u; ++bn) {{\n"
                    f"          float acc = 0.0f;\n"
                    f"#pragma unroll\n"
                    f"          for (unsigned int kc = 0; kc < {k_chunks}u; ++kc) {{\n"
                    f"            acc = fmaf(a_reg[kc], b_reg[bn][kc], acc);\n"
                    f"          }}\n"
                    f"          acc += __shfl_xor_sync(node_mask, acc, 16, 32);\n"
                    f"          acc += __shfl_xor_sync(node_mask, acc, 8, 32);\n"
                    f"          acc += __shfl_xor_sync(node_mask, acc, 4, 32);\n"
                    f"          acc += __shfl_xor_sync(node_mask, acc, 2, 32);\n"
                    f"          acc += __shfl_xor_sync(node_mask, acc, 1, 32);\n"
                    f"          if (l_lane == static_cast<int>(bn)) row_out = acc;\n"
                    f"        }}\n"
                    f"        const unsigned int out_col = bn_base + static_cast<unsigned int>(l_lane);\n"
                    f"        if (l_lane < {n_blk} && out_col < {n_mm}u) {{\n"
                    f"          const float val_s = {scaled_nt};\n"
                    f"          {' '.join(stores_nt_t)}\n"
                    f"        }}\n"
                    f"      }}\n"
                    f"    }}\n"
                    f"  }}"
                )

    # Path B: NN/TN column-register-tiled (N >= 16, K >= 4, M >= 4).
    if 4 <= m_mm and 16 <= n_mm:
        a_ch_nn: int | None = None
        b_ch_nn: int | None = None
        a_trans_nn = False
        k_nn = 0
        a_raw_nn: int | None = None
        if l1_mm[2] == n_lbl_mm and l1_mm[1] not in out_lbls_mm:
            k_lbl_nn = l1_mm[1]
            if l0_mm[1] == m_lbl_mm and l0_mm[2] == k_lbl_nn:
                a_ch_nn, b_ch_nn, a_trans_nn, k_nn, a_raw_nn = (
                    in0_src,
                    in1_src,
                    False,
                    int(sh1_mm[1].factor),
                    in0_mm,
                )
            elif l0_mm[1] == k_lbl_nn and l0_mm[2] == m_lbl_mm:
                a_ch_nn, b_ch_nn, a_trans_nn, k_nn, a_raw_nn = (
                    in0_src,
                    in1_src,
                    True,
                    int(sh1_mm[1].factor),
                    in0_mm,
                )
        elif l0_mm[2] == n_lbl_mm and l0_mm[1] not in out_lbls_mm:
            k_lbl_nn = l0_mm[1]
            if l1_mm[1] == m_lbl_mm and l1_mm[2] == k_lbl_nn:
                a_ch_nn, b_ch_nn, a_trans_nn, k_nn, a_raw_nn = (
                    in1_src,
                    in0_src,
                    False,
                    int(sh0_mm[1].factor),
                    in1_mm,
                )
            elif l1_mm[1] == k_lbl_nn and l1_mm[2] == m_lbl_mm:
                a_ch_nn, b_ch_nn, a_trans_nn, k_nn, a_raw_nn = (
                    in1_src,
                    in0_src,
                    True,
                    int(sh0_mm[1].factor),
                    in1_mm,
                )
        # Direct source-backed block-partitioned sparse Path B:
        # Reads nonzero entries of op(A)[M, K] straight from compact backing
        # tensors discovered by StaticSupport, eliminating dense sparse-assembly
        # SMEM/HBM buffers and loading only one connected block's B columns at a time.
        if (
            direct_sparse_a is not None
            and a_ch_nn == -1
            and b_ch_nn is not None
            and b_ch_nn >= 0
            and 4 <= k_nn <= 48
        ):
            _, _sp_trans, sup_a, _ = direct_sparse_a
            scaled_nn = (
                "ein_acc"
                if coeff == (1, 1)
                else f"({_cuda_lit('float32', coeff)} * ein_acc)"
            )
            col_loop_open = (
                "    const unsigned int col = static_cast<unsigned int>(l_lane);\n"
                if n_mm <= 32
                else f"    for (unsigned int col_base = 0; col_base < {n_mm}u; col_base += 32u) {{\n"
                f"      const unsigned int col = col_base + static_cast<unsigned int>(l_lane);\n"
            )
            col_loop_close = "" if n_mm <= 32 else "    }\n"
            col_guard_open = (
                "" if (n_mm % 32 == 0) else f"      if (col < {n_mm}u) {{\n"
            )
            col_guard_close = "" if (n_mm % 32 == 0) else "      }\n"

            def _load_support_src(src_id: int, flat_idx: int) -> str | None:
                if uniform_constants and src_id in uniform_constants:
                    return _cuda_lit("float32", uniform_constants[src_id])
                if src_id in eff_smem_offsets:
                    return f"sm_node[{eff_smem_offsets[src_id]} + {flat_idx}u]"
                if src_id in dyn_slot_id:
                    sl_src = dyn_slot_id[src_id]
                    off_src = (
                        f"__ldg(dyn_offs + {sl_src})"
                        if eff_use_offs_ptr
                        else f"dyn_off_{sl_src}"
                    )
                    w_src = int(_sym_product(sym_shapes[src_id]).factor)
                    if src_id in fp16_dyn_steps:
                        return (
                            f"{lowp_1_to_f}(gqc_ldg_lowp(reinterpret_cast<const {lowp_ty}*>(dyn_arena + {off_src}) "
                            f"+ static_cast<size_t>(node_i) * {w_src}ULL + {flat_idx}u))"
                        )
                    return (
                        f"__ldg(reinterpret_cast<const float*>(dyn_arena + {off_src}) "
                        f"+ static_cast<size_t>(node_i) * {w_src}ULL + {flat_idx}u)"
                    )
                if static_offsets and src_id in static_offsets:
                    return (
                        f"__ldg(reinterpret_cast<const float*>(static_arena + {static_offsets[src_id]}ULL) "
                        f"+ {flat_idx}u)"
                    )
                return None

            def _emit_affine_expr(entry: AffineEntry) -> str | None:
                parts: list[str] = []
                if entry.const != 0:
                    parts.append(
                        _cuda_lit(
                            "float32",
                            (entry.const.numerator, entry.const.denominator),
                        )
                    )
                for sid, sflat, cf in entry.terms:
                    ld = _load_support_src(sid, sflat)
                    if ld is None:
                        return None
                    if cf == 1:
                        parts.append(ld)
                    elif cf == -1:
                        parts.append(f"(-({ld}))")
                    else:
                        lit = _cuda_lit("float32", (cf.numerator, cf.denominator))
                        parts.append(f"({lit} * ({ld}))")
                if not parts:
                    return "0.0f"
                if len(parts) == 1:
                    return parts[0]
                return "(" + " + ".join(parts) + ")"

            grid_2d = sup_a.grid_2d(m_mm, k_nn, transpose=a_trans_nn)
            blocks_2d = sup_a.connected_blocks_2d(m_mm, k_nn, transpose=a_trans_nn)
            covered_rows = {r for rows_b, _ in blocks_2d for r in rows_b}
            zero_rows_sp = [r for r in range(m_mm) if r not in covered_rows]
            same_smem_b = (
                s in eff_smem_offsets
                and b_ch_nn in eff_smem_offsets
                and eff_smem_offsets[s] == eff_smem_offsets[b_ch_nn]
            )
            ok_ds = True
            body_chunks: list[str] = []
            if same_smem_b or len(blocks_2d) <= 1:
                active_cols = sorted({c for _, cols_b in blocks_2d for c in cols_b})
                col_to_slot = {c: idx_c for idx_c, c in enumerate(active_cols)}
                if active_cols:
                    body_chunks.append(f"        float b_col[{len(active_cols)}];")
                    for idx_c, bk_i in enumerate(active_cols):
                        b_ld_i = _mm_load_2d(b_ch_nn, f"{bk_i}u", "col", k_nn, n_mm)
                        if b_ld_i is None:
                            ok_ds = False
                            break
                        body_chunks.append(f"        b_col[{idx_c}] = {b_ld_i};")
                if ok_ds:
                    for am_i in range(m_mm):
                        stores_am = _mm_stores("col", row_expr=f"{am_i}u")
                        nz_e = [
                            (bk_i, ent_cell)
                            for bk_i in range(k_nn)
                            if (ent_cell := grid_2d[am_i][bk_i]) is not None
                            and not ent_cell.is_zero
                        ]
                        if not nz_e:
                            body_chunks.append(
                                f"        {{ const float val_s = 0.0f; {' '.join(stores_am)} }}"
                            )
                            continue
                        row_stmts: list[str] = []
                        for t_idx, (bk_i, ent) in enumerate(nz_e):
                            assert ent is not None
                            bv = f"b_col[{col_to_slot[bk_i]}]"
                            if ent.is_one:
                                row_stmts.append(
                                    f"float ein_acc = {bv};"
                                    if t_idx == 0
                                    else f"ein_acc += {bv};"
                                )
                            else:
                                a_ex = _emit_affine_expr(ent)
                                if a_ex is None:
                                    ok_ds = False
                                    break
                                row_stmts.append(
                                    f"float ein_acc = ({a_ex}) * {bv};"
                                    if t_idx == 0
                                    else f"ein_acc = fmaf({a_ex}, {bv}, ein_acc);"
                                )
                        if not ok_ds:
                            break
                        row_stmts.append(f"const float val_s = {scaled_nn};")
                        row_stmts.append(" ".join(stores_am))
                        body_chunks.append("        { " + " ".join(row_stmts) + " }")
            else:
                # Disjoint connected blocks: load only one block's B columns at a time
                # to minimize live register footprint (e.g. max 3-5 floats instead of K).
                _use_batched_sc = (
                    nl_scatter_batch_ctx is not None
                    and nl_weighted_fold is None
                    and n_mm == 32
                    and not (s in eff_smem_offsets and s in reg.smem_offsets)
                    and not (nl_reg_promoted and s in nl_reg_promoted)
                )
                if nl_weighted_fold is not None:
                    # Fused in-register weighted K-fold epilogue: each folded output
                    # row `r_o` combines `k_fold` source rows within its single
                    # connected block with hoisted static weights, eliminating the
                    # entire `(R_out * k_fold, 32)` intermediate SMEM buffer.
                    _wf_k = nl_weighted_fold.k_fold
                    _wf_r = nl_weighted_fold.r_out
                    _wf_seen_ro: set[int] = set()
                    for rows_b, cols_b in blocks_2d:
                        blk_lines: list[str] = ["        {"]
                        blk_lines.append(f"          float b_blk[{len(cols_b)}];")
                        col_to_slot = {c: idx_c for idx_c, c in enumerate(cols_b)}
                        for idx_c, bk_i in enumerate(cols_b):
                            b_ld_i = _mm_load_2d(b_ch_nn, f"{bk_i}u", "col", k_nn, n_mm)
                            if b_ld_i is None:
                                ok_ds = False
                                break
                            blk_lines.append(f"          b_blk[{idx_c}] = {b_ld_i};")
                        if not ok_ds:
                            break
                        _by_ro: dict[int, list[int]] = {}
                        for am_i in rows_b:
                            _by_ro.setdefault(am_i // _wf_k, []).append(am_i)
                        for r_o, sub_rows in sorted(_by_ro.items()):
                            _wf_seen_ro.add(r_o)
                            stores_ro = _mm_stores("col", row_expr=f"{r_o}u")
                            fold_stmts: list[str] = ["float fold_acc = 0.0f;"]
                            for sub_i, am_i in enumerate(sorted(sub_rows)):
                                kw_i = (
                                    0
                                    if nl_weighted_fold.w_single_row
                                    else (am_i % _wf_k)
                                )
                                w_var = f"{nl_weighted_fold.var_prefix}_{kw_i}"
                                nz_e = [
                                    (bk_i, ent_cell)
                                    for bk_i in cols_b
                                    if (ent_cell := grid_2d[am_i][bk_i]) is not None
                                    and not ent_cell.is_zero
                                ]
                                row_stmts = []
                                for t_idx, (bk_i, ent) in enumerate(nz_e):
                                    assert ent is not None
                                    bv = f"b_blk[{col_to_slot[bk_i]}]"
                                    if ent.is_one:
                                        row_stmts.append(
                                            f"float ein_acc = {bv};"
                                            if t_idx == 0
                                            else f"ein_acc += {bv};"
                                        )
                                    else:
                                        a_ex = _emit_affine_expr(ent)
                                        if a_ex is None:
                                            ok_ds = False
                                            break
                                        row_stmts.append(
                                            f"float ein_acc = ({a_ex}) * {bv};"
                                            if t_idx == 0
                                            else f"ein_acc = fmaf({a_ex}, {bv}, ein_acc);"
                                        )
                                if not ok_ds:
                                    break
                                if sub_i == 0:
                                    row_stmts.append(
                                        f"fold_acc = ({scaled_nn}) * {w_var};"
                                    )
                                else:
                                    row_stmts.append(
                                        f"fold_acc = fmaf(({scaled_nn}), {w_var}, fold_acc);"
                                    )
                                fold_stmts.append("{ " + " ".join(row_stmts) + " }")
                            if not ok_ds:
                                break
                            fold_stmts.append("const float val_s = fold_acc;")
                            fold_stmts.append(" ".join(stores_ro))
                            blk_lines.append(
                                "          { " + " ".join(fold_stmts) + " }"
                            )
                        if not ok_ds:
                            break
                        blk_lines.append("        }")
                        body_chunks.append("\n".join(blk_lines))
                    if ok_ds:
                        for r_o in range(_wf_r):
                            if r_o not in _wf_seen_ro:
                                stores_z = _mm_stores("col", row_expr=f"{r_o}u")
                                body_chunks.append(
                                    f"        {{ const float val_s = 0.0f; {' '.join(stores_z)} }}"
                                )
                elif _use_batched_sc:
                    assert nl_scatter_batch_ctx is not None
                    (
                        _scs_b,
                        _sc_map_b,
                        _sm_tile_b,
                        _sc_red_rows_b,
                        _is_last_step_b,
                        _sc_blk_red_b,
                    ) = nl_scatter_batch_ctx
                    _chunk_lim = max(1, min(8, _sc_red_rows_b))
                    # Coalesce consecutive small disjoint blocks into a single
                    # super-block up to `_chunk_lim` rows (and <= 8 B-columns) so
                    # tiny blocks (e.g. 1+3=4 rows) share ONE __syncthreads()!
                    merged_blocks: list[tuple[list[int], list[int]]] = []
                    for rows_b, cols_b in blocks_2d:
                        if (
                            merged_blocks
                            and len(merged_blocks[-1][0]) + len(rows_b) <= _chunk_lim
                            and len(merged_blocks[-1][1]) + len(cols_b) <= 8
                        ):
                            merged_blocks[-1] = (
                                merged_blocks[-1][0] + list(rows_b),
                                sorted(set(merged_blocks[-1][1]) | set(cols_b)),
                            )
                        else:
                            merged_blocks.append((list(rows_b), list(cols_b)))
                    for _blk_idx, (rows_b, cols_b) in enumerate(merged_blocks):
                        blk_lines = ["        {"]
                        blk_lines.append(f"          float b_blk[{len(cols_b)}];")
                        col_to_slot = {c: idx_c for idx_c, c in enumerate(cols_b)}
                        for idx_c, bk_i in enumerate(cols_b):
                            b_ld_i = _mm_load_2d(b_ch_nn, f"{bk_i}u", "col", k_nn, n_mm)
                            if b_ld_i is None:
                                ok_ds = False
                                break
                            blk_lines.append(f"          b_blk[{idx_c}] = {b_ld_i};")
                        if not ok_ds:
                            break
                        _n_rows_b = len(rows_b)
                        for _c0 in range(0, _n_rows_b, _chunk_lim):
                            _rows_c = rows_b[_c0 : _c0 + _chunk_lim]
                            blk_lines.append("          {")
                            _val_vars: list[str] = []
                            for _ci_r, am_i in enumerate(_rows_c):
                                nz_e = [
                                    (bk_i, ent_cell)
                                    for bk_i in cols_b
                                    if (ent_cell := grid_2d[am_i][bk_i]) is not None
                                    and not ent_cell.is_zero
                                ]
                                row_stmts = []
                                for t_idx, (bk_i, ent) in enumerate(nz_e):
                                    assert ent is not None
                                    bv = f"b_blk[{col_to_slot[bk_i]}]"
                                    if ent.is_one:
                                        row_stmts.append(
                                            f"float ein_acc = {bv};"
                                            if t_idx == 0
                                            else f"ein_acc += {bv};"
                                        )
                                    else:
                                        a_ex = _emit_affine_expr(ent)
                                        if a_ex is None:
                                            ok_ds = False
                                            break
                                        row_stmts.append(
                                            f"float ein_acc = ({a_ex}) * {bv};"
                                            if t_idx == 0
                                            else f"ein_acc = fmaf({a_ex}, {bv}, ein_acc);"
                                        )
                                if not ok_ds:
                                    break
                                _vn_c = f"sc_v_{_ci_r}"
                                _val_vars.append(_vn_c)
                                blk_lines.append(
                                    f"            float {_vn_c}; {{ {' '.join(row_stmts)} {_vn_c} = {scaled_nn}; }}"
                                )
                            if not ok_ds:
                                break
                            _is_final_blk_chunk = (
                                _is_last_step_b
                                and (_blk_idx == len(merged_blocks) - 1)
                                and (_c0 + _chunk_lim >= _n_rows_b)
                            )
                            blk_lines.extend(
                                emit_batched_scatter_epilogue_chunk(
                                    row_ids=_rows_c,
                                    val_vars=_val_vars,
                                    scs_u=_scs_b,
                                    sc_map_idx=_sc_map_b,
                                    dyn_slot_id=dyn_slot_id,
                                    eff_use_offs_ptr=eff_use_offs_ptr,
                                    smem_tile_base=_sm_tile_b,
                                    sm_sc_red_rows=_sc_red_rows_b,
                                    is_final_chunk_of_kernel=_is_final_blk_chunk,
                                    blk_red_maps=_sc_blk_red_b,
                                )
                            )
                            blk_lines.append("          }")
                        if not ok_ds:
                            break
                        blk_lines.append("        }")
                        body_chunks.append("\n".join(blk_lines))
                else:
                    for am_z in zero_rows_sp:
                        stores_z = _mm_stores("col", row_expr=f"{am_z}u")
                        body_chunks.append(
                            f"        {{ const float val_s = 0.0f; {' '.join(stores_z)} }}"
                        )
                    for rows_b, cols_b in blocks_2d:
                        blk_lines = ["        {"]
                        blk_lines.append(f"          float b_blk[{len(cols_b)}];")
                        col_to_slot = {c: idx_c for idx_c, c in enumerate(cols_b)}
                        for idx_c, bk_i in enumerate(cols_b):
                            b_ld_i = _mm_load_2d(b_ch_nn, f"{bk_i}u", "col", k_nn, n_mm)
                            if b_ld_i is None:
                                ok_ds = False
                                break
                            blk_lines.append(f"          b_blk[{idx_c}] = {b_ld_i};")
                        if not ok_ds:
                            break
                        for am_i in rows_b:
                            stores_am = _mm_stores("col", row_expr=f"{am_i}u")
                            nz_e = [
                                (bk_i, ent_cell)
                                for bk_i in cols_b
                                if (ent_cell := grid_2d[am_i][bk_i]) is not None
                                and not ent_cell.is_zero
                            ]
                            row_stmts = []
                            for t_idx, (bk_i, ent) in enumerate(nz_e):
                                assert ent is not None
                                bv = f"b_blk[{col_to_slot[bk_i]}]"
                                if ent.is_one:
                                    row_stmts.append(
                                        f"float ein_acc = {bv};"
                                        if t_idx == 0
                                        else f"ein_acc += {bv};"
                                    )
                                else:
                                    a_ex = _emit_affine_expr(ent)
                                    if a_ex is None:
                                        ok_ds = False
                                        break
                                    row_stmts.append(
                                        f"float ein_acc = ({a_ex}) * {bv};"
                                        if t_idx == 0
                                        else f"ein_acc = fmaf({a_ex}, {bv}, ein_acc);"
                                    )
                            if not ok_ds:
                                break
                            row_stmts.append(f"const float val_s = {scaled_nn};")
                            row_stmts.append(" ".join(stores_am))
                            blk_lines.append(
                                "          { " + " ".join(row_stmts) + " }"
                            )
                        if not ok_ds:
                            break
                        blk_lines.append("        }")
                        body_chunks.append("\n".join(blk_lines))
            if ok_ds:
                return (
                    f"  {{\n"
                    f"{col_loop_open}{col_guard_open}"
                    + "\n".join(body_chunks)
                    + f"\n{col_guard_close}{col_loop_close}"
                    f"  }}"
                )
        # Resolve compile-time structural zero/one mask for op(A)[M, K] when available.
        # Support up to 32x32 (e.g., 1+3+5+7+9 = 25 block-diagonal spherical frames)
        # by decomposing sparse masks into connected row/column components so live
        # per-lane register arrays stay bounded by the largest component width.
        a_sp_mask: list[list[int]] | None = None
        a_sp_nnz = m_mm * k_nn
        if a_ch_nn is not None and struct_masks and m_mm <= 32 and 4 <= k_nn <= 32:
            _cand_m = (
                struct_masks.get(a_raw_nn)
                if a_raw_nn is not None and a_raw_nn in struct_masks
                else struct_masks.get(a_ch_nn)
            )
            if _cand_m is not None:
                _msym, _maxis, _msh, _mvals = _cand_m
                if ((_msym is None) or (_msym == reg_sym and _maxis == 0)) and len(
                    _mvals
                ) == m_mm * k_nn:
                    if a_trans_nn:
                        _m2d = [
                            [_mvals[bk * m_mm + am] for bk in range(k_nn)]
                            for am in range(m_mm)
                        ]
                    else:
                        _m2d = [
                            _mvals[am * k_nn : (am + 1) * k_nn] for am in range(m_mm)
                        ]
                    _nnz = sum(1 for row in _m2d for v in row if v != _SP_ZERO)
                    _nones = sum(1 for row in _m2d for v in row if v == _SP_ONE)
                    if _nnz <= int(0.75 * m_mm * k_nn) or _nones >= 1:
                        a_sp_mask = _m2d
                        a_sp_nnz = _nnz
        if (
            a_ch_nn is not None
            and b_ch_nn is not None
            and k_nn >= 4
            and (
                a_ch_nn in eff_smem_offsets
                or is_small_region
                or (a_sp_mask is not None and a_sp_nnz <= 28 and k_nn <= 8)
                or (_in_fast_local(b_ch_nn) and k_nn <= 16 and m_mm * k_nn <= 64)
            )
        ):
            scaled_nn = (
                "ein_acc"
                if coeff == (1, 1)
                else f"({_cuda_lit('float32', coeff)} * ein_acc)"
            )
            stores_nn = _mm_stores("col")
            col_loop_open = (
                "    const unsigned int col = static_cast<unsigned int>(l_lane);\n"
                if n_mm <= 32
                else f"    for (unsigned int col_base = 0; col_base < {n_mm}u; col_base += 32u) {{\n"
                f"      const unsigned int col = col_base + static_cast<unsigned int>(l_lane);\n"
            )
            col_loop_close = "" if n_mm <= 32 else "    }\n"
            col_guard_open = (
                "" if (n_mm % 32 == 0) else f"      if (col < {n_mm}u) {{\n"
            )
            col_guard_close = "" if (n_mm % 32 == 0) else "      }\n"
            if a_sp_mask is not None and k_nn <= 32:
                # Sparse compile-time-unrolled Path B: decompose op(A)[M, K] into
                # connected (rows, cols) blocks so each block loads only its live
                # B columns into registers (e.g. max 9 floats for 1+3+5+7+9=25),
                # skipping all provable structural zeros and eliding multiplies by 1.
                nz_rows_by_col: dict[int, list[int]] = {}
                nz_cols_by_row: dict[int, list[int]] = {}
                for am_i in range(m_mm):
                    for bk_i in range(k_nn):
                        if int(a_sp_mask[am_i][bk_i]) != _SP_ZERO:
                            nz_cols_by_row.setdefault(am_i, []).append(bk_i)
                            nz_rows_by_col.setdefault(bk_i, []).append(am_i)
                sp_blocks: list[tuple[list[int], list[int]]] = []
                vis_r: set[int] = set()
                vis_c: set[int] = set()
                for am_seed in sorted(nz_cols_by_row):
                    if am_seed in vis_r:
                        continue
                    b_rows: set[int] = set()
                    b_cols: set[int] = set()
                    q_r = [am_seed]
                    vis_r.add(am_seed)
                    while q_r:
                        r_cur = q_r.pop()
                        b_rows.add(r_cur)
                        for c_cur in nz_cols_by_row.get(r_cur, ()):
                            if c_cur not in vis_c:
                                vis_c.add(c_cur)
                                b_cols.add(c_cur)
                                for r_nxt in nz_rows_by_col.get(c_cur, ()):
                                    if r_nxt not in vis_r:
                                        vis_r.add(r_nxt)
                                        q_r.append(r_nxt)
                    sp_blocks.append((sorted(b_rows), sorted(b_cols)))
                max_sp_blk_cols = max((len(cb) for _, cb in sp_blocks), default=0)
                if max_sp_blk_cols <= 28:
                    zero_rows_m = [r for r in range(m_mm) if r not in vis_r]
                    sp_chunks: list[str] = []
                    ok_sp_emit = True
                    for am_z in zero_rows_m:
                        stores_z = _mm_stores("col", row_expr=f"{am_z}u")
                        sp_chunks.append(
                            f"        {{ const float val_s = 0.0f; {' '.join(stores_z)} }}"
                        )
                    for rows_b, cols_b in sp_blocks:
                        blk_lines = ["        {"]
                        blk_lines.append(f"          float b_blk[{len(cols_b)}];")
                        col_to_slot = {c: idx_c for idx_c, c in enumerate(cols_b)}
                        for idx_c, bk_i in enumerate(cols_b):
                            b_ld_i = _mm_load_2d(b_ch_nn, f"{bk_i}u", "col", k_nn, n_mm)
                            if b_ld_i is None:
                                ok_sp_emit = False
                                break
                            blk_lines.append(f"          b_blk[{idx_c}] = {b_ld_i};")
                        if not ok_sp_emit:
                            break
                        for am_i in rows_b:
                            nz_terms = [
                                (bk_i, int(a_sp_mask[am_i][bk_i]))
                                for bk_i in cols_b
                                if int(a_sp_mask[am_i][bk_i]) != _SP_ZERO
                            ]
                            stores_am = _mm_stores("col", row_expr=f"{am_i}u")
                            row_stmts: list[str] = []
                            for t_idx, (bk_i, st_code) in enumerate(nz_terms):
                                bv = f"b_blk[{col_to_slot[bk_i]}]"
                                if st_code == _SP_ONE:
                                    if t_idx == 0:
                                        row_stmts.append(f"float ein_acc = {bv};")
                                    else:
                                        row_stmts.append(f"ein_acc += {bv};")
                                else:
                                    a_ld_c = (
                                        _mm_load_2d(
                                            a_ch_nn,
                                            f"{bk_i}u",
                                            f"{am_i}u",
                                            k_nn,
                                            m_mm,
                                        )
                                        if a_trans_nn
                                        else _mm_load_2d(
                                            a_ch_nn,
                                            f"{am_i}u",
                                            f"{bk_i}u",
                                            m_mm,
                                            k_nn,
                                        )
                                    )
                                    if a_ld_c is None:
                                        ok_sp_emit = False
                                        break
                                    if t_idx == 0:
                                        row_stmts.append(
                                            f"float ein_acc = ({a_ld_c}) * {bv};"
                                        )
                                    else:
                                        row_stmts.append(
                                            f"ein_acc = fmaf({a_ld_c}, {bv}, ein_acc);"
                                        )
                            if not ok_sp_emit:
                                break
                            row_stmts.append(f"const float val_s = {scaled_nn};")
                            row_stmts.append(" ".join(stores_am))
                            blk_lines.append(
                                "          { " + " ".join(row_stmts) + " }"
                            )
                        if not ok_sp_emit:
                            break
                        blk_lines.append("        }")
                        sp_chunks.append("\n".join(blk_lines))
                    if ok_sp_emit:
                        return (
                            f"  {{\n"
                            f"{col_loop_open}{col_guard_open}"
                            + "\n".join(sp_chunks)
                            + f"\n{col_guard_close}{col_loop_close}"
                            f"  }}"
                        )
            if k_nn <= 28:
                a_ld_nn = (
                    _mm_load_2d(a_ch_nn, "bk", "am", k_nn, m_mm)
                    if a_trans_nn
                    else _mm_load_2d(a_ch_nn, "am", "bk", m_mm, k_nn)
                )
                b_ld_nn = _mm_load_2d(b_ch_nn, "bk", "col", k_nn, n_mm)
                if a_ld_nn is not None and b_ld_nn is not None:
                    return (
                        f"  {{\n"
                        f"{col_loop_open}{col_guard_open}"
                        f"        float b_col[{k_nn}];\n"
                        f"#pragma unroll\n"
                        f"        for (unsigned int bk = 0; bk < {k_nn}u; ++bk) {{ b_col[bk] = {b_ld_nn}; }}\n"
                        f"        for (unsigned int am = 0; am < {m_mm}u; ++am) {{\n"
                        f"          float ein_acc = 0.0f;\n"
                        f"#pragma unroll\n"
                        f"          for (unsigned int bk = 0; bk < {k_nn}u; ++bk) {{\n"
                        f"            ein_acc = fmaf({a_ld_nn}, b_col[bk], ein_acc);\n"
                        f"          }}\n"
                        f"          const float val_s = {scaled_nn};\n"
                        f"          {' '.join(stores_nn)}\n"
                        f"        }}\n"
                        f"{col_guard_close}{col_loop_close}"
                        f"  }}"
                    )
            else:
                a_ld_nn2 = (
                    _mm_load_2d(a_ch_nn, "(k_base + bk)", "am", k_nn, m_mm)
                    if a_trans_nn
                    else _mm_load_2d(a_ch_nn, "am", "(k_base + bk)", m_mm, k_nn)
                )
                b_ld_nn2 = _mm_load_2d(b_ch_nn, "(k_base + bk)", "col", k_nn, n_mm)
                if a_ld_nn2 is not None and b_ld_nn2 is not None:
                    return (
                        f"  {{\n"
                        f"{col_loop_open}{col_guard_open}"
                        f"        for (unsigned int am_base = 0; am_base < {m_mm}u; am_base += 8u) {{\n"
                        f"          float acc_m[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};\n"
                        f"          for (unsigned int k_base = 0; k_base < {k_nn}u; k_base += 16u) {{\n"
                        f"            const unsigned int k_lim = (k_base + 16u < {k_nn}u) ? 16u : ({k_nn}u - k_base);\n"
                        f"            float b_col[16];\n"
                        f"            for (unsigned int bk = 0; bk < k_lim; ++bk) {{ b_col[bk] = {b_ld_nn2}; }}\n"
                        f"            for (unsigned int dm = 0; dm < 8u && (am_base + dm) < {m_mm}u; ++dm) {{\n"
                        f"              const unsigned int am = am_base + dm;\n"
                        f"              float s_acc = acc_m[dm];\n"
                        f"              for (unsigned int bk = 0; bk < k_lim; ++bk) {{\n"
                        f"                s_acc = fmaf({a_ld_nn2}, b_col[bk], s_acc);\n"
                        f"              }}\n"
                        f"              acc_m[dm] = s_acc;\n"
                        f"            }}\n"
                        f"          }}\n"
                        f"          for (unsigned int dm = 0; dm < 8u && (am_base + dm) < {m_mm}u; ++dm) {{\n"
                        f"            const unsigned int am = am_base + dm;\n"
                        f"            const float ein_acc = acc_m[dm];\n"
                        f"            const float val_s = {scaled_nn};\n"
                        f"            {' '.join(stores_nn)}\n"
                        f"          }}\n"
                        f"        }}\n"
                        f"{col_guard_close}{col_loop_close}"
                        f"  }}"
                    )
    return None
