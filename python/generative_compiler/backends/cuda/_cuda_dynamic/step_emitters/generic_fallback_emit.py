"""General standalone fallback (step_gen) CUDA kernel emitter."""

from __future__ import annotations

import math
import typing

from .....backends.cpu.cpu_resident_emit import _ctype
from .....ir.dynamic_symbolic import _sym_product
from ...cuda_resident_dynamic_expr import (
    _emit_step_compute_stmt,
)
from ...cuda_resident_dynamic_plan import (
    _collect_virtual_deps,
    _cuda_sym_coord,
    _leading_sym_axis,
)
from ..low_ir_emitters import try_emit_generic_pointwise_kernel_via_low_ir

if typing.TYPE_CHECKING:
    from .state import StepEmitState


def emit_generic_fallback_step(state: StepEmitState, i: int, step: typing.Any) -> None:
    """Emit generic dynamic CUDA fallback kernel for any remaining TensorIR step."""
    ctx = state.ctx
    _add_eval = ctx._add_eval
    _classify_step_node_reads = ctx._classify_step_node_reads
    _is_pure_pointwise_node_op = ctx._is_pure_pointwise_node_op
    _rb_node_sym = ctx._rb_node_sym
    _static_key = ctx._static_key
    _static_read_keys = ctx._static_read_keys
    depends_on_dyn_input = ctx.depends_on_dyn_input
    dyn_slot_id = ctx.dyn_slot_id
    fp16_dyn_steps = ctx.fp16_dyn_steps
    is_dynamic_step = ctx.is_dynamic_step
    kernel_defs = ctx.kernel_defs
    load_time_stmts = ctx.load_time_stmts
    lowp_1_to_f = ctx.lowp_1_to_f
    lowp_f_to_1 = ctx.lowp_f_to_1
    lowp_ty = ctx.lowp_ty
    mutable_static_steps = ctx.mutable_static_steps
    node_invariant_widths = ctx.node_invariant_widths
    plan = ctx.plan
    prefix = ctx.prefix
    static_offsets = ctx.static_offsets
    sym_ids = ctx.sym_ids
    sym_order = ctx.sym_order
    sym_shapes = ctx.sym_shapes
    table_offsets = ctx.table_offsets
    topo_eval_stmts = ctx.topo_eval_stmts
    topo_invariant_steps = ctx.topo_invariant_steps
    transposed_ns_slots = ctx.transposed_ns_slots
    uniform_constants = ctx.uniform_constants
    use_bf16_gemm = ctx.use_bf16_gemm
    node = step.node
    dtype = node.spec.dtype
    ty = _ctype(dtype)
    total_sym = _sym_product(sym_shapes[i])
    ext_slots_g: set[int] = set()
    if i in dyn_slot_id:
        ext_slots_g.add(dyn_slot_id[i])
    for d in (i, *_collect_virtual_deps(plan, i)):
        for ch in plan.steps[d].inputs:
            if ch in dyn_slot_id:
                ext_slots_g.add(dyn_slot_id[ch])
    sorted_sl = sorted(ext_slots_g)
    sl_params = "".join(f", size_t dyn_off_{sl}" for sl in sorted_sl)
    sl_args = "".join(f", ctx->dyn_offsets[{sl}]" for sl in sorted_sl)
    sym_params = "".join(f", int64_t sym{k}" for k in range(len(sym_order)))
    sym_args = "".join(f", ctx->sym_extents[{k}]" for k in range(len(sym_order)))
    is_node_inv = i in node_invariant_widths
    # For standalone dynamic kernels whose leading axis is a single dynamic
    # symbol (e.g. `(E, W)` or `(N, W)`), decompose `idx` into `(row_i, j)`
    # using fast 32-bit unsigned division when `count <= INT32_MAX` so all
    # inner coordinate arithmetic uses 32-bit integer ops + `__ldg` loads.
    lead_sym_g = (
        total_sym.sym if (not is_node_inv and total_sym.sym is not None) else None
    )
    inner_w_g = int(total_sym.factor)
    can_row_decomp = (
        lead_sym_g is not None
        and inner_w_g >= 1
        and _leading_sym_axis(sym_shapes[i], lead_sym_g) is not None
        and step.node.op != "reduce"
    )
    if can_row_decomp:
        assert lead_sym_g is not None
        for d_chk in (i, *_collect_virtual_deps(plan, i)):
            st_chk = plan.steps[d_chk]
            for inp_p, ch_chk in enumerate(st_chk.inputs):
                if inp_p == 0 and st_chk.node.op == "runtime_indexed_select":
                    if any(dim.sym == lead_sym_g for dim in sym_shapes[ch_chk]):
                        can_row_decomp = False
                        break
                    continue
                if plan.steps[ch_chk].virtual:
                    continue
                cs_chk = sym_shapes[ch_chk]
                if (
                    any(dim.sym == lead_sym_g for dim in cs_chk)
                    and _leading_sym_axis(cs_chk, lead_sym_g) is None
                ):
                    can_row_decomp = False
                    break
            if not can_row_decomp:
                break
    kname = f"{prefix}step_{i}_gen"
    cnt_expr = (
        f"{node_invariant_widths[i]}LL"
        if is_node_inv
        else (
            f"{total_sym.factor}LL"
            if total_sym.sym is None
            else f"({total_sym.factor}LL * ctx->sym_extents[{sym_ids[total_sym.sym]}])"
        )
    )
    is_load_time = (not is_dynamic_step[i]) and (not depends_on_dyn_input[i])

    # Verified, optimized low_ir fast path for eligible standalone pointwise steps.
    # Runs before legacy _emit_step_compute_stmt so low_ir-supported ops (e.g. erf/erfc)
    # lower directly without constructing unused legacy C++ strings.
    low_ir_pw = try_emit_generic_pointwise_kernel_via_low_ir(
        ctx,
        i,
        step,
        kname=kname,
        cnt_expr=cnt_expr,
        is_load_time=is_load_time,
    )
    if low_ir_pw is not None:
        ksrc_low, launch_low = low_ir_pw
        kernel_defs.append(ksrc_low)
        ctx.low_ir_kernels.add(kname)
        if is_load_time:
            load_time_stmts.append(launch_low)
            return
        if i in topo_invariant_steps:
            topo_eval_stmts.append(launch_low)
            return
        g_w = (dyn_slot_id[i],) if i in dyn_slot_id else (_static_key(i),)
        g_r = tuple(
            {
                *(sl for sl in sorted_sl if sl != dyn_slot_id.get(i)),
                *_static_read_keys((i,)),
            }
        )
        gen_chunk_ok = (
            lead_sym_g is not None
            and i in dyn_slot_id
            and _leading_sym_axis(sym_shapes[i], lead_sym_g) is not None
        )
        if gen_chunk_ok:
            assert lead_sym_g is not None
            for d_chk in (i, *_collect_virtual_deps(plan, i)):
                st_chk = plan.steps[d_chk]
                for ch_chk in st_chk.inputs:
                    if plan.steps[ch_chk].virtual:
                        continue
                    cs_chk = sym_shapes[ch_chk]
                    if (
                        any(dim.sym == lead_sym_g for dim in cs_chk)
                        and _leading_sym_axis(cs_chk, lead_sym_g) is None
                    ):
                        gen_chunk_ok = False
                        break
                if not gen_chunk_ok:
                    break
        g_dst_only_n, g_non_dst_n = _classify_step_node_reads((i,))
        g_is_pw_node = (
            gen_chunk_ok
            and lead_sym_g == _rb_node_sym
            and (i in dyn_slot_id)
            and _is_pure_pointwise_node_op((i,), g_w, g_r, uses_offs_ptr=False)
        )
        _add_eval(
            launch_low,
            i,
            i,
            g_w,
            g_r,
            force_lane0=(i not in dyn_slot_id),
            chunk_sym=lead_sym_g if gen_chunk_ok else None,
            chunk_kind="normal" if gen_chunk_ok else "none",
            is_pointwise_node_op=g_is_pw_node,
            reads_dst_only_node_slots=g_dst_only_n,
            reads_non_dst_node_slots=g_non_dst_n,
        )
        return

    pre_g, val_g = _emit_step_compute_stmt(
        i,
        "j" if can_row_decomp else "idx",
        plan=plan,
        sym_shapes=sym_shapes,
        sym_ids=sym_ids,
        uniform_constants=uniform_constants,
        static_offsets=static_offsets,
        table_offsets=table_offsets,
        mutable_static_steps=mutable_static_steps,
        dyn_slot_id=dyn_slot_id,
        smem_offsets=None,
        node_var="row_i" if can_row_decomp else ("0LL" if is_node_inv else None),
        node_sym=lead_sym_g if can_row_decomp else ("N" if is_node_inv else None),
        node_invariant_widths=node_invariant_widths,
        fp16_dyn_steps=frozenset(fp16_dyn_steps),
        lowp_is_bf16=use_bf16_gemm,
        transposed_ns_slots=transposed_ns_slots,
    )

    # Fast-path elision for standalone constant zero-fill kernels (e.g.
    # public all-zero outputs excluded from `uniform_constants`): replace
    # the custom kernel with a single `cudaMemsetAsync`.
    _is_zero_fill_gen = (
        not pre_g
        and val_g.strip()
        in (
            "0.0f",
            "0.0",
            "0x0.0p+0f",
            "0x0.0p+0",
            "0LL",
            "0",
            "false",
        )
        and i in dyn_slot_id
        and not is_node_inv
    )
    if _is_zero_fill_gen:
        cnt_z = (
            f"{total_sym.factor}LL"
            if total_sym.sym is None
            else f"({total_sym.factor}LL * ctx->sym_extents[{sym_ids[total_sym.sym]}])"
        )
        el_sz_z = (
            f"sizeof({lowp_ty})"
            if (i in fp16_dyn_steps and dtype == "float32")
            else f"sizeof({ty})"
        )
        z_stmt = (
            f"  {{\n"
            f"    const int64_t cnt = {cnt_z};\n"
            f"    if (cnt > 0) {{\n"
            f"      cudaMemsetAsync(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}], 0, static_cast<size_t>(cnt) * {el_sz_z}, stream);\n"
            f"    }}\n"
            f"  }}"
        )
        if i in topo_invariant_steps:
            topo_eval_stmts.append(z_stmt)
        else:
            z_chunk_ok = (
                lead_sym_g is not None
                and _leading_sym_axis(sym_shapes[i], lead_sym_g) is not None
            )
            _add_eval(
                z_stmt,
                i,
                i,
                (dyn_slot_id[i],),
                (),
                force_lane0=False,
                chunk_sym=lead_sym_g if z_chunk_ok else None,
                chunk_kind="normal" if z_chunk_ok else "none",
            )
        return

    def _format_gen_val(val_expr: str) -> tuple[bool, str]:
        """Return (is_lowp_direct, rhs_expr) for a step_gen output value."""
        if i in dyn_slot_id and i in fp16_dyn_steps and dtype == "float32":
            # Strip redundant lowp -> f32 -> lowp round-trips on pure view copies.
            prefix_lp = f"{lowp_1_to_f}("
            if val_expr.startswith(prefix_lp) and val_expr.endswith(")"):
                # Verify outer parens match (not e.g. `lowp(a) + lowp(b)`).
                depth_p = 0
                matched_outer = True
                for ch_pos in range(len(prefix_lp) - 1, len(val_expr) - 1):
                    c_p = val_expr[ch_pos]
                    if c_p == "(":
                        depth_p += 1
                    elif c_p == ")":
                        depth_p -= 1
                        if depth_p == 0:
                            matched_outer = False
                            break
                if matched_outer:
                    return True, val_expr[len(prefix_lp) : -1]
            return True, f"{lowp_f_to_1}({val_expr})"
        return False, val_expr

    def _format_gen_store(val_expr: str) -> str:
        is_lp, rhs = _format_gen_val(val_expr)
        if is_lp:
            return f"reinterpret_cast<{lowp_ty}*>(dyn_arena + dyn_off_{dyn_slot_id[i]})[idx] = {rhs};"
        if i in dyn_slot_id:
            return f"reinterpret_cast<{ty}*>(dyn_arena + dyn_off_{dyn_slot_id[i]})[idx] = {rhs};"
        return f"reinterpret_cast<{ty}*>(static_arena_mut + {static_offsets[i]}ULL)[idx] = {rhs};"

    out_store = _format_gen_store(val_g)
    # For non-row-decomposed standalone dynamic kernels (e.g. `(B, sym, W)`
    # transposes/concats/slices), emit a runtime-guarded 32-bit unsigned
    # index fast-path when `count` and all referenced input totals fit in
    # `INT32_MAX`, replacing 64-bit software division by `sym` with fast
    # 32-bit unsigned division.
    is_small_static_red_g = False
    if step.node.op == "reduce" and len(step.inputs) == 1:
        _rs_chk = sym_shapes[step.inputs[0]]
        _r_axes_chk = tuple(step.node.attrs.get("axes", ()))
        _r_dim_chk = _sym_product(tuple(_rs_chk[ax] for ax in _r_axes_chk))
        is_small_static_red_g = (
            _r_dim_chk.is_static and 1 <= int(_r_dim_chk.factor) <= 16
        )
    can_i32_gen = (
        not can_row_decomp
        and lead_sym_g is not None
        and not is_node_inv
        and (
            step.node.op
            not in (
                "reduce",
                "einsum",
                "runtime_indexed_select",
                "runtime_indexed_scatter_add",
                "runtime_indexed_max",
            )
            or is_small_static_red_g
        )
    )
    i32_guard_terms: list[str] = ["count <= 2147483647LL"]
    if can_i32_gen:
        for d_chk in (i, *_collect_virtual_deps(plan, i)):
            st_chk = plan.steps[d_chk]
            if st_chk.node.op in (
                "reduce",
                "einsum",
                "runtime_indexed_select",
                "runtime_indexed_scatter_add",
                "runtime_indexed_max",
            ) and not (d_chk == i and is_small_static_red_g):
                can_i32_gen = False
                break
            for ch_chk in (d_chk, *st_chk.inputs):
                tot_ch = _sym_product(sym_shapes[ch_chk])
                if tot_ch.sym is None:
                    if tot_ch.factor > 2147483647:
                        can_i32_gen = False
                        break
                else:
                    sid_c = sym_ids[tot_ch.sym]
                    lim_c = 2147483647 // max(1, int(tot_ch.factor))
                    term_c = f"sym{sid_c} <= {lim_c}LL"
                    if term_c not in i32_guard_terms:
                        i32_guard_terms.append(term_c)
            if not can_i32_gen:
                break
    # 2D prefix grid lowering for `(*static_prefix, SymDim(S, 1), *static_tail)`
    # kernels (`2 <= P <= 65535`): maps `blockIdx.y` to the static prefix `P`
    # and `blockIdx.x` to `S * T` (vectorized float4/uint2 when `T % 4 == 0`),
    # eliminating every runtime integer division/modulo by `T * S` and giving
    # warp-uniform static prefix coordinates with 100% coalesced stores.
    _sh_g = sym_shapes[i]
    _g_sym_axes = [ax for ax, d in enumerate(_sh_g) if d.sym is not None]
    _g_sym_ax = (
        _g_sym_axes[0]
        if (
            len(_g_sym_axes) == 1
            and _g_sym_axes[0] >= 1
            and int(_sh_g[_g_sym_axes[0]].factor) == 1
        )
        else -1
    )
    _trailing_sym_2d_p = (
        math.prod(int(d.factor) for d in _sh_g[:_g_sym_ax]) if _g_sym_ax >= 1 else 0
    )
    _trailing_sym_2d_t = (
        math.prod(int(d.factor) for d in _sh_g[_g_sym_ax + 1 :])
        if _g_sym_ax >= 1
        else 0
    )
    can_trailing_sym_2d_gen = (
        not can_row_decomp
        and not is_node_inv
        and is_dynamic_step[i]
        and _g_sym_ax >= 1
        and 2 <= _trailing_sym_2d_p <= 65535
        and step.node.op
        not in (
            "runtime_indexed_select",
            "runtime_indexed_scatter_add",
            "runtime_indexed_max",
        )
    )
    can_2d_vec4_gen = (
        can_trailing_sym_2d_gen
        and _trailing_sym_2d_t >= 4
        and (_trailing_sym_2d_t % 4) == 0
        and i in dyn_slot_id
        and dtype == "float32"
    )
    # Vectorize wide dynamic float32 / lowp step_gen kernels (4 contiguous
    # elements per thread -> uint2 for BF16/FP16, float4 for FP32) whenever
    # the static factor is >= 32 and a multiple of 4, cutting thread count,
    # index arithmetic, and store instructions by 4x.
    can_vec4_gen = (
        not can_trailing_sym_2d_gen
        and i in dyn_slot_id
        and dtype == "float32"
        and (can_row_decomp or can_i32_gen)
        and int(total_sym.factor) >= 32
        and (int(total_sym.factor) % 4) == 0
    )
    # Specialized vectorized uint2/float4 hoisted-branch path for contiguous
    # injective static zero-pad scatters (e.g. padding a `(sym, M_in, W)`
    # tensor into `(sym, M_out, W)` with `W % 4 == 0`), avoiding 4x scalar
    # modulo/div and lowp<->fp32 round-trips on zero lanes.
    _vec4_zpad_scatter: tuple[int, int, int, int, int, int, int, bool] | None = None
    if (
        can_vec4_gen
        and step.node.op == "scatter_add"
        and len(step.inputs) == 1
        and i in dyn_slot_id
        and dtype == "float32"
        and lead_sym_g is not None
        and _leading_sym_axis(sym_shapes[i], lead_sym_g) == 0
        and all(d.is_static for d in sym_shapes[i][1:])
    ):
        _sc_src = step.inputs[0]
        # Peel contiguous virtual reshape/slice views to a materialized backing slot
        # so zero-pad scatters of sliced buffers also hit the vectorized fast path.
        _sc_base = _sc_src
        _sc_col_off = 0
        _sc_peel_ok = True
        _sc_saw_slice = False
        while plan.steps[_sc_base].virtual:
            _st_p = plan.steps[_sc_base]
            _op_p = _st_p.node.op
            if _op_p in ("reshape", "stop_gradient") and len(_st_p.inputs) == 1:
                _sc_base = _st_p.inputs[0]
            elif _op_p == "slice" and len(_st_p.inputs) == 1:
                _p_in = _st_p.inputs[0]
                _p_sh = sym_shapes[_p_in]
                _p_rngs = tuple(_st_p.node.attrs["ranges"])
                if (
                    _leading_sym_axis(_p_sh, lead_sym_g) == 0
                    and all(d.is_static for d in _p_sh[1:])
                    and len(_p_rngs) == len(_p_sh)
                    and _p_rngs[0][0] == 0
                    and _p_rngs[0][1] == int(_st_p.node.spec.shape[0])
                ):
                    _sliced_axes = [
                        ax
                        for ax in range(1, len(_p_sh))
                        if _p_rngs[ax] != (0, int(_p_sh[ax].factor))
                    ]
                    if len(_sliced_axes) == 1:
                        _sax = _sliced_axes[0]
                        _pre_prod = 1
                        for _d_pre in _p_sh[1:_sax]:
                            _pre_prod *= int(_d_pre.factor)
                        _post_prod = 1
                        for _d_post in _p_sh[_sax + 1 :]:
                            _post_prod *= int(_d_post.factor)
                        if _pre_prod == 1:
                            _sc_col_off += int(_p_rngs[_sax][0]) * _post_prod
                            _sc_saw_slice = True
                            _sc_base = _p_in
                            continue
                _sc_peel_ok = False
                break
            else:
                _sc_peel_ok = False
                break
        if (
            _sc_peel_ok
            and not plan.steps[_sc_base].virtual
            and _sc_base in dyn_slot_id
            and (i in fp16_dyn_steps) == (_sc_base in fp16_dyn_steps)
            and plan.steps[_sc_base].node.spec.dtype == "float32"
            and _leading_sym_axis(sym_shapes[_sc_base], lead_sym_g) == 0
            and all(d.is_static for d in sym_shapes[_sc_base][1:])
            and _leading_sym_axis(sym_shapes[_sc_src], lead_sym_g) == 0
            and all(d.is_static for d in sym_shapes[_sc_src][1:])
            and len(sym_shapes[_sc_src]) == len(sym_shapes[i])
        ):
            _sc_ax = int(step.node.attrs["axis"])
            _sc_idxs = tuple(int(v) for v in step.node.attrs["positions"])
            if (
                _sc_ax >= 1
                and _sc_idxs
                and all(_sc_idxs[k] == _sc_idxs[0] + k for k in range(len(_sc_idxs)))
                and all(
                    sym_shapes[_sc_src][ax] == sym_shapes[i][ax]
                    for ax in range(len(sym_shapes[i]))
                    if ax != _sc_ax
                )
            ):
                _sc_mid = 1
                for _d_m in sym_shapes[i][1:_sc_ax]:
                    _sc_mid *= int(_d_m.factor)
                _sc_tail = 1
                for _d_t in sym_shapes[i][_sc_ax + 1 :]:
                    _sc_tail *= int(_d_t.factor)
                _sc_out_ax = int(sym_shapes[i][_sc_ax].factor)
                _sc_in_ax = int(sym_shapes[_sc_src][_sc_ax].factor)
                _sc_base_row = int(_sym_product(sym_shapes[_sc_base]).factor)
                _sc_block_in_val = _sc_in_ax * _sc_tail
                if (
                    (_sc_tail % 4) == 0
                    and (_sc_col_off % 4) == 0
                    and (_sc_base_row % 4) == 0
                    and (not _sc_saw_slice or _sc_mid == 1)
                    and _sc_in_ax == len(_sc_idxs)
                    and 0 <= _sc_idxs[0]
                    and _sc_idxs[0] + _sc_in_ax <= _sc_out_ax
                ):
                    _sc_src_stride = _sc_base_row if _sc_saw_slice else _sc_block_in_val
                    _vec4_zpad_scatter = (
                        _sc_base,
                        _sc_tail,
                        _sc_out_ax,
                        _sc_in_ax,
                        _sc_idxs[0],
                        _sc_src_stride,
                        _sc_col_off,
                        i in fp16_dyn_steps,
                    )
    if can_trailing_sym_2d_gen:
        _ts_sym = _sh_g[_g_sym_ax].sym
        assert _ts_sym is not None
        _ts_sid = sym_ids[_ts_sym]
        _pref_sh = _sh_g[:_g_sym_ax]
        _tail_sh = _sh_g[_g_sym_ax + 1 :]
        _pref_decls_32: list[str] = []
        _pref_coords_32: list[str] = []
        _pref_decls_64: list[str] = []
        _pref_coords_64: list[str] = []
        if len(_pref_sh) == 1:
            _pref_coords_32.append("p_idx")
            _pref_coords_64.append("p_idx64")
        else:
            for _pax in range(len(_pref_sh)):
                _pc32 = _cuda_sym_coord("p_idx", _pref_sh, _pax, sym_ids, use_i32=True)
                _pref_decls_32.append(
                    f"    const unsigned int p_c{_pax} = static_cast<unsigned int>({_pc32});"
                )
                _pref_coords_32.append(f"p_c{_pax}")
                _pref_decls_64.append(
                    f"    const int64_t p_c64_{_pax} = static_cast<int64_t>({_pc32});"
                )
                _pref_coords_64.append(f"p_c64_{_pax}")

        if _trailing_sym_2d_t == 1:
            # Trailing symbolic axis `(*P, S)` (plus any trailing unit axes):
            # 1D thread index along `S` with constant 0 coords for trailing 1s.
            _n_tail_ones = max(0, len(_sh_g) - len(_pref_sh) - 1)
            _ts_coords_64 = (*_pref_coords_64, "e_idx", *("0LL",) * _n_tail_ones)
            _ts_coords_32 = (*_pref_coords_32, "ue_idx", *("0u",) * _n_tail_ones)
            pre_ts64, val_ts64 = _emit_step_compute_stmt(
                i,
                "idx",
                plan=plan,
                sym_shapes=sym_shapes,
                sym_ids=sym_ids,
                uniform_constants=uniform_constants,
                static_offsets=static_offsets,
                table_offsets=table_offsets,
                mutable_static_steps=mutable_static_steps,
                dyn_slot_id=dyn_slot_id,
                smem_offsets=None,
                node_var=None,
                node_sym=None,
                node_invariant_widths=node_invariant_widths,
                fp16_dyn_steps=frozenset(fp16_dyn_steps),
                lowp_is_bf16=use_bf16_gemm,
                force_i32=False,
                coords_hint=(_sh_g, _ts_coords_64),
                transposed_ns_slots=transposed_ns_slots,
            )
            out_store_ts64 = _format_gen_store(val_ts64)
            if can_i32_gen:
                pre_ts32, val_ts32 = _emit_step_compute_stmt(
                    i,
                    "uidx",
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=None,
                    node_var=None,
                    node_sym=None,
                    node_invariant_widths=node_invariant_widths,
                    fp16_dyn_steps=frozenset(fp16_dyn_steps),
                    lowp_is_bf16=use_bf16_gemm,
                    force_i32=True,
                    coords_hint=(_sh_g, _ts_coords_32),
                    transposed_ns_slots=transposed_ns_slots,
                )
                out_store_ts32 = _format_gen_store(val_ts32)
                guard_expr = " && ".join(i32_guard_terms)
                body_ts = (
                    f"  const int64_t e_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n"
                    f"  if (e_idx >= sym{_ts_sid}) return;\n"
                    f"  const unsigned int p_idx = static_cast<unsigned int>(blockIdx.y);\n"
                    f"  const int64_t p_idx64 = static_cast<int64_t>(p_idx);\n"
                    f"  const int64_t idx = p_idx64 * sym{_ts_sid} + e_idx;\n"
                    f"  if ({guard_expr}) {{\n"
                    f"    const unsigned int ue_idx = static_cast<unsigned int>(e_idx);\n"
                    f"    const unsigned int uidx = static_cast<unsigned int>(idx);\n"
                    + ("\n".join(_pref_decls_32) + "\n" if _pref_decls_32 else "")
                    + f"    {chr(10).join('    ' + p for p in pre_ts32)}\n"
                    + f"    {out_store_ts32}\n"
                    + "  } else {\n"
                    + ("\n".join(_pref_decls_64) + "\n" if _pref_decls_64 else "")
                    + f"    {chr(10).join('    ' + p for p in pre_ts64)}\n"
                    + f"    {out_store_ts64}\n"
                    + "  }"
                )
            else:
                body_ts = (
                    f"  const int64_t e_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n"
                    f"  if (e_idx >= sym{_ts_sid}) return;\n"
                    f"  const unsigned int p_idx = static_cast<unsigned int>(blockIdx.y);\n"
                    f"  const int64_t p_idx64 = static_cast<int64_t>(p_idx);\n"
                    f"  const int64_t idx = p_idx64 * sym{_ts_sid} + e_idx;\n"
                    + ("\n".join(_pref_decls_64) + "\n" if _pref_decls_64 else "")
                    + f"  {chr(10).join('  ' + p for p in pre_ts64)}\n"
                    + f"  {out_store_ts64}"
                )
        else:
            # Middle symbolic axis `(*P, S, *T)` with static tail `T >= 2`:
            # `blockIdx.y = p_idx`, `blockIdx.x` covers `S * T` (vectorized 4x
            # when `T % 4 == 0`), so dividing by compile-time constant `T`
            # recovers `s_coord` and `tail_coords` with ZERO divisions by `sym`.
            _t2d = _trailing_sym_2d_t
            _tail_decls_32: list[str] = []
            _tail_coords_32: list[str] = []
            _tail_decls_64: list[str] = []
            _tail_coords_64: list[str] = []
            if len(_tail_sh) == 1:
                _tail_coords_32.append("ut_lin")
                _tail_coords_64.append("t_lin64")
            else:
                for _tax in range(len(_tail_sh)):
                    _tc32 = _cuda_sym_coord(
                        "ut_lin", _tail_sh, _tax, sym_ids, use_i32=True
                    )
                    _tail_decls_32.append(
                        f"      const unsigned int t_c{_tax} = static_cast<unsigned int>({_tc32});"
                    )
                    _tail_coords_32.append(f"t_c{_tax}")
                    _tc64 = _cuda_sym_coord(
                        "t_lin64", _tail_sh, _tax, sym_ids, use_i32=False
                    )
                    _tail_decls_64.append(
                        f"      const int64_t t_c64_{_tax} = static_cast<int64_t>({_tc64});"
                    )
                    _tail_coords_64.append(f"t_c64_{_tax}")
            pre_mt64, val_mt64 = _emit_step_compute_stmt(
                i,
                "idx",
                plan=plan,
                sym_shapes=sym_shapes,
                sym_ids=sym_ids,
                uniform_constants=uniform_constants,
                static_offsets=static_offsets,
                table_offsets=table_offsets,
                mutable_static_steps=mutable_static_steps,
                dyn_slot_id=dyn_slot_id,
                smem_offsets=None,
                node_var=None,
                node_sym=None,
                node_invariant_widths=node_invariant_widths,
                fp16_dyn_steps=frozenset(fp16_dyn_steps),
                lowp_is_bf16=use_bf16_gemm,
                force_i32=False,
                coords_hint=(
                    _sh_g,
                    (*_pref_coords_64, "s_idx64", *_tail_coords_64),
                ),
                transposed_ns_slots=transposed_ns_slots,
            )
            pre_mt32, val_mt32 = (
                _emit_step_compute_stmt(
                    i,
                    "uidx",
                    plan=plan,
                    sym_shapes=sym_shapes,
                    sym_ids=sym_ids,
                    uniform_constants=uniform_constants,
                    static_offsets=static_offsets,
                    table_offsets=table_offsets,
                    mutable_static_steps=mutable_static_steps,
                    dyn_slot_id=dyn_slot_id,
                    smem_offsets=None,
                    node_var=None,
                    node_sym=None,
                    node_invariant_widths=node_invariant_widths,
                    fp16_dyn_steps=frozenset(fp16_dyn_steps),
                    lowp_is_bf16=use_bf16_gemm,
                    force_i32=True,
                    coords_hint=(
                        _sh_g,
                        (*_pref_coords_32, "us_idx", *_tail_coords_32),
                    ),
                    transposed_ns_slots=transposed_ns_slots,
                )
                if can_i32_gen
                else ([], "")
            )
            if can_2d_vec4_gen:
                _sl_2d = dyn_slot_id[i]
                if i in fp16_dyn_steps:
                    _lp_p2 = (
                        "__floats2bfloat162_rn"
                        if use_bf16_gemm
                        else "__floats2half2_rn"
                    )
                    _lp_t2 = "__nv_bfloat162" if use_bf16_gemm else "__half2"
                    _v4_st_2d = (
                        f"  {{\n"
                        f"    const {_lp_t2} h01 = {_lp_p2}(out_v[0], out_v[1]);\n"
                        f"    const {_lp_t2} h23 = {_lp_p2}(out_v[2], out_v[3]);\n"
                        f"    *reinterpret_cast<uint2*>(reinterpret_cast<{lowp_ty}*>(dyn_arena + dyn_off_{_sl_2d}) + idx4) = "
                        f"make_uint2(*reinterpret_cast<const unsigned int*>(&h01), *reinterpret_cast<const unsigned int*>(&h23));\n"
                        f"  }}"
                    )
                else:
                    _v4_st_2d = (
                        f"  *reinterpret_cast<float4*>(reinterpret_cast<float*>(dyn_arena + dyn_off_{_sl_2d}) + idx4) = "
                        f"make_float4(out_v[0], out_v[1], out_v[2], out_v[3]);"
                    )
                _st_lim = f"(sym{_ts_sid} * {_t2d}LL)"
                if can_i32_gen:
                    guard_expr = " && ".join(i32_guard_terms)
                    body_ts = (
                        f"  const int64_t st_idx4 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4LL;\n"
                        f"  const int64_t st_lim = {_st_lim};\n"
                        f"  if (st_idx4 >= st_lim) return;\n"
                        f"  const unsigned int p_idx = static_cast<unsigned int>(blockIdx.y);\n"
                        f"  const int64_t p_idx64 = static_cast<int64_t>(p_idx);\n"
                        f"  const int64_t idx4 = p_idx64 * st_lim + st_idx4;\n"
                        f"  const int64_t s_idx64 = st_idx4 / {_t2d}LL;\n"
                        f"  const int64_t t_base64 = st_idx4 - s_idx64 * {_t2d}LL;\n"
                        f"  float out_v[4];\n"
                        f"  if ({guard_expr}) {{\n"
                        f"    const unsigned int us_idx = static_cast<unsigned int>(s_idx64);\n"
                        f"    const unsigned int ut_base = static_cast<unsigned int>(t_base64);\n"
                        f"    const unsigned int uidx4 = static_cast<unsigned int>(idx4);\n"
                        + ("\n".join(_pref_decls_32) + "\n" if _pref_decls_32 else "")
                        + "#pragma unroll\n"
                        + "    for (unsigned int _v = 0u; _v < 4u; ++_v) {\n"
                        + "      const unsigned int ut_lin = ut_base + _v;\n"
                        + "      const unsigned int uidx = uidx4 + _v;\n"
                        + ("\n".join(_tail_decls_32) + "\n" if _tail_decls_32 else "")
                        + f"      {chr(10).join('      ' + p for p in pre_mt32)}\n"
                        + f"      out_v[_v] = ({val_mt32});\n"
                        + "    }\n"
                        + "  } else {\n"
                        + ("\n".join(_pref_decls_64) + "\n" if _pref_decls_64 else "")
                        + "#pragma unroll\n"
                        + "    for (int64_t _v = 0; _v < 4LL; ++_v) {\n"
                        + "      const int64_t t_lin64 = t_base64 + _v;\n"
                        + "      const int64_t idx = idx4 + _v;\n"
                        + ("\n".join(_tail_decls_64) + "\n" if _tail_decls_64 else "")
                        + f"      {chr(10).join('      ' + p for p in pre_mt64)}\n"
                        + f"      out_v[_v] = ({val_mt64});\n"
                        + "    }\n"
                        + "  }\n"
                        + _v4_st_2d
                    )
                else:
                    body_ts = (
                        f"  const int64_t st_idx4 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4LL;\n"
                        f"  const int64_t st_lim = {_st_lim};\n"
                        f"  if (st_idx4 >= st_lim) return;\n"
                        f"  const unsigned int p_idx = static_cast<unsigned int>(blockIdx.y);\n"
                        f"  const int64_t p_idx64 = static_cast<int64_t>(p_idx);\n"
                        f"  const int64_t idx4 = p_idx64 * st_lim + st_idx4;\n"
                        f"  const int64_t s_idx64 = st_idx4 / {_t2d}LL;\n"
                        f"  const int64_t t_base64 = st_idx4 - s_idx64 * {_t2d}LL;\n"
                        f"  float out_v[4];\n"
                        + ("\n".join(_pref_decls_64) + "\n" if _pref_decls_64 else "")
                        + "#pragma unroll\n"
                        + "  for (int64_t _v = 0; _v < 4LL; ++_v) {\n"
                        + "    const int64_t t_lin64 = t_base64 + _v;\n"
                        + "    const int64_t idx = idx4 + _v;\n"
                        + ("\n".join(_tail_decls_64) + "\n" if _tail_decls_64 else "")
                        + f"    {chr(10).join('    ' + p for p in pre_mt64)}\n"
                        + f"    out_v[_v] = ({val_mt64});\n"
                        + "  }\n"
                        + _v4_st_2d
                    )
            else:
                out_store_mt64 = _format_gen_store(val_mt64)
                _st_lim = f"(sym{_ts_sid} * {_t2d}LL)"
                if can_i32_gen:
                    out_store_mt32 = _format_gen_store(val_mt32)
                    guard_expr = " && ".join(i32_guard_terms)
                    body_ts = (
                        f"  const int64_t st_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n"
                        f"  const int64_t st_lim = {_st_lim};\n"
                        f"  if (st_idx >= st_lim) return;\n"
                        f"  const unsigned int p_idx = static_cast<unsigned int>(blockIdx.y);\n"
                        f"  const int64_t p_idx64 = static_cast<int64_t>(p_idx);\n"
                        f"  const int64_t idx = p_idx64 * st_lim + st_idx;\n"
                        f"  const int64_t s_idx64 = st_idx / {_t2d}LL;\n"
                        f"  const int64_t t_lin64 = st_idx - s_idx64 * {_t2d}LL;\n"
                        f"  if ({guard_expr}) {{\n"
                        f"    const unsigned int us_idx = static_cast<unsigned int>(s_idx64);\n"
                        f"    const unsigned int ut_lin = static_cast<unsigned int>(t_lin64);\n"
                        f"    const unsigned int uidx = static_cast<unsigned int>(idx);\n"
                        + ("\n".join(_pref_decls_32) + "\n" if _pref_decls_32 else "")
                        + ("\n".join(_tail_decls_32) + "\n" if _tail_decls_32 else "")
                        + f"    {chr(10).join('    ' + p for p in pre_mt32)}\n"
                        + f"    {out_store_mt32}\n"
                        + "  } else {\n"
                        + ("\n".join(_pref_decls_64) + "\n" if _pref_decls_64 else "")
                        + ("\n".join(_tail_decls_64) + "\n" if _tail_decls_64 else "")
                        + f"    {chr(10).join('    ' + p for p in pre_mt64)}\n"
                        + f"    {out_store_mt64}\n"
                        + "  }"
                    )
                else:
                    body_ts = (
                        f"  const int64_t st_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;\n"
                        f"  const int64_t st_lim = {_st_lim};\n"
                        f"  if (st_idx >= st_lim) return;\n"
                        f"  const unsigned int p_idx = static_cast<unsigned int>(blockIdx.y);\n"
                        f"  const int64_t p_idx64 = static_cast<int64_t>(p_idx);\n"
                        f"  const int64_t idx = p_idx64 * st_lim + st_idx;\n"
                        f"  const int64_t s_idx64 = st_idx / {_t2d}LL;\n"
                        f"  const int64_t t_lin64 = st_idx - s_idx64 * {_t2d}LL;\n"
                        + ("\n".join(_pref_decls_64) + "\n" if _pref_decls_64 else "")
                        + ("\n".join(_tail_decls_64) + "\n" if _tail_decls_64 else "")
                        + f"  {chr(10).join('  ' + p for p in pre_mt64)}\n"
                        + f"  {out_store_mt64}"
                    )
        kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
{body_ts}
}}
""")
    elif _vec4_zpad_scatter is not None:
        (
            _zs_src,
            _zs_tail,
            _zs_out_ax,
            _zs_in_ax,
            _zs_lo,
            _zs_src_stride,
            _zs_col_off,
            _zs_lp,
        ) = _vec4_zpad_scatter
        _zs_hi = _zs_lo + _zs_in_ax
        _zs_block_out = _zs_out_ax * _zs_tail
        _zs_vec_ty = "uint2" if _zs_lp else "float4"
        _zs_el_ty = lowp_ty if _zs_lp else "float"
        _zs_zero = (
            "make_uint2(0u, 0u)" if _zs_lp else "make_float4(0.0f, 0.0f, 0.0f, 0.0f)"
        )
        _zs_dst_off = dyn_slot_id[i]
        _zs_src_off = dyn_slot_id[_zs_src]
        _zs_off_term = f" + {_zs_col_off}LL" if _zs_col_off > 0 else ""
        body_gen = (
            f"  const int64_t idx4 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4LL;\n"
            f"  if (idx4 >= count) return;\n"
            f"  const int64_t blk_i = idx4 / {_zs_block_out}LL;\n"
            f"  const int64_t blk_rem = idx4 - blk_i * {_zs_block_out}LL;\n"
            f"  const unsigned int sc_t = static_cast<unsigned int>(blk_rem / {_zs_tail}LL);\n"
            f"  {_zs_vec_ty} v_out = {_zs_zero};\n"
            f"  if (sc_t >= {_zs_lo}u && sc_t < {_zs_hi}u) {{\n"
            f"    const int64_t tail_off = blk_rem - static_cast<int64_t>(sc_t) * {_zs_tail}LL;\n"
            f"    const int64_t src_idx4 = blk_i * {_zs_src_stride}LL{_zs_off_term} + static_cast<int64_t>(sc_t - {_zs_lo}u) * {_zs_tail}LL + tail_off;\n"
            f"    v_out = __ldg(reinterpret_cast<const {_zs_vec_ty}*>(reinterpret_cast<const {_zs_el_ty}*>(dyn_arena + dyn_off_{_zs_src_off}) + src_idx4));\n"
            f"  }}\n"
            f"  *reinterpret_cast<{_zs_vec_ty}*>(reinterpret_cast<{_zs_el_ty}*>(dyn_arena + dyn_off_{_zs_dst_off}) + idx4) = v_out;"
        )
        kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
{body_gen}
}}
""")
    elif can_vec4_gen and can_row_decomp:
        is_lp_v, rhs_v = _format_gen_val(val_g)
        out_decl = (
            f"  union {{ {lowp_ty} v[4]; uint2 u; }} out_u;"
            if is_lp_v
            else "  float out_v[4];"
        )
        out_assign = "out_u.v[_v]" if is_lp_v else "out_v[_v]"
        vec_store_stmt = (
            f"  *reinterpret_cast<uint2*>(reinterpret_cast<{lowp_ty}*>(dyn_arena + dyn_off_{dyn_slot_id[i]}) + idx4) = out_u.u;"
            if is_lp_v
            else f"  *reinterpret_cast<float4*>(reinterpret_cast<float*>(dyn_arena + dyn_off_{dyn_slot_id[i]}) + idx4) = make_float4(out_v[0], out_v[1], out_v[2], out_v[3]);"
        )
        body_gen = (
            f"  const int64_t idx4 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4LL;\n"
            f"  if (idx4 >= count) return;\n"
            f"  int64_t row_i;\n"
            f"  unsigned int j0;\n"
            f"  if (count <= 2147483647LL) {{\n"
            f"    const unsigned int uidx4 = static_cast<unsigned int>(idx4);\n"
            f"    const unsigned int urow = uidx4 / {inner_w_g}u;\n"
            f"    row_i = static_cast<int64_t>(urow);\n"
            f"    j0 = uidx4 - urow * {inner_w_g}u;\n"
            f"  }} else {{\n"
            f"    row_i = idx4 / {inner_w_g}LL;\n"
            f"    j0 = static_cast<unsigned int>(idx4 - row_i * {inner_w_g}LL);\n"
            f"  }}\n"
            f"{out_decl}\n"
            f"#pragma unroll\n"
            f"  for (unsigned int _v = 0; _v < 4u; ++_v) {{\n"
            f"    const unsigned int j = j0 + _v;\n"
            f"    {chr(10).join('    ' + p for p in pre_g)}\n"
            f"    {out_assign} = {rhs_v};\n"
            f"  }}\n"
            f"{vec_store_stmt}"
        )
        kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
{body_gen}
}}
""")
    elif can_vec4_gen and can_i32_gen:
        pre_g32, val_g32 = _emit_step_compute_stmt(
            i,
            "uidx",
            plan=plan,
            sym_shapes=sym_shapes,
            sym_ids=sym_ids,
            uniform_constants=uniform_constants,
            static_offsets=static_offsets,
            table_offsets=table_offsets,
            mutable_static_steps=mutable_static_steps,
            dyn_slot_id=dyn_slot_id,
            smem_offsets=None,
            node_var=None,
            node_sym=None,
            node_invariant_widths=node_invariant_widths,
            fp16_dyn_steps=frozenset(fp16_dyn_steps),
            lowp_is_bf16=use_bf16_gemm,
            force_i32=True,
            transposed_ns_slots=transposed_ns_slots,
        )
        is_lp_v, rhs_v32 = _format_gen_val(val_g32)
        _, rhs_v64 = _format_gen_val(val_g)
        out_decl = (
            f"  union {{ {lowp_ty} v[4]; uint2 u; }} out_u;"
            if is_lp_v
            else "  float out_v[4];"
        )
        out_assign = "out_u.v[_v]" if is_lp_v else "out_v[_v]"
        vec_store_stmt = (
            f"  *reinterpret_cast<uint2*>(reinterpret_cast<{lowp_ty}*>(dyn_arena + dyn_off_{dyn_slot_id[i]}) + idx4) = out_u.u;"
            if is_lp_v
            else f"  *reinterpret_cast<float4*>(reinterpret_cast<float*>(dyn_arena + dyn_off_{dyn_slot_id[i]}) + idx4) = make_float4(out_v[0], out_v[1], out_v[2], out_v[3]);"
        )
        guard_expr = " && ".join(i32_guard_terms)
        body_gen = (
            f"  const int64_t idx4 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4LL;\n"
            f"  if (idx4 >= count) return;\n"
            f"{out_decl}\n"
            f"  if ({guard_expr}) {{\n"
            f"    const unsigned int uidx4 = static_cast<unsigned int>(idx4);\n"
            f"#pragma unroll\n"
            f"    for (unsigned int _v = 0; _v < 4u; ++_v) {{\n"
            f"      const unsigned int uidx = uidx4 + _v;\n"
            f"      {chr(10).join('      ' + p for p in pre_g32)}\n"
            f"      {out_assign} = {rhs_v32};\n"
            f"    }}\n"
            f"  }} else {{\n"
            f"#pragma unroll\n"
            f"    for (int64_t _v = 0; _v < 4LL; ++_v) {{\n"
            f"      const int64_t idx = idx4 + _v;\n"
            f"      {chr(10).join('      ' + p for p in pre_g)}\n"
            f"      {out_assign} = {rhs_v64};\n"
            f"    }}\n"
            f"  }}\n"
            f"{vec_store_stmt}"
        )
        kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
{body_gen}
}}
""")
    else:
        if can_row_decomp:
            if inner_w_g == 1:
                decomp_hdr = (
                    "  const int64_t row_i = idx;\n  const unsigned int j = 0u;\n"
                )
            else:
                decomp_hdr = (
                    f"  int64_t row_i;\n"
                    f"  unsigned int j;\n"
                    f"  if (count <= 2147483647LL) {{\n"
                    f"    const unsigned int uidx = static_cast<unsigned int>(idx);\n"
                    f"    const unsigned int urow = uidx / {inner_w_g}u;\n"
                    f"    row_i = static_cast<int64_t>(urow);\n"
                    f"    j = uidx - urow * {inner_w_g}u;\n"
                    f"  }} else {{\n"
                    f"    row_i = idx / {inner_w_g}LL;\n"
                    f"    j = static_cast<unsigned int>(idx - row_i * {inner_w_g}LL);\n"
                    f"  }}\n"
                )
            body_gen = (
                f"{decomp_hdr}  {chr(10).join('  ' + p for p in pre_g)}\n  {out_store}"
            )
        elif can_i32_gen:
            pre_g32, val_g32 = _emit_step_compute_stmt(
                i,
                "uidx",
                plan=plan,
                sym_shapes=sym_shapes,
                sym_ids=sym_ids,
                uniform_constants=uniform_constants,
                static_offsets=static_offsets,
                table_offsets=table_offsets,
                mutable_static_steps=mutable_static_steps,
                dyn_slot_id=dyn_slot_id,
                smem_offsets=None,
                node_var=None,
                node_sym=None,
                node_invariant_widths=node_invariant_widths,
                fp16_dyn_steps=frozenset(fp16_dyn_steps),
                lowp_is_bf16=use_bf16_gemm,
                force_i32=True,
                transposed_ns_slots=transposed_ns_slots,
            )
            out_store32 = _format_gen_store(val_g32)
            guard_expr = " && ".join(i32_guard_terms)
            body_gen = (
                f"  if ({guard_expr}) {{\n"
                f"    const unsigned int uidx = static_cast<unsigned int>(idx);\n"
                f"    {chr(10).join('    ' + p for p in pre_g32)}\n"
                f"    {out_store32}\n"
                f"  }} else {{\n"
                f"    {chr(10).join('    ' + p for p in pre_g)}\n"
                f"    {out_store}\n"
                f"  }}"
            )
        else:
            body_gen = f"  {chr(10).join('  ' + p for p in pre_g)}\n  {out_store}"
        kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ static_arena_mut,
    uint8_t* __restrict__ dyn_arena{sl_params}{sym_params}) {{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
{body_gen}
}}
""")
    blks_div_g = 1024 if can_vec4_gen else 256
    cnt_expr = (
        f"{node_invariant_widths[i]}LL"
        if is_node_inv
        else (
            f"{total_sym.factor}LL"
            if total_sym.sym is None
            else f"({total_sym.factor}LL * ctx->sym_extents[{sym_ids[total_sym.sym]}])"
        )
    )
    is_load_time = (not is_dynamic_step[i]) and (not depends_on_dyn_input[i])
    if can_trailing_sym_2d_gen:
        _ts_sym_l = _sh_g[_g_sym_ax].sym
        assert _ts_sym_l is not None
        _ts_sid_l = sym_ids[_ts_sym_l]
        _gx_div = 1024 if can_2d_vec4_gen else 256
        _st_mul_expr = (
            f"(ctx->sym_extents[{_ts_sid_l}] * {_trailing_sym_2d_t}LL)"
            if _trailing_sym_2d_t > 1
            else f"ctx->sym_extents[{_ts_sid_l}]"
        )
        gen_stmt = f"""  {{
    const int64_t cnt = {cnt_expr};
    const int64_t s_ext = {_st_mul_expr};
    if (cnt > 0 && s_ext > 0) {{
      dim3 grid_2d(static_cast<unsigned int>((s_ext + {_gx_div - 1}LL) / {_gx_div}LL), {_trailing_sym_2d_p}u);
      {kname}<<<grid_2d, 256, 0, stream>>>(cnt, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
    }}
  }}"""
    elif is_load_time:
        zero_syms = "".join(", 0LL" for _ in range(len(sym_order)))
        load_time_stmts.append(f"""  {{
    const int64_t cnt = {cnt_expr};
    if (cnt > 0) {{
      const int blks = static_cast<int>((cnt + {blks_div_g - 1}LL) / {blks_div_g}LL);
      {kname}<<<blks, 256>>>(cnt, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{zero_syms});
    }}
  }}""")
        gen_stmt = ""
    else:
        gen_stmt = f"""  {{
    const int64_t cnt = {cnt_expr};
    if (cnt > 0) {{
      const int blks = static_cast<int>((cnt + {blks_div_g - 1}LL) / {blks_div_g}LL);
      {kname}<<<blks, 256, 0, stream>>>(cnt, ctx->static_arena, ctx->static_arena, ctx->dynamic_arena{sl_args}{sym_args});
    }}
  }}"""
    if not is_load_time:
        if i in topo_invariant_steps:
            topo_eval_stmts.append(gen_stmt)
        else:
            g_w = (dyn_slot_id[i],) if i in dyn_slot_id else (_static_key(i),)
            g_r = tuple(
                {
                    *(sl for sl in sorted_sl if sl != dyn_slot_id.get(i)),
                    *_static_read_keys((i,)),
                }
            )
            gen_chunk_ok = (
                lead_sym_g is not None
                and i in dyn_slot_id
                and _leading_sym_axis(sym_shapes[i], lead_sym_g) is not None
            )
            if gen_chunk_ok:
                assert lead_sym_g is not None
                for d_chk in (i, *_collect_virtual_deps(plan, i)):
                    st_chk = plan.steps[d_chk]
                    if st_chk.node.op == "reduce":
                        src_r_chk = sym_shapes[st_chk.inputs[0]]
                        if any(
                            src_r_chk[ax].sym == lead_sym_g
                            for ax in st_chk.node.attrs["axes"]
                        ):
                            gen_chunk_ok = False
                            break
                    elif (
                        st_chk.node.op == "einsum"
                        and _leading_sym_axis(sym_shapes[d_chk], lead_sym_g) is None
                    ):
                        gen_chunk_ok = False
                        break
                    for inp_p, ch_chk in enumerate(st_chk.inputs):
                        if inp_p == 0 and st_chk.node.op == "runtime_indexed_select":
                            if any(dim.sym == lead_sym_g for dim in sym_shapes[ch_chk]):
                                gen_chunk_ok = False
                                break
                            continue
                        if plan.steps[ch_chk].virtual:
                            continue
                        cs_chk = sym_shapes[ch_chk]
                        if (
                            any(dim.sym == lead_sym_g for dim in cs_chk)
                            and _leading_sym_axis(cs_chk, lead_sym_g) is None
                        ):
                            gen_chunk_ok = False
                            break
                    if not gen_chunk_ok:
                        break
            g_dst_only_n, g_non_dst_n = _classify_step_node_reads((i,))
            g_is_pw_node = (
                gen_chunk_ok
                and lead_sym_g == _rb_node_sym
                and (i in dyn_slot_id)
                and _is_pure_pointwise_node_op((i,), g_w, g_r, uses_offs_ptr=False)
            )
            _add_eval(
                gen_stmt,
                i,
                i,
                g_w,
                g_r,
                force_lane0=(i not in dyn_slot_id),
                chunk_sym=lead_sym_g if gen_chunk_ok else None,
                chunk_kind="normal" if gen_chunk_ok else "none",
                is_pointwise_node_op=g_is_pw_node,
                reads_dst_only_node_slots=g_dst_only_n,
                reads_non_dst_node_slots=g_non_dst_n,
            )
