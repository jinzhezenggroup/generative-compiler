"""Scalar reduction, cuSOLVER linear algebra, PRNG, and conv_nd step emitters."""

from __future__ import annotations

import typing

from .....backends.cpu.cpu_resident_emit import _ctype
from .....ir.dynamic_symbolic import _sym_product
from ...cuda_resident_dynamic_expr import (
    _emit_device_read_expr,
)
from ...cuda_resident_dynamic_plan import (
    _collect_virtual_deps,
)

if typing.TYPE_CHECKING:
    from .state import StepEmitState


def try_emit_linalg_or_conv_step(
    state: StepEmitState, i: int, step: typing.Any
) -> bool:
    """Emit scalar full-reduce, linalg, PRNG, or conv_nd steps; return True if handled."""
    ctx = state.ctx
    _add_eval = ctx._add_eval
    _static_key = ctx._static_key
    _static_read_keys = ctx._static_read_keys
    dyn_slot_id = ctx.dyn_slot_id
    fp16_dyn_steps = ctx.fp16_dyn_steps
    gemm_precision = ctx.gemm_precision
    kernel_defs = ctx.kernel_defs
    mutable_static_steps = ctx.mutable_static_steps
    node_invariant_widths = ctx.node_invariant_widths
    plan = ctx.plan
    prefix = ctx.prefix
    static_offsets = ctx.static_offsets
    sym_ids = ctx.sym_ids
    sym_order = ctx.sym_order
    sym_shapes = ctx.sym_shapes
    table_offsets = ctx.table_offsets
    uniform_constants = ctx.uniform_constants
    use_bf16_gemm = ctx.use_bf16_gemm
    # Standalone step (including fast warp/block-parallel scalar FP64 reduce!).
    node = step.node
    dtype = node.spec.dtype
    ty = _ctype(dtype)

    # Fast block-parallel scalar reduction (e.g., total_energy = sum_i atom_energy[i]).
    if (
        node.op == "reduce"
        and not sym_shapes[i]
        and len(sym_shapes[step.inputs[0]]) == 1
        and not sym_shapes[step.inputs[0]][0].is_static
    ):
        src_idx = step.inputs[0]
        src_total = _sym_product(sym_shapes[src_idx])
        assert src_total.sym is not None
        sid = sym_ids[src_total.sym]
        ext_slots_s = {dyn_slot_id[src_idx]} if src_idx in dyn_slot_id else set()
        if plan.steps[src_idx].virtual:
            for d in (src_idx, *_collect_virtual_deps(plan, src_idx)):
                for ch in plan.steps[d].inputs:
                    if not plan.steps[ch].virtual and ch in dyn_slot_id:
                        ext_slots_s.add(dyn_slot_id[ch])
        sorted_sl = sorted(ext_slots_s)
        sl_params = "".join(f", size_t dyn_off_{sl}" for sl in sorted_sl)
        sl_args = "".join(f", ctx->dyn_offsets[{sl}]" for sl in sorted_sl)
        sym_params = "".join(f", int64_t sym{k}" for k in range(len(sym_order)))
        sym_args = "".join(f", ctx->sym_extents[{k}]" for k in range(len(sym_order)))
        pre_r: list[str] = []
        rd_val = _emit_device_read_expr(
            src_idx,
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
            tmp_counter=[0],
            preamble=pre_r,
        )
        kname = f"{prefix}step_{i}_sreduce"
        out_ptr = (
            f"reinterpret_cast<{ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
            if i in dyn_slot_id
            else f"reinterpret_cast<{ty}*>(ctx->static_arena + {static_offsets[i]}ULL)"
        )
        kernel_defs.append(f"""
__global__ void __launch_bounds__(256) {kname}(
    int64_t count,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena,
    {ty}* __restrict__ out_scalar{sl_params}{sym_params}) {{
  __shared__ double sm[8];
  double acc = 0.0;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < count; idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {{
    {" ".join(pre_r)}
    acc += static_cast<double>({rd_val});
  }}
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x < 8) {{
    double v = sm[threadIdx.x];
    for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffu, v, off);
    if (threadIdx.x == 0) atomicAdd(out_scalar, static_cast<{ty}>(v));
  }}
}}
""")
        cnt_expr = f"({src_total.factor}LL * ctx->sym_extents[{sid}])"
        sr_w = (dyn_slot_id[i],) if i in dyn_slot_id else (_static_key(i),)
        sr_r = tuple(
            {
                *(sl for sl in sorted_sl if sl != dyn_slot_id.get(i)),
                *_static_read_keys((src_idx,)),
            }
        )
        _add_eval(
            f"""  {{
    const int64_t cnt = {cnt_expr};
    {ty}* out_s = {out_ptr};
    cudaMemsetAsync(out_s, 0, sizeof({ty}), stream);
    if (cnt > 0) {{
      int blks = static_cast<int>((cnt + 255LL) / 256LL);
      if (blks > 256) blks = 256;
      {kname}<<<blks, 256, 0, stream>>>(cnt, ctx->static_arena, ctx->dynamic_arena, out_s{sl_args}{sym_args});
    }}
  }}""",
            i,
            i,
            sr_w,
            sr_r,
            force_lane0=(i not in dyn_slot_id),
        )
        return True

    # Standalone batched dense linear algebra CUDA kernels (small-N inline, large-N cuSOLVER/cuBLAS).
    if node.op in (
        "cholesky",
        "triangular_solve",
        "solve",
        "eigh_values",
        "eigh_vectors",
    ):
        a_step = step.inputs[0]
        a_sym = sym_shapes[a_step]
        n_mat = int(a_sym[-1].factor)
        nrhs_check = 1
        if node.op in ("triangular_solve", "solve"):
            b_sym_c = sym_shapes[step.inputs[1]]
            is_vec_c = len(b_sym_c) == len(a_sym) - 1
            nrhs_check = 1 if is_vec_c else int(b_sym_c[-1].factor)
        if n_mat == 0 or nrhs_check == 0:
            return True
        use_large_linalg = n_mat > 32 or (
            node.op == "solve" and n_mat * (n_mat + nrhs_check) > 1024
        )
        if use_large_linalg:
            ctx.uses_cusolver = True
            if not any("gc_cuda_cusolver_batched_cholesky" in kd for kd in kernel_defs):
                from ....linalg_codegen import CUDA_CUSOLVER_HELPERS

                kernel_defs.append(CUDA_CUSOLVER_HELPERS)
        else:
            if not any("gc_cuda_batched_cholesky_kernel" in kd for kd in kernel_defs):
                from ....linalg_codegen import CUDA_LINALG_HELPERS

                kernel_defs.append(CUDA_LINALG_HELPERS)
        batch_dim = _sym_product(a_sym[:-2])
        batch_expr = (
            f"{batch_dim.factor}LL"
            if batch_dim.sym is None
            else f"({batch_dim.factor}LL * ctx->sym_extents[{sym_ids[batch_dim.sym]}])"
        )
        a_ptr = (
            f"reinterpret_cast<const {ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[a_step]}])"
            if a_step in dyn_slot_id
            else f"reinterpret_cast<const {ty}*>(ctx->static_arena + {static_offsets[a_step]}ULL)"
        )
        out_ptr = (
            f"reinterpret_cast<{ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
            if i in dyn_slot_id
            else f"reinterpret_cast<{ty}*>(ctx->static_arena + {static_offsets[i]}ULL)"
        )
        r_slots: list[typing.Any] = []
        for ch in step.inputs:
            if ch in dyn_slot_id:
                r_slots.append(dyn_slot_id[ch])
            elif ch in static_offsets:
                r_slots.append(_static_key(ch))
        w_slots = (dyn_slot_id[i],) if i in dyn_slot_id else (_static_key(i),)
        if use_large_linalg:
            if node.op == "cholesky":
                call_stmt = (
                    f"int rc_l = gc_cuda_cusolver_batched_cholesky<{ty}>("
                    f"ctx->cusolver, &ctx->cusolver_work, &ctx->cusolver_work_bytes, &ctx->d_cusolver_info, "
                    f"{a_ptr}, {out_ptr}, batch_n, {n_mat}, ctx->d_linalg_err, stream);\n"
                    f"      if (rc_l != 0) return rc_l;"
                )
            elif node.op in ("eigh_values", "eigh_vectors"):
                want_v = "true" if node.op == "eigh_vectors" else "false"
                call_stmt = (
                    f"int rc_l = gc_cuda_cusolver_batched_eigh<{ty}>("
                    f"ctx->cusolver, &ctx->cusolver_work, &ctx->cusolver_work_bytes, &ctx->d_cusolver_info, "
                    f"{a_ptr}, {out_ptr}, batch_n, {n_mat}, {want_v}, ctx->d_linalg_err, stream);\n"
                    f"      if (rc_l != 0) return rc_l;"
                )
            else:
                b_step = step.inputs[1]
                b_sym = sym_shapes[b_step]
                is_vec = len(b_sym) == len(a_sym) - 1
                nrhs = 1 if is_vec else int(b_sym[-1].factor)
                b_ptr = (
                    f"reinterpret_cast<const {ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[b_step]}])"
                    if b_step in dyn_slot_id
                    else f"reinterpret_cast<const {ty}*>(ctx->static_arena + {static_offsets[b_step]}ULL)"
                )
                if node.op == "triangular_solve":
                    lo = "true" if bool(node.attrs["lower"]) else "false"
                    tr_a = "true" if bool(node.attrs["transpose_a"]) else "false"
                    ud = "true" if bool(node.attrs["unit_diagonal"]) else "false"
                    call_stmt = (
                        f"int rc_l = gc_cuda_cublas_batched_trsm<{ty}>("
                        f"ctx->cublas, {a_ptr}, {b_ptr}, {out_ptr}, batch_n, {n_mat}, {nrhs}, "
                        f"{lo}, {tr_a}, {ud}, stream);\n"
                        f"      if (rc_l != 0) return rc_l;"
                    )
                else:
                    call_stmt = (
                        f"int rc_l = gc_cuda_cusolver_batched_solve<{ty}>("
                        f"ctx->cusolver, &ctx->cusolver_work, &ctx->cusolver_work_bytes, "
                        f"&ctx->d_cusolver_piv, &ctx->cusolver_piv_bytes, &ctx->d_cusolver_info, "
                        f"{a_ptr}, {b_ptr}, {out_ptr}, batch_n, {n_mat}, {nrhs}, ctx->d_linalg_err, stream);\n"
                        f"      if (rc_l != 0) return rc_l;"
                    )
            _add_eval(
                f"""  {{
    const int64_t batch_n = {batch_expr};
    if (batch_n > 0) {{
      {call_stmt}
    }}
  }}""",
                i,
                i,
                w_slots,
                tuple(r_slots),
                force_lane0=True,
                coalescing_barrier=True,
            )
            return True
        dt_suf = "f64" if ty == "double" else "f32"
        if node.op == "cholesky":
            launch = (
                f"gc_cuda_batched_cholesky_kernel_{dt_suf}<<<blks, 64, 0, stream>>>("
                f"{a_ptr}, {out_ptr}, batch_n, {n_mat}, ctx->d_linalg_err);"
            )
        elif node.op in ("eigh_values", "eigh_vectors"):
            want_v = "true" if node.op == "eigh_vectors" else "false"
            launch = (
                f"gc_cuda_batched_eigh_kernel<{ty}, {n_mat}, {want_v}><<<blks, 64, 0, stream>>>("
                f"{a_ptr}, {out_ptr}, batch_n, ctx->d_linalg_err);"
            )
        else:
            b_step = step.inputs[1]
            b_sym = sym_shapes[b_step]
            is_vec = len(b_sym) == len(a_sym) - 1
            nrhs = 1 if is_vec else int(b_sym[-1].factor)
            b_ptr = (
                f"reinterpret_cast<const {ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[b_step]}])"
                if b_step in dyn_slot_id
                else f"reinterpret_cast<const {ty}*>(ctx->static_arena + {static_offsets[b_step]}ULL)"
            )
            if node.op == "triangular_solve":
                lo = 1 if bool(node.attrs["lower"]) else 0
                tr_a = 1 if bool(node.attrs["transpose_a"]) else 0
                ud = 1 if bool(node.attrs["unit_diagonal"]) else 0
                launch = (
                    f"gc_cuda_batched_trsm_kernel_{dt_suf}<<<blks, 64, 0, stream>>>("
                    f"{a_ptr}, {b_ptr}, {out_ptr}, batch_n, {n_mat}, {nrhs}, {lo}, {tr_a}, {ud}, ctx->d_linalg_err);"
                )
            else:
                launch = (
                    f"gc_cuda_batched_lu_solve_kernel<{ty}, {n_mat}, {nrhs}><<<blks, 64, 0, stream>>>("
                    f"{a_ptr}, {b_ptr}, {out_ptr}, batch_n, ctx->d_linalg_err);"
                )
        _add_eval(
            f"""  {{
    const int64_t batch_n = {batch_expr};
    if (batch_n > 0) {{
      const int blks = static_cast<int>((batch_n + 63LL) / 64LL);
      {launch}
    }}
  }}""",
            i,
            i,
            w_slots,
            tuple(r_slots),
            force_lane0=(i not in dyn_slot_id),
            coalescing_barrier=True,
        )
        return True

    # Standalone stateless Philox-4x32-10 PRNG CUDA kernels.
    if node.op in ("prng_uniform", "prng_normal"):
        if not any("gc_cuda_prng_uniform_kernel" in kd for kd in kernel_defs):
            from .....ir.prng import CUDA_PRNG_HELPERS

            kernel_defs.append(CUDA_PRNG_HELPERS)
        key_step = step.inputs[0]
        key_ptr = (
            f"reinterpret_cast<const int64_t*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[key_step]}])"
            if key_step in dyn_slot_id
            else f"reinterpret_cast<const int64_t*>(ctx->static_arena + {static_offsets[key_step]}ULL)"
        )
        out_ptr = (
            f"reinterpret_cast<{ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
            if i in dyn_slot_id
            else f"reinterpret_cast<{ty}*>(ctx->static_arena + {static_offsets[i]}ULL)"
        )
        cnt_dim = _sym_product(sym_shapes[i])
        cnt_expr = (
            f"{cnt_dim.factor}LL"
            if cnt_dim.sym is None
            else f"({cnt_dim.factor}LL * ctx->sym_extents[{sym_ids[cnt_dim.sym]}])"
        )
        ctr = int(node.attrs["counter"])
        kfn = (
            f"gc_cuda_prng_uniform_kernel<{ty}>"
            if node.op == "prng_uniform"
            else f"gc_cuda_prng_normal_kernel<{ty}>"
        )
        r_slots_p = (
            (dyn_slot_id[key_step],)
            if key_step in dyn_slot_id
            else (_static_key(key_step),)
        )
        w_slots_p = (dyn_slot_id[i],) if i in dyn_slot_id else (_static_key(i),)
        _add_eval(
            f"""  {{
    const int64_t cnt = {cnt_expr};
    if (cnt > 0) {{
      const int64_t n_blocks = (cnt + 3LL) / 4LL;
      const int blks = static_cast<int>((n_blocks + 127LL) / 128LL);
      {kfn}<<<blks, 128, 0, stream>>>({key_ptr}, {out_ptr}, cnt, {ctr}ULL);
    }}
  }}""",
            i,
            i,
            w_slots_p,
            r_slots_p,
            force_lane0=(i not in dyn_slot_id),
        )
        return True

    # Standalone 1D/2D/3D convolution & transposed convolution CUDA kernels
    # (Im2Col + cublasGemmEx for medium/large convs; direct kernel for tiny shapes).
    if node.op in ("conv_nd", "conv_nd_transpose"):
        x_step, w_step = step.inputs[0], step.inputs[1]
        x_sym = sym_shapes[x_step]
        w_sym = sym_shapes[w_step]
        y_sym = sym_shapes[i]
        n_dim = x_sym[0]
        n_expr = (
            f"{n_dim.factor}LL"
            if n_dim.is_static
            else f"({n_dim.factor}LL * ctx->sym_extents[{sym_ids[n_dim.sym]}])"
        )
        co = int(w_sym[0].factor)
        ci = int(w_sym[1].factor)
        spatial = len(x_sym) - 2
        pad_lead = 3 - spatial
        if node.op == "conv_nd":
            d_sp = (1,) * pad_lead + tuple(int(d.factor) for d in x_sym[2:])
            o_sp = (1,) * pad_lead + tuple(int(d.factor) for d in y_sym[2:])
            out_elems_per_n = co * o_sp[0] * o_sp[1] * o_sp[2]
            kfn = f"gc_cuda_conv_nd_kernel<{ty}>"
        else:
            o_sp = (1,) * pad_lead + tuple(int(d.factor) for d in x_sym[2:])
            d_sp = (1,) * pad_lead + tuple(int(d.factor) for d in y_sym[2:])
            out_elems_per_n = ci * d_sp[0] * d_sp[1] * d_sp[2]
            kfn = f"gc_cuda_conv_nd_transpose_kernel<{ty}>"
        k_sp = (1,) * pad_lead + tuple(int(d.factor) for d in w_sym[2:])
        s_sp = (1,) * pad_lead + tuple(int(v) for v in node.attrs["strides"])
        p_sp = (0,) * pad_lead + tuple(int(p[0]) for p in node.attrs["padding"])
        l_sp = (1,) * pad_lead + tuple(int(v) for v in node.attrs["dilations"])
        k_vol = k_sp[0] * k_sp[1] * k_sp[2]
        o_vol = o_sp[0] * o_sp[1] * o_sp[2]
        use_im2col_gemm = (
            co * ci * k_vol >= 64
            and o_vol >= 4
            and ci * k_vol * o_vol <= 64 * 1024 * 1024
        )
        x_ptr = (
            f"reinterpret_cast<const {ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[x_step]}])"
            if x_step in dyn_slot_id
            else f"reinterpret_cast<const {ty}*>(ctx->static_arena + {static_offsets[x_step]}ULL)"
        )
        w_ptr = (
            f"reinterpret_cast<const {ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[w_step]}])"
            if w_step in dyn_slot_id
            else f"reinterpret_cast<const {ty}*>(ctx->static_arena + {static_offsets[w_step]}ULL)"
        )
        out_ptr = (
            f"reinterpret_cast<{ty}*>(ctx->dynamic_arena + ctx->dyn_offsets[{dyn_slot_id[i]}])"
            if i in dyn_slot_id
            else f"reinterpret_cast<{ty}*>(ctx->static_arena + {static_offsets[i]}ULL)"
        )
        r_slots_c = tuple(
            dyn_slot_id[ch] if ch in dyn_slot_id else _static_key(ch)
            for ch in step.inputs
            if ch in dyn_slot_id or ch in static_offsets
        )
        w_slots_c = (dyn_slot_id[i],) if i in dyn_slot_id else (_static_key(i),)
        if use_im2col_gemm:
            ctx.uses_conv_gemm = True
            if not any("gc_cuda_conv_nd_gemm" in kd for kd in kernel_defs):
                from .....ir.conv_codegen import CUDA_CONV_IM2COL_HELPERS

                kernel_defs.append(CUDA_CONV_IM2COL_HELPERS)
            gfn = (
                f"gc_cuda_conv_nd_gemm<{ty}>"
                if node.op == "conv_nd"
                else f"gc_cuda_conv_nd_transpose_gemm<{ty}>"
            )
            use_tf32 = "true" if gemm_precision == "tf32" else "false"
            _add_eval(
                f"""  {{
    const int64_t n_b = {n_expr};
    if (n_b > 0) {{
      int rc_c = {gfn}(ctx->cublas, &ctx->conv_im2col_buf, &ctx->conv_im2col_bytes,
          {x_ptr}, {w_ptr}, {out_ptr}, n_b, {ci}, {co},
          {d_sp[0]}, {d_sp[1]}, {d_sp[2]}, {k_sp[0]}, {k_sp[1]}, {k_sp[2]},
          {o_sp[0]}, {o_sp[1]}, {o_sp[2]}, {s_sp[0]}, {s_sp[1]}, {s_sp[2]},
          {p_sp[0]}, {p_sp[1]}, {p_sp[2]}, {l_sp[0]}, {l_sp[1]}, {l_sp[2]},
          {use_tf32}, stream);
      if (rc_c != 0) return rc_c;
    }}
  }}""",
                i,
                i,
                w_slots_c,
                r_slots_c,
                force_lane0=True,
                coalescing_barrier=True,
            )
        else:
            if not any("gc_cuda_conv_nd_kernel" in kd for kd in kernel_defs):
                from .....ir.conv_codegen import CUDA_CONV_HELPERS

                kernel_defs.append(CUDA_CONV_HELPERS)
            _add_eval(
                f"""  {{
    const int64_t n_b = {n_expr};
    const int64_t tot = n_b * {out_elems_per_n}LL;
    if (tot > 0) {{
      const int blks = static_cast<int>((tot + 127LL) / 128LL);
      {kfn}<<<blks, 128, 0, stream>>>({x_ptr}, {w_ptr}, {out_ptr}, n_b, {ci}, {co},
          {d_sp[0]}, {d_sp[1]}, {d_sp[2]}, {k_sp[0]}, {k_sp[1]}, {k_sp[2]},
          {o_sp[0]}, {o_sp[1]}, {o_sp[2]}, {s_sp[0]}, {s_sp[1]}, {s_sp[2]},
          {p_sp[0]}, {p_sp[1]}, {p_sp[2]}, {l_sp[0]}, {l_sp[1]}, {l_sp[2]});
    }}
  }}""",
                i,
                i,
                w_slots_c,
                r_slots_c,
                force_lane0=(i not in dyn_slot_id),
            )
        return True

    return False
