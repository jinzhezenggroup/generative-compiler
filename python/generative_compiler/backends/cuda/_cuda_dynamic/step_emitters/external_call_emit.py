"""Opaque ``external_call`` FFI step emitter for dynamic CUDA resident codegen."""

from __future__ import annotations

import typing

if typing.TYPE_CHECKING:
    from .state import StepEmitState


def try_emit_external_call_step(state: StepEmitState, i: int, step: typing.Any) -> bool:
    """Emit direct arena-pointer dispatch for an ``external_call`` step."""
    node = step.node
    if node.op != "external_call":
        return False

    ctx = state.ctx
    plan = ctx.plan
    dyn_slot_id = ctx.dyn_slot_id
    static_offsets = ctx.static_offsets
    prefix = ctx.prefix
    ext_sym_ids = ctx.ext_sym_ids
    _add_eval = ctx._add_eval
    _static_key = ctx._static_key

    sym_name = str(node.attrs["symbol"])
    ext_id = int(ext_sym_ids[sym_name])
    opaque_bytes = bytes.fromhex(node.attrs["opaque_hex"])
    n_in = len(step.inputs)

    in_ptr_exprs: list[str] = []
    in_nb_exprs: list[str] = []
    r_slots: list[typing.Any] = []
    for ch in step.inputs:
        if ch in dyn_slot_id:
            sl = dyn_slot_id[ch]
            in_ptr_exprs.append(
                f"(ctx->dynamic_arena ? static_cast<const void*>(ctx->dynamic_arena + ctx->dyn_offsets[{sl}]) : nullptr)"
            )
            in_nb_exprs.append(f"ctx->dyn_nbytes[{sl}]")
            r_slots.append(sl)
        else:
            off = static_offsets[ch]
            ch_spec = plan.steps[ch].node.spec
            in_ptr_exprs.append(
                f"(ctx->static_arena ? static_cast<const void*>(ctx->static_arena + {off}ULL) : nullptr)"
            )
            in_nb_exprs.append(f"{int(ch_spec.size * ch_spec.itemsize)}ULL")
            r_slots.append(_static_key(ch))

    if i in dyn_slot_id:
        out_sl = dyn_slot_id[i]
        out_ptr_expr = f"(ctx->dynamic_arena ? static_cast<void*>(ctx->dynamic_arena + ctx->dyn_offsets[{out_sl}]) : nullptr)"
        out_nb_expr = f"ctx->dyn_nbytes[{out_sl}]"
        w_slots: tuple[typing.Any, ...] = (out_sl,)
    else:
        out_off = static_offsets[i]
        out_ptr_expr = f"(ctx->static_arena ? static_cast<void*>(ctx->static_arena + {out_off}ULL) : nullptr)"
        out_nb_expr = f"{int(node.spec.size * node.spec.itemsize)}ULL"
        w_slots = (_static_key(i),)

    in_decls = (
        f"    const void* ext_in_ptrs[{n_in}] = {{{', '.join(in_ptr_exprs)}}};\n"
        f"    const size_t ext_in_nbytes[{n_in}] = {{{', '.join(in_nb_exprs)}}};\n"
        if n_in > 0
        else ""
    )
    opaque_decl = (
        f"    static const uint8_t ext_opaque[{len(opaque_bytes)}] = {{"
        + ", ".join(str(b) for b in opaque_bytes)
        + "};\n"
        if opaque_bytes
        else ""
    )

    stmt = (
        "  {\n"
        f"    void* ext_raw = ctx->ext_fn_ptrs[{ext_id}];\n"
        "    if (!ext_raw) return -41;\n"
        "    auto ext_fn = reinterpret_cast<gqc_ext_cuda_fn>(ext_raw);\n"
        f"{in_decls}"
        f"    void* ext_out_ptrs[1] = {{{out_ptr_expr}}};\n"
        f"    const size_t ext_out_nbytes[1] = {{{out_nb_expr}}};\n"
        f"{opaque_decl}"
        "    const int ext_rc = ext_fn(\n"
        f"        {n_in},\n"
        f"        {'ext_in_ptrs' if n_in > 0 else 'nullptr'},\n"
        f"        {'ext_in_nbytes' if n_in > 0 else 'nullptr'},\n"
        "        1,\n"
        "        ext_out_ptrs,\n"
        "        ext_out_nbytes,\n"
        f"        {prefix}kNumSyms,\n"
        f"        ({prefix}kNumSyms > 0 ? ctx->sym_extents : nullptr),\n"
        f"        {'ext_opaque' if opaque_bytes else 'nullptr'},\n"
        f"        {len(opaque_bytes)}ULL,\n"
        "        static_cast<void*>(stream));\n"
        "    if (ext_rc != 0) return ext_rc;\n"
        "  }"
    )

    _add_eval(
        stmt,
        i,
        i,
        w_slots,
        tuple(r_slots),
        force_lane0=True,
        coalescing_barrier=True,
    )
    return True


__all__ = ["try_emit_external_call_step"]
