"""Opaque ``external_call`` FFI step emitter for dynamic CUDA resident codegen."""

from __future__ import annotations

import typing

if typing.TYPE_CHECKING:
    from .state import StepEmitState


def try_emit_external_call_step(state: StepEmitState, i: int, step: typing.Any) -> bool:
    """Emit direct arena-pointer dispatch for ``external_call`` and no-op ``external_call_out``."""
    node = step.node
    if node.op == "external_call_out":
        # Written in place by the parent external_call step; emit no extra kernel.
        return True
    if node.op != "external_call":
        return False

    ctx = state.ctx
    plan = ctx.plan
    dyn_slot_id = ctx.dyn_slot_id
    static_offsets = ctx.static_offsets
    prefix = ctx.prefix
    ext_sym_ids = ctx.ext_sym_ids
    sib_map = (ctx.ext_out_steps_by_parent or {}).get(i, {})
    _add_eval = ctx._add_eval
    _static_key = ctx._static_key

    sym_name = str(node.attrs["symbol"])
    ext_id = int(ext_sym_ids[sym_name])
    opaque_bytes = bytes.fromhex(node.attrs["opaque_hex"])
    n_in = len(step.inputs)
    n_out = int(node.attrs.get("n_outputs", 1))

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

    out_ptr_exprs: list[str] = []
    out_nb_exprs: list[str] = []
    w_slots: list[typing.Any] = []
    for out_idx in range(n_out):
        target_step = i if out_idx == 0 else sib_map.get(out_idx)
        if target_step is None:
            out_ptr_exprs.append("nullptr")
            out_nb_exprs.append("0ULL")
            continue
        if target_step in dyn_slot_id:
            out_sl = dyn_slot_id[target_step]
            out_ptr_exprs.append(
                f"(ctx->dynamic_arena ? static_cast<void*>(ctx->dynamic_arena + ctx->dyn_offsets[{out_sl}]) : nullptr)"
            )
            out_nb_exprs.append(f"ctx->dyn_nbytes[{out_sl}]")
            w_slots.append(out_sl)
        else:
            out_off = static_offsets[target_step]
            t_spec = plan.steps[target_step].node.spec
            out_ptr_exprs.append(
                f"(ctx->static_arena ? static_cast<void*>(ctx->static_arena + {out_off}ULL) : nullptr)"
            )
            out_nb_exprs.append(f"{int(t_spec.size * t_spec.itemsize)}ULL")
            w_slots.append(_static_key(target_step))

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
        f"    void* ext_out_ptrs[{n_out}] = {{{', '.join(out_ptr_exprs)}}};\n"
        f"    const size_t ext_out_nbytes[{n_out}] = {{{', '.join(out_nb_exprs)}}};\n"
        f"{opaque_decl}"
        "    const int ext_rc = ext_fn(\n"
        f"        {n_in},\n"
        f"        {'ext_in_ptrs' if n_in > 0 else 'nullptr'},\n"
        f"        {'ext_in_nbytes' if n_in > 0 else 'nullptr'},\n"
        f"        {n_out},\n"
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
        tuple(w_slots),
        tuple(r_slots),
        force_lane0=True,
        coalescing_barrier=True,
    )
    return True


__all__ = ["try_emit_external_call_step"]
