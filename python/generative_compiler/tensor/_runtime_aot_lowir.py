"""Verified ``low_ir`` kernel builders for runtime-shape AOT CUDA codegen.

Replaces hand-written CUDA C++ kernel strings in
:mod:`generative_compiler.tensor.runtime_aot_cuda` with domain-agnostic,
type-verified :class:`~generative_compiler.low_ir.KernelFunc` ASTs built via
:class:`~generative_compiler.low_ir.KernelBuilder` and lowered through
:func:`~generative_compiler.low_ir.emit_cuda_kernel`.
"""

from __future__ import annotations

import ast
from fractions import Fraction
from typing import TYPE_CHECKING

from ..low_ir import (
    BufRef,
    KernelBuilder,
    KernelFunc,
    ScalarType,
    Val,
    const,
    emit_cuda_kernel,
    verify_kernel,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def _scalar_dtype(scalar_type: str) -> ScalarType:
    if scalar_type == "double":
        return "f64"
    if scalar_type == "float":
        return "f32"
    raise ValueError(f"unsupported CUDA AOT scalar_type: {scalar_type!r}")


def _emit_verified_static_cuda(kernel: KernelFunc) -> str:
    """Verify a ``KernelFunc`` and emit it as a ``static __global__`` CUDA kernel."""
    verify_kernel(kernel)
    return emit_cuda_kernel(kernel, static_linkage=True).rstrip("\n")


def _parse_u64_dim_val(expr_str: str, allowed_vars: Mapping[str, Val]) -> Val:
    """Parse a simple symbolic unsigned integer dimension expression into a ``Val``."""
    tree = ast.parse(expr_str, mode="eval").body

    def _conv(node: ast.AST) -> Val:
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return const(int(node.value), "u64")
        if isinstance(node, ast.Name):
            val = allowed_vars.get(node.id)
            if val is None:
                raise ValueError(
                    f"unknown symbolic dimension identifier {node.id!r} in {expr_str!r}"
                )
            return val
        if isinstance(node, ast.BinOp):
            lhs, rhs = _conv(node.left), _conv(node.right)
            if isinstance(node.op, ast.Add):
                return lhs + rhs
            if isinstance(node.op, ast.Sub):
                return lhs - rhs
            if isinstance(node.op, ast.Mult):
                return lhs * rhs
            if isinstance(node.op, (ast.FloorDiv, ast.Div)):
                return lhs // rhs
            if isinstance(node.op, ast.Mod):
                return lhs % rhs
            raise ValueError(
                f"unsupported operator {type(node.op).__name__} in {expr_str!r}"
            )
        raise ValueError(
            f"unsupported dimension expression node {type(node).__name__} in {expr_str!r}"
        )

    return _conv(tree)


def _flat_index(
    coords: Sequence[Val], dims: Sequence[Val], *, dtype: ScalarType = "u64"
) -> Val:
    """Compute Horner row-major flat offset from per-axis coordinates and extents."""
    if not coords:
        return const(0, dtype)
    acc = coords[0]
    for dim, coord in zip(dims[1:], coords[1:], strict=True):
        acc = acc * dim + coord
    return acc


def _emit_block_reduce_256(
    b: KernelBuilder,
    src_val: Val,
    dt: ScalarType,
    warp_sums: BufRef,
    dst_name: str = "block_sum",
) -> Val:
    """Emit verified 256-thread block sum reduction using warp shuffle + shared memory."""
    wsum = b.warp_reduce("sum", src_val, "_br_wsum", width=32, dtype=dt)
    with b.if_(b.lane_id("u32").eq(0)):
        warp_sums[b.warp_id("u32")] = wsum
    b.barrier("block_sync")
    br_val = b.var(
        "_br_val",
        dt,
        (b.tid(0, "u32") < 8).select(warp_sums[b.lane_id("u32")], const(0.0, dt)),
    )
    return b.warp_reduce("sum", br_val, dst_name, width=8, dtype=dt)


def _to_fraction_or_float(
    coeff: Fraction | float | tuple[int, int],
) -> Fraction | float:
    return Fraction(coeff[0], coeff[1]) if isinstance(coeff, tuple) else coeff


def build_aot_helper_kernels(scalar_type: str) -> tuple[KernelFunc, ...]:
    """Build all 13 runtime-shape AOT CUDA helper kernels as verified ``KernelFunc`` ASTs."""
    dt = _scalar_dtype(scalar_type)
    zero = const(0.0, dt)
    one = const(1.0, dt)

    # 1. reduce_sum_all_kernel
    b = KernelBuilder("reduce_sum_all_kernel", workgroup_size=(256, 1, 1))
    a0 = b.buf("a0", dt, readonly=True, restrict=False)
    out = b.buf("out", dt, readonly=False, restrict=False)
    aot_n = b.param("aot_n", "u64")
    ws = b.shared("warp_sums", dt, 8)
    s_acc = b.var("sum", dt, zero)
    tid = b.let("tid", b.gid(0, "u64"))
    stride = b.let("stride", b.gdim(0, "u64") * b.bdim(0, "u64"))
    with b.for_("i", tid, aot_n, stride, dtype="u64") as i:
        b.assign(s_acc, s_acc + a0[i])
    bsum = _emit_block_reduce_256(b, s_acc, dt, ws)
    with b.if_(b.tid(0, "u32").eq(0)):
        out.atomic_add(const(0, "u64"), bsum)
    k_reduce_all = b.build(verify=False)

    # 2. fill_value_kernel
    b = KernelBuilder("fill_value_kernel", workgroup_size=(256, 1, 1))
    out = b.buf("out", dt, readonly=False, restrict=False)
    n = b.param("n", "u64")
    val = b.param("val", dt)
    i = b.let("i", b.gid(0, "u64"))
    with b.if_(i < n):
        out[i] = val
    k_fill_value = b.build(verify=False)

    # 3. identity_matrix_kernel
    b = KernelBuilder("identity_matrix_kernel", workgroup_size=(256, 1, 1))
    out = b.buf("out", dt, readonly=False, restrict=False)
    n = b.param("n", "u64")
    idx = b.let("idx", b.gid(0, "u64"))
    with b.if_(idx < n * n):
        out[idx] = (idx // n).eq(idx % n).select(one, zero)
    k_identity = b.build(verify=False)

    # 4. audit_finite_kernel
    b = KernelBuilder("audit_finite_kernel", workgroup_size=(256, 1, 1))
    data = b.buf("data", dt, readonly=True, restrict=False)
    n = b.param("n", "u64")
    flag = b.buf("flag", "i32", readonly=False, restrict=False)
    i = b.let("i", b.gid(0, "u64"))
    with b.if_((i < n).and_(data[i].isfinite().not_())):
        flag.atomic_op("exch", const(0, "i32"), const(1, "i32"))
    k_audit_finite = b.build(verify=False)

    # 5. fill_from_scalar_kernel
    b = KernelBuilder("fill_from_scalar_kernel", workgroup_size=(256, 1, 1))
    src = b.buf("src", dt, readonly=True, restrict=True)
    dst = b.buf("dst", dt, readonly=False, restrict=True)
    n = b.param("n", "u64")
    i = b.let("i", b.gid(0, "u64"))
    with b.if_(i < n):
        dst[i] = src[const(0, "u64")]
    k_fill_scalar = b.build(verify=False)

    # 6. broadcast_leading_kernel
    b = KernelBuilder("broadcast_leading_kernel", workgroup_size=(256, 1, 1))
    src = b.buf("src", dt, readonly=True, restrict=True)
    dst = b.buf("dst", dt, readonly=False, restrict=True)
    n = b.param("n", "u64")
    rep = b.param("repeat_inner", "u64")
    i = b.let("i", b.gid(0, "u64"))
    with b.if_(i < n):
        dst[i] = src[i // rep]
    k_bcast_lead = b.build(verify=False)

    # 7. broadcast_trailing_kernel
    b = KernelBuilder("broadcast_trailing_kernel", workgroup_size=(256, 1, 1))
    src = b.buf("src", dt, readonly=True, restrict=True)
    dst = b.buf("dst", dt, readonly=False, restrict=True)
    n = b.param("n", "u64")
    inner = b.param("inner", "u64")
    i = b.let("i", b.gid(0, "u64"))
    with b.if_(i < n):
        dst[i] = src[i % inner]
    k_bcast_trail = b.build(verify=False)

    # 8. transpose_32x32_batched_kernel
    b = KernelBuilder(
        "transpose_32x32_batched_kernel",
        workgroup_size=(32, 8, 1),
        doc="Coalesced 32x32 padded shared-memory batched transpose: (batch, rows, cols) -> (batch, cols, rows).",
    )
    src = b.buf("src", dt, readonly=True, restrict=True)
    dst = b.buf("dst", dt, readonly=False, restrict=True)
    batch = b.param("batch", "u64")
    rows = b.param("rows", "u64")
    cols = b.param("cols", "u64")
    tile = b.shared("tile", dt, 32 * 33)
    tiles_r = b.let("tiles_r", (rows + 31) >> 5)
    tiles_c = b.let("tiles_c", (cols + 31) >> 5)
    tiles_rc = b.let("tiles_rc", tiles_r * tiles_c)
    total_tiles = b.let("total_tiles", batch * tiles_rc)
    rc = b.let("rc", rows * cols)
    tx = b.let("tx", b.tid(0, "u32"))
    ty = b.let("ty", b.tid(1, "u32"))
    with b.for_("t", b.bid(0, "u64"), total_tiles, b.gdim(0, "u64"), dtype="u64") as t:
        b_idx = b.var("b", "u64", 0)
        tr = b.var("tr", "u64", 0)
        tc = b.var("tc", "u64", 0)
        with b.if_(total_tiles <= 0xFFFF0000) as br:
            t32 = b.let("t32", t.cast("u32"))
            trc32 = b.let("trc32", tiles_rc.cast("u32"))
            tc32 = b.let("tc32", tiles_c.cast("u32"))
            b32 = b.let("b32", t32 // trc32)
            rem32 = b.let("rem32", t32 - b32 * trc32)
            r32 = b.let("r32", rem32 // tc32)
            b.assign(b_idx, b32.cast("u64"))
            b.assign(tr, r32.cast("u64"))
            b.assign(tc, (rem32 - r32 * tc32).cast("u64"))
        with br.else_():
            b.assign(b_idx, t // tiles_rc)
            rem = b.let("rem", t - b_idx * tiles_rc)
            b.assign(tr, rem // tiles_c)
            b.assign(tc, rem - tr * tiles_c)
        base = b.let("base", b_idx * rc)
        in_col = b.let("in_col", (tc << 5) + tx.cast("u64"))
        in_row0 = b.let("in_row0", (tr << 5) + ty.cast("u64"))
        with (
            b.if_(in_col < cols),
            b.for_("k", 0, 32, 8, dtype="u32", unroll=True) as k,
        ):
            r = b.let("r", in_row0 + k.cast("u64"))
            with b.if_(r < rows):
                tile[(ty + k) * 33 + tx] = src[base + r * cols + in_col]
        b.barrier("block_sync")
        out_col = b.let("out_col", (tr << 5) + tx.cast("u64"))
        out_row0 = b.let("out_row0", (tc << 5) + ty.cast("u64"))
        with (
            b.if_(out_col < rows),
            b.for_("k", 0, 32, 8, dtype="u32", unroll=True) as k,
        ):
            c = b.let("c", out_row0 + k.cast("u64"))
            with b.if_(c < cols):
                dst[base + c * rows + out_col] = tile[tx * 33 + (ty + k)]
        b.barrier("block_sync")
    k_transpose = b.build(verify=False)

    # 9. reduce_trailing_sum_kernel
    b = KernelBuilder(
        "reduce_trailing_sum_kernel",
        workgroup_size=(256, 1, 1),
        doc="Warp-per-row coalesced reduction over trailing contiguous axes: (outer, inner) -> (outer).",
    )
    src = b.buf("src", dt, readonly=True, restrict=True)
    dst = b.buf("dst", dt, readonly=False, restrict=True)
    outer = b.param("outer", "u64")
    inner = b.param("inner", "u64")
    lane = b.let("lane", b.lane_id("u32"))
    warp_id = b.let("warp_id", b.gid(0, "u64") >> 5)
    total_warps = b.let("total_warps", (b.gdim(0, "u64") * b.bdim(0, "u64")) >> 5)
    with b.for_("row", warp_id, outer, total_warps, dtype="u64") as row:
        row_off = b.let("row_off", row * inner)
        s_acc = b.var("sum", dt, zero)
        with b.for_("c", lane.cast("u64"), inner, 32, dtype="u64") as c:
            b.assign(s_acc, s_acc + src[row_off + c])
        wsum = b.warp_reduce("sum", s_acc, "wsum", width=32, dtype=dt)
        with b.if_(lane.eq(0)):
            dst[row] = wsum
    k_red_trail = b.build(verify=False)

    # 10. reduce_trailing_block_sum_kernel
    b = KernelBuilder(
        "reduce_trailing_block_sum_kernel",
        workgroup_size=(256, 1, 1),
        doc="Block-per-row coalesced reduction over large trailing axes: (outer, inner) -> (outer).",
    )
    src = b.buf("src", dt, readonly=True, restrict=True)
    dst = b.buf("dst", dt, readonly=False, restrict=True)
    outer = b.param("outer", "u64")
    inner = b.param("inner", "u64")
    ws = b.shared("warp_sums", dt, 8)
    with b.for_("row", b.bid(0, "u64"), outer, b.gdim(0, "u64"), dtype="u64") as row:
        row_off = b.let("row_off", row * inner)
        s_acc = b.var("sum", dt, zero)
        with b.for_("c", b.tid(0, "u32").cast("u64"), inner, 256, dtype="u64") as c:
            b.assign(s_acc, s_acc + src[row_off + c])
        bsum = _emit_block_reduce_256(b, s_acc, dt, ws)
        with b.if_(b.tid(0, "u32").eq(0)):
            dst[row] = bsum
        b.barrier("block_sync")
    k_red_trail_blk = b.build(verify=False)

    # 11. reduce_leading_sum_kernel
    b = KernelBuilder(
        "reduce_leading_sum_kernel",
        workgroup_size=(256, 1, 1),
        doc="Coalesced reduction over leading contiguous axes: (outer, inner) -> (inner).",
    )
    src = b.buf("src", dt, readonly=True, restrict=True)
    dst = b.buf("dst", dt, readonly=False, restrict=True)
    outer = b.param("outer", "u64")
    inner = b.param("inner", "u64")
    tid = b.let("tid", b.gid(0, "u64"))
    stride = b.let("stride", b.gdim(0, "u64") * b.bdim(0, "u64"))
    with b.for_("col", tid, inner, stride, dtype="u64") as col:
        s_acc = b.var("sum", dt, zero)
        with b.for_("r", 0, outer, 1, dtype="u64") as r:
            b.assign(s_acc, s_acc + src[r * inner + col])
        dst[col] = s_acc
    k_red_lead = b.build(verify=False)

    # 12. reduce_leading_split_sum_kernel
    b = KernelBuilder(
        "reduce_leading_split_sum_kernel",
        workgroup_size=(256, 1, 1),
        doc="2D split-K coalesced reduction over large leading axes when inner is narrow.",
    )
    src = b.buf("src", dt, readonly=True, restrict=True)
    dst = b.buf("dst", dt, readonly=False, restrict=True)
    outer = b.param("outer", "u64")
    inner = b.param("inner", "u64")
    col = b.let("col", b.gid(0, "u64"))
    with b.if_(col >= inner):
        b.return_()
    gy = b.let("gy", b.gdim(1, "u64"))
    chunk = b.let("chunk", (outer + gy - 1) // gy)
    r_begin = b.let("r_begin", b.bid(1, "u64") * chunk)
    r_end = b.let(
        "r_end",
        (r_begin < outer)
        .and_((outer - r_begin) > chunk)
        .select(r_begin + chunk, outer),
    )
    s_acc = b.var("sum", dt, zero)
    with b.for_("r", r_begin, r_end, 1, dtype="u64") as r:
        b.assign(s_acc, s_acc + src[r * inner + col])
    with b.if_(r_begin < r_end):
        dst.atomic_add(col, s_acc)
    k_red_lead_split = b.build(verify=False)

    # 13. scale_inplace_kernel
    b = KernelBuilder("scale_inplace_kernel", workgroup_size=(256, 1, 1))
    out = b.buf("out", dt, readonly=False, restrict=False)
    n = b.param("n", "u64")
    factor = b.param("factor", dt)
    flat = b.let("flat", b.gid(0, "u64"))
    with b.if_(flat < n):
        out[flat] = out[flat] * factor
    k_scale_inplace = b.build(verify=False)

    return (
        k_reduce_all,
        k_fill_value,
        k_identity,
        k_audit_finite,
        k_fill_scalar,
        k_bcast_lead,
        k_bcast_trail,
        k_transpose,
        k_red_trail,
        k_red_trail_blk,
        k_red_lead,
        k_red_lead_split,
        k_scale_inplace,
    )


def emit_aot_helper_cuda_kernels(scalar_type: str) -> dict[str, str]:
    """Emit all verified AOT CUDA helper kernels keyed by kernel name."""
    return {
        k.name: _emit_verified_static_cuda(k)
        for k in build_aot_helper_kernels(scalar_type)
    }


def emit_ordered_outer_sum_cuda_kernel(
    kernel_name: str,
    output_tail_labels: Sequence[int],
    label_dims: Mapping[int, str],
    dim_names: Sequence[str],
    scalar_type: str,
) -> str:
    """Build and emit a bit-exact ordered outer-product sum kernel via ``low_ir``."""
    dt = _scalar_dtype(scalar_type)
    zero = const(0.0, dt)
    b = KernelBuilder(kernel_name, workgroup_size=(256, 1, 1))
    a_buf = b.buf("_aot_a", dt, readonly=True, restrict=False)
    b_buf = b.buf("_aot_b", dt, readonly=True, restrict=False)
    out_buf = b.buf("_aot_out", dt, readonly=False, restrict=False)
    aot_n = b.param("_aot_n", "u64")
    dim_vars = {d: b.param(d, "u64") for d in dim_names}
    d_val = {lbl: _parse_u64_dim_val(s, dim_vars) for lbl, s in label_dims.items()}

    flat = b.let("_aot_flat", b.gid(0, "u64"))
    with b.if_(flat >= aot_n):
        b.return_()
    rem = b.var("_aot_rem", flat)
    l_vars: dict[int, Val] = {}
    for lbl in reversed(output_tail_labels):
        l_vars[lbl] = b.let(f"_aot_l{lbl}", rem % d_val[lbl])
        b.assign(rem, rem // d_val[lbl])

    s_acc = b.var("_aot_sum", dt, zero)
    with b.for_("_aot_q", 0, d_val[0], 1, dtype="u64") as q:
        idx_a = (q * d_val[1] + l_vars[1]) * d_val[2] + l_vars[2]
        idx_b = (q * d_val[3] + l_vars[3]) * d_val[4] + l_vars[4]
        x = b.let("_aot_x", a_buf[idx_a])
        y = b.let("_aot_y", b_buf[idx_b])
        prod = b.let("_aot_prod", x.mul(y, rounding="rn"))
        term = b.let("_aot_term", zero.add(prod, rounding="rn"))
        b.assign(s_acc, s_acc.add(term, rounding="rn"))
    out_buf[flat] = s_acc
    return _emit_verified_static_cuda(b.build(verify=False))


def emit_elementwise_add_cuda_kernel(
    kernel_name: str,
    coeffs: Sequence[Fraction | float | tuple[int, int]],
    input_is_int64: Sequence[bool],
    scalar_type: str,
    *,
    accumulate_out: bool = False,
) -> str:
    """Build and emit a weighted linear-combination CUDA kernel via ``low_ir``."""
    dt = _scalar_dtype(scalar_type)
    b = KernelBuilder(kernel_name, workgroup_size=(256, 1, 1))
    in_bufs = [
        b.buf(f"a{i}", "i64" if is_i64 else dt, readonly=True, restrict=False)
        for i, is_i64 in enumerate(input_is_int64)
    ]
    out = b.buf("out", dt, readonly=False, restrict=False)
    n = b.param("n", "u64")
    flat = b.let("flat", b.gid(0, "u64"))
    with b.if_(flat < n):
        terms: list[Val] = [out[flat]] if accumulate_out else []
        for buf, coeff, is_i64 in zip(in_bufs, coeffs, input_is_int64, strict=True):
            v = buf[flat].cast(dt) if is_i64 else buf[flat]
            terms.append(const(_to_fraction_or_float(coeff), dt) * v)
        acc = terms[0] if terms else const(0.0, dt)
        for term in terms[1:]:
            acc = acc + term
        out[flat] = acc
    return _emit_verified_static_cuda(b.build(verify=False))


def emit_elementwise_binary_cuda_kernel(
    kernel_name: str,
    op: str,
    scalar_type: str,
) -> str:
    """Build and emit an elementwise ``multiply`` or checked ``divide`` CUDA kernel."""
    dt = _scalar_dtype(scalar_type)
    b = KernelBuilder(kernel_name, workgroup_size=(256, 1, 1))
    a0 = b.buf("a0", dt, readonly=True, restrict=False)
    a1 = b.buf("a1", dt, readonly=True, restrict=False)
    out = b.buf("out", dt, readonly=False, restrict=False)
    n = b.param("n", "u64")
    flat = b.let("flat", b.gid(0, "u64"))
    with b.if_(flat < n):
        if op == "multiply":
            out[flat] = a0[flat] * a1[flat]
        elif op == "divide":
            d = b.let("d", a1[flat])
            out[flat] = d.eq(0.0).select(const(float("nan"), dt), a0[flat] / d)
        else:
            raise ValueError(f"unsupported binary AOT op: {op!r}")
    return _emit_verified_static_cuda(b.build(verify=False))


def emit_elementwise_unary_math_cuda_kernel(
    kernel_name: str,
    op: str,
    scalar_type: str,
) -> str:
    """Build and emit a domain-guarded ``sqrt`` / ``exp`` / ``log`` CUDA kernel."""
    dt = _scalar_dtype(scalar_type)
    b = KernelBuilder(kernel_name, workgroup_size=(256, 1, 1))
    a0 = b.buf("a0", dt, readonly=True, restrict=False)
    out = b.buf("out", dt, readonly=False, restrict=False)
    n = b.param("n", "u64")
    flat = b.let("flat", b.gid(0, "u64"))
    with b.if_(flat < n):
        x = b.let("x", a0[flat])
        if op == "sqrt":
            cond = x >= 0.0
        elif op == "log":
            cond = x > 0.0
        elif op == "exp":
            cond = x.isfinite()
        else:
            raise ValueError(f"unsupported unary AOT math op: {op!r}")
        out[flat] = cond.select(x.math(op), const(float("nan"), dt))
    return _emit_verified_static_cuda(b.build(verify=False))


def emit_transpose_tiled_cuda_kernel(
    kernel_name: str,
    perm: Sequence[int],
    scalar_type: str,
) -> str:
    """Build a 32x32 padded shared-memory tiled higher-rank transpose CUDA kernel."""
    dt = _scalar_dtype(scalar_type)
    g_count = len(perm)
    o_last = g_count - 1
    src_o = perm[o_last]
    i_last = perm.index(g_count - 1)
    other_groups = [g for g in range(g_count) if g not in (i_last, o_last)]

    b = KernelBuilder(kernel_name, workgroup_size=(32, 8, 1))
    a0 = b.buf("a0", dt, readonly=True, restrict=True)
    out = b.buf("out", dt, readonly=False, restrict=True)
    g_vals = [b.param(f"tg{g}", "u64") for g in range(g_count)]
    tile = b.shared("tile", dt, 32 * 33)

    src_group_vals = [g_vals[perm.index(s)] for s in range(g_count)]
    ts: dict[int, Val] = {}
    for s in range(g_count - 2, -1, -1):
        ts[s] = b.let(
            f"ts{s}",
            src_group_vals[g_count - 1]
            if s == g_count - 2
            else ts[s + 1] * src_group_vals[s + 1],
        )
    to: dict[int, Val] = {}
    for g in range(g_count - 2, -1, -1):
        to[g] = b.let(
            f"to{g}",
            g_vals[g_count - 1] if g == g_count - 2 else to[g + 1] * g_vals[g + 1],
        )

    m_val, n_val = g_vals[i_last], g_vals[o_last]
    tx = b.let("tx", b.tid(0, "u32"))
    ty = b.let("ty", b.tid(1, "u32"))
    tiles_r = b.let("tiles_r", (m_val + 31) >> 5)
    tiles_c = b.let("tiles_c", (n_val + 31) >> 5)
    tiles_rc = b.let("tiles_rc", tiles_r * tiles_c)
    other_prod = g_vals[other_groups[0]]
    for g in other_groups[1:]:
        other_prod = other_prod * g_vals[g]
    total_tiles = b.let("total_tiles", other_prod * tiles_rc)

    with b.for_("t", b.bid(0, "u64"), total_tiles, b.gdim(0, "u64"), dtype="u64") as t:
        batch_idx = b.var("batch_idx", "u64", 0)
        tr = b.var("tr", "u64", 0)
        tc = b.var("tc", "u64", 0)
        with b.if_(total_tiles <= 0xFFFF0000) as br:
            t32 = b.let("t32", t.cast("u32"))
            trc32 = b.let("trc32", tiles_rc.cast("u32"))
            tc32 = b.let("tc32", tiles_c.cast("u32"))
            b32 = b.let("b32", t32 // trc32)
            rem32 = b.let("rem32", t32 - b32 * trc32)
            r32 = b.let("r32", rem32 // tc32)
            b.assign(batch_idx, b32.cast("u64"))
            b.assign(tr, r32.cast("u64"))
            b.assign(tc, (rem32 - r32 * tc32).cast("u64"))
        with br.else_():
            b.assign(batch_idx, t // tiles_rc)
            rem_t = b.let("rem_t", t - batch_idx * tiles_rc)
            b.assign(tr, rem_t // tiles_c)
            b.assign(tc, rem_t - tr * tiles_c)

        brem = b.var("brem", batch_idx)
        other_coords: list[Val] = [const(0, "u64")] * len(other_groups)
        for k in range(len(other_groups) - 1, -1, -1):
            g_dim = g_vals[other_groups[k]]
            if k == 0:
                other_coords[k] = b.let(f"tb{k}", brem)
            else:
                other_coords[k] = b.let(f"tb{k}", brem % g_dim)
                b.assign(brem, brem // g_dim)

        src_base_e = other_coords[0] * ts[perm[other_groups[0]]]
        out_base_e = other_coords[0] * to[other_groups[0]]
        for k in range(1, len(other_groups)):
            src_base_e = src_base_e + other_coords[k] * ts[perm[other_groups[k]]]
            out_base_e = out_base_e + other_coords[k] * to[other_groups[k]]
        src_base = b.let("src_base", src_base_e)
        out_base = b.let("out_base", out_base_e)

        r_in = b.let("r_in", (tr << 5) + tx.cast("u64"))
        c_in0 = b.let("c_in0", (tc << 5) + ty.cast("u64"))
        with (
            b.if_(r_in < m_val),
            b.for_("k", 0, 32, 8, dtype="u32", unroll=True) as k,
        ):
            c_in = b.let("c_in", c_in0 + k.cast("u64"))
            with b.if_(c_in < n_val):
                tile[(ty + k) * 33 + tx] = a0[src_base + c_in * ts[src_o] + r_in]
        b.barrier("block_sync")
        c_out = b.let("c_out", (tc << 5) + tx.cast("u64"))
        r_out0 = b.let("r_out0", (tr << 5) + ty.cast("u64"))
        with (
            b.if_(c_out < n_val),
            b.for_("k", 0, 32, 8, dtype="u32", unroll=True) as k,
        ):
            r_out = b.let("r_out", r_out0 + k.cast("u64"))
            with b.if_(r_out < m_val):
                out[out_base + r_out * to[i_last] + c_out] = tile[tx * 33 + (ty + k)]
        b.barrier("block_sync")
    return _emit_verified_static_cuda(b.build(verify=False))


def emit_transpose_coalesced_cuda_kernel(
    kernel_name: str,
    perm: Sequence[int],
    scalar_type: str,
) -> str:
    """Build a coalesced collapsed-axis 1D transpose kernel with uint32 division fast path."""
    dt = _scalar_dtype(scalar_type)
    g_count = len(perm)
    b = KernelBuilder(kernel_name, workgroup_size=(256, 1, 1))
    a0 = b.buf("a0", dt, readonly=True, restrict=True)
    out = b.buf("out", dt, readonly=False, restrict=True)
    n = b.param("n", "u64")
    g_vals = [b.param(f"tg{g}", "u64") for g in range(g_count)]
    src_group_vals = [g_vals[perm.index(s)] for s in range(g_count)]

    flat = b.let("flat", b.gid(0, "u64"))
    with b.if_(flat >= n):
        b.return_()
    with b.if_(n <= 0xFFFF0000):
        rem32 = b.var("rem32", flat.cast("u32"))
        out_c32: list[Val] = [const(0, "u32")] * g_count
        for axis in reversed(range(g_count)):
            if axis == 0:
                out_c32[0] = b.let("u0", rem32)
            else:
                d_ax = b.let(f"d{axis}", g_vals[axis].cast("u32"))
                q_ax = b.let(f"q{axis}", rem32 // d_ax)
                out_c32[axis] = b.let(f"u{axis}", rem32 - q_ax * d_ax)
                b.assign(rem32, q_ax)
        src_c32: list[Val] = [const(0, "u32")] * g_count
        src_d32: list[Val] = [const(0, "u32")] * g_count
        for out_axis, src_axis in enumerate(perm):
            src_c32[src_axis] = out_c32[out_axis]
            src_d32[src_axis] = g_vals[out_axis].cast("u32")
        out[flat] = a0[_flat_index(src_c32, src_d32, dtype="u32")]
        b.return_()

    rem = b.var("rem", flat)
    out_c: list[Val] = [const(0, "u64")] * g_count
    for axis in reversed(range(g_count)):
        if axis == 0:
            out_c[0] = b.let("c0", rem)
        else:
            out_c[axis] = b.let(f"c{axis}", rem % g_vals[axis])
            b.assign(rem, rem // g_vals[axis])
    src_c: list[Val] = [const(0, "u64")] * g_count
    for out_axis, src_axis in enumerate(perm):
        src_c[src_axis] = out_c[out_axis]
    out[flat] = a0[_flat_index(src_c, src_group_vals)]
    return _emit_verified_static_cuda(b.build(verify=False))


def emit_broadcast_general_cuda_kernel(
    kernel_name: str,
    axes: Sequence[int],
    out_dims: Sequence[str],
    src_dims: Sequence[str],
    dim_names: Sequence[str],
    scalar_type: str,
) -> str:
    """Build a general strided broadcast CUDA kernel via ``low_ir``."""
    dt = _scalar_dtype(scalar_type)
    rank = len(out_dims)
    b = KernelBuilder(kernel_name, workgroup_size=(256, 1, 1))
    a0 = b.buf("_aot_a0", dt, readonly=True, restrict=True)
    out = b.buf("_aot_out", dt, readonly=False, restrict=True)
    n = b.param("_aot_n", "u64")
    dim_vars = {d: b.param(d, "u64") for d in dim_names}
    out_d = [_parse_u64_dim_val(s, dim_vars) for s in out_dims]
    src_d = [_parse_u64_dim_val(s, dim_vars) for s in src_dims]

    flat = b.let("_aot_flat", b.gid(0, "u64"))
    with b.if_(flat >= n):
        b.return_()
    rem = b.var("_aot_rem", flat)
    used_axes = set(axes)
    min_used = min(used_axes)
    coords: dict[int, Val] = {}
    for axis in range(rank - 1, min_used - 1, -1):
        if axis in used_axes:
            coords[axis] = b.let(
                f"_aot_c{axis}", rem if axis == 0 else rem % out_d[axis]
            )
        if axis > min_used:
            b.assign(rem, rem // out_d[axis])
    out[flat] = a0[_flat_index([coords[a] for a in axes], src_d)]
    return _emit_verified_static_cuda(b.build(verify=False))


def emit_reduce_general_cuda_kernel(
    kernel_name: str,
    src_dims: Sequence[str],
    kept_axes: Sequence[int],
    reduced_axes: Sequence[int],
    dim_names: Sequence[str],
    scalar_type: str,
) -> str:
    """Build a general multi-axis sum reduction CUDA kernel via ``low_ir``."""
    dt = _scalar_dtype(scalar_type)
    b = KernelBuilder(kernel_name, workgroup_size=(256, 1, 1))
    a0 = b.buf("_aot_a0", dt, readonly=True, restrict=True)
    out = b.buf("_aot_out", dt, readonly=False, restrict=True)
    n = b.param("_aot_n", "u64")
    dim_vars = {d: b.param(d, "u64") for d in dim_names}
    src_d = [_parse_u64_dim_val(s, dim_vars) for s in src_dims]

    flat = b.let("_aot_flat", b.gid(0, "u64"))
    with b.if_(flat >= n):
        b.return_()
    src_coords: dict[int, Val] = {}
    if kept_axes:
        rem = b.var("_aot_rem", flat)
        for idx_k, ax in enumerate(reversed(kept_axes)):
            if idx_k == len(kept_axes) - 1:
                src_coords[ax] = b.let(f"_aot_c{ax}", rem)
            else:
                src_coords[ax] = b.let(f"_aot_c{ax}", rem % src_d[ax])
                b.assign(rem, rem // src_d[ax])
    s_acc = b.var("_aot_sum", dt, const(0.0, dt))

    def _nest(pos: int) -> None:
        if pos == len(reduced_axes):
            idx = _flat_index([src_coords[a] for a in range(len(src_dims))], src_d)
            b.assign(s_acc, s_acc + a0[idx])
            return
        ax = reduced_axes[pos]
        with b.for_(f"_aot_c{ax}", 0, src_d[ax], 1, dtype="u64") as c_var:
            src_coords[ax] = c_var
            _nest(pos + 1)

    _nest(0)
    out[flat] = s_acc
    return _emit_verified_static_cuda(b.build(verify=False))


def emit_strided_copy_cuda_kernel(
    kernel_name: str,
    iter_dims: Sequence[str],
    other_dims: Sequence[str],
    dim_names: Sequence[str],
    scalar_type: str,
    *,
    scatter: bool,
    offsets: Sequence[str] | None = None,
    dynamic_axis: int | None = None,
) -> str:
    """Build a verified ``slice`` / ``indexed_gather`` / ``scatter_add`` / ``concat`` CUDA kernel."""
    dt = _scalar_dtype(scalar_type)
    rank = len(iter_dims)
    b = KernelBuilder(kernel_name, workgroup_size=(256, 1, 1))
    a0 = b.buf("_aot_a0", dt, readonly=True, restrict=False)
    out = b.buf("_aot_out", dt, readonly=False, restrict=False)
    n = b.param("_aot_n", "u64")
    axis_offset = (
        b.param("_aot_axis_offset", "u64") if dynamic_axis is not None else None
    )
    dim_vars = {d: b.param(d, "u64") for d in dim_names}
    iter_d = [_parse_u64_dim_val(s, dim_vars) for s in iter_dims]
    other_d = [_parse_u64_dim_val(s, dim_vars) for s in other_dims]
    off_vals = (
        [None if s == "0" else _parse_u64_dim_val(s, dim_vars) for s in offsets]
        if offsets is not None
        else [None] * rank
    )

    flat = b.let("_aot_flat", b.gid(0, "u64"))
    with b.if_(flat >= n):
        b.return_()
    rem = b.var("_aot_rem", flat)
    coords: list[Val] = [const(0, "u64")] * rank
    for axis in reversed(range(rank)):
        c = b.let(f"_aot_c{axis}", rem % iter_d[axis])
        b.assign(rem, rem // iter_d[axis])
        if (
            dynamic_axis is not None
            and axis == dynamic_axis
            and axis_offset is not None
        ):
            coords[axis] = axis_offset + c
        elif off_vals[axis] is not None:
            coords[axis] = off_vals[axis] + c  # type: ignore[operator]
        else:
            coords[axis] = c
    other_idx = _flat_index(coords, other_d)
    if scatter:
        out[other_idx] = a0[flat]
    else:
        out[flat] = a0[other_idx]
    return _emit_verified_static_cuda(b.build(verify=False))


def emit_einsum_scalar_cuda_kernel(
    kernel_name: str,
    input_is_int64: Sequence[bool],
    labels: Sequence[Sequence[int]],
    src_dims_per_input: Sequence[Sequence[str]],
    reduced_labels: Sequence[int],
    label_dims: Mapping[int, str],
    dim_names: Sequence[str],
    coefficient: Fraction | float | tuple[int, int],
    scalar_type: str,
    *,
    all_flat_match: bool,
) -> str:
    """Build a multi-block grid-stride parallel scalar einsum CUDA kernel via ``low_ir``."""
    dt = _scalar_dtype(scalar_type)
    b = KernelBuilder(kernel_name, workgroup_size=(256, 1, 1))
    in_bufs = [
        b.buf(f"_aot_a{i}", "i64" if is_i64 else dt, readonly=True, restrict=False)
        for i, is_i64 in enumerate(input_is_int64)
    ]
    out = b.buf("_aot_out", dt, readonly=False, restrict=False)
    aot_total = b.param("_aot_total", "u64")
    dim_vars = {} if all_flat_match else {d: b.param(d, "u64") for d in dim_names}
    ws = b.shared("_aot_warp_sums", dt, 8)
    s_acc = b.var("_aot_sum", dt, const(0.0, dt))
    tid = b.let("_aot_tid", b.gid(0, "u64"))
    stride = b.let("_aot_stride", b.gdim(0, "u64") * b.bdim(0, "u64"))

    with b.for_("_aot_idx", tid, aot_total, stride, dtype="u64") as idx:
        if all_flat_match:
            factors = [
                buf[idx].cast(dt) if is_i64 else buf[idx]
                for buf, is_i64 in zip(in_bufs, input_is_int64, strict=True)
            ]
        else:
            l_vars: dict[int, Val] = {}
            if len(reduced_labels) == 1:
                l_vars[reduced_labels[0]] = b.let(f"_aot_l{reduced_labels[0]}", idx)
            else:
                rem = b.var("_aot_rem", idx)
                for pos in range(len(reduced_labels) - 1, -1, -1):
                    lbl = reduced_labels[pos]
                    if pos == 0:
                        l_vars[lbl] = b.let(f"_aot_l{lbl}", rem)
                    else:
                        d_v = _parse_u64_dim_val(label_dims[lbl], dim_vars)
                        l_vars[lbl] = b.let(f"_aot_l{lbl}", rem % d_v)
                        b.assign(rem, rem // d_v)
            factors = []
            for buf, is_i64, s_lbls, s_dims in zip(
                in_bufs, input_is_int64, labels, src_dims_per_input, strict=True
            ):
                f_idx = _flat_index(
                    [l_vars[lbl] for lbl in s_lbls],
                    [_parse_u64_dim_val(d, dim_vars) for d in s_dims],
                )
                factors.append(buf[f_idx].cast(dt) if is_i64 else buf[f_idx])
        prod = factors[0]
        for f in factors[1:]:
            prod = prod * f
        b.assign(s_acc, s_acc + prod)

    bsum = _emit_block_reduce_256(b, s_acc, dt, ws, dst_name="_aot_block_sum")
    with b.if_(b.tid(0, "u32").eq(0)):
        out.atomic_add(
            const(0, "u64"), const(_to_fraction_or_float(coefficient), dt) * bsum
        )
    return _emit_verified_static_cuda(b.build(verify=False))


def emit_einsum_general_cuda_kernel(
    kernel_name: str,
    input_is_int64: Sequence[bool],
    labels: Sequence[Sequence[int]],
    src_dims_per_input: Sequence[Sequence[str]],
    output_labels: Sequence[int],
    reduced_labels: Sequence[int],
    label_dims: Mapping[int, str],
    dim_names: Sequence[str],
    coefficient: Fraction | float | tuple[int, int],
    scalar_type: str,
) -> str:
    """Build a general tensor einsum CUDA kernel via ``low_ir``."""
    dt = _scalar_dtype(scalar_type)
    b = KernelBuilder(kernel_name, workgroup_size=(256, 1, 1))
    in_bufs = [
        b.buf(f"_aot_a{i}", "i64" if is_i64 else dt, readonly=True, restrict=False)
        for i, is_i64 in enumerate(input_is_int64)
    ]
    out = b.buf("_aot_out", dt, readonly=False, restrict=False)
    n = b.param("_aot_n", "u64")
    dim_vars = {d: b.param(d, "u64") for d in dim_names}
    l_dims = {lbl: _parse_u64_dim_val(s, dim_vars) for lbl, s in label_dims.items()}
    src_d_vals = [
        [_parse_u64_dim_val(d, dim_vars) for d in s_dims]
        for s_dims in src_dims_per_input
    ]

    flat = b.let("_aot_flat", b.gid(0, "u64"))
    with b.if_(flat >= n):
        b.return_()
    l_vars: dict[int, Val] = {}
    if output_labels:
        rem = b.var("_aot_rem", flat)
        for lbl in reversed(output_labels):
            l_vars[lbl] = b.let(f"_aot_l{lbl}", rem % l_dims[lbl])
            b.assign(rem, rem // l_dims[lbl])
    s_acc = b.var("_aot_sum", dt, const(0.0, dt))

    def _nest(pos: int) -> None:
        if pos == len(reduced_labels):
            factors = [
                (
                    buf[_flat_index([l_vars[lbl] for lbl in s_lbls], s_d)].cast(dt)
                    if is_i64
                    else buf[_flat_index([l_vars[lbl] for lbl in s_lbls], s_d)]
                )
                for buf, is_i64, s_lbls, s_d in zip(
                    in_bufs, input_is_int64, labels, src_d_vals, strict=True
                )
            ]
            prod = factors[0]
            for f in factors[1:]:
                prod = prod * f
            b.assign(s_acc, s_acc + prod)
            return
        lbl = reduced_labels[pos]
        with b.for_(f"_aot_l{lbl}", 0, l_dims[lbl], 1, dtype="u64") as lv:
            l_vars[lbl] = lv
            _nest(pos + 1)

    _nest(0)
    out[flat] = const(_to_fraction_or_float(coefficient), dt) * s_acc
    return _emit_verified_static_cuda(b.build(verify=False))


def emit_runtime_segment_sum_warp_cuda_kernel(
    kernel_name: str,
    scalar_type: str,
) -> str:
    """Build warp-per-segment ``runtime_segment_sum`` kernel (inner == 1) via ``low_ir``."""
    dt = _scalar_dtype(scalar_type)
    b = KernelBuilder(kernel_name, workgroup_size=(256, 1, 1))
    a0 = b.buf("a0", dt, readonly=True, restrict=False)
    a1 = b.buf("a1", "i64", readonly=True, restrict=False)
    out = b.buf("out", dt, readonly=False, restrict=False)
    aot_og = b.param("aot_og", "u64")
    aot_src_dim = b.param("aot_src_dim", "u64")
    aot_num_seg = b.param("aot_num_seg", "u64")

    warp_id = b.let("warp_id", b.gid(0, "u64") >> 5)
    with b.if_(warp_id >= aot_og):
        b.return_()
    lane = b.let("lane", b.lane_id("u32"))
    g = b.let("g", warp_id % aot_num_seg)
    o = b.let("o", warp_id // aot_num_seg)
    s0 = b.let("s0", a1[g])
    s1 = b.let("s1", a1[g + 1])
    bad = (s0 < 0).or_(s1 < s0).or_(s1.cast("u64") > aot_src_dim)
    with b.if_(bad):
        with b.if_(lane.eq(0)):
            out[warp_id] = const(float("nan"), dt)
        b.return_()
    s_acc = b.var("sum", dt, const(0.0, dt))
    base = b.let("base", o * aot_src_dim)
    with b.for_(
        "e", s0.cast("u64") + lane.cast("u64"), s1.cast("u64"), 32, dtype="u64"
    ) as e:
        b.assign(s_acc, s_acc + a0[base + e])
    wsum = b.warp_reduce("sum", s_acc, "wsum", width=32, dtype=dt)
    with b.if_(lane.eq(0)):
        out[warp_id] = wsum
    return _emit_verified_static_cuda(b.build(verify=False))


def emit_runtime_segment_op_cuda_kernel(
    kernel_name: str,
    scalar_type: str,
    *,
    is_broadcast: bool,
    is_2d: bool,
) -> str:
    """Build 1D or 2D ``runtime_segment_sum`` / ``runtime_segment_broadcast`` CUDA kernel."""
    dt = _scalar_dtype(scalar_type)
    b = KernelBuilder(kernel_name, workgroup_size=(256, 1, 1))
    a0 = b.buf("a0", dt, readonly=True, restrict=False)
    a1 = b.buf("a1", "i64", readonly=True, restrict=False)
    out = b.buf("out", dt, readonly=False, restrict=False)
    if is_broadcast:
        src_n = None if is_2d else b.param("src_n", "u64")
        out_n = b.param("out_n", "u64")
        inner = b.param("inner", "u64")
        axis_dim = b.param("dst_dim", "u64")
        num_seg = b.param("num_seg", "u64")
    else:
        src_n = None if is_2d else b.param("n", "u64")
        out_n = None
        inner = b.param("inner", "u64")
        axis_dim = b.param("src_dim", "u64")
        num_seg = b.param("num_seg", "u64")

    if is_2d:
        og = b.let("og", b.bid(0, "u64"))
        j = b.let("j", b.bid(1, "u64") * b.bdim(0, "u64") + b.tid(0, "u32").cast("u64"))
        with b.if_(j >= inner):
            b.return_()
        elem_idx = og * inner + j
    else:
        assert src_n is not None
        flat = b.let("flat", b.gid(0, "u64"))
        with b.if_(flat >= src_n):
            b.return_()
        j = b.let("j", flat % inner)
        og = b.let("og", flat // inner)
        elem_idx = flat

    g = b.let("g", og % num_seg)
    o = b.let("o", og // num_seg)
    s0 = b.let("s0", a1[g])
    s1 = b.let("s1", a1[g + 1])
    bad = (s0 < 0).or_(s1 < s0).or_(s1.cast("u64") > axis_dim)
    with b.if_(bad):
        if is_broadcast:
            assert out_n is not None
            with b.if_(out_n > 0):
                out[const(0, "u64")] = const(float("nan"), dt)
        else:
            out[elem_idx] = const(float("nan"), dt)
        b.return_()

    if is_broadcast:
        val = b.let("val", a0[elem_idx])
        with b.for_("e", s0.cast("u64"), s1.cast("u64"), 1, dtype="u64") as e:
            out[(o * axis_dim + e) * inner + j] = val
    else:
        s_acc = b.var("sum", dt, const(0.0, dt))
        with b.for_("e", s0.cast("u64"), s1.cast("u64"), 1, dtype="u64") as e:
            b.assign(s_acc, s_acc + a0[(o * axis_dim + e) * inner + j])
        out[elem_idx] = s_acc
    return _emit_verified_static_cuda(b.build(verify=False))


def emit_grouped_einsum_tiled_cuda_kernel(
    kernel_name: str,
    *,
    a_trans: bool,
    b_trans: bool,
    alpha: Fraction | float | tuple[int, int],
    scalar_type: str,
) -> str:
    """Build 16x16 shared-memory tiled cooperative GEMM ``grouped_einsum`` kernel."""
    dt = _scalar_dtype(scalar_type)
    zero = const(0.0, dt)
    b = KernelBuilder(kernel_name, workgroup_size=(16, 16, 1))
    a0 = b.buf("a0", dt, readonly=True, restrict=False)
    a1 = b.buf("a1", dt, readonly=True, restrict=False)
    a2 = b.buf("a2", "i64", readonly=True, restrict=False)
    out = b.buf("out", dt, readonly=False, restrict=False)
    aot_elems = b.param("aot_elems", "u64")
    aot_m = b.param("aot_m", "u64")
    aot_k = b.param("aot_k", "u64")
    aot_n = b.param("aot_n", "u64")
    As = b.shared("As", dt, 16 * 17)
    Bs = b.shared("Bs", dt, 16 * 17)

    g = b.let("g", b.bid(0, "u64"))
    tx = b.let("tx", b.tid(0, "u32"))
    ty = b.let("ty", b.tid(1, "u32"))
    tile_row = b.let("tile_row", b.bid(1, "u64") * 16)
    tile_col = b.let("tile_col", b.bid(2, "u64") * 16)
    row = b.let("row", tile_row + ty.cast("u64"))
    col = b.let("col", tile_col + tx.cast("u64"))
    s0 = b.let("s0", a2[g])
    s1 = b.let("s1", a2[g + 1])
    bad = (s0 < 0).or_(s1 < s0).or_(s1.cast("u64") > aot_elems)
    with b.if_(bad):
        with b.if_((row < aot_m).and_(col < aot_n)):
            out[(g * aot_m + row) * aot_n + col] = const(float("nan"), dt)
        b.return_()

    acc = b.var("acc", dt, zero)
    a_stride = b.let("a_stride", aot_m * aot_k)
    b_stride = b.let("b_stride", aot_k * aot_n)
    with b.for_("e", s0.cast("u64"), s1.cast("u64"), 1, dtype="u64") as e:
        a_off = b.let("a_off", e * a_stride)
        b_off = b.let("b_off", e * b_stride)
        with b.for_("kt", 0, aot_k, 16, dtype="u64") as kt:
            if a_trans:
                ak = b.let("ak", kt + ty.cast("u64"))
                am = b.let("am", tile_row + tx.cast("u64"))
                As[tx * 17 + ty] = (
                    (ak < aot_k)
                    .and_(am < aot_m)
                    .select(a0[a_off + ak * aot_m + am], zero)
                )
            else:
                ak = b.let("ak", kt + tx.cast("u64"))
                As[ty * 17 + tx] = (
                    (row < aot_m)
                    .and_(ak < aot_k)
                    .select(a0[a_off + row * aot_k + ak], zero)
                )
            if b_trans:
                bn = b.let("bn", tile_col + ty.cast("u64"))
                bk = b.let("bk", kt + tx.cast("u64"))
                Bs[tx * 17 + ty] = (
                    (bn < aot_n)
                    .and_(bk < aot_k)
                    .select(a1[b_off + bn * aot_k + bk], zero)
                )
            else:
                bk = b.let("bk", kt + ty.cast("u64"))
                Bs[ty * 17 + tx] = (
                    (bk < aot_k)
                    .and_(col < aot_n)
                    .select(a1[b_off + bk * aot_n + col], zero)
                )
            b.barrier("block_sync")
            with b.for_("p", 0, 16, 1, dtype="u32", unroll=True) as p:
                b.assign(acc, acc + As[ty * 17 + p] * Bs[p * 17 + tx])
            b.barrier("block_sync")
    with b.if_((row < aot_m).and_(col < aot_n)):
        out[(g * aot_m + row) * aot_n + col] = (
            const(_to_fraction_or_float(alpha), dt) * acc
        )
    return _emit_verified_static_cuda(b.build(verify=False))


def emit_grouped_einsum_general_cuda_kernel(
    kernel_name: str,
    lhs_labels: Sequence[int],
    rhs_labels: Sequence[int],
    lhs_dims: Sequence[str],
    rhs_dims: Sequence[str],
    output_labels: Sequence[int],
    reduced_labels: Sequence[int],
    label_dims: Mapping[int, str],
    elem_dim: str,
    dim_names: Sequence[str],
    coefficient: Fraction | float | tuple[int, int],
    scalar_type: str,
) -> str:
    """Build a general ``grouped_einsum`` CUDA kernel via ``low_ir``."""
    dt = _scalar_dtype(scalar_type)
    b = KernelBuilder(kernel_name, workgroup_size=(256, 1, 1))
    a0 = b.buf("_aot_a0", dt, readonly=True, restrict=False)
    a1 = b.buf("_aot_a1", dt, readonly=True, restrict=False)
    a2 = b.buf("_aot_a2", "i64", readonly=True, restrict=False)
    out = b.buf("_aot_out", dt, readonly=False, restrict=False)
    n = b.param("_aot_n", "u64")
    dim_vars = {d: b.param(d, "u64") for d in dim_names}
    l_dims = {lbl: _parse_u64_dim_val(s, dim_vars) for lbl, s in label_dims.items()}
    lhs_d = [_parse_u64_dim_val(d, dim_vars) for d in lhs_dims]
    rhs_d = [_parse_u64_dim_val(d, dim_vars) for d in rhs_dims]
    elem_d = _parse_u64_dim_val(elem_dim, dim_vars)

    flat = b.let("_aot_flat", b.gid(0, "u64"))
    with b.if_(flat >= n):
        b.return_()
    rem = b.var("_aot_rem", flat)
    l_vars: dict[int, Val] = {}
    for lbl in reversed(output_labels):
        l_vars[lbl] = b.let(f"_aot_l{lbl}", rem % l_dims[lbl])
        b.assign(rem, rem // l_dims[lbl])
    g = b.let("_aot_g", rem)
    s0 = b.let("_aot_s0", a2[g])
    s1 = b.let("_aot_s1", a2[g + 1])
    bad = (s0 < 0).or_(s1 < s0).or_(s1.cast("u64") > elem_d)
    with b.if_(bad):
        out[flat] = const(float("nan"), dt)
        b.return_()

    s_acc = b.var("_aot_sum", dt, const(0.0, dt))
    with b.for_("_aot_e", s0.cast("u64"), s1.cast("u64"), 1, dtype="u64") as e:

        def _nest(pos: int) -> None:
            if pos == len(reduced_labels):
                lhs_idx = _flat_index([e, *(l_vars[lbl] for lbl in lhs_labels)], lhs_d)
                rhs_idx = _flat_index([e, *(l_vars[lbl] for lbl in rhs_labels)], rhs_d)
                b.assign(s_acc, s_acc + a0[lhs_idx] * a1[rhs_idx])
                return
            lbl = reduced_labels[pos]
            with b.for_(f"_aot_l{lbl}", 0, l_dims[lbl], 1, dtype="u64") as lv:
                l_vars[lbl] = lv
                _nest(pos + 1)

        _nest(0)
    out[flat] = const(_to_fraction_or_float(coefficient), dt) * s_acc
    return _emit_verified_static_cuda(b.build(verify=False))
