"""Planning, NodeLocal region fusion, SMEM interval packing, and CUDA index helpers.

Internal planning and scalar-expression layer backing
:mod:`generative_compiler.tensor.cuda_resident_dynamic_expr` and
:mod:`generative_compiler.tensor.cuda_resident_dynamic_emit`.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from generative_compiler.common.arena_pack import ArenaInterval, pack_arena_intervals

from .cpu_resident_emit import (
    _ctype,
)
from .cuda_dtype import scalar_type
from .cuda_gemm import gemm_contract
from .dynamic_symbolic import (
    SymDim,
    _gemm_sym_dims,
    _sym_product,
    _sym_strides,
)
from .gemm_lowering import match_direct_gemm_axes
from .rational_power import emit_rational_power_statements

if typing.TYPE_CHECKING:
    from fractions import Fraction


@dataclass(frozen=True)
class CudaResidentDynamicBundle:
    """Compiled dynamic-extent CUDA C++ source, external weight blob, and metadata."""

    cuda_source: str
    weights_blob: bytes
    manifest: dict[str, typing.Any]


@dataclass(frozen=True)
class _NodeLocalRegion:
    region_id: int
    steps: tuple[int, ...]
    external_outputs: frozenset[int]
    smem_offsets: dict[int, int]  # step_idx -> float offset inside per-row SMEM
    smem_floats: int
    is_vec_ew: bool
    vec_width: int
    sym_name: str = "N"
    remat_steps: tuple[int, ...] = ()
    smem_aliases: frozenset[int] = frozenset()
    smem_inlines: frozenset[int] = frozenset()


def _leading_sym_axis(shape: tuple[SymDim, ...], node_sym: str) -> int | None:
    """Return axis index of ``node_sym`` if all preceding axes are static size 1
    and all following axes are static, else ``None``."""
    for ax, d in enumerate(shape):
        if d.sym == node_sym:
            return ax if all(x.is_static for x in shape[ax + 1 :]) else None
        if not (d.is_static and d.factor == 1):
            return None
    return None


def _local_eff_shape(
    shape: tuple[SymDim, ...], node_sym: str | None
) -> tuple[bool, tuple[SymDim, ...]]:
    """Return ``(is_local, eff_shape)`` replacing the leading ``node_sym`` axis
    (even after leading static size-1 axes) with its static factor."""
    if node_sym is None or not shape:
        return False, shape
    ax = _leading_sym_axis(shape, node_sym)
    if ax is None:
        return False, shape
    return True, (*shape[:ax], SymDim(None, shape[ax].factor), *shape[ax + 1 :])


def _emit_cuda_rational_power(
    v_expr: str,
    exponent: tuple[int, int] | Fraction,
    *,
    dtype: str,
    ty: str,
    preamble: list[str],
    tmp_counter: list[int],
) -> str:
    """Lower positive-base rational ``power`` to CUDA sqrt/cbrt/rsqrt ops."""
    tid = tmp_counter[0]
    tmp_counter[0] += 1
    base_var = f"pwb_{tid}"
    suf = "f" if dtype == "float32" else ""
    lowered = emit_rational_power_statements(
        base_var,
        exponent,
        ctype=ty,
        one_literal="1.0f" if dtype == "float32" else "1.0",
        mul=lambda lhs, rhs: f"(({lhs}) * ({rhs}))",
        div=lambda lhs, rhs: f"(({lhs}) / ({rhs}))",
        sqrt=lambda arg: f"sqrt{suf}({arg})",
        cbrt=lambda arg: f"cbrt{suf}({arg})",
        rsqrt=lambda arg: f"rsqrt{suf}({arg})",
        prefix=f"pw_{tid}",
    )
    if lowered is not None:
        setup_lines, expr = lowered
        if expr == base_var and not setup_lines:
            return v_expr
        if setup_lines or base_var in expr:
            preamble.append(f"const {ty} {base_var} = {v_expr};")
            preamble.extend(setup_lines)
        return expr
    fn = "powf" if dtype == "float32" else "pow"
    return f"{fn}({v_expr}, {_cuda_lit(dtype, exponent)})"


def _cuda_lit(dtype: str, value: typing.Any) -> str:
    """Spell a TensorIR scalar literal using the shared DFT ``cuda_dtype`` contract."""
    if dtype == "bool":
        return "true" if bool(value) else "false"
    if dtype == "int64":
        return f"{int(value)}LL"
    sc = scalar_type(dtype)
    if isinstance(value, tuple):
        return sc.literal(value)
    fval = float(value)
    if dtype == "float32":
        return f"{fval:.9e}{sc.suffix}"
    return f"{fval:.17e}{sc.suffix}"


def _cuda_cast(expr: str, src_dtype: str, dst_dtype: str) -> str:
    if src_dtype == dst_dtype:
        return expr
    return f"static_cast<{_ctype(dst_dtype)}>({expr})"


def _cuda_sym_expr(
    dim: SymDim, sym_ids: typing.Mapping[str, int], *, use_i32: bool = False
) -> str:
    if dim.sym is None:
        return f"{dim.factor}u" if use_i32 else f"{dim.factor}LL"
    sid = sym_ids[dim.sym]
    if use_i32:
        if dim.factor == 1:
            return f"static_cast<unsigned int>(sym{sid})"
        return f"({dim.factor}u * static_cast<unsigned int>(sym{sid}))"
    if dim.factor == 1:
        return f"sym{sid}"
    return f"({dim.factor}LL * sym{sid})"


def _cuda_div_nonneg(
    expr: str, dim: SymDim, sym_ids: typing.Mapping[str, int], *, use_i32: bool
) -> str:
    """Emit fast unsigned shift/magic-mul division for non-negative flat tensor indices."""
    if dim.is_static:
        f = dim.factor
        if f == 1:
            return f"({expr})"
        if f > 0 and (f & (f - 1)) == 0:
            sh = f.bit_length() - 1
            if use_i32:
                return f"(({expr}) >> {sh}u)"
            return f"static_cast<int64_t>(static_cast<uint64_t>({expr}) >> {sh}u)"
        if use_i32:
            return f"(({expr}) / {f}u)"
        return f"static_cast<int64_t>(static_cast<uint64_t>({expr}) / {f}ULL)"
    return f"(({expr}) / ({_cuda_sym_expr(dim, sym_ids, use_i32=use_i32)}))"


def _cuda_mod_nonneg(
    expr: str, dim: SymDim, sym_ids: typing.Mapping[str, int], *, use_i32: bool
) -> str:
    """Emit fast unsigned bitmask/magic-mul modulo for non-negative flat tensor indices."""
    if dim.is_static:
        f = dim.factor
        if f == 1:
            return "0" if use_i32 else "0LL"
        if f > 0 and (f & (f - 1)) == 0:
            mask = f - 1
            if use_i32:
                return f"(({expr}) & {mask}u)"
            return f"static_cast<int64_t>(static_cast<uint64_t>({expr}) & {mask}ULL)"
        if use_i32:
            return f"(({expr}) % {f}u)"
        return f"static_cast<int64_t>(static_cast<uint64_t>({expr}) % {f}ULL)"
    return f"(({expr}) % ({_cuda_sym_expr(dim, sym_ids, use_i32=use_i32)}))"


def _cuda_sym_coord(
    linear: str,
    shape: typing.Sequence[SymDim],
    axis: int,
    sym_ids: typing.Mapping[str, int],
    *,
    use_i32: bool = False,
) -> str:
    stride = _sym_product(shape[axis + 1 :])
    extent = shape[axis]
    if extent.is_static and extent.factor == 1:
        return "0" if use_i32 else "0LL"
    lead_unit = all(s.is_static and s.factor == 1 for s in shape[:axis])
    if axis == 0 or lead_unit:
        return _cuda_div_nonneg(linear, stride, sym_ids, use_i32=use_i32)
    if stride.is_static and stride.factor == 1:
        return _cuda_mod_nonneg(linear, extent, sym_ids, use_i32=use_i32)
    q = _cuda_div_nonneg(linear, stride, sym_ids, use_i32=use_i32)
    return _cuda_mod_nonneg(q, extent, sym_ids, use_i32=use_i32)


def _cuda_sym_flat(
    coordinates: typing.Sequence[str],
    shape: typing.Sequence[SymDim],
    sym_ids: typing.Mapping[str, int],
    *,
    use_i32: bool = False,
) -> str:
    terms: list[str] = []
    for coord, stride in zip(coordinates, _sym_strides(shape), strict=True):
        if coord in ("0", "0LL", "(0)", "(0LL)"):
            continue
        if stride.is_static and stride.factor == 1:
            terms.append(f"({coord})")
        else:
            terms.append(
                f"(({coord}) * ({_cuda_sym_expr(stride, sym_ids, use_i32=use_i32)}))"
            )
    return " + ".join(terms) or ("0" if use_i32 else "0LL")


def _is_cublas_gemm_step(
    plan: typing.Any,
    i: int,
    sym_shapes: list[tuple[SymDim, ...]],
    absorbed: frozenset[int],
    *,
    uniform_constants: typing.Mapping[int, typing.Any]
    | typing.AbstractSet[int] = frozenset(),
    node_invariant_widths: typing.Mapping[int, int] | None = None,
) -> bool:
    step = plan.steps[i]
    if step.virtual or i in absorbed or step.node.op != "einsum":
        return False
    if step.node.spec.dtype not in ("float32", "float64"):
        return False
    for ch in step.inputs:
        if plan.steps[ch].node.spec.dtype != step.node.spec.dtype:
            return False
        if plan.steps[ch].virtual or ch in uniform_constants:
            return False
    kind = str(getattr(step, "gemm", ""))
    if not kind.startswith("direct-"):
        return False
    g = gemm_contract(step.node)
    if g is None:
        return False
    b_dim, m_dim, n_dim, k_dim = _gemm_sym_dims(plan, i, sym_shapes)
    swapped = kind.startswith("direct-swap-")
    a_step, b_step = (
        (step.inputs[1], step.inputs[0])
        if swapped
        else (step.inputs[0], step.inputs[1])
    )
    if swapped:
        m_dim, n_dim = n_dim, m_dim
    a_niw = node_invariant_widths is not None and a_step in node_invariant_widths
    b_niw = node_invariant_widths is not None and b_step in node_invariant_widths
    if b_dim.is_static and (a_niw or b_niw):
        return False
    # Case 1: unbatched (B=1) -> cublasGemmEx.
    #   1a: dynamic M, static N & K (forward / activation-grad projections).
    #   1b: static M & N, dynamic K (training weight-gradient contractions A^T @ B
    #       over dynamic atom/edge axis N or E; avoids tiny-grid serial-K loops).
    #   1c: all-static M, N, K (e.g. weight-space / low-rank parameter contractions
    #       whose naive serial-K kernel under-occupies the GPU).
    if b_dim.is_static and b_dim.factor == 1:
        if m_dim.is_static and n_dim.is_static and k_dim.is_static:
            if _sym_product(sym_shapes[a_step]) != SymDim(
                None, m_dim.factor * k_dim.factor
            ) or _sym_product(sym_shapes[b_step]) != SymDim(
                None, k_dim.factor * n_dim.factor
            ):
                return False
            return (
                int(k_dim.factor) >= 32
                and (int(m_dim.factor) * int(n_dim.factor) * int(k_dim.factor)) >= 16384
            )
        if m_dim.is_static and n_dim.is_static and not k_dim.is_static:
            if _sym_product(sym_shapes[a_step]) != SymDim(
                k_dim.sym, m_dim.factor * k_dim.factor
            ) or _sym_product(sym_shapes[b_step]) != SymDim(
                k_dim.sym, k_dim.factor * n_dim.factor
            ):
                return False
            return (m_dim.factor * n_dim.factor) >= 8
        if m_dim.is_static or not n_dim.is_static or not k_dim.is_static:
            return False
        if _sym_product(sym_shapes[a_step]) != SymDim(
            m_dim.sym, m_dim.factor * k_dim.factor
        ) or _sym_product(sym_shapes[b_step]) != SymDim(
            None, k_dim.factor * n_dim.factor
        ):
            return False
        if m_dim.sym == "E":
            return (
                min(n_dim.factor, k_dim.factor) >= 4
                and (m_dim.factor * n_dim.factor * k_dim.factor) >= 256
            )
        return (
            min(n_dim.factor, k_dim.factor) >= 4
            and (m_dim.factor * n_dim.factor * k_dim.factor) >= 2048
        )
    # Case 2: static batch B > 1 -> cublasGemmStridedBatchedEx.
    #   2a: dynamic M, static N & K.
    #   2b: static M & N, dynamic K (batched training weight-gradient contractions).
    if b_dim.is_static and b_dim.factor > 1:
        if m_dim.is_static and n_dim.is_static and not k_dim.is_static:
            if _sym_product(sym_shapes[a_step]) != SymDim(
                k_dim.sym, b_dim.factor * m_dim.factor * k_dim.factor
            ) or _sym_product(sym_shapes[b_step]) != SymDim(
                k_dim.sym, b_dim.factor * k_dim.factor * n_dim.factor
            ):
                return False
            return (b_dim.factor * m_dim.factor * n_dim.factor) >= 8
        if m_dim.is_static or not n_dim.is_static or not k_dim.is_static:
            return False
        if _sym_product(sym_shapes[a_step]) != SymDim(
            m_dim.sym, b_dim.factor * m_dim.factor * k_dim.factor
        ) or _sym_product(sym_shapes[b_step]) != SymDim(
            None, b_dim.factor * k_dim.factor * n_dim.factor
        ):
            return False
        if m_dim.sym == "E":
            return (
                min(n_dim.factor, k_dim.factor) >= 4
                and (b_dim.factor * m_dim.factor * n_dim.factor * k_dim.factor) >= 512
            )
        return (b_dim.factor * n_dim.factor * k_dim.factor) >= 4096
    # Case 3: dynamic batch B, static M, N, K (e.g. Lebedev / multi-head contractions)
    # -> cublasGemmStridedBatchedEx (supports dynamic x dynamic operands on Tensor Cores!).
    # Require min(M, N, K) >= 16 and M*N*K >= 4096 so tiny/unaligned batched contractions
    # (e.g. 4x4 or 7x9 equivariant SO(2)/Wigner-D rotations with B=E) stay fused inside
    # warp-per-row NodeLocal kernels instead of falling back to low-occupancy align1 WMMA
    # + 2x FP32->FP16 cast launches.
    if not b_dim.is_static and m_dim.is_static and n_dim.is_static and k_dim.is_static:
        if a_niw and b_niw:
            return False
        if _sym_product(sym_shapes[a_step]) != SymDim(
            b_dim.sym, b_dim.factor * m_dim.factor * k_dim.factor
        ) or _sym_product(sym_shapes[b_step]) != SymDim(
            b_dim.sym, b_dim.factor * k_dim.factor * n_dim.factor
        ):
            return False
        if a_niw or b_niw:
            # Broadcast-batched (N, M, K) @ (K, N_out) via stride=0 on the
            # node-invariant operand (stored once in static_arena).
            return (
                min(m_dim.factor, n_dim.factor, k_dim.factor) >= 4
                and (m_dim.factor * n_dim.factor * k_dim.factor) >= 4096
            )
        return (
            min(m_dim.factor, n_dim.factor, k_dim.factor) >= 16
            and (m_dim.factor * n_dim.factor * k_dim.factor) >= 4096
        ) or (
            min(m_dim.factor, n_dim.factor, k_dim.factor) >= 4
            and max(m_dim.factor, n_dim.factor) >= 128
            and (m_dim.factor * n_dim.factor * k_dim.factor) >= 32768
        )
    return False


@dataclass(frozen=True)
class _BroadcastBatchedGemm:
    """Direct strided-batched GEMM where one operand is unbatched (stride=0).

    Represents row-major ``C[B, M, N] = alpha * op(A) @ op(B)`` where ``B`` is
    a leading dynamic batch axis present on ``C`` and on exactly one of ``A``
    or ``B``, while the other operand is static and broadcast across all ``B``
    slices via ``stride = 0`` in ``cublasGemmStridedBatchedEx``.
    """

    a_step: int
    b_step: int
    trans_a: bool
    trans_b: bool
    a_batched: bool
    b_batched: bool
    b_dim: SymDim
    m_dim: SymDim
    n_dim: SymDim
    k_dim: SymDim
    alpha: float


def _match_broadcast_batched_gemm(
    plan: typing.Any,
    i: int,
    sym_shapes: list[tuple[SymDim, ...]],
    absorbed: frozenset[int],
    *,
    uniform_constants: typing.Mapping[int, typing.Any]
    | typing.AbstractSet[int] = frozenset(),
    node_invariant_widths: typing.Mapping[int, int] | None = None,
) -> _BroadcastBatchedGemm | None:
    """Match a binary einsum with a leading dynamic batch on one operand to cuBLAS."""
    step = plan.steps[i]
    if step.virtual or i in absorbed or step.node.op != "einsum":
        return None
    if len(step.inputs) != 2 or step.node.spec.dtype not in ("float32", "float64"):
        return None
    in0, in1 = step.inputs
    for ch in (in0, in1):
        if plan.steps[ch].node.spec.dtype != step.node.spec.dtype:
            return None
        if plan.steps[ch].virtual or ch in uniform_constants:
            return None
        if node_invariant_widths is not None and ch in node_invariant_widths:
            return None
    a_lbls, b_lbls = step.node.attrs["labels"]
    out_lbls = tuple(step.node.attrs["output"])
    if len(set(a_lbls)) != len(a_lbls) or len(set(b_lbls)) != len(b_lbls):
        return None
    a_set, b_set, out_set = set(a_lbls), set(b_lbls), set(out_lbls)
    if (a_set ^ b_set) - out_set:
        return None
    common = a_set & b_set
    k_set = common - out_set
    if not k_set:
        return None

    # Identify leading dynamic batch prefix on output that belongs to exactly one operand.
    out_shape = sym_shapes[i]
    if not out_shape or out_shape[0].is_static:
        return None
    b_lbl = out_lbls[0]
    b_dim = out_shape[0]
    if b_lbl in common:
        return None
    in0_batched = b_lbl in a_set
    in1_batched = b_lbl in b_set
    if in0_batched == in1_batched:
        return None
    if in0_batched and a_lbls[0] != b_lbl:
        return None
    if in1_batched and b_lbls[0] != b_lbl:
        return None

    # Strip the leading dynamic batch axis and verify all remaining dims are static.
    rem_a = a_lbls[1:] if in0_batched else a_lbls
    rem_b = b_lbls[1:] if in1_batched else b_lbls
    rem_c = out_lbls[1:]
    rem_sh_a = sym_shapes[in0][1:] if in0_batched else sym_shapes[in0]
    rem_sh_b = sym_shapes[in1][1:] if in1_batched else sym_shapes[in1]
    rem_sh_c = out_shape[1:]
    if not (
        all(d.is_static for d in rem_sh_a)
        and all(d.is_static for d in rem_sh_b)
        and all(d.is_static for d in rem_sh_c)
    ):
        return None

    rem_a_set, rem_b_set = set(rem_a), set(rem_b)
    m_lbls = tuple(l for l in rem_c if l in rem_a_set - rem_b_set)
    n_lbls = tuple(l for l in rem_c if l in rem_b_set - rem_a_set)
    k_lbls = tuple(l for l in rem_a if l in k_set)
    if not m_lbls or not n_lbls or not k_lbls:
        return None
    if (rem_a_set & rem_b_set) != k_set:
        return None

    matched = match_direct_gemm_axes(
        rem_a,
        rem_b,
        rem_c,
        (),
        m_lbls,
        n_lbls,
        k_lbls,
        allow_swap=True,
    )
    if matched is None:
        return None
    swapped, left_trans, right_trans, _b_ord, left_rows, right_cols, k_ord = matched
    dim_map: dict[int, int] = {}
    for l, d in zip(rem_a, rem_sh_a, strict=True):
        dim_map[l] = int(d.factor)
    for l, d in zip(rem_b, rem_sh_b, strict=True):
        dim_map[l] = int(d.factor)
    m_val = 1
    for l in left_rows:
        m_val *= dim_map[l]
    n_val = 1
    for l in right_cols:
        n_val *= dim_map[l]
    k_val = 1
    for l in k_ord:
        k_val *= dim_map[l]
    min_macs_bbg = 1024 if b_dim.sym == "E" else 4096
    if min(m_val, n_val, k_val) < 4 or (m_val * n_val * k_val) < min_macs_bbg:
        return None

    if swapped:
        a_step, b_step = in1, in0
        a_batched, b_batched = in1_batched, in0_batched
    else:
        a_step, b_step = in0, in1
        a_batched, b_batched = in0_batched, in1_batched
    alpha = scalar_type(step.node.spec.dtype).coefficient(
        step.node.attrs["coefficient"]
    )
    return _BroadcastBatchedGemm(
        a_step=a_step,
        b_step=b_step,
        trans_a=left_trans,
        trans_b=right_trans,
        a_batched=a_batched,
        b_batched=b_batched,
        b_dim=b_dim,
        m_dim=SymDim(None, m_val),
        n_dim=SymDim(None, n_val),
        k_dim=SymDim(None, k_val),
        alpha=alpha,
    )


@dataclass(frozen=True)
class _RunGroupedBatchedGemm:
    """Static-batch GEMM whose weight operand is a repeated-index gather view.

    Represents row-major ``C[B, M_dyn, N] = alpha * A[B, M_dyn, K] @ op(W[pos[b]])``
    where ``W`` is a compact materialized tensor ``(D, K, N)`` (or ``(D, N, K)``)
    indexed along axis 0 by contiguous runs ``(start_b, run_len, src_idx)``.
    Each contiguous run executes as one contiguous ``cublasGemmEx`` with
    ``M_run = run_len * M_dyn``, eliminating weight duplication while increasing
    Tensor Core arithmetic intensity.
    """

    a_step: int
    w_step: int
    trans_b: bool
    runs: tuple[tuple[int, int, int], ...]
    b_total: int
    m_dim: SymDim
    n_dim: SymDim
    k_dim: SymDim
    alpha: float


def _unwrap_run_grouped_weight(
    plan: typing.Any,
    step_idx: int,
    sym_shapes: list[tuple[SymDim, ...]],
) -> tuple[int, tuple[int, ...], bool] | None:
    """Unwrap virtual reshape/transpose wrappers over an axis-0 static gather.

    Returns ``(w_step, positions, transposed_inner)`` when ``step_idx`` is a
    3-axis view ``(B, R0, R1)`` (after flattening unit axes) backed by a
    materialized static tensor ``w_step`` indexed along axis 0 via ``gather`` or
    ``indexed_gather``, with ``transposed_inner=True`` iff the two non-unit
    inner dimensions of ``w_step`` are swapped relative to ``step_idx``.
    """
    cur = step_idx
    if not plan.steps[cur].virtual:
        return None
    cur_sh = sym_shapes[cur]
    if len(cur_sh) < 3 or not all(d.is_static for d in cur_sh):
        return None
    b_ext = int(cur_sh[0].factor)
    if b_ext <= 1:
        return None
    transposed_inner = False
    visited: set[int] = set()
    while plan.steps[cur].virtual:
        if cur in visited:
            return None
        visited.add(cur)
        st = plan.steps[cur]
        nd = st.node
        op = nd.op
        if op == "stop_gradient":
            cur = st.inputs[0]
            continue
        if op == "reshape":
            if len(st.inputs) != 1:
                return None
            inp = st.inputs[0]
            in_sh = sym_shapes[inp]
            if not in_sh or not all(d.is_static for d in in_sh):
                return None
            if int(in_sh[0].factor) != b_ext:
                return None
            cur = inp
            continue
        if op == "transpose":
            if len(st.inputs) != 1:
                return None
            axes = tuple(int(a) for a in nd.attrs["axes"])
            if not axes or axes[0] != 0:
                return None
            inp = st.inputs[0]
            in_sh = sym_shapes[inp]
            if not all(d.is_static for d in in_sh):
                return None
            non_unit_perm = [ax for ax in axes[1:] if int(in_sh[ax].factor) > 1]
            if len(non_unit_perm) <= 1:
                pass
            elif len(non_unit_perm) == 2:
                if non_unit_perm[0] > non_unit_perm[1]:
                    transposed_inner = not transposed_inner
            else:
                return None
            cur = inp
            continue
        if op in ("gather", "indexed_gather"):
            if int(nd.attrs["axis"]) != 0 or len(st.inputs) != 1:
                return None
            positions = tuple(int(p) for p in nd.attrs["positions"])
            if len(positions) != b_ext:
                return None
            # Continue unwrapping trailing virtual reshape/transpose/stop_gradient
            # wrappers below the gather (e.g. trainable parameter reshapes inserting
            # unit axes before axis-0 gather) until reaching the materialized table.
            w_step = st.inputs[0]
            w_sh0 = sym_shapes[w_step]
            if not w_sh0 or not all(d.is_static for d in w_sh0):
                return None
            src_b = int(w_sh0[0].factor)
            while plan.steps[w_step].virtual:
                if w_step in visited:
                    return None
                visited.add(w_step)
                wst = plan.steps[w_step]
                wnd = wst.node
                wop = wnd.op
                if wop == "stop_gradient":
                    w_step = wst.inputs[0]
                    continue
                if wop == "reshape":
                    if len(wst.inputs) != 1:
                        return None
                    winp = wst.inputs[0]
                    win_sh = sym_shapes[winp]
                    if (
                        not win_sh
                        or not all(d.is_static for d in win_sh)
                        or int(win_sh[0].factor) != src_b
                    ):
                        return None
                    w_step = winp
                    continue
                if wop == "transpose":
                    if len(wst.inputs) != 1:
                        return None
                    waxes = tuple(int(a) for a in wnd.attrs["axes"])
                    if not waxes or waxes[0] != 0:
                        return None
                    winp = wst.inputs[0]
                    win_sh = sym_shapes[winp]
                    if not all(d.is_static for d in win_sh):
                        return None
                    wnon_unit = [ax for ax in waxes[1:] if int(win_sh[ax].factor) > 1]
                    if len(wnon_unit) <= 1:
                        pass
                    elif len(wnon_unit) == 2:
                        if wnon_unit[0] > wnon_unit[1]:
                            transposed_inner = not transposed_inner
                    else:
                        return None
                    w_step = winp
                    continue
                return None
            w_sh = sym_shapes[w_step]
            if not w_sh or not all(d.is_static for d in w_sh):
                return None
            return w_step, positions, transposed_inner
        return None
    return None


def _match_run_grouped_batched_gemm(
    plan: typing.Any,
    i: int,
    sym_shapes: list[tuple[SymDim, ...]],
    absorbed: frozenset[int],
    *,
    uniform_constants: typing.Mapping[int, typing.Any]
    | typing.AbstractSet[int] = frozenset(),
    node_invariant_widths: typing.Mapping[int, int] | None = None,
) -> _RunGroupedBatchedGemm | None:
    """Match ``einsum`` with a static-batch repeated-gather weight to run-grouped cuBLAS."""
    step = plan.steps[i]
    if step.virtual or i in absorbed or step.node.op != "einsum":
        return None
    if len(step.inputs) != 2 or step.node.spec.dtype not in ("float32", "float64"):
        return None
    in0, in1 = step.inputs
    if (
        plan.steps[in0].node.spec.dtype != step.node.spec.dtype
        or plan.steps[in1].node.spec.dtype != step.node.spec.dtype
    ):
        return None
    a_lbls, b_lbls = step.node.attrs["labels"]
    out_lbls = tuple(step.node.attrs["output"])
    if len(set(a_lbls)) != len(a_lbls) or len(set(b_lbls)) != len(b_lbls):
        return None
    out_sh = sym_shapes[i]
    if len(out_sh) < 3 or not out_sh[0].is_static:
        return None
    b_lbl = out_lbls[0]
    b_total = int(out_sh[0].factor)
    if b_total <= 1 or a_lbls[0] != b_lbl or b_lbls[0] != b_lbl:
        return None

    # Exactly one operand is materialized dynamic (B, M_dyn, K) and the other is
    # a virtual repeated-index gather view (B, K, N) or (B, N, K).
    w_info_1 = _unwrap_run_grouped_weight(plan, in1, sym_shapes)
    w_info_0 = (
        None
        if w_info_1 is not None
        else _unwrap_run_grouped_weight(plan, in0, sym_shapes)
    )
    if w_info_1 is not None:
        a_step, w_step, positions, w_trans_inner = in0, *w_info_1
        a_rem, w_rem = a_lbls[1:], b_lbls[1:]
        a_rem_sh, w_rem_sh = sym_shapes[in0][1:], sym_shapes[in1][1:]
    elif w_info_0 is not None:
        a_step, w_step, positions, w_trans_inner = in1, *w_info_0
        a_rem, w_rem = b_lbls[1:], a_lbls[1:]
        a_rem_sh, w_rem_sh = sym_shapes[in1][1:], sym_shapes[in0][1:]
    else:
        return None

    if (
        plan.steps[a_step].virtual
        or a_step in uniform_constants
        or w_step in uniform_constants
        or (node_invariant_widths is not None and a_step in node_invariant_widths)
    ):
        return None
    c_rem = out_lbls[1:]
    a_set, w_set, c_set = set(a_rem), set(w_rem), set(c_rem)
    k_set = (a_set & w_set) - c_set
    if not k_set or (a_set & w_set) != k_set or (a_set ^ w_set) != c_set:
        return None
    m_lbls = tuple(l for l in c_rem if l in a_set - w_set)
    n_lbls = tuple(l for l in c_rem if l in w_set - a_set)
    k_lbls = tuple(l for l in a_rem if l in k_set)
    if not m_lbls or not n_lbls or not k_lbls:
        return None

    matched = match_direct_gemm_axes(
        a_rem,
        w_rem,
        c_rem,
        (),
        m_lbls,
        n_lbls,
        k_lbls,
        allow_swap=False,
    )
    if matched is None:
        return None
    _swapped, left_trans, right_trans, _b_ord, left_rows, right_cols, k_ord = matched
    if left_trans:
        return None
    dim_map: dict[int, SymDim] = {}
    for l, d in zip(a_rem, a_rem_sh, strict=True):
        dim_map[l] = d
    for l, d in zip(w_rem, w_rem_sh, strict=True):
        dim_map[l] = d
    m_dim = _sym_product([dim_map[l] for l in left_rows])
    n_dim = _sym_product([dim_map[l] for l in right_cols])
    k_dim = _sym_product([dim_map[l] for l in k_ord])
    if m_dim.is_static or not n_dim.is_static or not k_dim.is_static:
        return None
    n_val, k_val = int(n_dim.factor), int(k_dim.factor)
    if min(n_val, k_val) < 4:
        return None
    if _sym_product(sym_shapes[w_step][1:]) != SymDim(None, k_val * n_val):
        return None

    # Compress positions into contiguous runs (start_b, run_len, src_idx).
    runs: list[tuple[int, int, int]] = []
    cur_start = 0
    cur_src = positions[0]
    for idx_p in range(1, len(positions)):
        if positions[idx_p] != cur_src:
            runs.append((cur_start, idx_p - cur_start, cur_src))
            cur_start = idx_p
            cur_src = positions[idx_p]
    runs.append((cur_start, len(positions) - cur_start, cur_src))
    if len(set(positions)) >= b_total:
        return None

    # Effective transpose of w_step's (K, N) slice in row-major order.
    eff_trans_b = right_trans ^ w_trans_inner
    alpha = scalar_type(step.node.spec.dtype).coefficient(
        step.node.attrs["coefficient"]
    )
    return _RunGroupedBatchedGemm(
        a_step=a_step,
        w_step=w_step,
        trans_b=eff_trans_b,
        runs=tuple(runs),
        b_total=b_total,
        m_dim=m_dim,
        n_dim=n_dim,
        k_dim=k_dim,
        alpha=alpha,
    )


def _collect_virtual_deps(plan: typing.Any, root: int) -> list[int]:
    """Return all virtual steps transitively referenced by ``root`` (excluding root)."""
    out: list[int] = []
    seen: set[int] = set()

    def _visit(idx: int) -> None:
        for ch in plan.steps[idx].inputs:
            if ch in seen:
                continue
            seen.add(ch)
            if plan.steps[ch].virtual:
                _visit(ch)
                out.append(ch)

    _visit(root)
    return out


def _is_node_local_step(
    plan: typing.Any,
    i: int,
    sym_shapes: list[tuple[SymDim, ...]],
    uniform_constants: typing.Mapping[int, typing.Any],
    absorbed: frozenset[int],
    gemm_steps: frozenset[int],
    node_sym: str,
) -> bool:
    """Return True if materialized step ``i`` executes purely per node on ``node_sym``."""
    step = plan.steps[i]
    if step.virtual or i in absorbed or i in gemm_steps or i in uniform_constants:
        return False
    node = step.node
    if node.op in (
        "input",
        "constant",
        "runtime_indexed_scatter_add",
        "runtime_indexed_max",
        "runtime_cartesian_scatter_add",
        "runtime_segment_sum",
        "runtime_segment_broadcast",
        "grouped_einsum",
        "cholesky",
        "triangular_solve",
        "solve",
        "eigh_values",
        "eigh_vectors",
        "prng_uniform",
        "prng_normal",
        "conv_nd",
        "conv_nd_transpose",
    ):
        return False
    _bool_nl_ops = frozenset(
        (
            "less",
            "less_equal",
            "greater",
            "greater_equal",
            "equal",
            "not_equal",
            "logical_and",
            "logical_or",
            "logical_not",
            "where",
            "reshape",
            "broadcast",
        )
    )
    if node.spec.dtype != "float32" and not (
        node.spec.dtype == "bool" and node.op in _bool_nl_ops
    ):
        return False
    ss = sym_shapes[i]
    out_sym_ax = _leading_sym_axis(ss, node_sym)
    if out_sym_ax is None:
        return False
    # Check transitive virtual inputs & materialized operands, stopping before
    # `inputs[0]` of `runtime_indexed_select` (the indexed table on another
    # symbol, which is validated explicitly in the `runtime_indexed_select` branch).
    all_to_check: list[int] = []
    _chk_seen: set[int] = set()
    _chk_stack = [i]
    while _chk_stack:
        cur_chk = _chk_stack.pop()
        if cur_chk in _chk_seen:
            continue
        _chk_seen.add(cur_chk)
        all_to_check.append(cur_chk)
        cur_st = plan.steps[cur_chk]
        for inp_pos, ch_chk in enumerate(cur_st.inputs):
            if inp_pos == 0 and cur_st.node.op == "runtime_indexed_select":
                continue
            if plan.steps[ch_chk].virtual:
                _chk_stack.append(ch_chk)
    for idx in all_to_check:
        nd = plan.steps[idx].node
        if nd.op in (
            "runtime_indexed_scatter_add",
            "runtime_indexed_max",
            "runtime_cartesian_scatter_add",
            "runtime_cartesian_select",
            "runtime_segment_sum",
            "runtime_segment_broadcast",
            "grouped_einsum",
            "cholesky",
            "triangular_solve",
            "solve",
            "eigh_values",
            "eigh_vectors",
            "prng_uniform",
            "prng_normal",
            "conv_nd",
            "conv_nd_transpose",
        ):
            return False
        if nd.op == "runtime_indexed_select":
            # Allowed when gathering from a static table OR a dynamic table (or virtual
            # view such as transpose/reshape/slice thereof) on another symbol (e.g.
            # `(N, W)` or transposed `(K, N, W)` indexed by `(E,)` dst_idx/src_idx),
            # provided every dynamic axis of the table is covered by 1D node_sym maps
            # and no transitive source tensor carries `node_sym`.
            src_step_sel = plan.steps[idx].inputs[0]
            src_s = sym_shapes[src_step_sel]
            sel_axes = set(nd.attrs["axes"])
            if not all(d.is_static for d in src_s):
                if any(
                    not d.is_static and ax not in sel_axes for ax, d in enumerate(src_s)
                ):
                    return False
                if any(d.sym == node_sym for d in src_s):
                    return False
                if plan.steps[src_step_sel].virtual:
                    for v_dep in (
                        src_step_sel,
                        *_collect_virtual_deps(plan, src_step_sel),
                    ):
                        for v_ch in plan.steps[v_dep].inputs:
                            if not plan.steps[v_ch].virtual and any(
                                d.sym == node_sym for d in sym_shapes[v_ch]
                            ):
                                return False
            if any(
                sym_shapes[m] != (SymDim(node_sym, 1),)
                for m in plan.steps[idx].inputs[1:]
            ):
                return False
        if nd.op == "reduce":
            # Dynamic symbol axis must NOT be reduced.
            src_s = sym_shapes[plan.steps[idx].inputs[0]]
            if any(not src_s[ax].is_static for ax in nd.attrs["axes"]):
                return False
        if nd.op == "einsum":
            # Avoid trapping excessively wide contractions (>4096 outputs/row) inside
            # 1-warp/row kernels, while still permitting tiled warp-cooperative 2D
            # matmuls up to e.g. 32x128 or 26x128.
            if int(_sym_product(sym_shapes[idx]).factor) > 4096:
                return False
            # Ensure node_sym appears at a leading axis of output and is NEVER contracted.
            out_lbls = nd.attrs["output"]
            in_lbls_list = nd.attrs["labels"]
            idx_ax = _leading_sym_axis(sym_shapes[idx], node_sym)
            if not out_lbls or idx_ax is None:
                return False
            out_lbl_set = set(out_lbls)
            out_ax_lbl = out_lbls[idx_ax]
            saw_out_ax_node = False
            for ch, lbls in zip(plan.steps[idx].inputs, in_lbls_list, strict=True):
                cs = sym_shapes[ch]
                if not all(d.is_static for d in cs) and (
                    _leading_sym_axis(cs, node_sym) is None
                ):
                    return False
                for lbl, dim in zip(lbls, cs, strict=True):
                    if lbl == out_ax_lbl and dim.sym == node_sym:
                        saw_out_ax_node = True
                    if lbl not in out_lbl_set and not dim.is_static:
                        return False
            if not saw_out_ax_node:
                return False
        if nd.op == "sampled_contract":
            if int(_sym_product(sym_shapes[idx]).factor) > 4096:
                return False
            if _leading_sym_axis(sym_shapes[idx], node_sym) is None:
                return False
            s0_sc = sym_shapes[plan.steps[idx].inputs[0]]
            s1_sc = sym_shapes[plan.steps[idx].inputs[1]]
            if not (
                s0_sc[-2].is_static
                and s0_sc[-1].is_static
                and s1_sc[-2].is_static
                and s1_sc[-1].is_static
            ):
                return False
        # Verify every non-virtual input is either static or leading node_sym
        # (except the indexed source table of runtime_indexed_select, validated above).
        for inp_pos, ch in enumerate(plan.steps[idx].inputs):
            if inp_pos == 0 and nd.op == "runtime_indexed_select":
                continue
            if plan.steps[ch].virtual:
                continue
            cs = sym_shapes[ch]
            if not all(d.is_static for d in cs) and (
                _leading_sym_axis(cs, node_sym) is None
            ):
                return False
    return True


def _is_pure_vec_ew_step(
    plan: typing.Any,
    i: int,
    sym_shapes: list[tuple[SymDim, ...]],
    width: int,
    node_sym: str,
) -> bool:
    """Return True if step ``i`` (and its virtual tree) is pure elementwise on ``(node_sym, width)``."""
    allowed_ops = (
        "add",
        "multiply",
        "divide",
        "scaled_bilinear",
        "exp",
        "expm1",
        "sqrt",
        "tanh",
        "sin",
        "cos",
        "log",
        "log1p",
        "power",
        "stop_gradient",
        "floor",
        "round",
        "where",
        "broadcast",
        "reshape",
        "cast",
        "logical_and",
        "logical_or",
        "logical_not",
        "equal",
        "not_equal",
        "less",
        "less_equal",
        "greater",
        "greater_equal",
        "slice",
        "concat",
        "runtime_indexed_select",
    )
    if plan.steps[i].node.spec.dtype not in ("float32", "bool"):
        return False
    if _sym_product(sym_shapes[i]) != SymDim(node_sym, width):
        return False
    # Walk virtual deps without descending into `inputs[0]` (the cross-symbol
    # source table) of `runtime_indexed_select`, which is validated separately.
    vec_visit: list[int] = []
    vec_seen: set[int] = set()
    vec_stack = [i]
    while vec_stack:
        cur = vec_stack.pop()
        if cur in vec_seen:
            continue
        vec_seen.add(cur)
        vec_visit.append(cur)
        cur_st = plan.steps[cur]
        for inp_pos, ch in enumerate(cur_st.inputs):
            if inp_pos == 0 and cur_st.node.op == "runtime_indexed_select":
                continue
            if plan.steps[ch].virtual:
                vec_stack.append(ch)
    for idx in vec_visit:
        st = plan.steps[idx]
        nd = st.node
        if nd.op not in allowed_ops:
            return False
        if nd.spec.dtype not in ("float32", "bool", "int32", "int64"):
            return False
        if nd.op == "runtime_indexed_select":
            if _leading_sym_axis(sym_shapes[idx], node_sym) is None:
                return False
            src_step_sel = st.inputs[0]
            src_s = sym_shapes[src_step_sel]
            sel_axes = set(nd.attrs["axes"])
            if not all(d.is_static for d in src_s):
                if any(
                    not d.is_static and ax not in sel_axes for ax, d in enumerate(src_s)
                ):
                    return False
                if any(d.sym == node_sym for d in src_s):
                    return False
                if plan.steps[src_step_sel].virtual:
                    for v_dep in (
                        src_step_sel,
                        *_collect_virtual_deps(plan, src_step_sel),
                    ):
                        for v_ch in plan.steps[v_dep].inputs:
                            if not plan.steps[v_ch].virtual and any(
                                d.sym == node_sym for d in sym_shapes[v_ch]
                            ):
                                return False
            if any(sym_shapes[m] != (SymDim(node_sym, 1),) for m in st.inputs[1:]):
                return False
            continue
        if nd.op == "slice":
            ch = st.inputs[0]
            src_s = sym_shapes[ch]
            ranges_s = nd.attrs["ranges"]
            src_nd_shape = plan.steps[ch].node.spec.shape
            sym_ax_sl = _leading_sym_axis(src_s, node_sym)
            if (
                sym_ax_sl is None
                or len(ranges_s) <= sym_ax_sl + 1
                or not all(d.is_static for d in src_s[sym_ax_sl + 1 :])
                or any(
                    ranges_s[k] != (0, src_nd_shape[k]) for k in range(sym_ax_sl + 1)
                )
                or any(
                    ranges_s[k] != (0, src_nd_shape[k])
                    for k in range(sym_ax_sl + 2, len(ranges_s))
                )
            ):
                return False
            continue
        if nd.op == "concat":
            ax_c = int(nd.attrs["axis"])
            sym_ax_cc = _leading_sym_axis(sym_shapes[idx], node_sym)
            if sym_ax_cc is None or ax_c <= sym_ax_cc:
                return False
            for ch in st.inputs:
                cs = sym_shapes[ch]
                if (
                    _leading_sym_axis(cs, node_sym) != sym_ax_cc
                    or not all(d.is_static for d in cs[sym_ax_cc + 1 :])
                    or not cs[ax_c].is_static
                ):
                    return False
            continue
        for ch in st.inputs:
            if plan.steps[ch].virtual:
                continue
            cs = sym_shapes[ch]
            p = _sym_product(cs)
            if p.is_static:
                continue
            if p not in (SymDim(node_sym, width), SymDim(node_sym, 1)):
                return False
    return True


def _pack_smem_intervals(
    steps: typing.Sequence[int],
    plan: typing.Any,
    sym_shapes: typing.Sequence[tuple[SymDim, ...]],
    external_outputs: frozenset[int],
    *,
    align: int = 4,
    step_dep_overrides: typing.Mapping[int, tuple[int, ...]] | None = None,
    no_inline_steps: frozenset[int] = frozenset(),
) -> tuple[dict[int, int], int, frozenset[int], frozenset[int]]:
    """Greedy first-fit interval packer for per-node SMEM float slots.

    Supports zero-copy ``reshape``/``stop_gradient`` aliasing and zero-SMEM
    inlining of pure ``transpose`` and single-use contiguous-slice ``scatter_add``
    steps directly into their consumers' SMEM read expressions.
    """
    last_pos = {s: idx for idx, s in enumerate(steps)}

    def _eff_nonvirt_inputs(step_i: int) -> tuple[int, ...]:
        if step_dep_overrides and step_i in step_dep_overrides:
            out_d: list[int] = []
            for ch in step_dep_overrides[step_i]:
                if not plan.steps[ch].virtual:
                    out_d.append(ch)
                else:
                    for dv in (ch, *_collect_virtual_deps(plan, ch)):
                        for ch_v in plan.steps[dv].inputs:
                            if not plan.steps[ch_v].virtual:
                                out_d.append(ch_v)
            return tuple(out_d)
        out_d = []
        for d in (step_i, *_collect_virtual_deps(plan, step_i)):
            for ch in plan.steps[d].inputs:
                if not plan.steps[ch].virtual:
                    out_d.append(ch)
        return tuple(out_d)

    # Count direct/virtual-mediated uses of every step inside `steps`.
    use_count: dict[int, int] = {s: 0 for s in steps}
    for s in steps:
        seen_in_s: set[int] = set()
        for ch in _eff_nonvirt_inputs(s):
            if ch in last_pos and ch not in seen_in_s:
                seen_in_s.add(ch)
                use_count[ch] += 1

    # Identify zero-copy reshape/stop_gradient aliases and inlineable pure index-view
    # (transpose/reshape/slice/broadcast/stop_gradient), single-use contiguous-slice
    # scatter_add, or tiny cheap elementwise steps within SMEM.
    # (Note: intentionally exclude `concat` because inlining concat into contraction loops
    # extends both inputs' SMEM lifetimes and duplicates branches inside inner loops.)
    pure_view_ops = frozenset(
        ("reshape", "transpose", "slice", "broadcast", "stop_gradient")
    )
    cheap_ew_ops = frozenset(("add", "subtract", "multiply", "neg", "scale"))

    def _is_pure_smem_view(step_i: int, depth: int = 0) -> bool:
        """Return True if step_i is a pure single-input index-view chain rooted inside `last_pos`."""
        if depth > 6:
            return False
        st_c = plan.steps[step_i]
        op_c = st_c.node.op
        if op_c not in pure_view_ops or len(st_c.inputs) != 1:
            return False
        src_c = st_c.inputs[0]
        if not plan.steps[src_c].virtual:
            return src_c in last_pos
        return _is_pure_smem_view(src_c, depth + 1)

    def _is_tiny_inline_ew(step_i: int) -> bool:
        """Return True for tiny (<=4 floats, <=2 uses) cheap EW ops on SMEM/const inputs."""
        st_c = plan.steps[step_i]
        if st_c.node.op not in cheap_ew_ops or use_count.get(step_i, 0) > 2:
            return False
        sz_c = int(_sym_product(sym_shapes[step_i]).factor)
        if sz_c > 4:
            return False
        for ch_c in st_c.inputs:
            if plan.steps[ch_c].node.op == "constant":
                continue
            if plan.steps[ch_c].virtual:
                if not _is_pure_smem_view(ch_c):
                    return False
            elif ch_c not in last_pos or ch_c in inline_steps:
                return False
        return True

    # Track direct consumers inside `steps` for safe single-use gather inlining.
    single_consumer_map: dict[int, int] = {}
    for s_c in steps:
        for ch_c in _eff_nonvirt_inputs(s_c):
            if ch_c in last_pos:
                single_consumer_map[ch_c] = s_c

    inline_gather_consumer_ops = frozenset(
        (
            "add",
            "multiply",
            "divide",
            "scaled_bilinear",
            "where",
            "cast",
            "neg",
            "abs",
            "exp",
            "expm1",
            "log",
            "log1p",
            "sqrt",
            "tanh",
            "sin",
            "cos",
            "atan2",
        )
    )

    alias_root: dict[int, int] = {}
    inline_steps: set[int] = set()
    for s in steps:
        if s in external_outputs or s in no_inline_steps:
            continue
        st = plan.steps[s]
        op = st.node.op
        if op in ("reshape", "stop_gradient") and len(st.inputs) == 1:
            src = st.inputs[0]
            if (
                not plan.steps[src].virtual
                and src in last_pos
                and src not in inline_steps
            ):
                alias_root[s] = alias_root.get(src, src)
            elif _is_pure_smem_view(s):
                inline_steps.add(s)
        elif op in pure_view_ops:
            if _is_pure_smem_view(s):
                inline_steps.add(s)
        elif op == "scatter_add" and use_count.get(s, 0) == 1:
            positions = st.node.attrs.get("positions")
            if positions and positions == tuple(
                range(positions[0], positions[0] + len(positions))
            ):
                inline_steps.add(s)
        elif (
            op == "runtime_indexed_select"
            and use_count.get(s, 0) == 1
            and s in single_consumer_map
            and plan.steps[single_consumer_map[s]].node.op in inline_gather_consumer_ops
            and _sym_product(sym_shapes[single_consumer_map[s]])
            == _sym_product(sym_shapes[s])
        ):
            # Single-use cross-symbol gather fed directly into a same-width
            # elementwise op (e.g. h_src + h_dst): inline into the consumer to
            # avoid allocating redundant wide SMEM buffers and halving occupancy.
            inline_steps.add(s)
        elif _is_tiny_inline_ew(s):
            inline_steps.add(s)

    # Compute internal last use index within `steps`, transitively propagating
    # consumer positions back through virtuals, alias_root, and inline_steps so
    # backing SMEM slots are never freed while an alias or inline view is live!
    internal_last: dict[int, int] = {}

    def _mark_deps(step_i: int, pos: int) -> None:
        stack = [step_i]
        visited: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            for ch in _eff_nonvirt_inputs(cur):
                if ch not in last_pos:
                    continue
                if ch in inline_steps:
                    stack.append(ch)
                else:
                    r = alias_root.get(ch, ch)
                    internal_last[r] = max(internal_last.get(r, 0), pos)

    for pos, s in enumerate(steps):
        if s in alias_root or s in inline_steps:
            continue
        if int(_sym_product(sym_shapes[s]).factor) == 0:
            continue
        _mark_deps(s, pos)

    intervals: list[ArenaInterval[int]] = []
    for pos, s in enumerate(steps):
        if s in inline_steps or s in alias_root:
            continue
        # If `s` is ONLY an external output and never read by a later step inside
        # this region, it writes directly to HBM and needs zero SMEM!
        if s in external_outputs and s not in internal_last:
            continue
        sz = int(_sym_product(sym_shapes[s]).factor)
        if sz == 0:
            continue
        # Align to `align` floats (4 for warp-cooperative SMEM, 1 for register-local scalar rows).
        aligned_sz = (sz + align - 1) & ~(align - 1) if align > 1 else sz
        intervals.append(
            ArenaInterval(
                key=s,
                aligned_bytes=aligned_sz,
                first_phase=pos,
                last_phase=max(pos, internal_last.get(s, pos)),
            )
        )

    packed = pack_arena_intervals(intervals, alignment=max(1, align))
    offsets: dict[int, int] = dict(packed.offsets)
    for s in steps:
        if s in alias_root:
            root = alias_root[s]
            if root in offsets:
                offsets[s] = offsets[root]

    return (
        offsets,
        packed.total_bytes,
        frozenset(s for s in alias_root if s in offsets),
        frozenset(inline_steps),
    )


def _plan_node_local_regions(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    uniform_constants: typing.Mapping[int, typing.Any],
    absorbed: frozenset[int],
    gemm_steps: frozenset[int],
    node_sym: str,
    *,
    barriers: frozenset[int] = frozenset(),
    force_materialize: frozenset[int] = frozenset(),
    absorbed_boundary_inputs: frozenset[int] | None = None,
    max_smem_floats: int = 2560,
    step_dep_overrides: typing.Mapping[int, tuple[int, ...]] | None = None,
    no_inline_steps: frozenset[int] = frozenset(),
    inline_mma_steps: frozenset[int] = frozenset(),
    inline_mma_max_smem_floats: int = 0,
    inline_mma_single_max_smem_floats: int = 0,
) -> list[_NodeLocalRegion]:
    """Partition maximal contiguous node-local step chains into fused GPU regions."""
    eligible = [
        (i in inline_mma_steps)
        or _is_node_local_step(
            plan, i, sym_shapes, uniform_constants, absorbed, gemm_steps, node_sym
        )
        for i in range(len(plan.steps))
    ]
    output_steps = {idx for _, idx in plan.outputs}

    # Precompute consumers of every materialized step (through virtual wrappers),
    # including virtual steps forced to materialize for BSS / external bindings.
    consumers: dict[int, set[int]] = {i: set() for i in range(len(plan.steps))}
    for i, st in enumerate(plan.steps):
        if (
            (st.virtual and i not in force_materialize)
            or i in absorbed
            or i in uniform_constants
        ):
            continue
        if step_dep_overrides and i in step_dep_overrides:
            for ch in step_dep_overrides[i]:
                if not plan.steps[ch].virtual:
                    consumers[ch].add(i)
                else:
                    for dv in (ch, *_collect_virtual_deps(plan, ch)):
                        for ch_v in plan.steps[dv].inputs:
                            if not plan.steps[ch_v].virtual:
                                consumers[ch_v].add(i)
        else:
            for d in (i, *_collect_virtual_deps(plan, i)):
                for ch in plan.steps[d].inputs:
                    if not plan.steps[ch].virtual:
                        consumers[ch].add(i)

    # Mark externally-consumed steps (model outputs, forced-materialized boundary
    # tensors, and live inputs of absorbed subgraphs). When the caller provides
    # exact `absorbed_boundary_inputs` for fused kernels (CSR edge / fused MLP / BSS),
    # avoid forcing dead internal intermediates of absorbed subgraphs to HBM.
    external_forced: set[int] = set(output_steps) | set(force_materialize)
    if absorbed_boundary_inputs is not None:
        external_forced.update(absorbed_boundary_inputs)
        for i in force_materialize:
            if plan.steps[i].virtual:
                for d in (i, *_collect_virtual_deps(plan, i)):
                    for ch in plan.steps[d].inputs:
                        if not plan.steps[ch].virtual and ch not in absorbed:
                            external_forced.add(ch)
    else:
        for i in absorbed | force_materialize:
            for d in (i, *_collect_virtual_deps(plan, i)):
                for ch in plan.steps[d].inputs:
                    if not plan.steps[ch].virtual and ch not in absorbed:
                        external_forced.add(ch)

    regions: list[_NodeLocalRegion] = []
    cur_chain: list[int] = []

    def _finalize(chain: list[int]) -> None:
        if not chain:
            return
        # Split into sub-regions if SMEM exceeds max_smem_floats or to separate
        # pure vectorized elementwise chains from contraction chains.
        sub_chains: list[list[int]] = []
        idx = 0
        while idx < len(chain):
            # Try growing a pure vectorized elementwise chain first when width%4==0
            # (only split single-step EW off SMEM when width >= 192 or chain length >= 2,
            # keeping 1-step descriptor normalization/de-normalization fused into SMEM!).
            s0 = chain[idx]
            w0 = int(_sym_product(sym_shapes[s0]).factor)
            if (
                s0 not in inline_mma_steps
                and w0 >= 16
                and (w0 % 4 == 0)
                and _is_pure_vec_ew_step(plan, s0, sym_shapes, w0, node_sym)
            ):
                ew_group = [s0]
                j = idx + 1
                while (
                    j < len(chain)
                    and chain[j] not in inline_mma_steps
                    and _is_pure_vec_ew_step(plan, chain[j], sym_shapes, w0, node_sym)
                ):
                    ew_group.append(chain[j])
                    j += 1
                tail_set = set(chain[j:])
                split_extra_writes = any(
                    s not in external_forced
                    and any(u in tail_set for u in consumers[s])
                    for s in ew_group
                )
                if j == len(chain) or (
                    not split_extra_writes and (len(ew_group) >= 2 or w0 >= 192)
                ):
                    sub_chains.append(ew_group)
                    idx = j
                    continue
            # Otherwise grow a general SMEM region up to max_smem_floats.
            grp = [s0]
            j = idx + 1
            while j < len(chain):
                sj = chain[j]
                wj = int(_sym_product(sym_shapes[sj]).factor)
                # Break before a multi-step wide pure-elementwise chain (e.g. fitting MLP silu)
                # so it gets the 128-bit float4 kernel, while keeping 1-step normalizations
                # (e.g. width 144) fused inside the SMEM subgraph to avoid HBM round-trips.
                if (
                    sj not in inline_mma_steps
                    and wj >= 128
                    and (wj % 4 == 0)
                    and _is_pure_vec_ew_step(plan, sj, sym_shapes, wj, node_sym)
                    and (
                        j + 1 < len(chain)
                        and chain[j + 1] not in inline_mma_steps
                        and _is_pure_vec_ew_step(
                            plan, chain[j + 1], sym_shapes, wj, node_sym
                        )
                    )
                ):
                    break
                cand = grp + [sj]
                cand_set = set(cand)
                cand_ext = frozenset(
                    s
                    for s in cand
                    if s in external_forced
                    or any(u not in cand_set for u in consumers[s])
                )
                _, smem_sz, _, _ = _pack_smem_intervals(
                    cand,
                    plan,
                    sym_shapes,
                    cand_ext,
                    step_dep_overrides=step_dep_overrides,
                    no_inline_steps=no_inline_steps,
                )
                cand_has_mma = any(s in inline_mma_steps for s in cand)
                smem_cap = (
                    inline_mma_max_smem_floats
                    if (cand_has_mma and inline_mma_max_smem_floats > 0)
                    else max_smem_floats
                )
                if smem_sz > smem_cap:
                    break
                grp = cand
                j += 1
            sub_chains.append(grp)
            idx = j

        for grp in sub_chains:
            # Strip unfused leading/trailing inline MMA steps that have neither
            # an internal NodeLocal producer nor an internal NodeLocal consumer
            # (standalone GEMMs belong to cuBLAS; inline MMA only pays off when
            # it eliminates at least one intermediate HBM round-trip).
            if inline_mma_steps and any(s in inline_mma_steps for s in grp):
                # Keep an inline MMA step iff it participates in at least one
                # internal dependency edge within `grp` AND `grp` contains at
                # least one non-MMA NodeLocal step.
                g_non_mma = {
                    s
                    for s in grp
                    if s not in inline_mma_steps
                    and plan.steps[s].node.op
                    not in ("reshape", "transpose", "slice", "stop_gradient")
                }
                if not g_non_mma:
                    continue
                g_set_all = set(grp)
                keep_mma: set[int] = set()
                for s_k in grp:
                    if s_k not in inline_mma_steps:
                        continue
                    deps_k = (
                        step_dep_overrides[s_k]
                        if (step_dep_overrides and s_k in step_dep_overrides)
                        else ()
                    )
                    has_int_prod = any(d in g_set_all for d in deps_k)
                    has_int_cons = any(u in g_set_all for u in consumers[s_k])
                    if has_int_prod or has_int_cons:
                        keep_mma.add(s_k)
                if len(keep_mma) < sum(1 for s in grp if s in inline_mma_steps):
                    # Split around any dropped unfused MMA step to preserve causality.
                    cur_sub: list[int] = []
                    for s_k in grp:
                        if s_k in inline_mma_steps and s_k not in keep_mma:
                            if cur_sub:
                                sub_chains.append(cur_sub)
                                cur_sub = []
                        else:
                            cur_sub.append(s_k)
                    if cur_sub:
                        sub_chains.append(cur_sub)
                    continue
                # Verify SMEM budget for the finalized inline-MMA group.
                _lim_mma_smf = (
                    inline_mma_single_max_smem_floats
                    if (len(keep_mma) == 1 and inline_mma_single_max_smem_floats > 0)
                    else inline_mma_max_smem_floats
                )
                if _lim_mma_smf > 0:
                    g_ext_chk = frozenset(
                        s
                        for s in grp
                        if s in external_forced
                        or any(u not in g_set_all for u in consumers[s])
                    )
                    _, sm_chk, _, _ = _pack_smem_intervals(
                        grp,
                        plan,
                        sym_shapes,
                        g_ext_chk,
                        step_dep_overrides=step_dep_overrides,
                        no_inline_steps=no_inline_steps,
                    )
                    if sm_chk > _lim_mma_smf:
                        # Split around every inline MMA step to preserve causality.
                        cur_sub = []
                        for s_k in grp:
                            if s_k in inline_mma_steps:
                                if cur_sub:
                                    sub_chains.append(cur_sub)
                                    cur_sub = []
                            else:
                                cur_sub.append(s_k)
                        if cur_sub:
                            sub_chains.append(cur_sub)
                        continue
            # Keep single-step regions for pure vec_ew (128-bit float4 loads/stores)
            # or 3D batched matmuls (warp-cooperative register-tiled Path A/B).
            w0 = int(_sym_product(sym_shapes[grp[0]]).factor)
            is_ew = (
                not any(s in inline_mma_steps for s in grp)
                and w0 >= 16
                and (w0 % 4 == 0)
                and all(
                    _is_pure_vec_ew_step(plan, s, sym_shapes, w0, node_sym) for s in grp
                )
            )
            is_warp_matmul = len(grp) == 1 and (
                (
                    plan.steps[grp[0]].node.op == "einsum"
                    and len(plan.steps[grp[0]].inputs) == 2
                    and len(sym_shapes[grp[0]]) == 3
                    and w0 >= 64
                )
                or (
                    plan.steps[grp[0]].node.op == "sampled_contract"
                    and len(plan.steps[grp[0]].inputs) == 2
                    and len(sym_shapes[grp[0]]) == 2
                )
            )
            if len(grp) == 1 and not is_ew and not is_warp_matmul:
                continue
            grp_set = set(grp)
            ext_out = frozenset(
                s
                for s in grp
                if s in external_forced or any(u not in grp_set for u in consumers[s])
            )
            if is_ew:
                # For pure vec_ew, every element is independent across channels -> 0 SMEM!
                regions.append(
                    _NodeLocalRegion(
                        region_id=len(regions),
                        steps=tuple(grp),
                        external_outputs=ext_out,
                        smem_offsets={},
                        smem_floats=0,
                        is_vec_ew=True,
                        vec_width=w0,
                        sym_name=node_sym,
                    )
                )
            else:
                smem_offs, smem_floats, smem_aliases, smem_inlines = (
                    _pack_smem_intervals(
                        grp,
                        plan,
                        sym_shapes,
                        ext_out,
                        step_dep_overrides=step_dep_overrides,
                        no_inline_steps=no_inline_steps,
                    )
                )
                regions.append(
                    _NodeLocalRegion(
                        region_id=len(regions),
                        steps=tuple(grp),
                        external_outputs=ext_out,
                        smem_offsets=smem_offs,
                        smem_floats=smem_floats,
                        is_vec_ew=False,
                        vec_width=0,
                        sym_name=node_sym,
                        smem_aliases=smem_aliases,
                        smem_inlines=smem_inlines,
                    )
                )

    _HARD_CHAIN_BREAK_OPS = frozenset(
        (
            "runtime_indexed_scatter_add",
            "runtime_indexed_max",
            "runtime_cartesian_scatter_add",
            "runtime_segment_sum",
            "runtime_segment_broadcast",
            "grouped_einsum",
            "cholesky",
            "triangular_solve",
            "solve",
            "eigh_values",
            "eigh_vectors",
            "conv_nd",
            "conv_nd_transpose",
            "fft",
            "ifft",
        )
    )
    skipped_since_last = False
    for i, st in enumerate(plan.steps):
        if i in barriers or (i in gemm_steps and i not in inline_mma_steps):
            _finalize(cur_chain)
            cur_chain = []
            skipped_since_last = False
            continue
        if st.virtual or i in absorbed or i in uniform_constants:
            continue
        if st.node.op in ("input", "constant"):
            continue
        if eligible[i]:
            # Causal invariant: a fused NodeLocal kernel launches at cur_chain[0].
            # Never fuse step `i` into cur_chain if `i` depends on any non-virtual
            # step produced at or after cur_chain[0] that is NOT already in cur_chain
            # (e.g. an interleaved row_dot, GEMM, or absorbed kernel launch).
            if cur_chain:
                chain_start = cur_chain[0]
                chain_set = set(cur_chain)
                breaks_causal = False
                reads_chain = False
                deps_causal = (
                    step_dep_overrides[i]
                    if (
                        i in inline_mma_steps
                        and step_dep_overrides
                        and i in step_dep_overrides
                    )
                    else tuple(
                        ch
                        for d in (i, *_collect_virtual_deps(plan, i))
                        for ch in plan.steps[d].inputs
                        if not plan.steps[ch].virtual
                    )
                )
                for ch in deps_causal:
                    if ch in chain_set:
                        reads_chain = True
                    elif (
                        ch not in uniform_constants
                        and plan.steps[ch].node.op not in ("input", "constant")
                        and ch >= chain_start
                    ):
                        breaks_causal = True
                        break
                # When unrelated non-eligible steps (e.g. interleaved ops on another
                # dynamic symbol) appeared since the previous chain step, fuse `i`
                # across them only if `i` directly consumes `cur_chain` (eliminating
                # the intermediate HBM round-trip without pulling unrelated future
                # work ahead of its consumers).
                if breaks_causal or (skipped_since_last and not reads_chain):
                    _finalize(cur_chain)
                    cur_chain = []
            cur_chain.append(i)
            skipped_since_last = False
        else:
            # Cross-symbol scatters/solvers or steps on the SAME symbol (e.g. fp64
            # casts or wide contractions) remain hard boundaries; unrelated steps on
            # other symbols / static metadata may be bridged for producer-consumer
            # fusion within a bounded window.
            is_same_sym = _leading_sym_axis(sym_shapes[i], node_sym) is not None
            if (
                st.node.op in _HARD_CHAIN_BREAK_OPS
                or is_same_sym
                or (cur_chain and (i - cur_chain[-1]) > 48)
            ):
                _finalize(cur_chain)
                cur_chain = []
                skipped_since_last = False
            elif cur_chain:
                skipped_since_last = True
    _finalize(cur_chain)
    return regions
