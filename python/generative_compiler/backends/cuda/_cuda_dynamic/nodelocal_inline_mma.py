"""Inline static-weight Tensor-Core MMA absorption for NodeLocal CUDA kernels.

Allows compact static-weight per-node linear maps ``(S, K) @ (K, N)`` and
multi-subrow ``(S, r, K) @ (K, N)`` (``r <= 2``, ``K, N <= 96``) to be absorbed
directly into surrounding ``NodeLocal`` regions on dynamic symbol ``S`` when
``gemm_precision`` is low-precision (``bf16`` / ``fp16``) on ``sm_80+``.

Rather than terminating a ``NodeLocal`` region at every small linear projection
and materializing wide intermediate activations to HBM for standalone cuBLAS
launches, the absorbed region executes ``BM = 16`` nodes per 256-thread CTA
(8 warps, 2 nodes/warp for normal ``NodeLocal`` segments) and lowers each
absorbed linear map in-place via ``mma.sync.aligned.m16n8k16`` over K-tiled
``BK = 32`` shared-memory tiles derived from :class:`CudaTargetInfo` budgets.
"""

from __future__ import annotations

import dataclasses
import typing

from ....ir.dynamic_symbolic import SymDim, _sym_product

if typing.TYPE_CHECKING:
    from ....common.cuda_target import CudaTargetInfo


@dataclasses.dataclass(frozen=True)
class InlineMmaBudget:
    """Target-derived SMEM and dimension limits for inline NodeLocal MMA."""

    supported: bool
    bm: int
    threads: int
    bk: int
    max_k: int
    max_n: int
    max_r: int
    max_rkn: int
    cta_smem_bytes: int
    single_gemm_cta_smem_bytes: int
    target_ctas: int

    @classmethod
    def from_target(cls, target: CudaTargetInfo) -> InlineMmaBudget:
        """Derive inline-MMA CTA budgets from ``CudaTargetInfo`` limits."""
        sm_major = int(getattr(target, "compute_capability_major", 8))
        smem_blk = int(getattr(target, "shared_memory_per_block", 49152))
        smem_sm = int(getattr(target, "shared_memory_per_sm", 102400))
        max_blk_sm = max(1, int(getattr(target, "maximum_blocks_per_sm", 16)))
        # Sustain >= 4 resident 256-thread CTAs per SM (>= 67% warp occupancy on
        # sm_120) for multi-GEMM fused regions and >= 5 CTAs/SM for single-GEMM
        # absorption so a lone GEMM never degrades a wide NodeLocal kernel's
        # occupancy. Cap r*K*N <= 4096 so high-intensity 2x64x64 GEMMs remain
        # on cuBLAS where larger BM tiles amortize weight traffic.
        target_ctas = min(4, max_blk_sm)
        single_ctas = min(5, max_blk_sm)
        cta_smem = min(smem_blk, smem_sm // target_ctas)
        single_cta_smem = min(smem_blk, smem_sm // single_ctas)
        return cls(
            supported=sm_major >= 8 and cta_smem >= 16384,
            bm=16,
            threads=256,
            bk=32,
            max_k=64,
            max_n=64,
            max_r=2,
            max_rkn=4096,
            cta_smem_bytes=cta_smem,
            single_gemm_cta_smem_bytes=single_cta_smem,
            target_ctas=target_ctas,
        )

    def mma_scratch_bytes(self, max_r_reg: int, max_n_pad_reg: int) -> int:
        """Byte size of K-tiled BF16/FP16 ``sm_mma_a`` + ``sm_mma_w`` buffers."""
        a_elems = max_r_reg * self.bm * (self.bk + 8)
        w_elems = self.bk * (max_n_pad_reg + 8)
        return (a_elems + w_elems) * 2

    def max_smem_floats_for(
        self, max_r_reg: int, max_n_pad_reg: int, *, single_gemm: bool = False
    ) -> int:
        """Maximum per-node FP32 ``sm_all[BM][smem_f]`` width fitting CTA SMEM."""
        cta_bytes = (
            self.single_gemm_cta_smem_bytes if single_gemm else self.cta_smem_bytes
        )
        avail = cta_bytes - self.mma_scratch_bytes(max_r_reg, max_n_pad_reg) - 256
        if avail <= 0:
            return 0
        return avail // (self.bm * 4)


@dataclasses.dataclass(frozen=True)
class InlineMmaGemmSpec:
    """Matched compact static-weight GEMM eligible for inline NodeLocal MMA."""

    gemm_step: int
    sym_name: str
    a_step: int
    a_base_step: int
    a_col_lo: int
    a_src_w: int
    b_step: int
    r_sub: int
    k_dim: int
    n_dim: int
    trans_b: bool
    alpha: float

    @property
    def k_pad(self) -> int:
        return ((self.k_dim + 15) // 16) * 16

    @property
    def n_pad(self) -> int:
        return ((self.n_dim + 15) // 16) * 16


def unwrap_inline_a_operand(
    plan: typing.Any,
    a_step: int,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_name: str,
    *,
    r_sub: int,
    k_dim: int,
    allow_strided_slice: bool = False,
) -> tuple[int, int, int, int] | None:
    """Unwrap virtual views / slices to ``(base, col_lo, src_w, sub_stride)``.

    When ``allow_strided_slice=False``, requires a single contiguous column span
    of width ``k_dim`` (with ``r_sub == 1`` and ``sub_stride == k_dim``). When
    ``allow_strided_slice=True``, also allows inner-axis slices across ``r_sub``
    subrows addressable as ``col_lo + p * sub_stride + k``.
    """
    cur = a_step
    col_lo = 0
    sub_stride = k_dim
    strided_sliced = False
    while plan.steps[cur].virtual:
        st = plan.steps[cur]
        op = st.node.op
        if op in ("reshape", "stop_gradient") and len(st.inputs) == 1:
            if strided_sliced and op == "reshape":
                # Keep reshape-over-strided-slice conservative unless inner layout is preserved.
                return None
            cur = st.inputs[0]
            continue
        if op == "transpose" and len(st.inputs) == 1:
            src_sh = sym_shapes[st.inputs[0]]
            axes = tuple(st.node.attrs["axes"])
            # Allow transpose only when non-unit dimensions keep identical order.
            non_unit_in = [
                ax
                for ax, d in enumerate(src_sh)
                if not (d.is_static and int(d.factor) == 1)
            ]
            non_unit_out = [
                ax
                for ax in axes
                if not (src_sh[ax].is_static and int(src_sh[ax].factor) == 1)
            ]
            if non_unit_in == non_unit_out:
                cur = st.inputs[0]
                continue
            return None
        if op == "slice" and len(st.inputs) == 1:
            if strided_sliced:
                return None
            src = st.inputs[0]
            src_sh = sym_shapes[src]
            ranges = tuple(st.node.attrs["ranges"])
            if len(ranges) != len(src_sh):
                return None
            # Find the leading dynamic axis; all preceding axes must be unit-1.
            dyn_ax = -1
            for ax, d in enumerate(src_sh):
                if d.sym == sym_name and int(d.factor) == 1:
                    dyn_ax = ax
                    break
                if not (d.is_static and int(d.factor) == 1):
                    return None
            if dyn_ax < 0:
                return None
            # Dynamic axis must not be sliced; after it, allow at most one
            # non-full slice axis.
            if ranges[dyn_ax][0] != 0 or ranges[dyn_ax][1] != int(
                plan.steps[src].node.spec.shape[dyn_ax]
            ):
                return None
            sl_ax = -1
            for ax in range(dyn_ax + 1, len(src_sh)):
                lo, hi = int(ranges[ax][0]), int(ranges[ax][1])
                ext = int(plan.steps[src].node.spec.shape[ax])
                if lo != 0 or hi != ext:
                    if sl_ax >= 0:
                        return None
                    sl_ax = ax
            if sl_ax >= 0:
                trailing_w = 1
                for ax in range(sl_ax + 1, len(src_sh)):
                    trailing_w *= int(plan.steps[src].node.spec.shape[ax])
                lo_s, hi_s = int(ranges[sl_ax][0]), int(ranges[sl_ax][1])
                if not allow_strided_slice:
                    col_lo += lo_s * trailing_w
                else:
                    outer_prod = 1
                    for ax in range(dyn_ax + 1, sl_ax):
                        outer_prod *= int(plan.steps[src].node.spec.shape[ax])
                    ext_s = int(plan.steps[src].node.spec.shape[sl_ax])
                    if outer_prod == 1:
                        col_lo += lo_s * trailing_w
                    elif (
                        r_sub > 1
                        and outer_prod == r_sub
                        and (hi_s - lo_s) * trailing_w == k_dim
                        and col_lo == 0
                    ):
                        col_lo = lo_s * trailing_w
                        sub_stride = ext_s * trailing_w
                        strided_sliced = True
                    else:
                        return None
            cur = src
            continue
        return None

    base_st = plan.steps[cur]
    if base_st.node.spec.dtype != "float32":
        return None
    sp_base = _sym_product(sym_shapes[cur])
    if sp_base.sym != sym_name:
        return None
    src_w = int(sp_base.factor)
    if col_lo < 0 or col_lo + (r_sub - 1) * sub_stride + k_dim > src_w:
        return None
    return cur, col_lo, src_w, sub_stride


def _unwrap_inline_a_operand(
    plan: typing.Any,
    a_step: int,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_name: str,
    expected_w: int,
) -> tuple[int, int, int] | None:
    """Unwrap virtual pure views / contiguous inner slices to ``(base, col_lo, src_w)``."""
    res = unwrap_inline_a_operand(
        plan,
        a_step,
        sym_shapes,
        sym_name,
        r_sub=1,
        k_dim=expected_w,
        allow_strided_slice=False,
    )
    if res is None:
        return None
    return res[0], res[1], res[2]


def match_inline_mma_gemms(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    is_dynamic_step: list[bool],
    unbatched_gemm_steps: frozenset[int] | set[int],
    *,
    budget: InlineMmaBudget,
    excluded_steps: frozenset[int],
    static_offsets: typing.Mapping[int, int],
    mutable_static_steps: frozenset[int] | set[int],
    sym_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None = None,
) -> dict[int, InlineMmaGemmSpec]:
    """Identify static-weight per-node GEMMs eligible for inline NodeLocal MMA.

    Restricts absorption to high-cardinality non-target dynamic symbols (e.g.
    edge axis ``E`` in graph workloads, or the sole dynamic symbol in dense
    workloads) where eliminating intermediate HBM round-trips yields large
    bandwidth savings while preserving cuBLAS on small ``N``-axis projections.
    """
    if not budget.supported:
        return {}
    idx_targets = set((index_target_symbols or {}).values())
    eligible_syms = (
        {s for s in sym_order if s not in idx_targets}
        if len(sym_order) > 1 and idx_targets
        else set(sym_order)
    )
    matched: dict[int, InlineMmaGemmSpec] = {}
    for g_step in sorted(unbatched_gemm_steps):
        if g_step in excluded_steps:
            continue
        st = plan.steps[g_step]
        if (
            st.virtual
            or st.node.op != "einsum"
            or len(st.inputs) != 2
            or st.node.spec.dtype != "float32"
            or not st.gemm
        ):
            continue
        in0, in1 = st.inputs
        if is_dynamic_step[in0] == is_dynamic_step[in1]:
            continue
        dyn_pos = 0 if is_dynamic_step[in0] else 1
        wt_pos = 1 - dyn_pos
        a_step = st.inputs[dyn_pos]
        b_step = st.inputs[wt_pos]
        lbls = st.node.attrs["labels"]
        dyn_lbls = tuple(lbls[dyn_pos])
        wt_lbls = tuple(lbls[wt_pos])
        out_lbls = tuple(st.node.attrs["output"])
        sh_a = sym_shapes[a_step]
        sh_b = sym_shapes[b_step]
        sh_o = sym_shapes[g_step]
        # Strip leading unit-1 batch axis `(1, M, K) @ (1, K, N) -> (1, M, N)`.
        if len(dyn_lbls) == 3 and len(wt_lbls) == 3 and len(out_lbls) == 3:
            if not (
                dyn_lbls[0] == wt_lbls[0] == out_lbls[0]
                and sh_a[0].is_static
                and int(sh_a[0].factor) == 1
                and sh_b[0].is_static
                and int(sh_b[0].factor) == 1
                and sh_o[0].is_static
                and int(sh_o[0].factor) == 1
            ):
                continue
            dyn_lbls = dyn_lbls[1:]
            wt_lbls = wt_lbls[1:]
            out_lbls = out_lbls[1:]
            sh_a = sh_a[1:]
            sh_b = sh_b[1:]
            sh_o = sh_o[1:]
        # Support 2D `(S*r, K) @ (K, N) -> (S*r, N)` and 3D `(S, r, K) @ (K, N) -> (S, r, N)`.
        if len(dyn_lbls) == 3 and len(wt_lbls) == 2 and len(out_lbls) == 3:
            if not (
                dyn_lbls[0] == out_lbls[0]
                and dyn_lbls[1] == out_lbls[1]
                and not sh_a[0].is_static
                and sh_a[0].sym is not None
                and int(sh_a[0].factor) == 1
                and sh_a[1].is_static
                and sh_o[0] == sh_a[0]
                and sh_o[1] == sh_a[1]
            ):
                continue
            sym_nm = sh_a[0].sym
            r_sub = int(sh_a[1].factor)
            k_lbl = dyn_lbls[2]
            n_lbl = out_lbls[2]
            k_d = sh_a[2]
            n_d = sh_o[2]
        elif len(dyn_lbls) == 2 and len(wt_lbls) == 2 and len(out_lbls) == 2:
            if not (
                dyn_lbls[0] == out_lbls[0]
                and not sh_a[0].is_static
                and sh_a[0].sym is not None
                and sh_o[0] == sh_a[0]
            ):
                continue
            sym_nm = sh_a[0].sym
            r_sub = int(sh_a[0].factor)
            k_lbl = dyn_lbls[1]
            n_lbl = out_lbls[1]
            k_d = sh_a[1]
            n_d = sh_o[1]
        else:
            continue
        if k_lbl in out_lbls or not (k_d.is_static and n_d.is_static):
            continue
        if wt_lbls == (k_lbl, n_lbl):
            trans_b = False
        elif wt_lbls == (n_lbl, k_lbl):
            trans_b = True
        else:
            continue
        if sym_nm not in eligible_syms or r_sub < 1 or r_sub > budget.max_r:
            continue
        k_val = int(k_d.factor)
        n_val = int(n_d.factor)
        if not (sh_b[0].is_static and sh_b[1].is_static):
            continue
        exp_b = (n_val, k_val) if trans_b else (k_val, n_val)
        if (int(sh_b[0].factor), int(sh_b[1].factor)) != exp_b:
            continue
        if (
            k_val < 8
            or k_val > budget.max_k
            or n_val < 8
            or n_val > budget.max_n
            or (trans_b and n_val > 16)
            or r_sub * k_val * n_val > budget.max_rkn
            or r_sub * k_val > 192
            or r_sub * n_val > 192
        ):
            continue
        if (
            is_dynamic_step[b_step]
            or b_step in mutable_static_steps
            or b_step not in static_offsets
            or plan.steps[b_step].node.spec.dtype != "float32"
        ):
            continue
        sp_out = _sym_product(sym_shapes[g_step])
        if sp_out.sym != sym_nm or int(sp_out.factor) != r_sub * n_val:
            continue
        unwrapped = _unwrap_inline_a_operand(
            plan, a_step, sym_shapes, sym_nm, r_sub * k_val
        )
        if unwrapped is None:
            continue
        a_base, a_col_lo, a_src_w = unwrapped
        coeff = tuple(int(x) for x in st.node.attrs.get("coefficient", (1, 1)))
        alpha = float(coeff[0]) / float(coeff[1])
        matched[g_step] = InlineMmaGemmSpec(
            gemm_step=g_step,
            sym_name=sym_nm,
            a_step=a_step,
            a_base_step=a_base,
            a_col_lo=a_col_lo,
            a_src_w=a_src_w,
            b_step=b_step,
            r_sub=r_sub,
            k_dim=k_val,
            n_dim=n_val,
            trans_b=trans_b,
            alpha=alpha,
        )
    return matched


def emit_inline_mma_step_code(
    spec: InlineMmaGemmSpec,
    *,
    prefix: str,
    use_bf16: bool,
    w16_off: int,
    a_smem_off: int | None,
    a_dyn_slot: int | None,
    a_is_lowp: bool,
    y_smem_off: int | None,
    y_dyn_slot: int | None,
    y_is_lowp: bool,
    use_dyn_offs_ptr: bool,
    smem_f: int,
    bk: int = 32,
) -> str:
    """Emit CTA-wide K-tiled ``mma.sync.aligned.m16n8k16`` code inside a BM=16 NodeLocal kernel.

    Assumes the enclosing kernel defines:
    - ``sm_all[16][smem_f]`` (``float``)
    - ``sm_mma_a`` (``lowp_ty[max_r * 16 * (bk + 8)]``)
    - ``sm_mma_w`` (``lowp_ty[bk * (max_n_pad + 8)]``)
    - ``fp16_weights_arena`` (``const uint8_t* __restrict__``)
    - ``tid``, ``warp_id``, ``l_lane``, ``blk_m0``, ``valid_m``
    """
    el_ty = "__nv_bfloat16" if use_bf16 else "__half"
    el2_ty = "__nv_bfloat162" if use_bf16 else "__half2"
    f_to_el = "__float2bfloat16" if use_bf16 else "__float2half_rn"
    f2_to_el2 = "__floats2bfloat162_rn" if use_bf16 else "__floats2half2_rn"
    k_val = spec.k_dim
    n_val = spec.n_dim
    r_sub = spec.r_sub
    k_pad = spec.k_pad
    n_pad = spec.n_pad
    n_pairs16 = n_pad // 16
    a_stride = bk + 8
    w_stride = n_pad + 8

    # Cooperative A tile load: [r_sub, 16, bk_cur] -> sm_mma_a.
    # Use vectorized 8-byte uint2 loads (4x BF16/FP16) for aligned HBM inputs
    # and 16-byte float4 reads -> 2x lowp2 writes for aligned SMEM inputs.
    if a_smem_off is not None:
        a_ptr_decl = ""
        if (k_val % 4) == 0 and ((a_smem_off + spec.a_col_lo) % 4) == 0:
            a_load_loop = f"""      const int bk_a4 = bk_cur >> 2;
      const int a_v4_tot = {r_sub * 16} * bk_a4;
      for (int idx = tid; idx < a_v4_tot; idx += 256) {{
        const int pr = idx / bk_a4;
        const int c4 = idx - pr * bk_a4;
        const int c = c4 << 2;
        const int p = pr >> 4;
        const int r = pr & 15;
        if (r < valid_m && (k0 + c) < {k_val}) {{
          const float4 fv = *reinterpret_cast<const float4*>(&sm_all[r][{a_smem_off + spec.a_col_lo} + p * {k_val} + k0 + c]);
          union {{ uint2 u; {el2_ty} v2[2]; }} av;
          av.v2[0] = {f2_to_el2}(fv.x, fv.y);
          av.v2[1] = {f2_to_el2}(fv.z, fv.w);
          *reinterpret_cast<uint2*>(&sm_mma_a[pr * {a_stride} + c]) = av.u;
        }} else {{
          *reinterpret_cast<uint2*>(&sm_mma_a[pr * {a_stride} + c]) = make_uint2(0u, 0u);
        }}
      }}"""
        else:
            a_elem_expr = f"{f_to_el}(sm_all[r][{a_smem_off + spec.a_col_lo} + p * {k_val} + k0 + c])"
            a_load_loop = f"""      const int a_tot = {r_sub * 16} * bk_cur;
      for (int idx = tid; idx < a_tot; idx += 256) {{
        const int pr = idx / bk_cur;
        const int c = idx - pr * bk_cur;
        const int p = pr >> 4;
        const int r = pr & 15;
        sm_mma_a[pr * {a_stride} + c] =
            (r < valid_m && (k0 + c) < {k_val}) ? {a_elem_expr} : {f_to_el}(0.0f);
      }}"""
    else:
        assert a_dyn_slot is not None
        off_a = (
            f"__ldg(dyn_offs + {a_dyn_slot})"
            if use_dyn_offs_ptr
            else f"dyn_off_{a_dyn_slot}"
        )
        if a_is_lowp:
            a_ptr_decl = (
                f"    const {el_ty}* __restrict__ a_src_p = "
                f"reinterpret_cast<const {el_ty}*>(dyn_arena + {off_a});\n"
            )
            if (
                (k_val % 4) == 0
                and (spec.a_src_w % 4) == 0
                and (spec.a_col_lo % 4) == 0
            ):
                a_src_v4 = spec.a_src_w // 4
                a_col_v4 = spec.a_col_lo // 4
                k_v4_a = k_val // 4
                a_load_loop = f"""      const int bk_a4 = bk_cur >> 2;
      const int a_v4_tot = {r_sub * 16} * bk_a4;
      const uint2* __restrict__ a_src_v4 = reinterpret_cast<const uint2*>(a_src_p);
      for (int idx = tid; idx < a_v4_tot; idx += 256) {{
        const int pr = idx / bk_a4;
        const int c4 = idx - pr * bk_a4;
        const int c = c4 << 2;
        const int p = pr >> 4;
        const int r = pr & 15;
        const uint2 av = (r < valid_m && (k0 + c) < {k_val})
            ? __ldg(a_src_v4 + static_cast<size_t>(blk_m0 + r) * {a_src_v4}ULL + {a_col_v4} + p * {k_v4_a} + (k0 >> 2) + c4)
            : make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&sm_mma_a[pr * {a_stride} + c]) = av;
      }}"""
            else:
                a_elem_expr = (
                    f"__ldg(a_src_p + static_cast<size_t>(blk_m0 + r) * {spec.a_src_w}ULL "
                    f"+ {spec.a_col_lo} + p * {k_val} + k0 + c)"
                )
                a_load_loop = f"""      const int a_tot = {r_sub * 16} * bk_cur;
      for (int idx = tid; idx < a_tot; idx += 256) {{
        const int pr = idx / bk_cur;
        const int c = idx - pr * bk_cur;
        const int p = pr >> 4;
        const int r = pr & 15;
        sm_mma_a[pr * {a_stride} + c] =
            (r < valid_m && (k0 + c) < {k_val}) ? {a_elem_expr} : {f_to_el}(0.0f);
      }}"""
        else:
            a_ptr_decl = (
                f"    const float* __restrict__ a_src_p = "
                f"reinterpret_cast<const float*>(dyn_arena + {off_a});\n"
            )
            a_elem_expr = (
                f"{f_to_el}(__ldg(a_src_p + static_cast<size_t>(blk_m0 + r) * {spec.a_src_w}ULL "
                f"+ {spec.a_col_lo} + p * {k_val} + k0 + c))"
            )
            a_load_loop = f"""      const int a_tot = {r_sub * 16} * bk_cur;
      for (int idx = tid; idx < a_tot; idx += 256) {{
        const int pr = idx / bk_cur;
        const int c = idx - pr * bk_cur;
        const int p = pr >> 4;
        const int r = pr & 15;
        sm_mma_a[pr * {a_stride} + c] =
            (r < valid_m && (k0 + c) < {k_val}) ? {a_elem_expr} : {f_to_el}(0.0f);
      }}"""

    # Cooperative W tile load: [bk_cur, n_pad] -> sm_mma_w.
    # Always traverse the contiguous memory axis across adjacent threads:
    # - trans_b=False (W[K, N]): consecutive threads read consecutive N (uint2 when N%4==0).
    # - trans_b=True  (W[N, K]): consecutive threads read consecutive K (uint2 when K%4==0)
    #   and scatter into transposed sm_mma_w[rk * w_stride + cn], eliminating 32x
    #   strided uncoalesced HBM weight loads!
    if not spec.trans_b and (n_val % 4) == 0 and n_val == n_pad:
        n_v4 = n_val // 4
        w_load_loop = f"""      const int w_v4_tot = bk_cur * {n_v4};
      const uint2* __restrict__ w_src_v4 = reinterpret_cast<const uint2*>(w_src_p);
      for (int idx = tid; idx < w_v4_tot; idx += 256) {{
        const int rk = idx / {n_v4};
        const int cn4 = idx - rk * {n_v4};
        const uint2 wv = ((k0 + rk) < {k_val}) ? __ldg(w_src_v4 + (k0 + rk) * {n_v4} + cn4) : make_uint2(0u, 0u);
        *reinterpret_cast<uint2*>(&sm_mma_w[rk * {w_stride} + cn4 * 4]) = wv;
      }}"""
    elif spec.trans_b and (k_val % 4) == 0:
        k_v4 = k_val // 4
        w_load_loop = f"""      const int bk_v4 = bk_cur >> 2;
      const int w_v4_tot = {n_pad} * bk_v4;
      const uint2* __restrict__ w_src_v4 = reinterpret_cast<const uint2*>(w_src_p);
      for (int idx = tid; idx < w_v4_tot; idx += 256) {{
        const int cn = idx / bk_v4;
        const int rk4 = idx - cn * bk_v4;
        const int rk0 = rk4 << 2;
        union {{ uint2 u; {el_ty} v[4]; }} wu;
        wu.u = (cn < {n_val} && (k0 + rk0) < {k_val})
            ? __ldg(w_src_v4 + cn * {k_v4} + ((k0 >> 2) + rk4))
            : make_uint2(0u, 0u);
        sm_mma_w[(rk0 + 0) * {w_stride} + cn] = wu.v[0];
        sm_mma_w[(rk0 + 1) * {w_stride} + cn] = wu.v[1];
        sm_mma_w[(rk0 + 2) * {w_stride} + cn] = wu.v[2];
        sm_mma_w[(rk0 + 3) * {w_stride} + cn] = wu.v[3];
      }}"""
    elif spec.trans_b:
        w_load_loop = f"""      const int w_tot = {n_pad} * bk_cur;
      for (int idx = tid; idx < w_tot; idx += 256) {{
        const int cn = idx / bk_cur;
        const int rk = idx - cn * bk_cur;
        sm_mma_w[rk * {w_stride} + cn] =
            ((k0 + rk) < {k_val} && cn < {n_val}) ? __ldg(w_src_p + cn * {k_val} + (k0 + rk)) : {f_to_el}(0.0f);
      }}"""
    else:
        w_load_loop = f"""      const int w_tot = bk_cur * {n_pad};
      for (int idx = tid; idx < w_tot; idx += 256) {{
        const int rk = idx / {n_pad};
        const int cn = idx - rk * {n_pad};
        sm_mma_w[rk * {w_stride} + cn] =
            ((k0 + rk) < {k_val} && cn < {n_val}) ? __ldg(w_src_p + (k0 + rk) * {n_val} + cn) : {f_to_el}(0.0f);
      }}"""

    # Scale expression
    def _scale(v: str) -> str:
        if spec.alpha == 1.0:
            return v
        return f"({v} * {spec.alpha:.9e}f)"

    # Output store statements (SMEM and/or external HBM)
    out_decls: list[str] = []
    if y_dyn_slot is not None:
        off_y = (
            f"__ldg(dyn_offs + {y_dyn_slot})"
            if use_dyn_offs_ptr
            else f"dyn_off_{y_dyn_slot}"
        )
        if y_is_lowp:
            out_decls.append(
                f"    {el_ty}* __restrict__ y_hbm_p = "
                f"reinterpret_cast<{el_ty}*>(dyn_arena + {off_y});"
            )
        else:
            out_decls.append(
                f"    float* __restrict__ y_hbm_p = "
                f"reinterpret_cast<float*>(dyn_arena + {off_y});"
            )

    def _emit_pair_store(row_v: str, col_v: str, p_v: str, v0: str, v1: str) -> str:
        s0 = _scale(v0)
        s1 = _scale(v1)
        parts: list[str] = []
        if y_smem_off is not None:
            parts.append(
                f"sm_all[{row_v}][{y_smem_off} + {p_v} * {n_val} + {col_v}] = {s0};"
            )
            parts.append(
                f"if ({col_v} + 1 < {n_val}) {{ sm_all[{row_v}][{y_smem_off} + {p_v} * {n_val} + ({col_v} + 1)] = {s1}; }}"
            )
        if y_dyn_slot is not None:
            if y_is_lowp and (n_val % 2) == 0:
                parts.append(
                    f"*reinterpret_cast<{el2_ty}*>(&y_hbm_p[static_cast<size_t>(blk_m0 + {row_v}) * {r_sub * n_val}ULL "
                    f"+ {p_v} * {n_val} + {col_v}]) = {f2_to_el2}({s0}, {s1});"
                )
            elif y_is_lowp:
                parts.append(
                    f"y_hbm_p[static_cast<size_t>(blk_m0 + {row_v}) * {r_sub * n_val}ULL "
                    f"+ {p_v} * {n_val} + {col_v}] = {f_to_el}({s0});"
                )
                parts.append(
                    f"if ({col_v} + 1 < {n_val}) {{ y_hbm_p[static_cast<size_t>(blk_m0 + {row_v}) * {r_sub * n_val}ULL "
                    f"+ {p_v} * {n_val} + ({col_v} + 1)] = {f_to_el}({s1}); }}"
                )
            else:
                parts.append(
                    f"y_hbm_p[static_cast<size_t>(blk_m0 + {row_v}) * {r_sub * n_val}ULL "
                    f"+ {p_v} * {n_val} + {col_v}] = {s0};"
                )
                parts.append(
                    f"if ({col_v} + 1 < {n_val}) {{ y_hbm_p[static_cast<size_t>(blk_m0 + {row_v}) * {r_sub * n_val}ULL "
                    f"+ {p_v} * {n_val} + ({col_v} + 1)] = {s1}; }}"
                )
        return " ".join(parts)

    out_decl_str = ("\n".join(out_decls) + "\n") if out_decls else ""
    # Distribute (p, n_tile) MMA sub-tiles across all 8 warps when r_sub * n_pairs16 <= 8,
    # activating warps 4..7 on r_sub == 2 and halving per-thread accumulator registers (16 -> 8).
    total_warp_tiles = r_sub * n_pairs16
    if total_warp_tiles <= 8:
        return f"""  {{ // inline MMA step {spec.gemm_step}: r={r_sub}, K={k_val}, N={n_val}, transB={int(spec.trans_b)}
{a_ptr_decl}    const {el_ty}* __restrict__ w_src_p = reinterpret_cast<const {el_ty}*>(fp16_weights_arena + {w16_off}ULL);
    float acc_m[2][4];
    acc_m[0][0] = 0.0f; acc_m[0][1] = 0.0f; acc_m[0][2] = 0.0f; acc_m[0][3] = 0.0f;
    acc_m[1][0] = 0.0f; acc_m[1][1] = 0.0f; acc_m[1][2] = 0.0f; acc_m[1][3] = 0.0f;
    const int p_w = warp_id / {n_pairs16};
    const int nt_w = warp_id - p_w * {n_pairs16};
#pragma unroll
    for (int k0 = 0; k0 < {k_pad}; k0 += {bk}) {{
      const int bk_cur = ({k_pad} - k0 < {bk}) ? ({k_pad} - k0) : {bk};
{a_load_loop}
{w_load_loop}
      __syncthreads();
      if (warp_id < {total_warp_tiles}) {{
        const int a_r = l_lane & 15;
        const int a_c_off = (l_lane >> 4) << 3;
        const int b_m_idx = l_lane >> 3;
        const int b_k_off = ((b_m_idx & 1) << 3) + (l_lane & 7);
        const int b_n_off = (b_m_idx >> 1) << 3;
        for (int kk = 0; kk < bk_cur; kk += 16) {{
          uint32_t b0, b1, b2, b3, a0, a1, a2, a3;
          {prefix}tile_ldmatrix_x4_trans(
              b0, b1, b2, b3,
              &sm_mma_w[(kk + b_k_off) * {w_stride} + nt_w * 16 + b_n_off]);
          {prefix}tile_ldmatrix_x4(
              a0, a1, a2, a3,
              &sm_mma_a[(p_w * 16 + a_r) * {a_stride} + kk + a_c_off]);
          {prefix}tile_mma_m16n8k16(
              acc_m[0][0], acc_m[0][1], acc_m[0][2], acc_m[0][3],
              a0, a1, a2, a3, b0, b1);
          {prefix}tile_mma_m16n8k16(
              acc_m[1][0], acc_m[1][1], acc_m[1][2], acc_m[1][3],
              a0, a1, a2, a3, b2, b3);
        }}
      }}
      __syncthreads();
    }}
{out_decl_str}    if (warp_id < {total_warp_tiles}) {{
      const int g = l_lane >> 2;
      const int t = l_lane & 3;
      const int row0 = g;
      const int row1 = g + 8;
      const int col0 = nt_w * 16 + t * 2;
      const int col1 = nt_w * 16 + 8 + t * 2;
      if (row0 < valid_m && col0 < {n_val}) {{ {_emit_pair_store("row0", "col0", "p_w", "acc_m[0][0]", "acc_m[0][1]")} }}
      if (row1 < valid_m && col0 < {n_val}) {{ {_emit_pair_store("row1", "col0", "p_w", "acc_m[0][2]", "acc_m[0][3]")} }}
      if (row0 < valid_m && col1 < {n_val}) {{ {_emit_pair_store("row0", "col1", "p_w", "acc_m[1][0]", "acc_m[1][1]")} }}
      if (row1 < valid_m && col1 < {n_val}) {{ {_emit_pair_store("row1", "col1", "p_w", "acc_m[1][2]", "acc_m[1][3]")} }}
    }}
  }}
  __syncthreads();"""
    return f"""  {{ // inline MMA step {spec.gemm_step}: r={r_sub}, K={k_val}, N={n_val}, transB={int(spec.trans_b)}
{a_ptr_decl}    const {el_ty}* __restrict__ w_src_p = reinterpret_cast<const {el_ty}*>(fp16_weights_arena + {w16_off}ULL);
    float acc_m[{r_sub}][2][4];
#pragma unroll
    for (int p = 0; p < {r_sub}; ++p) {{
      acc_m[p][0][0] = 0.0f; acc_m[p][0][1] = 0.0f; acc_m[p][0][2] = 0.0f; acc_m[p][0][3] = 0.0f;
      acc_m[p][1][0] = 0.0f; acc_m[p][1][1] = 0.0f; acc_m[p][1][2] = 0.0f; acc_m[p][1][3] = 0.0f;
    }}
#pragma unroll
    for (int k0 = 0; k0 < {k_pad}; k0 += {bk}) {{
      const int bk_cur = ({k_pad} - k0 < {bk}) ? ({k_pad} - k0) : {bk};
{a_load_loop}
{w_load_loop}
      __syncthreads();
      if (warp_id < {n_pairs16}) {{
        const int a_r = l_lane & 15;
        const int a_c_off = (l_lane >> 4) << 3;
        const int b_m_idx = l_lane >> 3;
        const int b_k_off = ((b_m_idx & 1) << 3) + (l_lane & 7);
        const int b_n_off = (b_m_idx >> 1) << 3;
        for (int kk = 0; kk < bk_cur; kk += 16) {{
          uint32_t b0, b1, b2, b3;
          {prefix}tile_ldmatrix_x4_trans(
              b0, b1, b2, b3,
              &sm_mma_w[(kk + b_k_off) * {w_stride} + warp_id * 16 + b_n_off]);
#pragma unroll
          for (int p = 0; p < {r_sub}; ++p) {{
            uint32_t a0, a1, a2, a3;
            {prefix}tile_ldmatrix_x4(
                a0, a1, a2, a3,
                &sm_mma_a[(p * 16 + a_r) * {a_stride} + kk + a_c_off]);
            {prefix}tile_mma_m16n8k16(
                acc_m[p][0][0], acc_m[p][0][1], acc_m[p][0][2], acc_m[p][0][3],
                a0, a1, a2, a3, b0, b1);
            {prefix}tile_mma_m16n8k16(
                acc_m[p][1][0], acc_m[p][1][1], acc_m[p][1][2], acc_m[p][1][3],
                a0, a1, a2, a3, b2, b3);
          }}
        }}
      }}
      __syncthreads();
    }}
{out_decl_str}    if (warp_id < {n_pairs16}) {{
      const int g = l_lane >> 2;
      const int t = l_lane & 3;
      const int row0 = g;
      const int row1 = g + 8;
#pragma unroll
      for (int p = 0; p < {r_sub}; ++p) {{
        const int col0 = warp_id * 16 + t * 2;
        const int col1 = warp_id * 16 + 8 + t * 2;
        if (row0 < valid_m && col0 < {n_val}) {{ {_emit_pair_store("row0", "col0", "p", "acc_m[p][0][0]", "acc_m[p][0][1]")} }}
        if (row1 < valid_m && col0 < {n_val}) {{ {_emit_pair_store("row1", "col0", "p", "acc_m[p][0][2]", "acc_m[p][0][3]")} }}
        if (row0 < valid_m && col1 < {n_val}) {{ {_emit_pair_store("row0", "col1", "p", "acc_m[p][1][0]", "acc_m[p][1][1]")} }}
        if (row1 < valid_m && col1 < {n_val}) {{ {_emit_pair_store("row1", "col1", "p", "acc_m[p][1][2]", "acc_m[p][1][3]")} }}
      }}
    }}
  }}
  __syncthreads();"""
