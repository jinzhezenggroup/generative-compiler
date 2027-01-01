"""Inline static-weight strict IEEE FP32 SIMT GEMM absorption for NodeLocal CUDA kernels.

Allows compact static-weight per-node linear maps ``(S, K) @ (K, N)`` and
multi-subrow ``(S, r, K) @ (K, N)`` (``r <= 2``, both ``trans_b=False`` and
``trans_b=True``) to be absorbed directly into surrounding ``NodeLocal``
regions on dynamic symbol ``S`` when ``gemm_precision == "fp32"``.

Rather than terminating a ``NodeLocal`` region at every small FP32 linear
projection and materializing wide intermediate activations to HBM for
standalone cuBLAS SGEMM launches, the absorbed region executes ``BM = 16``
nodes per 256-thread CTA (8 warps, 2 nodes/warp for normal ``NodeLocal``
segments) and lowers each absorbed linear map in-place using strict IEEE FP32
``fmaf`` register-tiled SIMT arithmetic over K-tiled ``BK = 16`` shared-memory
weight tiles derived from :class:`CudaTargetInfo` budgets. When the ``A``
operand already resides in ``sm_all``, it is read directly from shared memory
without an extra copy or staging buffer.
"""

from __future__ import annotations

import dataclasses
import typing

from ..dynamic_symbolic import SymDim, _sym_product

if typing.TYPE_CHECKING:
    from ...common.cuda_target import CudaTargetInfo


@dataclasses.dataclass(frozen=True)
class InlineSimtBudget:
    """Target-derived SMEM, occupancy, and dimension limits for inline FP32 SIMT GEMM."""

    supported: bool
    bm: int
    threads: int
    bk: int
    min_k: int
    min_n: int
    max_k: int
    max_n: int
    max_r: int
    max_rkn: int
    cta_smem_bytes: int
    single_gemm_cta_smem_bytes: int
    target_ctas: int

    @classmethod
    def from_target(
        cls,
        target: CudaTargetInfo,
        *,
        max_k: int = 64,
        max_n: int = 64,
        max_rkn: int = 2048,
    ) -> InlineSimtBudget:
        """Derive inline-SIMT CTA budgets from ``CudaTargetInfo`` limits."""
        smem_blk = int(getattr(target, "shared_memory_per_block", 49152))
        smem_sm = int(getattr(target, "shared_memory_per_sm", 102400))
        max_blk_sm = max(1, int(getattr(target, "maximum_blocks_per_sm", 16)))
        regs_sm = int(getattr(target, "registers_per_sm", 65536))
        max_thr_blk = int(getattr(target, "maximum_threads_per_block", 1024))
        max_thr_sm = int(getattr(target, "maximum_threads_per_sm", 1536))
        threads = 256
        # Sustain >= 4 resident 256-thread CTAs/SM (within register, thread, and
        # SMEM limits) for multi-GEMM fused regions and >= 5 CTAs/SM for
        # single-GEMM absorption so a lone projection never drops occupancy.
        max_ctas_by_thr = max(1, max_thr_sm // threads)
        max_ctas_by_reg = max(1, regs_sm // (64 * threads))
        target_ctas = min(4, max_blk_sm, max_ctas_by_thr, max_ctas_by_reg)
        single_ctas = min(5, max_blk_sm, max_ctas_by_thr)
        cta_smem = min(smem_blk, smem_sm // max(1, target_ctas))
        single_cta_smem = min(smem_blk, smem_sm // max(1, single_ctas))
        return cls(
            supported=(max_thr_blk >= threads and cta_smem >= 16384),
            bm=16,
            threads=threads,
            bk=16,
            min_k=4,
            min_n=4,
            max_k=max_k,
            max_n=max_n,
            max_r=2,
            max_rkn=max_rkn,
            cta_smem_bytes=cta_smem,
            single_gemm_cta_smem_bytes=single_cta_smem,
            target_ctas=target_ctas,
        )

    @staticmethod
    def w_stride_for(n_dim: int) -> int:
        """16-byte-aligned row stride for ``sm_simt_w[BK][w_stride]``.

        Keeping ``w_stride % 4 == 0`` enables aligned ``float4`` ``LDS.128``
        reads, while avoiding multiples of 8 reduces bank conflicts during
        ``trans_b=True`` column-scatter writes.
        """
        ws = (max(4, n_dim) + 3) & ~3
        if (ws % 8) == 0:
            ws += 4
        return ws

    @staticmethod
    def sm_all_stride_for(smem_f: int) -> int:
        """16-byte-aligned row stride for ``sm_all[BM][smem_f_pad]``.

        Avoiding multiples of 32 ensures two distinct rows broadcast by
        adjacent half-warps map to distinct SMEM banks.
        """
        sf = (max(4, smem_f) + 3) & ~3
        if (sf % 32) == 0:
            sf += 4
        return sf

    def simt_scratch_bytes(
        self, max_r_reg: int, max_n_reg: int, *, needs_a_smem: bool = True
    ) -> int:
        """Byte size of K-tiled FP32 ``sm_simt_w`` (+ optional ``sm_simt_a``)."""
        a_elems = (max_r_reg * self.bm * (self.bk + 4)) if needs_a_smem else 0
        w_elems = self.bk * self.w_stride_for(max_n_reg)
        return (a_elems + w_elems) * 4

    def max_smem_floats_for(
        self,
        max_r_reg: int,
        max_n_reg: int,
        *,
        needs_a_smem: bool = True,
        single_gemm: bool = False,
    ) -> int:
        """Maximum per-node FP32 ``sm_all[BM][smem_f]`` width fitting CTA SMEM."""
        cta_bytes = (
            self.single_gemm_cta_smem_bytes if single_gemm else self.cta_smem_bytes
        )
        avail = (
            cta_bytes
            - self.simt_scratch_bytes(max_r_reg, max_n_reg, needs_a_smem=needs_a_smem)
            - 256
        )
        if avail <= 0:
            return 0
        # Reserve 4 floats for sm_all_stride_for anti-bank-conflict padding and
        # cap at 384 floats/node so wide BM=16 regions never degrade occupancy.
        return min(384, max(0, (avail // (self.bm * 4)) - 4))


@dataclasses.dataclass(frozen=True)
class InlineSimtGemmSpec:
    """Matched compact static-weight FP32 GEMM eligible for inline NodeLocal SIMT."""

    gemm_step: int
    sym_name: str
    a_step: int
    a_base_step: int
    a_col_lo: int
    a_src_w: int
    a_sub_stride: int
    b_step: int
    r_sub: int
    k_dim: int
    n_dim: int
    trans_b: bool
    alpha: float


def _unwrap_inline_simt_a_operand(
    plan: typing.Any,
    a_step: int,
    sym_shapes: list[tuple[SymDim, ...]],
    sym_name: str,
    r_sub: int,
    k_dim: int,
) -> tuple[int, int, int, int] | None:
    """Unwrap virtual views / slices to ``(base, col_lo, src_w, sub_stride)``.

    Supports both contiguous slices and inner-axis slices across ``r_sub``
    subrows (e.g. ``(S, 2, 128)[:, :, 64:128]`` -> ``col_lo=64, sub_stride=128``).
    Returns ``None`` if ``a_step`` involves a non-contiguous view that cannot be
    addressed by ``col_lo + p * sub_stride + k``.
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
            dyn_ax = -1
            for ax, d in enumerate(src_sh):
                if d.sym == sym_name and int(d.factor) == 1:
                    dyn_ax = ax
                    break
                if not (d.is_static and int(d.factor) == 1):
                    return None
            if dyn_ax < 0:
                return None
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
                outer_prod = 1
                for ax in range(dyn_ax + 1, sl_ax):
                    outer_prod *= int(plan.steps[src].node.spec.shape[ax])
                trailing_w = 1
                for ax in range(sl_ax + 1, len(src_sh)):
                    trailing_w *= int(plan.steps[src].node.spec.shape[ax])
                lo_s, hi_s = int(ranges[sl_ax][0]), int(ranges[sl_ax][1])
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


def match_inline_simt_gemms(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    is_dynamic_step: list[bool],
    unbatched_gemm_steps: frozenset[int] | set[int],
    *,
    budget: InlineSimtBudget,
    excluded_steps: frozenset[int],
    static_offsets: typing.Mapping[int, int],
    mutable_static_steps: frozenset[int] | set[int],
    sym_order: typing.Sequence[str],
    index_target_symbols: typing.Mapping[str, str] | None = None,
) -> dict[int, InlineSimtGemmSpec]:
    """Identify static-weight FP32 per-node GEMMs eligible for inline NodeLocal SIMT.

    Restricts absorption to high-cardinality non-target dynamic symbols (e.g.
    the edge axis in sparse graph workloads, or the sole dynamic symbol in
    dense workloads) where eliminating intermediate FP32 HBM round-trips yields
    the largest bandwidth savings while preserving cuBLAS on small target-axis
    projections. Supports both ``trans_b=False`` and ``trans_b=True``.
    """
    if not budget.supported:
        return {}
    idx_targets = set((index_target_symbols or {}).values())
    eligible_syms = (
        {s for s in sym_order if s not in idx_targets}
        if len(sym_order) > 1 and idx_targets
        else set(sym_order)
    )
    matched: dict[int, InlineSimtGemmSpec] = {}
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
            k_val < budget.min_k
            or k_val > budget.max_k
            or n_val < budget.min_n
            or n_val > budget.max_n
            or r_sub * k_val * n_val > budget.max_rkn
            or r_sub * k_val > 256
            or r_sub * n_val > 256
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
        unwrapped = _unwrap_inline_simt_a_operand(
            plan, a_step, sym_shapes, sym_nm, r_sub, k_val
        )
        if unwrapped is None:
            continue
        a_base, a_col_lo, a_src_w, a_sub_stride = unwrapped
        coeff = tuple(int(x) for x in st.node.attrs.get("coefficient", (1, 1)))
        alpha = float(coeff[0]) / float(coeff[1])
        matched[g_step] = InlineSimtGemmSpec(
            gemm_step=g_step,
            sym_name=sym_nm,
            a_step=a_step,
            a_base_step=a_base,
            a_col_lo=a_col_lo,
            a_src_w=a_src_w,
            a_sub_stride=a_sub_stride,
            b_step=b_step,
            r_sub=r_sub,
            k_dim=k_val,
            n_dim=n_val,
            trans_b=trans_b,
            alpha=alpha,
        )
    return matched


def emit_inline_simt_step_code(
    spec: InlineSimtGemmSpec,
    *,
    w_static_off: int,
    a_smem_off: int | None,
    a_dyn_slot: int | None,
    y_smem_off: int | None,
    y_dyn_slot: int | None,
    use_dyn_offs_ptr: bool,
    smem_f_pad: int,
    bk: int = 16,
) -> str:
    """Emit CTA-wide K-tiled strict IEEE FP32 SIMT GEMM inside a BM=16 NodeLocal kernel.

    Assumes the enclosing 256-thread kernel defines:
    - ``sm_all[16][smem_f_pad]`` (``float``)
    - ``sm_simt_w`` (``float[bk * max_w_stride]``)
    - ``sm_simt_a`` (``float[max_r_ext * 16 * (bk + 4)]``) when ``a_smem_off is None``
    - ``static_arena`` (``const uint8_t* __restrict__``)
    - ``tid``, ``blk_m0``, ``valid_m``
    """
    k_val = spec.k_dim
    n_val = spec.n_dim
    r_sub = spec.r_sub
    w_stride = InlineSimtBudget.w_stride_for(n_val)
    a_stride = bk + 4

    # Cooperative A tile load ONLY when A is external (not in sm_all).
    if a_smem_off is not None:
        a_ptr_decl = ""
        a_load_loop = ""
    else:
        assert a_dyn_slot is not None
        off_a = (
            f"__ldg(dyn_offs + {a_dyn_slot})"
            if use_dyn_offs_ptr
            else f"dyn_off_{a_dyn_slot}"
        )
        a_ptr_decl = (
            f"    const float* __restrict__ a_src_p = "
            f"reinterpret_cast<const float*>(dyn_arena + {off_a});\n"
        )
        if (
            (k_val % 4) == 0
            and (spec.a_src_w % 4) == 0
            and (spec.a_col_lo % 4) == 0
            and (spec.a_sub_stride % 4) == 0
            and (bk % 4) == 0
        ):
            a_src_v4 = spec.a_src_w // 4
            a_col_v4 = spec.a_col_lo // 4
            a_sub_v4 = spec.a_sub_stride // 4
            a_load_loop = f"""      const int bk_a4 = bk_cur >> 2;
      const int a_v4_tot = {r_sub * 16} * bk_a4;
      const float4* __restrict__ a_src_v4 = reinterpret_cast<const float4*>(a_src_p);
      for (int idx = tid; idx < a_v4_tot; idx += 256) {{
        const int pr = idx / bk_a4;
        const int c4 = idx - pr * bk_a4;
        const int c = c4 << 2;
        const int p = pr >> 4;
        const int r = pr & 15;
        const float4 av = (r < valid_m)
            ? __ldg(a_src_v4 + static_cast<size_t>(blk_m0 + r) * {a_src_v4}ULL + {a_col_v4} + p * {a_sub_v4} + (k0 >> 2) + c4)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(&sm_simt_a[pr * {a_stride} + c]) = av;
      }}"""
        else:
            a_load_loop = f"""      const int a_tot = {r_sub * 16} * bk_cur;
      for (int idx = tid; idx < a_tot; idx += 256) {{
        const int pr = idx / bk_cur;
        const int c = idx - pr * bk_cur;
        const int p = pr >> 4;
        const int r = pr & 15;
        sm_simt_a[pr * {a_stride} + c] = (r < valid_m)
            ? __ldg(a_src_p + static_cast<size_t>(blk_m0 + r) * {spec.a_src_w}ULL + {spec.a_col_lo} + p * {spec.a_sub_stride} + k0 + c)
            : 0.0f;
      }}"""

    # Cooperative W tile load: [bk_cur, n_val] -> sm_simt_w[rk * w_stride + cn].
    # Traverse contiguous weight axis across adjacent threads (float4 when aligned).
    w_aligned16 = (w_static_off % 16) == 0
    if not spec.trans_b and w_aligned16 and (n_val % 4) == 0:
        n_v4 = n_val // 4
        w_load_loop = f"""      const int w_v4_tot = bk_cur * {n_v4};
      const float4* __restrict__ w_src_v4 = reinterpret_cast<const float4*>(w_src_p);
      for (int idx = tid; idx < w_v4_tot; idx += 256) {{
        const int rk = idx / {n_v4};
        const int cn4 = idx - rk * {n_v4};
        *reinterpret_cast<float4*>(&sm_simt_w[rk * {w_stride} + (cn4 << 2)]) =
            __ldg(w_src_v4 + (k0 + rk) * {n_v4} + cn4);
      }}"""
    elif spec.trans_b and w_aligned16 and (k_val % 4) == 0 and (bk % 4) == 0:
        k_v4 = k_val // 4
        w_load_loop = f"""      const int bk_v4 = bk_cur >> 2;
      const int w_v4_tot = {n_val} * bk_v4;
      const float4* __restrict__ w_src_v4 = reinterpret_cast<const float4*>(w_src_p);
      for (int idx = tid; idx < w_v4_tot; idx += 256) {{
        const int cn = idx / bk_v4;
        const int rk4 = idx - cn * bk_v4;
        const int rk0 = rk4 << 2;
        const float4 wv = __ldg(w_src_v4 + cn * {k_v4} + (k0 >> 2) + rk4);
        sm_simt_w[(rk0 + 0) * {w_stride} + cn] = wv.x;
        sm_simt_w[(rk0 + 1) * {w_stride} + cn] = wv.y;
        sm_simt_w[(rk0 + 2) * {w_stride} + cn] = wv.z;
        sm_simt_w[(rk0 + 3) * {w_stride} + cn] = wv.w;
      }}"""
    elif spec.trans_b:
        w_load_loop = f"""      const int w_tot = {n_val} * bk_cur;
      for (int idx = tid; idx < w_tot; idx += 256) {{
        const int cn = idx / bk_cur;
        const int rk = idx - cn * bk_cur;
        sm_simt_w[rk * {w_stride} + cn] = __ldg(w_src_p + cn * {k_val} + (k0 + rk));
      }}"""
    else:
        w_load_loop = f"""      const int w_tot = bk_cur * {n_val};
      for (int idx = tid; idx < w_tot; idx += 256) {{
        const int rk = idx / {n_val};
        const int cn = idx - rk * {n_val};
        sm_simt_w[rk * {w_stride} + cn] = __ldg(w_src_p + (k0 + rk) * {n_val} + cn);
      }}"""

    def _scale(v: str) -> str:
        if spec.alpha == 1.0:
            return v
        return f"({v} * {spec.alpha:.9e}f)"

    def _a_read(p_idx: int) -> str:
        if a_smem_off is not None:
            off_p = a_smem_off + spec.a_col_lo + p_idx * spec.a_sub_stride
            return f"sm_all[r_tid][{off_p} + k0 + kk]"
        return f"sm_simt_a[({p_idx * 16} + r_tid) * {a_stride} + kk]"

    out_decl_str = ""
    if y_dyn_slot is not None:
        off_y = (
            f"__ldg(dyn_offs + {y_dyn_slot})"
            if use_dyn_offs_ptr
            else f"dyn_off_{y_dyn_slot}"
        )
        out_decl_str = (
            f"    float* __restrict__ y_hbm_p = "
            f"reinterpret_cast<float*>(dyn_arena + {off_y});\n"
        )

    sm_y_vec4 = (
        y_smem_off is not None
        and (y_smem_off % 4) == 0
        and (smem_f_pad % 4) == 0
        and (n_val % 4) == 0
    )
    sm_y_vec2 = (
        y_smem_off is not None
        and (y_smem_off % 2) == 0
        and (smem_f_pad % 2) == 0
        and (n_val % 2) == 0
    )

    if (n_val % 16) == 0:
        # Vectorized 16-row x 16-col-lane decomposition: N = 64*q4 + 32*q2 + 16*q1.
        # Achieves 100% CTA thread utilization and bank-conflict-free LDS.128/LDS.64.
        q4 = n_val // 64
        rem64 = n_val - q4 * 64
        q2 = rem64 // 32
        q1 = (rem64 - q2 * 32) // 16
        n_acc = q4 * 4 + q2 * 2 + q1

        fma_lines: list[str] = []
        for p_idx in range(r_sub):
            fma_lines.append(f"          const float av_{p_idx} = {_a_read(p_idx)};")
        for g in range(q4):
            base_c = g * 64
            base_a = g * 4
            fma_lines.append(
                f"          const float4 wv4_{g} = *reinterpret_cast<const float4*>(&sm_simt_w[kk * {w_stride} + {base_c} + (c_tid << 2)]);"
            )
            for p_idx in range(r_sub):
                fma_lines.append(
                    f"          acc[{p_idx}][{base_a + 0}] = fmaf(av_{p_idx}, wv4_{g}.x, acc[{p_idx}][{base_a + 0}]);"
                )
                fma_lines.append(
                    f"          acc[{p_idx}][{base_a + 1}] = fmaf(av_{p_idx}, wv4_{g}.y, acc[{p_idx}][{base_a + 1}]);"
                )
                fma_lines.append(
                    f"          acc[{p_idx}][{base_a + 2}] = fmaf(av_{p_idx}, wv4_{g}.z, acc[{p_idx}][{base_a + 2}]);"
                )
                fma_lines.append(
                    f"          acc[{p_idx}][{base_a + 3}] = fmaf(av_{p_idx}, wv4_{g}.w, acc[{p_idx}][{base_a + 3}]);"
                )
        if q2:
            base_c = q4 * 64
            base_a = q4 * 4
            fma_lines.append(
                f"          const float2 wv2 = *reinterpret_cast<const float2*>(&sm_simt_w[kk * {w_stride} + {base_c} + (c_tid << 1)]);"
            )
            for p_idx in range(r_sub):
                fma_lines.append(
                    f"          acc[{p_idx}][{base_a + 0}] = fmaf(av_{p_idx}, wv2.x, acc[{p_idx}][{base_a + 0}]);"
                )
                fma_lines.append(
                    f"          acc[{p_idx}][{base_a + 1}] = fmaf(av_{p_idx}, wv2.y, acc[{p_idx}][{base_a + 1}]);"
                )
        if q1:
            base_c = q4 * 64 + q2 * 32
            base_a = q4 * 4 + q2 * 2
            fma_lines.append(
                f"          const float wv1 = sm_simt_w[kk * {w_stride} + {base_c} + c_tid];"
            )
            for p_idx in range(r_sub):
                fma_lines.append(
                    f"          acc[{p_idx}][{base_a}] = fmaf(av_{p_idx}, wv1, acc[{p_idx}][{base_a}]);"
                )
        fma_body = "\n".join(fma_lines)

        store_lines: list[str] = []
        for p_idx in range(r_sub):
            for g in range(q4):
                col_e = f"{g * 64} + (c_tid << 2)"
                ba = g * 4
                v0 = _scale(f"acc[{p_idx}][{ba + 0}]")
                v1 = _scale(f"acc[{p_idx}][{ba + 1}]")
                v2 = _scale(f"acc[{p_idx}][{ba + 2}]")
                v3 = _scale(f"acc[{p_idx}][{ba + 3}]")
                store_lines.append(
                    f"      const float4 ov4_{p_idx}_{g} = make_float4({v0}, {v1}, {v2}, {v3});"
                )
                if y_smem_off is not None:
                    sm_base = y_smem_off + p_idx * n_val
                    if sm_y_vec4:
                        store_lines.append(
                            f"      *reinterpret_cast<float4*>(&sm_all[r_tid][{sm_base} + {col_e}]) = ov4_{p_idx}_{g};"
                        )
                    else:
                        store_lines.append(
                            f"      sm_all[r_tid][{sm_base} + {col_e} + 0] = ov4_{p_idx}_{g}.x;"
                            f" sm_all[r_tid][{sm_base} + {col_e} + 1] = ov4_{p_idx}_{g}.y;"
                            f" sm_all[r_tid][{sm_base} + {col_e} + 2] = ov4_{p_idx}_{g}.z;"
                            f" sm_all[r_tid][{sm_base} + {col_e} + 3] = ov4_{p_idx}_{g}.w;"
                        )
                if y_dyn_slot is not None:
                    store_lines.append(
                        f"      *reinterpret_cast<float4*>(&y_hbm_p[static_cast<size_t>(blk_m0 + r_tid) * {r_sub * n_val}ULL + {p_idx * n_val} + {col_e}]) = ov4_{p_idx}_{g};"
                    )
            if q2:
                col_e = f"{q4 * 64} + (c_tid << 1)"
                ba = q4 * 4
                v0 = _scale(f"acc[{p_idx}][{ba + 0}]")
                v1 = _scale(f"acc[{p_idx}][{ba + 1}]")
                store_lines.append(
                    f"      const float2 ov2_{p_idx} = make_float2({v0}, {v1});"
                )
                if y_smem_off is not None:
                    sm_base = y_smem_off + p_idx * n_val
                    if sm_y_vec2:
                        store_lines.append(
                            f"      *reinterpret_cast<float2*>(&sm_all[r_tid][{sm_base} + {col_e}]) = ov2_{p_idx};"
                        )
                    else:
                        store_lines.append(
                            f"      sm_all[r_tid][{sm_base} + {col_e} + 0] = ov2_{p_idx}.x;"
                            f" sm_all[r_tid][{sm_base} + {col_e} + 1] = ov2_{p_idx}.y;"
                        )
                if y_dyn_slot is not None:
                    store_lines.append(
                        f"      *reinterpret_cast<float2*>(&y_hbm_p[static_cast<size_t>(blk_m0 + r_tid) * {r_sub * n_val}ULL + {p_idx * n_val} + {col_e}]) = ov2_{p_idx};"
                    )
            if q1:
                col_e = f"{q4 * 64 + q2 * 32} + c_tid"
                ba = q4 * 4 + q2 * 2
                v0 = _scale(f"acc[{p_idx}][{ba}]")
                if y_smem_off is not None:
                    sm_base = y_smem_off + p_idx * n_val
                    store_lines.append(
                        f"      sm_all[r_tid][{sm_base} + {col_e}] = {v0};"
                    )
                if y_dyn_slot is not None:
                    store_lines.append(
                        f"      y_hbm_p[static_cast<size_t>(blk_m0 + r_tid) * {r_sub * n_val}ULL + {p_idx * n_val} + {col_e}] = {v0};"
                    )
        store_body = "\n".join(store_lines)
        acc_cols = n_acc
    else:
        # General scalar column-tiled fallback for non-multiple-of-16 N.
        n_tiles16 = (n_val + 15) // 16
        acc_cols = n_tiles16
        fma_lines = []
        for p_idx in range(r_sub):
            fma_lines.append(f"          const float av_{p_idx} = {_a_read(p_idx)};")
        for ct in range(n_tiles16):
            col_e = f"{ct * 16} + c_tid"
            if ct < n_tiles16 - 1:
                fma_lines.append(
                    f"          const float wv_{ct} = sm_simt_w[kk * {w_stride} + {col_e}];"
                )
                for p_idx in range(r_sub):
                    fma_lines.append(
                        f"          acc[{p_idx}][{ct}] = fmaf(av_{p_idx}, wv_{ct}, acc[{p_idx}][{ct}]);"
                    )
            else:
                fma_lines.append(f"          if ({col_e} < {n_val}) {{")
                fma_lines.append(
                    f"            const float wv_{ct} = sm_simt_w[kk * {w_stride} + {col_e}];"
                )
                for p_idx in range(r_sub):
                    fma_lines.append(
                        f"            acc[{p_idx}][{ct}] = fmaf(av_{p_idx}, wv_{ct}, acc[{p_idx}][{ct}]);"
                    )
                fma_lines.append("          }")
        fma_body = "\n".join(fma_lines)

        store_lines = []
        for ct in range(n_tiles16):
            col_e = f"{ct * 16} + c_tid"
            guard_open = (
                f"      if ({col_e} < {n_val}) {{" if ct == n_tiles16 - 1 else ""
            )
            guard_close = "      }" if ct == n_tiles16 - 1 else ""
            ind = "        " if guard_open else "      "
            if guard_open:
                store_lines.append(guard_open)
            for p_idx in range(r_sub):
                sv = _scale(f"acc[{p_idx}][{ct}]")
                if y_smem_off is not None:
                    store_lines.append(
                        f"{ind}sm_all[r_tid][{y_smem_off + p_idx * n_val} + {col_e}] = {sv};"
                    )
                if y_dyn_slot is not None:
                    store_lines.append(
                        f"{ind}y_hbm_p[static_cast<size_t>(blk_m0 + r_tid) * {r_sub * n_val}ULL + {p_idx * n_val} + {col_e}] = {sv};"
                    )
            if guard_close:
                store_lines.append(guard_close)
        store_body = "\n".join(store_lines)

    a_load_block = (a_load_loop + "\n") if a_load_loop else ""
    return f"""  {{ // inline SIMT FP32 step {spec.gemm_step}: r={r_sub}, K={k_val}, N={n_val}, transB={int(spec.trans_b)}
{a_ptr_decl}    const float* __restrict__ w_src_p = reinterpret_cast<const float*>(static_arena + {w_static_off}ULL);
    const int r_tid = tid >> 4;
    const int c_tid = tid & 15;
    float acc[{r_sub}][{acc_cols}];
#pragma unroll
    for (int p = 0; p < {r_sub}; ++p) {{
#pragma unroll
      for (int c = 0; c < {acc_cols}; ++c) acc[p][c] = 0.0f;
    }}
#pragma unroll
    for (int k0 = 0; k0 < {k_val}; k0 += {bk}) {{
      const int bk_cur = ({k_val} - k0 < {bk}) ? ({k_val} - k0) : {bk};
{a_load_block}{w_load_loop}
      __syncthreads();
      if (r_tid < valid_m) {{
#pragma unroll
        for (int kk = 0; kk < bk_cur; ++kk) {{
{fma_body}
        }}
      }}
      __syncthreads();
    }}
{out_decl_str}    if (r_tid < valid_m) {{
{store_body}
    }}
  }}
  __syncthreads();"""
