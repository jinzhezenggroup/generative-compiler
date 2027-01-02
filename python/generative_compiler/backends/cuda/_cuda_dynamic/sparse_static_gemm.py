"""Model-agnostic coalesced block-sparse static-weight SpMM CUDA lowering.

Replaces dense ``(S, K) @ W(K, N) -> (S, N)`` (and transposed ``(K, S)`` input
or ``(N, S)`` output) contractions whose immutable load-time static weight ``W``
has sparse nonzero support (exact zeros or sub-ULP float32 round-off noise) with
a shared-memory-staged, coalesced static-CSC SpMM kernel:

- Fuses single-use ``transpose((1, 0))`` and ``multiply(A, B)`` producers on
  the dynamic input ``X`` directly into the coalesced staging load, eliminating
  dense ``(S, K)`` intermediate transpose buffers and ``step_gen`` kernels.
- When every consumer of the ``(S, N)`` output reads it through a virtual
  ``transpose((1, 0))`` (as ``(N, S)``), stores the output slot directly in
  coalesced ``(N, S)`` layout so both SpMM writes and downstream ``step_gen``
  loads achieve 100% coalesced 128-byte transactions with zero warp-transpose.
- Packs nonzero weights at load time into the tail of ``static_arena`` without
  altering ``weights.bin`` layout, keeping CPU/CUDA weight blobs byte-identical.
- Derives all density and shared-memory budgets strictly from ``CudaTargetInfo``.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

from ....ir.dynamic_symbolic import SymDim
from ....opt.static_support import (
    SparseStaticMatrix2D,
    analyze_sparse_static_matrix_2d,
)


@dataclass(frozen=True)
class SparseStaticGemmBudget:
    """Target-derived profitability and SMEM limits for sparse static-weight SpMM."""

    max_smem_per_block: int
    warp_size: int
    max_density_fp32: float
    max_density_lowp: float
    max_nnz: int

    @classmethod
    def from_target(cls, target: typing.Any) -> SparseStaticGemmBudget:
        """Derive sparse SpMM thresholds from ``CudaTargetInfo``."""
        static_smem = int(getattr(target, "shared_memory_per_block", 49152) or 49152)
        optin_smem = int(
            getattr(target, "shared_memory_per_block_optin", static_smem) or static_smem
        )
        warp_sz = int(getattr(target, "warp_size", 32) or 32)
        # Static `__shared__` arrays are bounded by 48 KiB per block on CUDA;
        # cap to <= half of opt-in SMEM/SM when opt-in SMEM is >= 64 KiB so
        # at least 2 CTAs/SM remain resident.
        eff_smem = min(static_smem, 49152)
        if optin_smem >= 65536:
            eff_smem = min(eff_smem, optin_smem // 2)
        return cls(
            max_smem_per_block=eff_smem,
            warp_size=warp_sz,
            max_density_fp32=0.55,
            max_density_lowp=0.25,
            max_nnz=16384,
        )


@dataclass(frozen=True)
class SparseStaticGemmSpec:
    """Matched sparse static-weight contraction ready for CUDA SpMM emission."""

    step_idx: int
    sym: str
    k_dim: int
    n_dim: int
    # Input source: either a single materialized slot (x_step, None) or fused
    # elementwise product of two materialized slots (x_step, x_mul_step).
    x_step: int
    x_mul_step: int | None
    x_is_ks: bool
    # Static weight backing step and transpose/scale metadata.
    w_step: int
    w_trans: bool
    coeff: tuple[int, int]
    # Sparse CSC structure of effective (K, N) weight matrix.
    sparse: SparseStaticMatrix2D
    # When True, output slot `step_idx` is stored physically in `(N, S)` layout.
    store_as_ns: bool
    # Single-use producer steps absorbed into `x_step` / `x_mul_step` fusion.
    absorbed_steps: frozenset[int]
    # Kernel regime: "block_diag" (register-tiled dense connected blocks),
    # "stage_k" (K staged once in SMEM), or "tile_k_reg_n" (tile K, N in regs).
    regime: str
    n_warps: int
    k_tile: int

    @property
    def packed_floats(self) -> int:
        if self.regime == "block_diag":
            return sum(len(rb) * len(cb) for rb, cb in self.sparse.connected_blocks)
        return self.sparse.nnz


def _sym_product_local(shape: typing.Sequence[SymDim]) -> SymDim:
    sym: str | None = None
    fac = 1
    for d in shape:
        if d.sym is not None:
            sym = d.sym
        fac *= int(d.factor)
    return SymDim(sym, fac)


def _lookup_static_weight_values(
    w_in: int,
    *,
    plan: typing.Any,
    static_const_values: typing.Mapping[int, typing.Any],
    weight_feeds: typing.Mapping[str, typing.Any] | None,
) -> typing.Any:
    if w_in in static_const_values:
        return static_const_values[w_in]
    if weight_feeds:
        nd = plan.steps[w_in].node
        if nd.op == "input":
            nm = nd.attrs.get("name", "")
            if nm in weight_feeds:
                return weight_feeds[nm]
    return None


def _match_2d_einsum_operands(
    plan: typing.Any,
    node: typing.Any,
    in_steps: tuple[int, int],
    sym_shapes: list[tuple[SymDim, ...]],
    out_shape: tuple[SymDim, ...],
    static_const_values: typing.Mapping[int, typing.Any],
    weight_feeds: typing.Mapping[str, typing.Any] | None,
    is_immutable_static: typing.Callable[[int], bool],
) -> tuple[int, bool, int, bool, str, int, int, bool] | None:
    """Match a 2D dynamic x static contraction; return geometry metadata or None.

    Returns ``(x_in, x_is_ks, w_in, w_trans, sym, k_dim, n_dim, y_is_ns)``.
    """
    if len(out_shape) != 2:
        return None
    lbls = node.attrs.get("labels")
    out_l = node.attrs.get("output")
    if not lbls or len(lbls) != 2 or not out_l or len(out_l) != 2:
        return None
    l0, l1 = tuple(lbls[0]), tuple(lbls[1])
    if len(l0) != 2 or len(l1) != 2:
        return None
    for w_pos in (0, 1):
        w_in = in_steps[w_pos]
        x_in = in_steps[1 - w_pos]
        if not is_immutable_static(w_in):
            continue
        if (
            _lookup_static_weight_values(
                w_in,
                plan=plan,
                static_const_values=static_const_values,
                weight_feeds=weight_feeds,
            )
            is None
        ):
            continue
        w_sh = sym_shapes[w_in]
        x_sh = sym_shapes[x_in]
        if len(w_sh) != 2 or len(x_sh) != 2:
            continue
        if not (w_sh[0].is_static and w_sh[1].is_static):
            continue
        wl = lbls[w_pos]
        xl = lbls[1 - w_pos]
        shared = [lb for lb in xl if lb in wl and lb not in out_l]
        if len(shared) != 1:
            continue
        k_lbl = shared[0]
        x_free = [lb for lb in xl if lb != k_lbl]
        w_free = [lb for lb in wl if lb != k_lbl]
        if len(x_free) != 1 or len(w_free) != 1:
            continue
        s_lbl = x_free[0]
        n_lbl = w_free[0]
        if {s_lbl, n_lbl} != set(out_l):
            continue
        x_s_ax = 0 if xl[0] == s_lbl else 1
        x_k_ax = 1 - x_s_ax
        if x_sh[x_s_ax].is_static or int(x_sh[x_s_ax].factor) != 1:
            continue
        if not x_sh[x_k_ax].is_static:
            continue
        sym_name = x_sh[x_s_ax].sym
        assert sym_name is not None
        k_dim = int(x_sh[x_k_ax].factor)
        w_k_ax = 0 if wl[0] == k_lbl else 1
        w_n_ax = 1 - w_k_ax
        if int(w_sh[w_k_ax].factor) != k_dim:
            continue
        n_dim = int(w_sh[w_n_ax].factor)
        x_is_ks = x_s_ax == 1
        w_trans = w_k_ax == 1
        y_is_ns = out_l[1] == s_lbl
        return x_in, x_is_ks, w_in, w_trans, sym_name, k_dim, n_dim, y_is_ns
    return None


def _peel_single_use_input(
    x_in: int,
    x_is_ks: bool,
    *,
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    all_consumers: typing.Sequence[list[int]],
    output_step_set: typing.AbstractSet[int],
    csr_absorbed: typing.AbstractSet[int],
) -> tuple[int, int | None, bool, frozenset[int]] | None:
    """Peel single-use ``transpose((1, 0))`` and ``multiply(A, B)`` on SpMM input ``x_in``.

    Returns ``(base_a, base_b_or_none, eff_is_ks, absorbed_steps)`` or ``None`` if
    ``x_in`` cannot be resolved to materialized dynamic backing slot(s).
    """
    cur = x_in
    cur_ks = x_is_ks
    absorbed: set[int] = set()

    def _single_use_ok(s_idx: int) -> bool:
        if s_idx in output_step_set or s_idx in csr_absorbed:
            return False
        cons = [c for c in all_consumers[s_idx] if c >= 0]
        return len(cons) == 1

    # Peel chain of virtual or single-use transpose / stop_gradient / reshape(same 2D) ops.
    while True:
        st = plan.steps[cur]
        op = st.node.op
        if (
            op == "stop_gradient"
            and len(st.inputs) == 1
            and (st.virtual or _single_use_ok(cur))
        ):
            if not st.virtual:
                absorbed.add(cur)
            cur = st.inputs[0]
            continue
        if (
            op == "transpose"
            and len(st.inputs) == 1
            and tuple(int(a) for a in st.node.attrs["axes"]) == (1, 0)
            and len(sym_shapes[st.inputs[0]]) == 2
            and (st.virtual or _single_use_ok(cur))
        ):
            if not st.virtual:
                absorbed.add(cur)
            cur = st.inputs[0]
            cur_ks = not cur_ks
            continue
        break

    st_cur = plan.steps[cur]
    if (
        st_cur.node.op == "multiply"
        and len(st_cur.inputs) == 2
        and (st_cur.virtual or _single_use_ok(cur))
    ):
        a_s, b_s = st_cur.inputs

        def _peel_virtual_view(s_in: int, ks_flag: bool) -> tuple[int, bool]:
            u = s_in
            u_ks = ks_flag
            while plan.steps[u].virtual and len(plan.steps[u].inputs) == 1:
                u_op = plan.steps[u].node.op
                if u_op == "stop_gradient":
                    u = plan.steps[u].inputs[0]
                    continue
                if (
                    u_op == "transpose"
                    and tuple(int(ax) for ax in plan.steps[u].node.attrs["axes"])
                    == (1, 0)
                    and len(sym_shapes[plan.steps[u].inputs[0]]) == 2
                ):
                    u = plan.steps[u].inputs[0]
                    u_ks = not u_ks
                    continue
                break
            return u, u_ks

        a_base, a_ks = _peel_virtual_view(a_s, cur_ks)
        b_base, b_ks = _peel_virtual_view(b_s, cur_ks)
        if (
            a_ks == b_ks
            and not plan.steps[a_base].virtual
            and not plan.steps[b_base].virtual
            and plan.steps[a_base].node.spec.dtype == "float32"
            and plan.steps[b_base].node.spec.dtype == "float32"
            and sym_shapes[a_base] == sym_shapes[b_base]
        ):
            if not st_cur.virtual:
                absorbed.add(cur)
            return a_base, b_base, a_ks, frozenset(absorbed)

    if st_cur.virtual or st_cur.node.spec.dtype != "float32":
        return None
    return cur, None, cur_ks, frozenset(absorbed)


def _all_consumers_transposed_step_gen(
    step_idx: int,
    *,
    plan: typing.Any,
    all_consumers: typing.Sequence[list[int]],
    output_step_set: typing.AbstractSet[int],
    sym_shapes: list[tuple[SymDim, ...]],
) -> bool:
    """Return True if ``step_idx`` is only consumed via virtual ``transpose((1, 0))`` into non-GEMM ops."""
    if step_idx in output_step_set:
        return False
    cons = [c for c in all_consumers[step_idx] if c >= 0]
    if not cons:
        return False
    for c in cons:
        st_c = plan.steps[c]
        if not st_c.virtual or st_c.node.op != "transpose":
            return False
        if tuple(int(a) for a in st_c.node.attrs["axes"]) != (1, 0):
            return False
        # Walk downstream virtual chain from the transpose to confirm no materialized
        # consumer requires raw `(S, N)` layout (e.g. cuBLAS, runtime scatter, NodeLocal).
        stack = [c]
        visited: set[int] = set()
        while stack:
            u = stack.pop()
            if u in visited:
                continue
            visited.add(u)
            for nxt in all_consumers[u]:
                if nxt < 0:
                    return False
                st_n = plan.steps[nxt]
                if st_n.virtual:
                    stack.append(nxt)
                else:
                    # Only allow materialized consumers whose output shape has a
                    # non-leading symbolic axis (i.e. trailing-sym `step_gen` kernels)
                    # and are not einsums or runtime scatters.
                    if st_n.node.op in (
                        "einsum",
                        "runtime_indexed_scatter_add",
                        "runtime_indexed_max",
                        "runtime_indexed_select",
                    ):
                        return False
                    n_sh = sym_shapes[nxt]
                    if not n_sh or n_sh[-1].is_static:
                        return False
    return True


def _choose_regime(
    k_dim: int,
    n_dim: int,
    *,
    sp_w: SparseStaticMatrix2D,
    x_is_ks: bool,
    x_has_mul: bool,
    store_as_ns: bool,
    use_lowp_gemm: bool,
    budget: SparseStaticGemmBudget,
) -> tuple[str, int, int] | None:
    """Select an SMEM-safe, roofline-profitable SpMM / block-diagonal kernel regime."""
    has_fusion_win = x_is_ks or x_has_mul or store_as_ns
    # Regime 0 ("block_diag"): zero-`sm_out` single-CTA coalesced block-diagonal GEMM.
    # Packs each output column's block weights contiguously in column-major order
    # so every CTA loads `(TILE_M, K)` (or `(K, TILE_M)`) into SMEM ONCE, then
    # computes outputs directly into registers and stores 100% unit-stride
    # coalesced to HBM with ZERO `sm_out` buffer, 1 `__syncthreads()`, and 50–100%
    # SM occupancy:
    # - `(S, N)` output: 1 warp = 4 rows x 32 lanes across output columns (4 FMAs/weight load).
    # - `(N, S)` output: 8 warps = 1 warp/output col x 32 rows (100% uniform weight broadcast).
    # Roofline profitability guard: narrow contractions with `min(K, N) < 32` have
    # low arithmetic intensity (`0.5 * K * N / (K + N) < 16 FLOP/B`), making dense
    # cuBLAS / TensorCore already memory-bandwidth bound unless transpose or multiply
    # fusion eliminates full-width HBM round-trips.
    blocks = sp_w.connected_blocks
    if blocks and (min(k_dim, n_dim) >= 32 or has_fusion_win):
        blk_area = sum(len(rb) * len(cb) for rb, cb in blocks)
        max_kb = max(len(rb) for rb, _ in blocks)
        max_nb = max(len(cb) for _, cb in blocks)
        area_cap = (
            int(0.30 * k_dim * n_dim) if use_lowp_gemm else int(0.50 * k_dim * n_dim)
        )
        if (
            (len(blocks) >= 2 or blk_area <= area_cap)
            and blk_area <= area_cap
            and (not use_lowp_gemm or has_fusion_win)
            and 1 <= max_kb <= 128
            and 1 <= max_nb <= 128
        ):
            k_pad = k_dim | 1
            if store_as_ns:
                tile_candidates = (32, 16)
            else:
                # Keep `sm_x <= 20 KiB` so 5-8 CTAs/SM remain resident.
                tile_candidates = (32, 16) if k_dim <= 64 else (16,)
            for tile_m in tile_candidates:
                tm_pad = tile_m | 1
                sm_x_f = (k_dim * tm_pad) if x_is_ks else (tile_m * k_pad)
                if sm_x_f * 4 <= budget.max_smem_per_block:
                    n_warps_bd = 8 if (store_as_ns or tile_m == 32) else 4
                    return "block_diag", n_warps_bd, tile_m

    # Fallback scalar CSC SpMM regimes only for small, ultra-sparse non-block-diagonal
    # FP32 matrices where scalar CSC beats dense cuBLAS launch + FLOP overhead.
    if use_lowp_gemm or sp_w.nnz > 1024 or sp_w.density > 0.25:
        return None

    # Regime 1 ("stage_k"): stage entire K x 32 warp tile of X in SMEM once.
    x_stride = 32 if x_is_ks else 33
    out_smem_per_warp = 0 if store_as_ns else (32 * 17 * 4)
    per_warp_stage_k = k_dim * x_stride * 4 + out_smem_per_warp
    if k_dim <= 192:
        for nw in (4, 2):
            if nw * per_warp_stage_k <= budget.max_smem_per_block:
                return "stage_k", nw, k_dim

    # Regime 2 ("tile_k_reg_n"): keep N accumulators in registers (N <= 32).
    if n_dim <= 32:
        k_tile = min(64, k_dim)
        x_tile_bytes = k_tile * x_stride * 4
        out_tile_bytes = 0 if store_as_ns else (32 * (n_dim + 1) * 4)
        per_warp_bytes = max(x_tile_bytes, out_tile_bytes)
        for nw in (4, 2):
            if nw * per_warp_bytes <= budget.max_smem_per_block:
                return "tile_k_reg_n", nw, k_tile

    return None


def match_sparse_static_gemms(
    plan: typing.Any,
    sym_shapes: list[tuple[SymDim, ...]],
    *,
    static_const_values: typing.Mapping[int, typing.Any],
    weight_feeds: typing.Mapping[str, typing.Any] | None = None,
    is_immutable_static: typing.Callable[[int], bool],
    all_consumers: typing.Sequence[list[int]],
    output_step_set: typing.AbstractSet[int],
    csr_absorbed: typing.AbstractSet[int],
    uniform_constants: typing.Mapping[int, typing.Any] | typing.AbstractSet[int],
    node_invariant_widths: typing.Mapping[int, int],
    use_lowp_gemm: bool,
    budget: SparseStaticGemmBudget,
) -> tuple[
    dict[int, SparseStaticGemmSpec], frozenset[int], dict[int, tuple[int, SymDim]]
]:
    """Identify eligible sparse static-weight 2D contractions across ``plan``.

    Returns ``(matched_specs, absorbed_producer_steps, transposed_ns_slots)``.
    """
    specs: dict[int, SparseStaticGemmSpec] = {}
    absorbed_all: set[int] = set()
    transposed_ns: dict[int, tuple[int, SymDim]] = {}
    density_cap = budget.max_density_lowp if use_lowp_gemm else budget.max_density_fp32

    for i, st in enumerate(plan.steps):
        if (
            st.virtual
            or i in csr_absorbed
            or i in uniform_constants
            or i in node_invariant_widths
            or st.node.op != "einsum"
            or st.node.spec.dtype != "float32"
            or len(st.inputs) != 2
        ):
            continue
        geom = _match_2d_einsum_operands(
            plan,
            st.node,
            (st.inputs[0], st.inputs[1]),
            sym_shapes,
            sym_shapes[i],
            static_const_values,
            weight_feeds,
            is_immutable_static,
        )
        if geom is None:
            continue
        x_in, x_is_ks, w_in, w_trans, sym_name, k_dim, n_dim, y_is_ns = geom
        if k_dim < 16 or n_dim < 8 or (k_dim * n_dim) < 512 or (k_dim * n_dim) > 65536:
            continue
        peeled = _peel_single_use_input(
            x_in,
            x_is_ks,
            plan=plan,
            sym_shapes=sym_shapes,
            all_consumers=all_consumers,
            output_step_set=output_step_set,
            csr_absorbed=csr_absorbed,
        )
        if peeled is None:
            continue
        x_base, x_mul, eff_x_ks, abs_set = peeled
        if x_base in uniform_constants or (
            x_mul is not None and x_mul in uniform_constants
        ):
            continue
        w_arr = _lookup_static_weight_values(
            w_in,
            plan=plan,
            static_const_values=static_const_values,
            weight_feeds=weight_feeds,
        )
        if w_arr is None:
            continue
        w_rows = int(sym_shapes[w_in][0].factor)
        w_cols = int(sym_shapes[w_in][1].factor)
        sp_w = analyze_sparse_static_matrix_2d(
            w_arr,
            w_rows,
            w_cols,
            dtype="float32",
            max_density=density_cap,
            transpose=w_trans,
        )
        if sp_w is None or sp_w.nnz > budget.max_nnz:
            continue
        store_as_ns = y_is_ns or _all_consumers_transposed_step_gen(
            i,
            plan=plan,
            all_consumers=all_consumers,
            output_step_set=output_step_set,
            sym_shapes=sym_shapes,
        )
        regime_sel = _choose_regime(
            k_dim,
            n_dim,
            sp_w=sp_w,
            x_is_ks=eff_x_ks,
            x_has_mul=(x_mul is not None),
            store_as_ns=store_as_ns,
            use_lowp_gemm=use_lowp_gemm,
            budget=budget,
        )
        if regime_sel is None:
            continue
        regime, n_warps, k_tile = regime_sel
        coeff = tuple(int(v) for v in st.node.attrs["coefficient"])
        specs[i] = SparseStaticGemmSpec(
            step_idx=i,
            sym=sym_name,
            k_dim=k_dim,
            n_dim=n_dim,
            x_step=x_base,
            x_mul_step=x_mul,
            x_is_ks=eff_x_ks,
            w_step=w_in,
            w_trans=w_trans,
            coeff=(coeff[0], coeff[1]),
            sparse=sp_w,
            store_as_ns=store_as_ns,
            absorbed_steps=abs_set,
            regime=regime,
            n_warps=n_warps,
            k_tile=k_tile,
        )
        absorbed_all.update(abs_set)
        if store_as_ns and not y_is_ns:
            transposed_ns[i] = (n_dim, SymDim(sym_name, 1))

    return specs, frozenset(absorbed_all), transposed_ns


def _format_int_array(vals: typing.Sequence[int], per_line: int = 24) -> str:
    lines: list[str] = []
    for pos in range(0, len(vals), per_line):
        lines.append(", ".join(str(v) for v in vals[pos : pos + per_line]))
    return ",\n    ".join(lines) if lines else "0"


def emit_sparse_static_gemm_kernels_and_launch(
    spec: SparseStaticGemmSpec,
    *,
    prefix: str,
    sym_ids: typing.Mapping[str, int],
    dyn_slot_id: typing.Mapping[int, int],
    static_offsets: typing.Mapping[int, int],
    fp16_dyn_steps: frozenset[int] | set[int],
    use_bf16_gemm: bool,
    sp_val_arena_off: int,
) -> tuple[str, str, str]:
    """Emit load-time weight packer, SpMM CUDA kernel, and runtime launch statement.

    Returns ``(kernel_defs_code, load_time_stmt, eval_launch_stmt)``.
    """
    i = spec.step_idx
    k_dim = spec.k_dim
    n_dim = spec.n_dim
    sp = spec.sparse
    nnz = sp.nnz
    s_sid = sym_ids[spec.sym]
    out_sl = dyn_slot_id[i]
    x_sl = dyn_slot_id[spec.x_step]
    xm_sl = dyn_slot_id[spec.x_mul_step] if spec.x_mul_step is not None else -1
    w_off = static_offsets[spec.w_step]

    lowp_ty = "__nv_bfloat16" if use_bf16_gemm else "__half"
    lowp_to_f = "__bfloat162float" if use_bf16_gemm else "__half2float"
    lowp_from_f = "__float2bfloat16" if use_bf16_gemm else "__float2half"

    x_is_lp = spec.x_step in fp16_dyn_steps
    xm_is_lp = spec.x_mul_step is not None and spec.x_mul_step in fp16_dyn_steps
    out_is_lp = i in fp16_dyn_steps

    def _ld_slot(ptr_expr: str, is_lp: bool) -> str:
        if is_lp:
            return f"{lowp_to_f}(gqc_ldg_lowp(reinterpret_cast<const {lowp_ty}*>({ptr_expr})))"
        return f"__ldg(reinterpret_cast<const float*>({ptr_expr}))"

    def _st_val(v_expr: str, is_lp: bool) -> str:
        return f"{lowp_from_f}({v_expr})" if is_lp else v_expr

    out_el_ty = lowp_ty if out_is_lp else "float"
    x_el_ty = lowp_ty if x_is_lp else "float"
    xm_el_ty = lowp_ty if xm_is_lp else "float"

    c_num, c_den = spec.coeff
    scale_f = float(c_num) / float(c_den)
    scale_lit = f"{scale_f:.9e}f"

    pack_kname = f"{prefix}step_{i}_sparse_spmm_pack"
    spmm_kname = f"{prefix}step_{i}_sparse_spmm"

    # Regime 0 ("block_diag"): zero-`sm_out` single-CTA coalesced block-diagonal GEMM.
    if spec.regime == "block_diag":
        blocks = sp.connected_blocks
        tile_m = spec.k_tile  # 16 or 32 rows per CTA
        n_warps_bd = spec.n_warps  # 4 or 8 warps
        n_threads_bd = n_warps_bd * 32
        tm_pad = tile_m | 1
        k_pad = k_dim | 1

        # Build per-output-column lookup tables (column-major packed weights).
        col_k = [0] * n_dim
        col_roff = [0] * n_dim
        col_woff = [0] * n_dim
        all_ridx: list[int] = []
        src_flat_bd: list[int] = []
        for rb, cb in blocks:
            r_off_b = len(all_ridx)
            all_ridx.extend(rb)
            kb_len = len(rb)
            for c_eff in cb:
                col_k[c_eff] = kb_len
                col_roff[c_eff] = r_off_b
                col_woff[c_eff] = len(src_flat_bd)
                for r_eff in rb:
                    flat_w = (
                        (c_eff * k_dim + r_eff)
                        if spec.w_trans
                        else (r_eff * n_dim + c_eff)
                    )
                    src_flat_bd.append(flat_w)
        n_pack_bd = len(src_flat_bd)
        pack_def = f"""
__global__ void __launch_bounds__(256) {pack_kname}(
    const float* __restrict__ w_dense,
    float* __restrict__ w_packed) {{
  static constexpr int32_t kSrcFlat[{n_pack_bd}] = {{
    {_format_int_array(src_flat_bd)}
  }};
  const int q = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  if (q >= {n_pack_bd}) return;
  w_packed[q] = w_dense[kSrcFlat[q]] * {scale_lit};
}}
"""
        pack_blks = (n_pack_bd + 255) // 256
        load_stmt = (
            f"  {pack_kname}<<<{pack_blks}, 256>>>("
            f"reinterpret_cast<const float*>(ctx->static_arena + {w_off}ULL), "
            f"reinterpret_cast<float*>(ctx->static_arena + {sp_val_arena_off}ULL));"
        )
        xm_param = f", size_t dyn_off_{xm_sl}" if xm_sl >= 0 else ""
        xm_arg = f", ctx->dyn_offsets[{xm_sl}]" if xm_sl >= 0 else ""

        sm_x_decl = (
            f"__shared__ float sm_x[{k_dim}][{tm_pad}];"
            if spec.x_is_ks
            else f"__shared__ float sm_x[{tile_m}][{k_pad}];"
        )

        # Single-pass 100% coalesced load of `(nrows, K)` or `(K, nrows)` into `sm_x`.
        xm_ptr_decl = (
            f"  const {xm_el_ty}* __restrict__ xmp = reinterpret_cast<const {xm_el_ty}*>(dyn_arena + dyn_off_{xm_sl});\n"
            if xm_sl >= 0
            else ""
        )
        ld_expr_bd = (
            f"{_ld_slot('xp + pos', x_is_lp)} * {_ld_slot('xmp + pos', xm_is_lp)}"
            if xm_sl >= 0
            else _ld_slot("xp + pos", x_is_lp)
        )
        if spec.x_is_ks:
            if tile_m == 16:
                # 16 rows per CTA: each warp loads 2 k-rows at once (lanes 0..15 & 16..31).
                load_x_bd = f"""  const {x_el_ty}* __restrict__ xp = reinterpret_cast<const {x_el_ty}*>(dyn_arena + dyn_off_{x_sl});
{xm_ptr_decl}  {{
    const int r_ld = threadIdx.x & 15;
    const int k_st = threadIdx.x >> 4;
    if (r_ld < nrows) {{
      for (int k = k_st; k < {k_dim}; k += {n_threads_bd // 16}) {{
        const size_t pos = static_cast<size_t>(k) * static_cast<size_t>(n_rows) + static_cast<size_t>(row_base + r_ld);
        sm_x[k][r_ld] = {ld_expr_bd};
      }}
    }}
  }}"""
            else:
                load_x_bd = f"""  const {x_el_ty}* __restrict__ xp = reinterpret_cast<const {x_el_ty}*>(dyn_arena + dyn_off_{x_sl});
{xm_ptr_decl}  if (lane < nrows) {{
    for (int k = warp_id; k < {k_dim}; k += {n_warps_bd}) {{
      const size_t pos = static_cast<size_t>(k) * static_cast<size_t>(n_rows) + static_cast<size_t>(row_base + lane);
      sm_x[k][lane] = {ld_expr_bd};
    }}
  }}"""
        elif (k_dim % 4) == 0 and (not x_is_lp) and xm_sl < 0:
            k4 = k_dim // 4
            load_x_bd = f"""  const float4* __restrict__ xp4 = reinterpret_cast<const float4*>(dyn_arena + dyn_off_{x_sl});
  for (int r_ld = warp_id; r_ld < nrows; r_ld += {n_warps_bd}) {{
    const float4* __restrict__ row_p = xp4 + static_cast<size_t>(row_base + r_ld) * {k4}ULL;
    for (int c4 = lane; c4 < {k4}; c4 += 32) {{
      const float4 v = __ldg(row_p + c4);
      const int c0 = c4 * 4;
      sm_x[r_ld][c0 + 0] = v.x;
      sm_x[r_ld][c0 + 1] = v.y;
      sm_x[r_ld][c0 + 2] = v.z;
      sm_x[r_ld][c0 + 3] = v.w;
    }}
  }}"""
        else:
            load_x_bd = f"""  const {x_el_ty}* __restrict__ xp = reinterpret_cast<const {x_el_ty}*>(dyn_arena + dyn_off_{x_sl});
{xm_ptr_decl}  for (int r_ld = warp_id; r_ld < nrows; r_ld += {n_warps_bd}) {{
    const size_t row_off_x = static_cast<size_t>(row_base + r_ld) * {k_dim}ULL;
    for (int k = lane; k < {k_dim}; k += 32) {{
      const size_t pos = row_off_x + static_cast<size_t>(k);
      sm_x[r_ld][k] = {ld_expr_bd};
    }}
  }}"""

        if spec.store_as_ns:
            # Variant B: `(N, S)` output. Each warp owns output column `c` across
            # `tile_m` consecutive rows -> 100% uniform weight broadcast + 100%
            # unit-stride coalesced `(N, S)` stores directly from registers!
            sm_x_at_lane = "sm_x[r_idx][lane]" if spec.x_is_ks else "sm_x[lane][r_idx]"
            compute_and_store = f"""  {out_el_ty}* __restrict__ out_p = reinterpret_cast<{out_el_ty}*>(dyn_arena + dyn_off_{out_sl});
  if (lane < nrows) {{
    for (int c = warp_id; c < {n_dim}; c += {n_warps_bd}) {{
      const int kb = static_cast<int>(kColK[c]);
      const int roff = static_cast<int>(kColRowOff[c]);
      const float* __restrict__ wc = w_packed + static_cast<int>(kColWOff[c]);
      float acc = 0.0f;
      for (int k = 0; k < kb; ++k) {{
        const int r_idx = static_cast<int>(kAllRowIdx[roff + k]);
        acc = fmaf({sm_x_at_lane}, __ldg(wc + k), acc);
      }}
      out_p[static_cast<size_t>(c) * static_cast<size_t>(n_rows) + static_cast<size_t>(row_base + lane)] = {_st_val("acc", out_is_lp)};
    }}
  }}"""
        else:
            # Variant A: `(S, N)` output. Each warp owns 4 rows (`r0..r0+3`) and
            # sweeps output columns `c = lane, lane+32, ...`: 4 FMAs per 1 weight
            # load and 100% unit-stride coalesced `(S, N)` stores directly to HBM!
            sm_x_r0 = "sm_x[r_idx][r0 + 0]" if spec.x_is_ks else "sm_x[r0 + 0][r_idx]"
            sm_x_r1 = "sm_x[r_idx][r0 + 1]" if spec.x_is_ks else "sm_x[r0 + 1][r_idx]"
            sm_x_r2 = "sm_x[r_idx][r0 + 2]" if spec.x_is_ks else "sm_x[r0 + 2][r_idx]"
            sm_x_r3 = "sm_x[r_idx][r0 + 3]" if spec.x_is_ks else "sm_x[r0 + 3][r_idx]"
            compute_and_store = f"""  {out_el_ty}* __restrict__ out_p = reinterpret_cast<{out_el_ty}*>(dyn_arena + dyn_off_{out_sl});
  const int r0 = warp_id * 4;
  if (r0 < nrows) {{
    const int nr_w = (nrows - r0) < 4 ? (nrows - r0) : 4;
    for (int c = lane; c < {n_dim}; c += 32) {{
      const int kb = static_cast<int>(kColK[c]);
      const int roff = static_cast<int>(kColRowOff[c]);
      const float* __restrict__ wc = w_packed + static_cast<int>(kColWOff[c]);
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      if (nr_w == 4) {{
        for (int k = 0; k < kb; ++k) {{
          const int r_idx = static_cast<int>(kAllRowIdx[roff + k]);
          const float wv = __ldg(wc + k);
          a0 = fmaf({sm_x_r0}, wv, a0);
          a1 = fmaf({sm_x_r1}, wv, a1);
          a2 = fmaf({sm_x_r2}, wv, a2);
          a3 = fmaf({sm_x_r3}, wv, a3);
        }}
        const size_t base_o = static_cast<size_t>(row_base + r0) * {n_dim}ULL + static_cast<size_t>(c);
        out_p[base_o + 0ULL * {n_dim}ULL] = {_st_val("a0", out_is_lp)};
        out_p[base_o + 1ULL * {n_dim}ULL] = {_st_val("a1", out_is_lp)};
        out_p[base_o + 2ULL * {n_dim}ULL] = {_st_val("a2", out_is_lp)};
        out_p[base_o + 3ULL * {n_dim}ULL] = {_st_val("a3", out_is_lp)};
      }} else {{
        for (int k = 0; k < kb; ++k) {{
          const int r_idx = static_cast<int>(kAllRowIdx[roff + k]);
          const float wv = __ldg(wc + k);
          a0 = fmaf({sm_x_r0}, wv, a0);
          if (nr_w > 1) a1 = fmaf({sm_x_r1}, wv, a1);
          if (nr_w > 2) a2 = fmaf({sm_x_r2}, wv, a2);
        }}
        const size_t base_o = static_cast<size_t>(row_base + r0) * {n_dim}ULL + static_cast<size_t>(c);
        out_p[base_o + 0ULL * {n_dim}ULL] = {_st_val("a0", out_is_lp)};
        if (nr_w > 1) out_p[base_o + 1ULL * {n_dim}ULL] = {_st_val("a1", out_is_lp)};
        if (nr_w > 2) out_p[base_o + 2ULL * {n_dim}ULL] = {_st_val("a2", out_is_lp)};
      }}
    }}
  }}"""

        spmm_def = f"""
__global__ void __launch_bounds__({n_threads_bd}, 2) {spmm_kname}(
    int64_t n_rows,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena,
    size_t dyn_off_{x_sl}{xm_param},
    size_t dyn_off_{out_sl}) {{
  static constexpr int16_t kColK[{n_dim}] = {{
    {_format_int_array(col_k)}
  }};
  static constexpr int16_t kColRowOff[{n_dim}] = {{
    {_format_int_array(col_roff)}
  }};
  static constexpr int32_t kColWOff[{n_dim}] = {{
    {_format_int_array(col_woff)}
  }};
  static constexpr int16_t kAllRowIdx[{len(all_ridx)}] = {{
    {_format_int_array(all_ridx)}
  }};
  {sm_x_decl}
  const int64_t row_base = static_cast<int64_t>(blockIdx.x) * {tile_m}LL;
  if (row_base >= n_rows) return;
  const int nrows = static_cast<int>((n_rows - row_base) < {tile_m}LL ? (n_rows - row_base) : {tile_m}LL);
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
{load_x_bd}
  __syncthreads();
  const float* __restrict__ w_packed = reinterpret_cast<const float*>(static_arena + {sp_val_arena_off}ULL);
{compute_and_store}
}}
"""
        eval_stmt = f"""  {{
    const int64_t n_sp_rows = ctx->sym_extents[{s_sid}];
    if (n_sp_rows > 0) {{
      const int blks_bd = static_cast<int>((n_sp_rows + {tile_m - 1}LL) / {tile_m}LL);
      {spmm_kname}<<<blks_bd, {n_threads_bd}, 0, stream>>>(n_sp_rows, ctx->static_arena, ctx->dynamic_arena, ctx->dyn_offsets[{x_sl}]{xm_arg}, ctx->dyn_offsets[{out_sl}]);
    }}
  }}"""
        return pack_def + spmm_def, load_stmt, eval_stmt

    # Build CSC metadata for the selected scalar SpMM regime.
    if spec.regime == "stage_k":
        ptr_init = _format_int_array(sp.col_ptr)
        ridx_init = _format_int_array(sp.row_idx)
        src_flat_init = _format_int_array(sp.col_src_flat)
        n_pack = nnz
    else:
        # "tile_k_reg_n": order entries by (kt, c) so `#pragma unroll` over `c`
        # indexes `acc[c]` strictly with compile-time constants (0 stack spills).
        k_tile = spec.k_tile
        n_ktiles = (k_dim + k_tile - 1) // k_tile
        tile_col_ptr: list[int] = [0]
        tile_ridx: list[int] = []
        tile_src_flat: list[int] = []
        for kt in range(n_ktiles):
            k0 = kt * k_tile
            k1 = min(k0 + k_tile, k_dim)
            for c_eff in range(n_dim):
                for q in range(sp.col_ptr[c_eff], sp.col_ptr[c_eff + 1]):
                    r_eff = sp.row_idx[q]
                    if k0 <= r_eff < k1:
                        tile_ridx.append(r_eff - k0)
                        tile_src_flat.append(sp.col_src_flat[q])
                tile_col_ptr.append(len(tile_ridx))
        ptr_init = _format_int_array(tile_col_ptr)
        ridx_init = _format_int_array(tile_ridx)
        src_flat_init = _format_int_array(tile_src_flat)
        n_pack = len(tile_src_flat)

    # 1. Load-time weight gather kernel (packs nnz floats into static_arena tail).
    pack_def = f"""
__global__ void __launch_bounds__(256) {pack_kname}(
    const float* __restrict__ w_dense,
    float* __restrict__ w_packed) {{
  static constexpr int32_t kSrcFlat[{n_pack}] = {{
    {src_flat_init}
  }};
  const int q = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  if (q >= {n_pack}) return;
  w_packed[q] = w_dense[kSrcFlat[q]] * {scale_lit};
}}
"""
    pack_blks = (n_pack + 255) // 256
    load_stmt = (
        f"  {pack_kname}<<<{pack_blks}, 256>>>("
        f"reinterpret_cast<const float*>(ctx->static_arena + {w_off}ULL), "
        f"reinterpret_cast<float*>(ctx->static_arena + {sp_val_arena_off}ULL));"
    )

    n_warps = spec.n_warps
    n_threads = n_warps * 32
    x_stride = 32 if spec.x_is_ks else 33

    xm_param = f", size_t dyn_off_{xm_sl}" if xm_sl >= 0 else ""
    xm_arg = f", ctx->dyn_offsets[{xm_sl}]" if xm_sl >= 0 else ""

    if spec.x_is_ks:
        # Coalesced `(K, S)` load: lane `0..31` reads consecutive `s = s_base + lane`.
        if xm_sl >= 0:
            x_load_code = f"""    if (active) {{
      const {x_el_ty}* __restrict__ xp = reinterpret_cast<const {x_el_ty}*>(dyn_arena + dyn_off_{x_sl}) + s_idx;
      const {xm_el_ty}* __restrict__ xmp = reinterpret_cast<const {xm_el_ty}*>(dyn_arena + dyn_off_{xm_sl}) + s_idx;
      for (int k = 0; k < {k_dim}; ++k) {{
        const size_t off_k = static_cast<size_t>(k) * static_cast<size_t>(n_rows);
        sm_x[warp_id][k][lane] = {_ld_slot("xp + off_k", x_is_lp)} * {_ld_slot("xmp + off_k", xm_is_lp)};
      }}
    }}"""
        else:
            x_load_code = f"""    if (active) {{
      const {x_el_ty}* __restrict__ xp = reinterpret_cast<const {x_el_ty}*>(dyn_arena + dyn_off_{x_sl}) + s_idx;
      for (int k = 0; k < {k_dim}; ++k) {{
        sm_x[warp_id][k][lane] = {_ld_slot("xp + static_cast<size_t>(k) * static_cast<size_t>(n_rows)", x_is_lp)};
      }}
    }}"""
    else:
        # Coalesced `(S, K)` warp-transpose load into `sm_x[warp_id][k][r]`.
        if xm_sl >= 0:
            x_load_code = f"""    {{
      const {x_el_ty}* __restrict__ xp = reinterpret_cast<const {x_el_ty}*>(dyn_arena + dyn_off_{x_sl}) + static_cast<size_t>(s_base) * {k_dim}ULL;
      const {xm_el_ty}* __restrict__ xmp = reinterpret_cast<const {xm_el_ty}*>(dyn_arena + dyn_off_{xm_sl}) + static_cast<size_t>(s_base) * {k_dim}ULL;
      const int tot_x = n_valid * {k_dim};
      for (int t = lane; t < tot_x; t += 32) {{
        const int r = t / {k_dim};
        const int k = t - r * {k_dim};
        sm_x[warp_id][k][r] = {_ld_slot("xp + t", x_is_lp)} * {_ld_slot("xmp + t", xm_is_lp)};
      }}
    }}
    __syncwarp(0xffffffffu);"""
        else:
            x_load_code = f"""    {{
      const {x_el_ty}* __restrict__ xp = reinterpret_cast<const {x_el_ty}*>(dyn_arena + dyn_off_{x_sl}) + static_cast<size_t>(s_base) * {k_dim}ULL;
      const int tot_x = n_valid * {k_dim};
      for (int t = lane; t < tot_x; t += 32) {{
        const int r = t / {k_dim};
        const int k = t - r * {k_dim};
        sm_x[warp_id][k][r] = {_ld_slot("xp + t", x_is_lp)};
      }}
    }}
    __syncwarp(0xffffffffu);"""

    if spec.regime == "stage_k":
        if spec.store_as_ns:
            # Direct coalesced `(N, S)` stores, 4 output rows per strip -> minimal registers.
            spmm_def = f"""
__global__ void __launch_bounds__({n_threads}, 2) {spmm_kname}(
    int64_t n_rows,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena,
    size_t dyn_off_{x_sl}{xm_param},
    size_t dyn_off_{out_sl}) {{
  static constexpr int32_t kColPtr[{n_dim + 1}] = {{
    {ptr_init}
  }};
  static constexpr uint16_t kRowIdx[{nnz}] = {{
    {ridx_init}
  }};
  __shared__ float sm_x[{n_warps}][{k_dim}][{x_stride}];
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t s_base = (static_cast<int64_t>(blockIdx.x) * {n_warps}LL + static_cast<int64_t>(warp_id)) * 32LL;
  if (s_base >= n_rows) return;
  const int n_valid = static_cast<int>((n_rows - s_base) < 32LL ? (n_rows - s_base) : 32LL);
  const int64_t s_idx = s_base + lane;
  const bool active = (lane < n_valid);
{x_load_code}
  const float* __restrict__ w_vals = reinterpret_cast<const float*>(static_arena + {sp_val_arena_off}ULL);
  {out_el_ty}* __restrict__ out_p = reinterpret_cast<{out_el_ty}*>(dyn_arena + dyn_off_{out_sl});
  if (active) {{
    for (int c = 0; c < {n_dim}; ++c) {{
      const int beg = kColPtr[c];
      const int end = kColPtr[c + 1];
      float acc = 0.0f;
      for (int q = beg; q < end; ++q) {{
        acc = fmaf(sm_x[warp_id][kRowIdx[q]][lane], __ldg(w_vals + q), acc);
      }}
      out_p[static_cast<size_t>(c) * static_cast<size_t>(n_rows) + static_cast<size_t>(s_idx)] = {_st_val("acc", out_is_lp)};
    }}
  }}
}}
"""
        else:
            # Coalesced `(S, N)` output via warp-transpose strips of 16 columns.
            c_tile = 16
            spmm_def = f"""
__global__ void __launch_bounds__({n_threads}, 2) {spmm_kname}(
    int64_t n_rows,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena,
    size_t dyn_off_{x_sl}{xm_param},
    size_t dyn_off_{out_sl}) {{
  static constexpr int32_t kColPtr[{n_dim + 1}] = {{
    {ptr_init}
  }};
  static constexpr uint16_t kRowIdx[{nnz}] = {{
    {ridx_init}
  }};
  __shared__ float sm_x[{n_warps}][{k_dim}][{x_stride}];
  __shared__ float sm_out[{n_warps}][32][{c_tile + 1}];
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t s_base = (static_cast<int64_t>(blockIdx.x) * {n_warps}LL + static_cast<int64_t>(warp_id)) * 32LL;
  if (s_base >= n_rows) return;
  const int n_valid = static_cast<int>((n_rows - s_base) < 32LL ? (n_rows - s_base) : 32LL);
  const int64_t s_idx = s_base + lane;
  const bool active = (lane < n_valid);
{x_load_code}
  const float* __restrict__ w_vals = reinterpret_cast<const float*>(static_arena + {sp_val_arena_off}ULL);
  {out_el_ty}* __restrict__ out_base = reinterpret_cast<{out_el_ty}*>(dyn_arena + dyn_off_{out_sl}) + static_cast<size_t>(s_base) * {n_dim}ULL;
  for (int c0 = 0; c0 < {n_dim}; c0 += {c_tile}) {{
    const int nc = (c0 + {c_tile} <= {n_dim}) ? {c_tile} : ({n_dim} - c0);
    if (active) {{
      for (int lc = 0; lc < nc; ++lc) {{
        const int c = c0 + lc;
        const int beg = kColPtr[c];
        const int end = kColPtr[c + 1];
        float acc = 0.0f;
        for (int q = beg; q < end; ++q) {{
          acc = fmaf(sm_x[warp_id][kRowIdx[q]][lane], __ldg(w_vals + q), acc);
        }}
        sm_out[warp_id][lane][lc] = acc;
      }}
    }}
    __syncwarp(0xffffffffu);
    const int tot_o = n_valid * nc;
    for (int t = lane; t < tot_o; t += 32) {{
      const int r = t / nc;
      const int lc = t - r * nc;
      out_base[static_cast<size_t>(r) * {n_dim}ULL + static_cast<size_t>(c0 + lc)] = {_st_val("sm_out[warp_id][r][lc]", out_is_lp)};
    }}
    __syncwarp(0xffffffffu);
  }}
}}
"""
    else:
        # Regime 2 ("tile_k_reg_n"): stream K in `k_tile`-row tiles, hold all N outputs in registers.
        k_tile = spec.k_tile
        n_ktiles = (k_dim + k_tile - 1) // k_tile
        if spec.x_is_ks:
            if xm_sl >= 0:
                tile_load_code = f"""    if (active) {{
      const {x_el_ty}* __restrict__ xp = reinterpret_cast<const {x_el_ty}*>(dyn_arena + dyn_off_{x_sl}) + s_idx;
      const {xm_el_ty}* __restrict__ xmp = reinterpret_cast<const {xm_el_ty}*>(dyn_arena + dyn_off_{xm_sl}) + s_idx;
      for (int lk = 0; lk < nk; ++lk) {{
        const size_t off_k = static_cast<size_t>(k0 + lk) * static_cast<size_t>(n_rows);
        sm.x[warp_id][lk][lane] = {_ld_slot("xp + off_k", x_is_lp)} * {_ld_slot("xmp + off_k", xm_is_lp)};
      }}
    }}"""
            else:
                tile_load_code = f"""    if (active) {{
      const {x_el_ty}* __restrict__ xp = reinterpret_cast<const {x_el_ty}*>(dyn_arena + dyn_off_{x_sl}) + s_idx;
      for (int lk = 0; lk < nk; ++lk) {{
        sm.x[warp_id][lk][lane] = {_ld_slot("xp + static_cast<size_t>(k0 + lk) * static_cast<size_t>(n_rows)", x_is_lp)};
      }}
    }}"""
        else:
            if xm_sl >= 0:
                tile_load_code = f"""    {{
      const {x_el_ty}* __restrict__ xp = reinterpret_cast<const {x_el_ty}*>(dyn_arena + dyn_off_{x_sl}) + static_cast<size_t>(s_base) * {k_dim}ULL;
      const {xm_el_ty}* __restrict__ xmp = reinterpret_cast<const {xm_el_ty}*>(dyn_arena + dyn_off_{xm_sl}) + static_cast<size_t>(s_base) * {k_dim}ULL;
      const int tot_x = n_valid * nk;
      for (int t = lane; t < tot_x; t += 32) {{
        const int r = t / nk;
        const int lk = t - r * nk;
        const size_t off_r = static_cast<size_t>(r) * {k_dim}ULL + static_cast<size_t>(k0 + lk);
        sm.x[warp_id][lk][r] = {_ld_slot("xp + off_r", x_is_lp)} * {_ld_slot("xmp + off_r", xm_is_lp)};
      }}
    }}
    __syncwarp(0xffffffffu);"""
            else:
                tile_load_code = f"""    {{
      const {x_el_ty}* __restrict__ xp = reinterpret_cast<const {x_el_ty}*>(dyn_arena + dyn_off_{x_sl}) + static_cast<size_t>(s_base) * {k_dim}ULL;
      const int tot_x = n_valid * nk;
      for (int t = lane; t < tot_x; t += 32) {{
        const int r = t / nk;
        const int lk = t - r * nk;
        const size_t off_r = static_cast<size_t>(r) * {k_dim}ULL + static_cast<size_t>(k0 + lk);
        sm.x[warp_id][lk][r] = {_ld_slot("xp + off_r", x_is_lp)};
      }}
    }}
    __syncwarp(0xffffffffu);"""

        if spec.store_as_ns:
            out_store_block = f"""  if (active) {{
    {out_el_ty}* __restrict__ out_p = reinterpret_cast<{out_el_ty}*>(dyn_arena + dyn_off_{out_sl});
#pragma unroll
    for (int c = 0; c < {n_dim}; ++c) {{
      out_p[static_cast<size_t>(c) * static_cast<size_t>(n_rows) + static_cast<size_t>(s_idx)] = {_st_val("acc[c]", out_is_lp)};
    }}
  }}"""
        else:
            out_store_block = f"""  __syncwarp(0xffffffffu);
  if (active) {{
#pragma unroll
    for (int c = 0; c < {n_dim}; ++c) sm.out[warp_id][lane][c] = acc[c];
  }}
  __syncwarp(0xffffffffu);
  {{
    {out_el_ty}* __restrict__ out_base = reinterpret_cast<{out_el_ty}*>(dyn_arena + dyn_off_{out_sl}) + static_cast<size_t>(s_base) * {n_dim}ULL;
    const int tot_o = n_valid * {n_dim};
    for (int t = lane; t < tot_o; t += 32) {{
      const int r = t / {n_dim};
      const int c = t - r * {n_dim};
      out_base[t] = {_st_val("sm.out[warp_id][r][c]", out_is_lp)};
    }}
  }}"""

        spmm_def = f"""
__global__ void __launch_bounds__({n_threads}, 2) {spmm_kname}(
    int64_t n_rows,
    const uint8_t* __restrict__ static_arena,
    uint8_t* __restrict__ dyn_arena,
    size_t dyn_off_{x_sl}{xm_param},
    size_t dyn_off_{out_sl}) {{
  static constexpr int32_t kTileColPtr[{n_ktiles * n_dim + 1}] = {{
    {ptr_init}
  }};
  static constexpr uint8_t kTileRow[{n_pack}] = {{
    {ridx_init}
  }};
  __shared__ union {{
    float x[{n_warps}][{k_tile}][{x_stride}];
    float out[{n_warps}][32][{n_dim + 1}];
  }} sm;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t s_base = (static_cast<int64_t>(blockIdx.x) * {n_warps}LL + static_cast<int64_t>(warp_id)) * 32LL;
  if (s_base >= n_rows) return;
  const int n_valid = static_cast<int>((n_rows - s_base) < 32LL ? (n_rows - s_base) : 32LL);
  const int64_t s_idx = s_base + lane;
  const bool active = (lane < n_valid);
  const float* __restrict__ w_vals = reinterpret_cast<const float*>(static_arena + {sp_val_arena_off}ULL);
  float acc[{n_dim}];
#pragma unroll
  for (int c = 0; c < {n_dim}; ++c) acc[c] = 0.0f;
  for (int kt = 0; kt < {n_ktiles}; ++kt) {{
    const int k0 = kt * {k_tile};
    const int nk = (k0 + {k_tile} <= {k_dim}) ? {k_tile} : ({k_dim} - k0);
{tile_load_code}
    if (active) {{
      const int ptr_base = kt * {n_dim};
#pragma unroll
      for (int c = 0; c < {n_dim}; ++c) {{
        const int beg = kTileColPtr[ptr_base + c];
        const int end = kTileColPtr[ptr_base + c + 1];
        float a = acc[c];
        for (int q = beg; q < end; ++q) {{
          a = fmaf(sm.x[warp_id][kTileRow[q]][lane], __ldg(w_vals + q), a);
        }}
        acc[c] = a;
      }}
    }}
    __syncwarp(0xffffffffu);
  }}
{out_store_block}
}}
"""

    rows_per_blk = n_warps * 32
    eval_stmt = f"""  {{
    const int64_t n_sp_rows = ctx->sym_extents[{s_sid}];
    if (n_sp_rows > 0) {{
      const int blks = static_cast<int>((n_sp_rows + {rows_per_blk - 1}LL) / {rows_per_blk}LL);
      {spmm_kname}<<<blks, {n_threads}, 0, stream>>>(n_sp_rows, ctx->static_arena, ctx->dynamic_arena, ctx->dyn_offsets[{x_sl}]{xm_arg}, ctx->dyn_offsets[{out_sl}]);
    }}
  }}"""

    return pack_def + spmm_def, load_stmt, eval_stmt
