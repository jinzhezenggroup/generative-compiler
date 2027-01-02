"""Unified JAX-like dynamic multi-backend compiler facade for TensorIR programs.

Compiles *any* TensorIR :class:`~generative_compiler.tensor.program.Program`
(whether traced from DFT SCF, a dynamic-grid XC functional, coupled-cluster
equations, or an Array-API MLIP with reverse-mode AD) through the single shared
:func:`~generative_compiler.tensor.cuda_plan.plan_cuda` pipeline to:

- ``backend="cuda"``: zero-LibTorch native CUDA C++ (NodeLocal SMEM/``float4``
  fusion, CSR edge fusion, small-M WMMA + large-M cuBLAS GEMMs) + external
  ``weights.bin``.
- ``backend="cpu"``: portable C++17 / WASM-SIMD dynamic resident bundle +
  byte-identical ``weights.bin``.
- ``backend="webgpu"``: WGSL compute shaders + TypeScript runtime +
  byte-identical ``weights.bin``.
"""

from __future__ import annotations

import typing
from fractions import Fraction

from generative_compiler.common.cuda_target import (
    CudaTargetInfo,
    cuda_target_info,
    normalize_cuda_architecture,
)

from . import ir as tensor_ir
from .cpu_resident_dynamic_emit import pack_cpu_resident_dynamic_bundle
from .cuda_plan import DEFAULT_DYNAMIC_SCHEDULE, TensorSchedule, plan_cuda
from .cuda_resident_dynamic_emit import (
    CudaResidentDynamicBundle,
    pack_cuda_resident_dynamic_bundle,
)
from .optimize import fold_static_weight_subgraphs, optimize
from .program import Program
from .static_support import compact_static_linear_chains
from .webgpu_emit import pack_webgpu_dynamic_bundle

if typing.TYPE_CHECKING:
    from pathlib import Path

    from .contracts import (
        DynamicBackendName,
        GemmPrecisionMode,
        WeightStorageDtype,
    )
    from .cpu_resident_emit import CpuResidentBundle
    from .cuda_workspace_budget import BudgetedDynamicCudaBundle
    from .dynamic_symbolic import DynamicAxisSpec
    from .export import DynamicProgramLike
    from .webgpu_emit import WebGpuDynamicBundle


def _canonicalize_transposed_batched_einsums(
    program: Program, *, max_inner: int = 64
) -> Program:
    """Rewrite narrow transposed/flattened batched ``einsum`` ops into leading-batch form.

    Two general patterns break per-row ``NodeLocal`` fusion on small channel widths:

    1. ``W_(M, K) @ reshape(transpose(X_(D, K, C...), (1, 0, 2...)), (K, D*C))``:
       moving the dynamic axis ``D`` to axis 1 forces HBM transpose copies and
       prevents fusion. When ``K * prod(C) <= max_inner`` and ``M * prod(C) <= max_inner``,
       rewriting as leading-batch ``einsum`` producing ``(D, M, C...)`` followed by
       an inverse ``transpose`` + ``reshape`` lets ``optimize()`` cancel matching
       wrappers and fuse the entire chain in SMEM/registers without serializing wide
       contractions.
    2. ``reshape(X_(D, K, C), (D*K, C)) @ W_(C, M)``: flattening ``K`` into axis 0
       hides the per-row structure from ``NodeLocal``. When ``K * max(C, M) <= max_inner``,
       rewriting as ``einsum("dkc,cm->dkm", X, W)`` + ``reshape`` restores axis-0
       alignment so surrounding elementwise/reduction ops fuse cleanly.
    """
    import math

    repl: dict[tensor_ir.Node, tensor_ir.Node] = {}
    new_nodes: list[tensor_ir.Node] = []

    def _get(nd: tensor_ir.Node) -> tensor_ir.Node:
        return repl.get(nd, nd)

    changed = False
    for nd in program.nodes:
        cur_in = tuple(_get(c) for c in nd.inputs)
        if nd.op == "einsum" and len(cur_in) == 2:
            lbls = tuple(tuple(int(x) for x in l) for l in nd.attrs["labels"])
            out_l = tuple(int(x) for x in nd.attrs["output"])
            coef = Fraction(*nd.attrs["coefficient"])
            rewritten: tensor_ir.Node | None = None
            for w_pos in (0, 1):
                x_pos = 1 - w_pos
                w_nd, r_nd = cur_in[w_pos], cur_in[x_pos]
                w_l, r_l = lbls[w_pos], lbls[x_pos]
                if len(w_l) != 2 or len(r_l) != 2 or len(out_l) != 2:
                    continue
                if r_nd.op != "reshape":
                    continue
                # Pattern 1: W @ reshape(transpose(X, (1, 0, 2...)), (K, D*C))
                t_nd = r_nd.inputs[0]
                if t_nd.op == "transpose":
                    x_nd = t_nd.inputs[0]
                    perm = tuple(int(ax) for ax in t_nd.attrs["axes"])
                    if (
                        2 <= len(perm) <= 10
                        and perm[0] == 1
                        and perm[1] == 0
                        and perm[2:] == tuple(range(2, len(perm)))
                        and r_nd.spec.shape[0] == x_nd.spec.shape[1]
                    ):
                        k_lbl, batch_lbl = r_l[0], r_l[1]
                        if (
                            k_lbl in w_l
                            and k_lbl not in out_l
                            and batch_lbl not in w_l
                            and batch_lbl in out_l
                        ):
                            m_lbl = w_l[1] if w_l[0] == k_lbl else w_l[0]
                            if m_lbl in out_l:
                                tail_elems = math.prod(
                                    int(d) for d in x_nd.spec.shape[2:]
                                )
                                k_dim = int(x_nd.spec.shape[1])
                                m_dim = int(
                                    w_nd.spec.shape[0 if w_l[0] == m_lbl else 1]
                                )
                                if (
                                    k_dim * tail_elems <= max_inner
                                    and m_dim * tail_elems <= max_inner
                                ):
                                    w_str = "ab" if w_l[0] == m_lbl else "ba"
                                    c_str = "".join(
                                        chr(ord("d") + ci)
                                        for ci in range(len(perm) - 2)
                                    )
                                    x_str = f"cb{c_str}"
                                    y_str = f"ca{c_str}"
                                    y_lead = tensor_ir.einsum(
                                        f"{w_str},{x_str}->{y_str}",
                                        w_nd,
                                        x_nd,
                                        coefficient=coef,
                                    )
                                    if out_l == (m_lbl, batch_lbl):
                                        t_back_perm = (1, 0, *range(2, len(perm)))
                                    else:
                                        t_back_perm = (0, *range(2, len(perm)), 1)
                                    y_t = tensor_ir.transpose(y_lead, t_back_perm)
                                    y_out = tensor_ir.reshape(y_t, nd.spec.indices)
                                    new_nodes.extend((y_lead, y_t, y_out))
                                    rewritten = y_out
                                    break
                # Pattern 2: reshape(X_(D, K, C), (D*K, C)) @ W_(C, M), unwrapping
                # chained reshapes (e.g. from earlier rewritten einsums in the same pass).
                x_nd = r_nd.inputs[0]
                while (
                    x_nd.op == "reshape" and len(x_nd.spec.shape) == 2 and x_nd.inputs
                ):
                    x_nd = x_nd.inputs[0]
                if (
                    len(x_nd.spec.shape) == 3
                    and int(r_nd.spec.shape[1]) == int(x_nd.spec.shape[2])
                    and int(r_nd.spec.shape[0])
                    == int(x_nd.spec.shape[0]) * int(x_nd.spec.shape[1])
                ):
                    batch_lbl, k_lbl = r_l[0], r_l[1]
                    if (
                        k_lbl in w_l
                        and k_lbl not in out_l
                        and batch_lbl not in w_l
                        and batch_lbl in out_l
                        and out_l == (batch_lbl, w_l[1] if w_l[0] == k_lbl else w_l[0])
                    ):
                        m_lbl = w_l[1] if w_l[0] == k_lbl else w_l[0]
                        k_mid = int(x_nd.spec.shape[1])
                        c_in = int(x_nd.spec.shape[2])
                        m_dim = int(w_nd.spec.shape[0 if w_l[0] == m_lbl else 1])
                        if k_mid >= 2 and k_mid * max(c_in, m_dim) <= max_inner:
                            w_str = "cd" if w_l[0] == k_lbl else "dc"
                            y_3d = tensor_ir.einsum(
                                f"abc,{w_str}->abd", x_nd, w_nd, coefficient=coef
                            )
                            y_out = tensor_ir.reshape(y_3d, nd.spec.indices)
                            new_nodes.extend((y_3d, y_out))
                            rewritten = y_out
                            break
            if rewritten is not None:
                repl[nd] = rewritten
                changed = True
                continue
        if cur_in != nd.inputs:
            nd_new = tensor_ir.Node(nd.op, cur_in, nd.spec, nd.attributes)
            repl[nd] = nd_new
            new_nodes.append(nd_new)
        else:
            new_nodes.append(nd)
    if not changed:
        return program
    out_map = {k: _get(v) for k, v in program.outputs.items()}
    return optimize(Program(out_map, tuple(dict.fromkeys(new_nodes))))


def _extract_static_int_list(raw: typing.Any) -> list[int] | None:
    """Flatten a 1D compile-time integer weight feed without importing NumPy."""
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)):
        return None
    out: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int):
            return None
        out.append(int(item))
    return out


def _fold_static_map_runtime_index_ops(
    program: Program,
    *,
    weight_feeds: typing.Mapping[str, typing.Any],
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]],
) -> Program:
    """Lower compile-time-constant 1D runtime_indexed_{scatter_add,select} to static ops.

    When a single-axis ``runtime_indexed_scatter_add`` or ``runtime_indexed_select``
    uses an immutable static integer index table (from ``constant`` or a non-dynamic
    ``weight_feeds`` entry) with in-bounds positions along axis 0, rewriting it into
    static ``scatter_add`` / ``indexed_gather`` eliminates global atomic scatters and
    enables transpose cancellation and static-support sparse contraction fusion.
    """
    if not weight_feeds and not any(
        nd.op == "constant" and nd.spec.dtype == "int64" for nd in program.nodes
    ):
        return program

    repl: dict[tensor_ir.Node, tensor_ir.Node] = {}
    new_nodes: list[tensor_ir.Node] = []
    changed = False

    def _get(nd: tensor_ir.Node) -> tensor_ir.Node:
        return repl.get(nd, nd)

    def _static_positions(map_nd: tensor_ir.Node) -> tuple[int, ...] | None:
        if map_nd.spec.dtype != "int64" or len(map_nd.spec.shape) != 1:
            return None
        n_pos = int(map_nd.spec.shape[0])
        if n_pos <= 0 or n_pos > 1024:
            return None
        if map_nd.op == "constant":
            vals = map_nd.attrs.get("values")
            if vals is None or len(vals) != n_pos:
                return None
            pos: list[int] = []
            for v in vals:
                if isinstance(v, tuple) and len(v) == 2 and int(v[1]) == 1:
                    pos.append(int(v[0]))
                elif isinstance(v, int) and not isinstance(v, bool):
                    pos.append(int(v))
                else:
                    return None
            return tuple(pos)
        if map_nd.op == "input":
            name = map_nd.attrs.get("name")
            if (
                not isinstance(name, str)
                or name in dynamic_axes
                or name not in weight_feeds
            ):
                return None
            pos_l = _extract_static_int_list(weight_feeds[name])
            if pos_l is None or len(pos_l) != n_pos:
                return None
            return tuple(pos_l)
        return None

    for nd in program.nodes:
        cur_in = tuple(_get(c) for c in nd.inputs)
        rewritten: tensor_ir.Node | None = None
        if (
            nd.op in ("runtime_indexed_scatter_add", "runtime_indexed_select")
            and len(cur_in) == 2
            and tuple(nd.attrs["axes"]) == (0,)
            and not nd.spec.symmetries
            and not cur_in[0].spec.symmetries
        ):
            src_nd, map_nd = cur_in
            pos = _static_positions(map_nd)
            if pos is not None:
                if nd.op == "runtime_indexed_scatter_add":
                    out_ext = int(nd.spec.shape[0])
                    if (
                        int(src_nd.spec.shape[0]) == len(pos)
                        and len(src_nd.spec.shape) == len(nd.spec.shape)
                        and all(0 <= p < out_ext for p in pos)
                    ):
                        out_idx0 = nd.spec.indices[0]
                        used_names = {ix.name for ix in src_nd.spec.indices[1:]}
                        if out_idx0.name in used_names:
                            from dataclasses import replace as _dc_replace

                            cand_nm = f"{out_idx0.name}_sc"
                            sfx = 0
                            while cand_nm in used_names:
                                cand_nm = f"{out_idx0.name}_sc{sfx}"
                                sfx += 1
                            out_idx0 = _dc_replace(out_idx0, name=cand_nm)
                        cand = tensor_ir.scatter_add(src_nd, 0, pos, out_idx0)
                        if cand.spec != nd.spec:
                            cand = tensor_ir.Node("reshape", (cand,), nd.spec)
                        rewritten = cand
                else:
                    src_ext = int(src_nd.spec.shape[0])
                    if (
                        int(nd.spec.shape[0]) == len(pos)
                        and len(src_nd.spec.shape) == len(nd.spec.shape)
                        and all(0 <= p < src_ext for p in pos)
                    ):
                        out_idx0 = nd.spec.indices[0]
                        used_names = {ix.name for ix in src_nd.spec.indices[1:]}
                        if out_idx0.name in used_names:
                            from dataclasses import replace as _dc_replace

                            cand_nm = f"{out_idx0.name}_ig"
                            sfx = 0
                            while cand_nm in used_names:
                                cand_nm = f"{out_idx0.name}_ig{sfx}"
                                sfx += 1
                            out_idx0 = _dc_replace(out_idx0, name=cand_nm)
                        cand = tensor_ir.indexed_gather(src_nd, 0, pos, out_idx0)
                        if cand.spec != nd.spec:
                            cand = tensor_ir.Node("reshape", (cand,), nd.spec)
                        rewritten = cand
        if rewritten is not None:
            repl[nd] = rewritten
            changed = True
            new_nodes.append(rewritten)
        elif cur_in != nd.inputs:
            rebuilt = tensor_ir.Node(nd.op, cur_in, nd.spec, nd.attributes)
            repl[nd] = rebuilt
            new_nodes.append(rebuilt)
        else:
            new_nodes.append(nd)
    if not changed:
        return program
    out_map = {k: _get(v) for k, v in program.outputs.items()}
    return optimize(Program(out_map, tuple(dict.fromkeys(new_nodes))))


@typing.overload
def compile_dynamic_program(
    program: Program | DynamicProgramLike,
    *,
    backend: typing.Literal["cuda"] = "cuda",
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]]
    | None = None,
    symbol_order: typing.Sequence[str] | None = None,
    weight_feeds: typing.Mapping[str, typing.Any] | None = None,
    index_target_symbols: typing.Mapping[str, str] | None = None,
    target: str | CudaTargetInfo = "sm_80",
    schedule: TensorSchedule = DEFAULT_DYNAMIC_SCHEDULE,
    max_bytes: int = 64 * 1024**3,
    gemm_precision: GemmPrecisionMode | str = "fp32",
    weight_storage_dtype: WeightStorageDtype | str = "float32",
    prefix: str = "gqc_",
    extra_source: str = "",
    enable_csr_edge_fusion: bool = True,
    enable_node_local_fusion: bool = True,
    enable_macro_tile: bool | None = None,
    fold_static_weights: bool = True,
    out_dir: str | Path | None = None,
    workspace_budget_remat: typing.Literal[False] = False,
    min_cut_tier1_bpu: int = 512,
    min_cut_tier2_bpu: int = 1024,
    use_low_ir: bool | typing.Literal["auto"] = False,
    autotune_cache_dir: str | Path | None = None,
) -> CudaResidentDynamicBundle: ...


@typing.overload
def compile_dynamic_program(
    program: Program | DynamicProgramLike,
    *,
    backend: typing.Literal["cuda"] = "cuda",
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]]
    | None = None,
    symbol_order: typing.Sequence[str] | None = None,
    weight_feeds: typing.Mapping[str, typing.Any] | None = None,
    index_target_symbols: typing.Mapping[str, str] | None = None,
    target: str | CudaTargetInfo = "sm_80",
    schedule: TensorSchedule = DEFAULT_DYNAMIC_SCHEDULE,
    max_bytes: int = 64 * 1024**3,
    gemm_precision: GemmPrecisionMode | str = "fp32",
    weight_storage_dtype: WeightStorageDtype | str = "float32",
    prefix: str = "gqc_",
    extra_source: str = "",
    enable_csr_edge_fusion: bool = True,
    enable_node_local_fusion: bool = True,
    enable_macro_tile: bool | None = None,
    fold_static_weights: bool = True,
    out_dir: str | Path | None = None,
    workspace_budget_remat: typing.Literal[True],
    min_cut_tier1_bpu: int = 512,
    min_cut_tier2_bpu: int = 1024,
    use_low_ir: typing.Literal[False, "auto"] = False,
    autotune_cache_dir: str | Path | None = None,
) -> BudgetedDynamicCudaBundle: ...


@typing.overload
def compile_dynamic_program(
    program: Program | DynamicProgramLike,
    *,
    backend: typing.Literal["cpu"],
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]]
    | None = None,
    symbol_order: typing.Sequence[str] | None = None,
    weight_feeds: typing.Mapping[str, typing.Any] | None = None,
    index_target_symbols: typing.Mapping[str, str] | None = None,
    target: str | CudaTargetInfo = "sm_80",
    schedule: TensorSchedule = DEFAULT_DYNAMIC_SCHEDULE,
    max_bytes: int = 64 * 1024**3,
    gemm_precision: GemmPrecisionMode | str = "fp32",
    weight_storage_dtype: WeightStorageDtype | str = "float32",
    prefix: str = "gqc_",
    extra_source: str = "",
    enable_csr_edge_fusion: bool = True,
    enable_node_local_fusion: bool = True,
    enable_macro_tile: bool | None = None,
    fold_static_weights: bool = True,
    out_dir: str | Path | None = None,
    workspace_budget_remat: typing.Literal[False] = False,
    min_cut_tier1_bpu: int = 512,
    min_cut_tier2_bpu: int = 1024,
    use_low_ir: bool | typing.Literal["auto"] = False,
    autotune_cache_dir: str | Path | None = None,
) -> CpuResidentBundle: ...


@typing.overload
def compile_dynamic_program(
    program: Program | DynamicProgramLike,
    *,
    backend: typing.Literal["webgpu"],
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]]
    | None = None,
    symbol_order: typing.Sequence[str] | None = None,
    weight_feeds: typing.Mapping[str, typing.Any] | None = None,
    index_target_symbols: typing.Mapping[str, str] | None = None,
    target: str | CudaTargetInfo = "sm_80",
    schedule: TensorSchedule = DEFAULT_DYNAMIC_SCHEDULE,
    max_bytes: int = 64 * 1024**3,
    gemm_precision: GemmPrecisionMode | str = "fp32",
    weight_storage_dtype: WeightStorageDtype | str = "float32",
    prefix: str = "gqc_",
    extra_source: str = "",
    enable_csr_edge_fusion: bool = True,
    enable_node_local_fusion: bool = True,
    enable_macro_tile: bool | None = None,
    fold_static_weights: bool = True,
    out_dir: str | Path | None = None,
    workspace_budget_remat: typing.Literal[False] = False,
    min_cut_tier1_bpu: int = 512,
    min_cut_tier2_bpu: int = 1024,
    use_low_ir: bool | typing.Literal["auto"] = False,
    autotune_cache_dir: str | Path | None = None,
) -> WebGpuDynamicBundle: ...


@typing.overload
def compile_dynamic_program(
    program: Program | DynamicProgramLike,
    *,
    backend: DynamicBackendName = "cuda",
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]]
    | None = None,
    symbol_order: typing.Sequence[str] | None = None,
    weight_feeds: typing.Mapping[str, typing.Any] | None = None,
    index_target_symbols: typing.Mapping[str, str] | None = None,
    target: str | CudaTargetInfo = "sm_80",
    schedule: TensorSchedule = DEFAULT_DYNAMIC_SCHEDULE,
    max_bytes: int = 64 * 1024**3,
    gemm_precision: GemmPrecisionMode | str = "fp32",
    weight_storage_dtype: WeightStorageDtype | str = "float32",
    prefix: str = "gqc_",
    extra_source: str = "",
    enable_csr_edge_fusion: bool = True,
    enable_node_local_fusion: bool = True,
    enable_macro_tile: bool | None = None,
    fold_static_weights: bool = True,
    out_dir: str | Path | None = None,
    workspace_budget_remat: bool = False,
    min_cut_tier1_bpu: int = 512,
    min_cut_tier2_bpu: int = 1024,
    use_low_ir: bool | typing.Literal["auto"] = False,
    autotune_cache_dir: str | Path | None = None,
) -> (
    CudaResidentDynamicBundle
    | BudgetedDynamicCudaBundle
    | CpuResidentBundle
    | WebGpuDynamicBundle
): ...


def compile_dynamic_program(
    program: Program | DynamicProgramLike,
    *,
    backend: DynamicBackendName = "cuda",
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]]
    | None = None,
    symbol_order: typing.Sequence[str] | None = None,
    weight_feeds: typing.Mapping[str, typing.Any] | None = None,
    index_target_symbols: typing.Mapping[str, str] | None = None,
    target: str | CudaTargetInfo = "sm_80",
    schedule: TensorSchedule = DEFAULT_DYNAMIC_SCHEDULE,
    max_bytes: int = 64 * 1024**3,
    gemm_precision: GemmPrecisionMode | str = "fp32",
    weight_storage_dtype: WeightStorageDtype | str = "float32",
    prefix: str = "gqc_",
    extra_source: str = "",
    enable_csr_edge_fusion: bool = True,
    enable_node_local_fusion: bool = True,
    enable_macro_tile: bool | None = None,
    fold_static_weights: bool = True,
    out_dir: str | Path | None = None,
    workspace_budget_remat: bool = False,
    min_cut_tier1_bpu: int = 512,
    min_cut_tier2_bpu: int = 1024,
    use_low_ir: bool | typing.Literal["auto"] = False,
    autotune_cache_dir: str | Path | None = None,
) -> (
    CudaResidentDynamicBundle
    | BudgetedDynamicCudaBundle
    | CpuResidentBundle
    | WebGpuDynamicBundle
):
    """Plan and emit any TensorIR ``Program`` or ``DynamicProgramLike`` for CUDA, CPU/WASM, or WebGPU.

    Every domain (DFT SCF/XC, post-HF, geometry, MLIP) enters through the same
    TensorIR + :func:`plan_cuda` + backend emitter stack, sharing identical
    symbolic-axis propagation and ``weights.bin`` serialization.

    When ``workspace_budget_remat=True`` (opt-in, ``backend="cuda"`` only),
    returns a :class:`BudgetedDynamicCudaBundle` containing at most two
    deduplicated variants (``"baseline"`` and ``"min_cut"``) for runtime
    workspace-budget-driven selection.
    """
    resolved_program: Program
    if isinstance(program, Program):
        resolved_program = program
    else:
        if dynamic_axes is None:
            dynamic_axes = program.dynamic_axes
        if symbol_order is None:
            symbol_order = program.symbol_order
        if weight_feeds is None:
            weight_feeds = program.weight_feeds
        if index_target_symbols is None:
            index_target_symbols = program.index_target_symbols
        resolved_program = program.program
    resolved_sym_order = tuple(symbol_order or ())
    dyn_axes = dict(dynamic_axes or {})
    weights = dict(weight_feeds or {})
    if any(nd.op == "region_call" for nd in resolved_program.live_nodes):
        from ..ir.region import inline_regions

        resolved_program = inline_regions(resolved_program)
    if dyn_axes:
        resolved_program = _fold_static_map_runtime_index_ops(
            resolved_program, weight_feeds=weights, dynamic_axes=dyn_axes
        )
    if weights and fold_static_weights:
        # Fold pure static weight subgraphs once at compile time (ALG010),
        # leaving dynamic-axis inputs and differentiable trainables untouched.
        resolved_program, weights = fold_static_weight_subgraphs(
            resolved_program,
            weights,
            exclude_names=frozenset(dyn_axes),
        )
    if not isinstance(use_low_ir, bool) and use_low_ir != "auto":
        raise ValueError(f"use_low_ir must be a bool or 'auto', got {use_low_ir!r}")
    if workspace_budget_remat:
        if use_low_ir is True:
            raise ValueError(
                "use_low_ir=True cannot be combined with workspace_budget_remat=True"
            )
        if backend != "cuda":
            raise ValueError(
                "workspace_budget_remat=True is supported only for backend='cuda'"
            )
        from .cuda_workspace_budget import compile_dynamic_cuda_budgeted

        return compile_dynamic_cuda_budgeted(
            resolved_program,
            dynamic_axes=dyn_axes,
            symbol_order=resolved_sym_order,
            weight_feeds=weights,
            index_target_symbols=index_target_symbols,
            target=target,
            schedule=schedule,
            max_bytes=max_bytes,
            gemm_precision=gemm_precision,
            weight_storage_dtype=weight_storage_dtype,
            prefix=prefix,
            extra_source=extra_source,
            enable_csr_edge_fusion=enable_csr_edge_fusion,
            enable_node_local_fusion=enable_node_local_fusion,
            min_cut_tier1_bpu=min_cut_tier1_bpu,
            min_cut_tier2_bpu=min_cut_tier2_bpu,
        )
    resolved_target = (
        target
        if isinstance(target, CudaTargetInfo)
        else cuda_target_info(normalize_cuda_architecture(target))
    )
    if dyn_axes:
        resolved_program = compact_static_linear_chains(
            resolved_program,
            dynamic_axes=dyn_axes,
            weight_feeds=weights,
            index_target_symbols=index_target_symbols,
        )
    if backend == "cuda" and dyn_axes and enable_node_local_fusion:
        resolved_program = _canonicalize_transposed_batched_einsums(
            resolved_program, max_inner=256
        )
    remat_spec = (
        (
            dyn_axes,
            resolved_sym_order,
            index_target_symbols,
            str(gemm_precision),
            enable_macro_tile,
        )
        if backend == "cuda" and dyn_axes and resolved_sym_order
        else None
    )
    plan = plan_cuda(
        resolved_program,
        resolved_target,
        max_bytes=max_bytes,
        schedule=schedule,
        dynamic_remat_spec=remat_spec,
    )

    should_use_low_ir = False
    if use_low_ir is True:
        should_use_low_ir = True
    elif use_low_ir == "auto":
        from generative_compiler.ir.dynamic_symbolic import _parse_dynamic_axis_spec
        from generative_compiler.low_ir.lower_tensor import supports_low_ir_lowering

        unit_dyn_factors = all(
            _parse_dynamic_axis_spec(spec)[1] == 1
            for ax_map in dyn_axes.values()
            for spec in ax_map.values()
        )
        should_use_low_ir = unit_dyn_factors and supports_low_ir_lowering(
            resolved_program
        )

    if should_use_low_ir:
        from generative_compiler.low_ir.dynamic_bridge import (
            compile_dynamic_program_via_low_ir,
        )

        return compile_dynamic_program_via_low_ir(
            resolved_program,
            plan,
            backend=backend,
            dynamic_axes=dyn_axes,
            symbol_order=resolved_sym_order,
            weight_feeds=weights,
            index_target_symbols=index_target_symbols,
            target=resolved_target,
            gemm_precision=str(gemm_precision),
            weight_storage_dtype=str(weight_storage_dtype),
            prefix=prefix,
            extra_source=extra_source,
            out_dir=out_dir,
            autotune_cache_dir=autotune_cache_dir,
        )

    if backend == "cuda":
        return pack_cuda_resident_dynamic_bundle(
            plan,
            dynamic_axes=dyn_axes,
            symbol_order=resolved_sym_order,
            weight_feeds=weights,
            index_target_symbols=index_target_symbols,
            gemm_precision=gemm_precision,
            weight_storage_dtype=weight_storage_dtype,
            prefix=prefix,
            extra_cuda=extra_source,
            enable_csr_edge_fusion=enable_csr_edge_fusion,
            enable_node_local_fusion=enable_node_local_fusion,
            enable_macro_tile=enable_macro_tile,
        )
    if backend == "cpu":
        return pack_cpu_resident_dynamic_bundle(
            plan,
            dynamic_axes=dyn_axes,
            symbol_order=resolved_sym_order,
            weight_feeds=weights,
            index_target_symbols=index_target_symbols,
            weight_storage_dtype=weight_storage_dtype,
            prefix=prefix,
            extra_cpp=extra_source,
            out_dir=out_dir,
        )
    if backend == "webgpu":
        return pack_webgpu_dynamic_bundle(
            plan,
            dynamic_axes=dyn_axes,
            symbol_order=resolved_sym_order,
            weight_feeds=weights,
            index_target_symbols=index_target_symbols,
            weight_storage_dtype=weight_storage_dtype,
            out_dir=out_dir,
        )
    raise ValueError(
        f"unsupported dynamic backend {backend!r}; expected 'cuda', 'cpu', or 'webgpu'"
    )
