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
from .contracts import (
    DynamicBackendName,
    GemmPrecisionMode,
    WeightStorageDtype,
)
from .cpu_resident_dynamic_emit import pack_cpu_resident_dynamic_bundle
from .cuda_plan import TensorSchedule, plan_cuda
from .cuda_resident_dynamic_emit import (
    CudaResidentDynamicBundle,
    pack_cuda_resident_dynamic_bundle,
)
from .dynamic_symbolic import DynamicAxisSpec
from .optimize import optimize
from .program import Program
from .webgpu_emit import pack_webgpu_dynamic_bundle

if typing.TYPE_CHECKING:
    from pathlib import Path

    from .cpu_resident_emit import CpuResidentBundle
    from .cuda_workspace_budget import BudgetedDynamicCudaBundle
    from .webgpu_emit import WebGpuDynamicBundle

DEFAULT_DYNAMIC_SCHEDULE = TensorSchedule(views=True, fuse=True, direct_gemm=True)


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


def compile_dynamic_program(
    program: Program,
    *,
    backend: DynamicBackendName = "cuda",
    dynamic_axes: typing.Mapping[str, typing.Mapping[int, DynamicAxisSpec]]
    | None = None,
    symbol_order: typing.Sequence[str] = (),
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
    out_dir: str | Path | None = None,
    workspace_budget_remat: bool = False,
    min_cut_tier1_bpu: int = 512,
    min_cut_tier2_bpu: int = 1024,
) -> (
    CudaResidentDynamicBundle
    | BudgetedDynamicCudaBundle
    | CpuResidentBundle
    | WebGpuDynamicBundle
):
    """Plan and emit any TensorIR ``Program`` for CUDA, CPU/WASM, or WebGPU.

    Every domain (DFT SCF/XC, post-HF, geometry, MLIP) enters through the same
    TensorIR + :func:`plan_cuda` + backend emitter stack, sharing identical
    symbolic-axis propagation and ``weights.bin`` serialization.

    When ``workspace_budget_remat=True`` (opt-in, ``backend="cuda"`` only),
    returns a :class:`BudgetedDynamicCudaBundle` containing at most two
    deduplicated variants (``"baseline"`` and ``"min_cut"``) for runtime
    workspace-budget-driven selection.
    """
    if workspace_budget_remat:
        if backend != "cuda":
            raise ValueError(
                "workspace_budget_remat=True is supported only for backend='cuda'"
            )
        from .cuda_workspace_budget import compile_dynamic_cuda_budgeted

        return compile_dynamic_cuda_budgeted(
            program,
            dynamic_axes=dynamic_axes,
            symbol_order=symbol_order,
            weight_feeds=weight_feeds,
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
    dyn_axes = dict(dynamic_axes or {})
    weights = dict(weight_feeds or {})
    if backend == "cuda" and dyn_axes and enable_node_local_fusion:
        program = _canonicalize_transposed_batched_einsums(program, max_inner=256)
    remat_spec = (
        (dyn_axes, tuple(symbol_order), index_target_symbols, str(gemm_precision))
        if backend == "cuda" and dyn_axes and symbol_order
        else None
    )
    plan = plan_cuda(
        program,
        resolved_target,
        max_bytes=max_bytes,
        schedule=schedule,
        dynamic_remat_spec=remat_spec,
    )

    if backend == "cuda":
        return pack_cuda_resident_dynamic_bundle(
            plan,
            dynamic_axes=dyn_axes,
            symbol_order=symbol_order,
            weight_feeds=weights,
            index_target_symbols=index_target_symbols,
            gemm_precision=gemm_precision,
            weight_storage_dtype=weight_storage_dtype,
            prefix=prefix,
            extra_cuda=extra_source,
            enable_csr_edge_fusion=enable_csr_edge_fusion,
            enable_node_local_fusion=enable_node_local_fusion,
        )
    if backend == "cpu":
        return pack_cpu_resident_dynamic_bundle(
            plan,
            dynamic_axes=dyn_axes,
            symbol_order=symbol_order,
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
            symbol_order=symbol_order,
            weight_feeds=weights,
            index_target_symbols=index_target_symbols,
            weight_storage_dtype=weight_storage_dtype,
            out_dir=out_dir,
        )
    raise ValueError(
        f"unsupported dynamic backend {backend!r}; expected 'cuda', 'cpu', or 'webgpu'"
    )
