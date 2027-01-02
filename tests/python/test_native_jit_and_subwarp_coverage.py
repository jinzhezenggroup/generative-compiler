"""Comprehensive CPU-only branch-coverage tests for ``native_jit`` and ``cuda_dynamic_edge_demat_subwarp``.

Exercises:
- ``generative_compiler.backends.cuda.cuda_dynamic_edge_demat_subwarp``:
  - Scatter peeling (``stop_gradient``, nested ``concat``, flattening ``reshape``).
  - Forward & backward placement analysis (``LanePlacement`` propagation,
    ``_request_fwd`` upgrades/conflicts, forward verification adjustments,
    wide/narrow/f64/uniform-const backward gather peeling, and rejection paths).
  - Lockstep sharded SSA emission (``_emit_sharded_subgraph``) across every
    supported op, dtype (f32/f64/int64/bool), phase/alignment/guard variant,
    ``_materialize_replicated``, ``_read_for_sharded_elem``, spline caching,
    shrinking/expanding/small einsums, reductions, and unsupported-op errors.
  - Full forward + backward subwarp kernel emission (``EW=4`` and ``EW=8``) on
    both synthetic plans and a real traced TensorIR edge-MLIP graph, plus
    ``try_emit_subwarp_edge_demat_fwd`` SMEM threshold gating.
- ``generative_compiler.backends.native_jit``:
  - Compiler/env/cache helpers (``_probe_nvcc_version``,
    ``_resolve_nvcc_arch_flags``, ``_default_cache_dir``, ``_find_cxx_compiler``,
    ``_find_nvcc``, ``_dtype_to_numpy``, ``_atomic_build_shared``, ``_load_cdll``).
  - ``_CudaVariantRuntime`` full lifecycle, symbol binding (optional symbols
    present and absent), weight loading, external callback registration,
    budgeted/unbudgeted preparation, error recovery, and bound/unbound
    ``run_raw_ptrs``.
  - ``CompiledDynamicProgram`` in multi-variant CUDA mode, single-variant CUDA
    mode (with and without ``workspace_layout`` and ``shared_workspace``), and
    real compiled CPU mode (tiny slot-view path, >4 KiB zero-copy bound path,
    zero-size dynamic dimensions, non-contiguous inputs, validation errors,
    bound/unbound raw pointers, ``infer_sym_extents``, and ``output_shape``).
  - ``_compile_cuda_so``, ``compile_and_load`` dispatch paths,
    ``_reconstruct_specs_from_manifest``, and ``load_exported_program`` (single
    and sharded weights, directory/``.so``/manifest/artifact inputs, and all
    error diagnostics).
"""

from __future__ import annotations

import ctypes
import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from generative_compiler.backends import native_jit
from generative_compiler.backends.cuda.cuda_dynamic_edge_demat import (
    EdgeDematBwdGatherSpec,
    EdgeDematCostDecision,
    EdgeDematScatterSpec,
    GeneralEdgeDematMatch,
)
from generative_compiler.backends.cuda.cuda_dynamic_edge_demat_subwarp import (
    LanePlacement,
    _analyze_subwarp_plan,
    _emit_sharded_subgraph,
    _peel_scatter_pieces,
    try_emit_subwarp_edge_demat_fwd,
    try_emit_subwarp_edge_demat_kernels,
)
from generative_compiler.backends.cuda.cuda_workspace_budget import (
    WorkspaceBudgetExceededError,
)
from generative_compiler.backends.native_jit import (
    CompiledDynamicProgram,
    _atomic_build_shared,
    _compile_cuda_so,
    _CudaVariantRuntime,
    _default_cache_dir,
    _dtype_to_numpy,
    _find_cxx_compiler,
    _find_nvcc,
    _load_cdll,
    _probe_nvcc_version,
    _reconstruct_specs_from_manifest,
    _resolve_nvcc_arch_flags,
    compile_and_load,
    load_exported_program,
)
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.ir.dynamic_symbolic import SymDim
from generative_compiler.ir.program import Program
from generative_compiler.mlip.spec import EdgeGraphInputs, trace_edge_mlip
from generative_compiler.tensor.ir import add, input_tensor, multiply
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec

# =============================================================================
# Part 1: Synthetic Plan Builder & Tests for cuda_dynamic_edge_demat_subwarp
# =============================================================================


class _FakeSubwarpBuilder:
    """Lightweight TensorIR step-plan builder for subwarp unit tests.

    Constructs ``plan.steps`` entries with the minimal ``.node.{op, attrs, spec}``
    and ``.inputs`` interface consumed by ``cuda_dynamic_edge_demat_subwarp`` so
    every analysis branch and SSA emitter path can be tested deterministically
    in milliseconds without running full CUDA codegen.
    """

    def __init__(self) -> None:
        self.steps: list[Any] = []
        self.sym_shapes: list[tuple[SymDim, ...]] = []
        self.static_offsets: dict[int, int] = {}
        self.uniform_constants: dict[int, Any] = {}
        self._next_static_off = 0

    @property
    def plan(self) -> Any:
        return SimpleNamespace(steps=self.steps)

    def add_step(
        self,
        op: str,
        inputs: tuple[int, ...] = (),
        *,
        shape: tuple[int | str, ...],
        dtype: str = "float32",
        attrs: dict[str, Any] | None = None,
        static_arena: bool = False,
        uniform_const: Any = None,
    ) -> int:
        """Append a step with symbolic/static shape and return its step id."""
        sym_sh: list[SymDim] = []
        concrete_sh: list[int] = []
        for dim in shape:
            if isinstance(dim, str):
                sym_sh.append(SymDim(dim, 1))
                concrete_sh.append(4)
            else:
                sym_sh.append(SymDim(None, int(dim)))
                concrete_sh.append(int(dim))
        sid = len(self.steps)
        node = SimpleNamespace(
            op=op,
            attrs=dict(attrs or {}),
            spec=SimpleNamespace(dtype=dtype, shape=tuple(concrete_sh)),
        )
        self.steps.append(SimpleNamespace(node=node, inputs=tuple(inputs)))
        self.sym_shapes.append(tuple(sym_sh))
        if static_arena:
            self.static_offsets[sid] = self._next_static_off
            elem_bytes = 8 if dtype in ("float64", "int64") else 4
            n_elems = 1
            for d in concrete_sh:
                n_elems *= d
            self._next_static_off += max(64, ((n_elems * elem_bytes + 63) // 64) * 64)
        if uniform_const is not None:
            self.uniform_constants[sid] = uniform_const
        return sid

    def make_match(
        self,
        *,
        edge_vec_step: int,
        dst_idx_step: int = 0,
        dst_type_e_step: int | None = None,
        src_type_e_step: int | None = None,
        fwd_scatters: tuple[EdgeDematScatterSpec, ...],
        bwd_gathers: tuple[EdgeDematBwdGatherSpec, ...] = (),
        edge_grad_step: int = 0,
        fwd_edge_steps: tuple[int, ...],
        bwd_edge_steps: tuple[int, ...] = (),
    ) -> GeneralEdgeDematMatch:
        """Construct a ``GeneralEdgeDematMatch`` pointing at steps in this builder."""
        cost = EdgeDematCostDecision(
            profitable=True,
            saved_e_slots=2,
            saved_bytes_per_edge=256,
            fwd_edge_ops=4,
            bwd_edge_ops=4,
            out_width=sum(s.width for s in fwd_scatters),
            rationale="synthetic-test",
        )
        return GeneralEdgeDematMatch(
            edge_vec_step=edge_vec_step,
            dst_idx_step=dst_idx_step,
            dst_type_e_step=dst_type_e_step,
            src_type_e_step=src_type_e_step,
            fwd_scatters=fwd_scatters,
            bwd_gathers=bwd_gathers,
            fwd_anchor_step=fwd_scatters[0].fwd_scatter_step,
            out_width=sum(s.width for s in fwd_scatters),
            edge_grad_step=edge_grad_step,
            fwd_edge_steps=fwd_edge_steps,
            bwd_edge_steps=bwd_edge_steps,
            all_absorbed_e_steps=frozenset(fwd_edge_steps) | frozenset(bwd_edge_steps),
            cost=cost,
        )


def _base_edge_inputs(b: _FakeSubwarpBuilder) -> tuple[int, int, int, int]:
    """Create standard (edge_vec, dst_idx, dst_type_e, src_type_e) steps."""
    edge_vec = b.add_step("input", shape=("E", 3), dtype="float32")
    dst_idx = b.add_step("input", shape=("E",), dtype="int64")
    ti = b.add_step("input", shape=("E",), dtype="int64")
    tj = b.add_step("input", shape=("E",), dtype="int64")
    return edge_vec, dst_idx, ti, tj


def _add_r_scalar(b: _FakeSubwarpBuilder, edge_vec: int) -> tuple[int, int, int]:
    """Build r2 -> r scalar edge steps from edge_vec."""
    sq = b.add_step("multiply", (edge_vec, edge_vec), shape=("E", 3))
    r2 = b.add_step("reduce", (sq,), shape=("E",), attrs={"axes": (1,)})
    r = b.add_step("sqrt", (r2,), shape=("E",))
    return sq, r2, r


def test_subwarp_peel_scatter_pieces() -> None:
    """Exercise all branches of ``_peel_scatter_pieces``."""
    b = _FakeSubwarpBuilder()
    s_base = b.add_step("input", shape=("E", 2, 16))
    s_flat = b.add_step("reshape", (s_base,), shape=("E", 32))
    s_scalar = b.add_step("input", shape=("E",))
    s_scalar_2d = b.add_step("reshape", (s_scalar,), shape=("E", 1))
    s_cat = b.add_step(
        "concat", (s_flat, s_scalar_2d), shape=("E", 33), attrs={"axis": 1}
    )
    s_sg = b.add_step("stop_gradient", (s_cat,), shape=("E", 33))
    fwd_set = {s_base, s_flat, s_scalar, s_scalar_2d, s_cat, s_sg}

    pieces = _peel_scatter_pieces(b.plan, b.sym_shapes, s_sg, 0, 0, "float32", fwd_set)
    assert pieces == [
        (0, 0, s_base, (1, 2, 16), "float32"),
        (0, 32, s_scalar, (1,), "float32"),
    ]

    # Non-peelable reshape (expanding rank from 1D non-scalar to 2D) stays intact.
    s_vec = b.add_step("input", shape=("E", 8))
    s_expand = b.add_step("reshape", (s_vec,), shape=("E", 2, 4))
    fwd_set2 = {s_vec, s_expand}
    pieces2 = _peel_scatter_pieces(
        b.plan, b.sym_shapes, s_expand, 1, 4, "float32", fwd_set2
    )
    assert pieces2 == [(1, 4, s_expand, (1, 2, 4), "float32")]


def test_subwarp_forward_analysis_paths_and_rejections() -> None:
    """Exercise forward placement propagation, adjustments, and rejection paths."""

    def _make_simple_spline_fwd(
        *,
        width: int = 40,
        extra_f64_scatter: bool = False,
        extra_small_f32_scatter: bool = False,
        ew: int = 4,
        max_regs: int = 40,
    ) -> tuple[_FakeSubwarpBuilder, GeneralEdgeDematMatch, Any]:
        b = _FakeSubwarpBuilder()
        ev, dst, ti, tj = _base_edge_inputs(b)
        sq, r2, r = _add_r_scalar(b, ev)
        ctbl = b.add_step("input", shape=(16, width, 4), static_arena=True)
        sp = b.add_step(
            "cubic_spline_1d",
            (r, ctbl),
            shape=("E", width),
            attrs={"lower": (0, 1), "inv_step": (2, 1), "deriv": 0},
        )
        sc0_step = b.add_step(
            "runtime_indexed_scatter_add", (sp, dst), shape=("N", width)
        )
        scatters = [EdgeDematScatterSpec(sc0_step, sp, width, "float32")]
        fwd_steps = [ev, ti, tj, sq, r2, r, sp]
        if extra_f64_scatter:
            r_f64 = b.add_step("cast", (r,), shape=("E",), dtype="float64")
            sc1_step = b.add_step(
                "runtime_indexed_scatter_add",
                (r_f64, dst),
                shape=("N",),
                dtype="float64",
            )
            scatters.append(EdgeDematScatterSpec(sc1_step, r_f64, 1, "float64"))
            fwd_steps.append(r_f64)
        if extra_small_f32_scatter:
            r_2d = b.add_step("reshape", (r,), shape=("E", 1))
            sc2_step = b.add_step(
                "runtime_indexed_scatter_add", (r_2d, dst), shape=("N", 1)
            )
            scatters.append(EdgeDematScatterSpec(sc2_step, r_2d, 1, "float32"))
            fwd_steps.append(r_2d)
        m = b.make_match(
            edge_vec_step=ev,
            dst_idx_step=dst,
            dst_type_e_step=ti,
            src_type_e_step=tj,
            fwd_scatters=tuple(scatters),
            fwd_edge_steps=tuple(fwd_steps),
        )
        res = _analyze_subwarp_plan(
            m,
            plan=b.plan,
            sym_shapes=b.sym_shapes,
            ew=ew,
            max_acc_regs_per_lane=max_regs,
            fwd_only=True,
        )
        return b, m, res

    # 1. Mixed wide f32 + small f64 + small f32 scatters succeed.
    _, _, plan_ok = _make_simple_spline_fwd(
        width=40, extra_f64_scatter=True, extra_small_f32_scatter=True
    )
    assert plan_ok is not None
    assert len(plan_ok.fwd_pieces) == 3

    # 2. No wide piece (width < ew) -> None.
    _, _, plan_narrow = _make_simple_spline_fwd(width=2, ew=4)
    assert plan_narrow is None

    # 3. Exceeds max_acc_regs_per_lane -> None.
    _, _, plan_oom = _make_simple_spline_fwd(width=40, ew=4, max_regs=4)
    assert plan_oom is None

    # 4. Conflicting fwd_demand on the same scatter payload step -> None.
    b = _FakeSubwarpBuilder()
    ev, dst, ti, tj = _base_edge_inputs(b)
    sq, r2, r = _add_r_scalar(b, ev)
    ctbl = b.add_step("input", shape=(8, 20, 4), static_arena=True)
    sp = b.add_step(
        "cubic_spline_1d",
        (r, ctbl),
        shape=("E", 20),
        attrs={"lower": (0, 1), "inv_step": (1, 1)},
    )
    sc0 = b.add_step("runtime_indexed_scatter_add", (sp, dst), shape=("N", 20))
    sc1 = b.add_step(
        "runtime_indexed_scatter_add", (sp, dst), shape=("N", 20), dtype="float64"
    )
    m = b.make_match(
        edge_vec_step=ev,
        dst_idx_step=dst,
        fwd_scatters=(
            EdgeDematScatterSpec(sc0, sp, 20, "float32"),
            EdgeDematScatterSpec(sc1, sp, 20, "float64"),
        ),
        fwd_edge_steps=(ev, sq, r2, r, sp),
    )
    assert (
        _analyze_subwarp_plan(
            m, plan=b.plan, sym_shapes=b.sym_shapes, ew=4, fwd_only=True
        )
        is None
    )

    # 5. Rich forward DAG exercising stop_gradient, reshape, broadcast (creating and
    #    preserving sharded axis), transpose, aligned & unaligned slice, small
    #    replicated slice of wide sharded tensor, concat (along sharded & non-sharded
    #    axes), runtime_indexed_select, einsum (sharded K & replicated K), reduce
    #    (non-sharded axis & replicated collapsing sharded axis), and elementwise ops.
    b = _FakeSubwarpBuilder()
    ev, dst, ti, tj = _base_edge_inputs(b)
    sq, r2, r = _add_r_scalar(b, ev)
    ctbl = b.add_step("input", shape=(8, 32, 4), static_arena=True)
    sp = b.add_step(
        "cubic_spline_1d",
        (r, ctbl),
        shape=("E", 32),
        attrs={"lower": (0, 1), "inv_step": (1, 1)},
    )
    # Small replicated slice (<= 8 elems) of wide sharded spline -> broadcast via shfl.
    gate_sl = b.add_step(
        "slice", (sp,), shape=("E", 2), attrs={"ranges": ((0, 4), (0, 2))}
    )
    gate_tot = b.add_step("reduce", (gate_sl,), shape=("E",), attrs={"axes": (1,)})
    # Broadcast replicated scalar along sharded axis.
    gate_bc = b.add_step(
        "broadcast", (gate_tot,), shape=("E", 16), attrs={"axes": (0,)}
    )
    # Aligned slice + unaligned slice (start=1, phase=0) + concat along axis 1.
    sl_a = b.add_step(
        "slice", (sp,), shape=("E", 8), attrs={"ranges": ((0, 4), (0, 8))}
    )
    sl_b = b.add_step(
        "slice", (sp,), shape=("E", 8), attrs={"ranges": ((0, 4), (1, 9))}
    )
    cat_1 = b.add_step("concat", (sl_a, sl_b), shape=("E", 16), attrs={"axis": 1})
    # Sharded einsum (K=16 >= ew=4) + replicated-input einsum (K=3 < ew=4).
    w16 = b.add_step("input", shape=(16, 16), static_arena=True)
    e_sh = b.add_step(
        "einsum",
        (cat_1, w16),
        shape=("E", 16),
        attrs={"labels": ((0, 1), (1, 2)), "output": (0, 2)},
    )
    w3 = b.add_step("input", shape=(3, 16), static_arena=True)
    e_rep = b.add_step(
        "einsum",
        (ev, w3),
        shape=("E", 16),
        attrs={"labels": ((0, 1), (1, 2)), "output": (0, 2)},
    )
    # Table select + stop_gradient + reshape + transpose + broadcast + concat non-sharded + reduce.
    tab = b.add_step("input", shape=(4, 16), static_arena=True)
    sel = b.add_step("runtime_indexed_select", (tab, ti), shape=("E", 16))
    sum16 = b.add_step(
        "add",
        (e_sh, e_rep, sel),
        shape=("E", 16),
        attrs={"coefficients": ((1, 1), (1, 1), (1, 1))},
    )
    gated = b.add_step("multiply", (sum16, gate_bc), shape=("E", 16))
    sg = b.add_step("stop_gradient", (gated,), shape=("E", 16))
    bc3 = b.add_step("broadcast", (sg,), shape=("E", 2, 16), attrs={"axes": (0, 2)})
    tr3 = b.add_step("transpose", (bc3,), shape=("E", 16, 2), attrs={"axes": (0, 2, 1)})
    tr3_back = b.add_step(
        "transpose", (tr3,), shape=("E", 2, 16), attrs={"axes": (0, 2, 1)}
    )
    cat_outer = b.add_step(
        "concat", (bc3, tr3_back), shape=("E", 4, 16), attrs={"axis": 1}
    )
    red_outer = b.add_step(
        "reduce", (cat_outer,), shape=("E", 16), attrs={"axes": (1,)}
    )
    rs_2d = b.add_step("reshape", (red_outer,), shape=("E", 1, 16))
    out_32 = b.add_step(
        "concat",
        (b.add_step("reshape", (rs_2d,), shape=("E", 16)), sum16),
        shape=("E", 32),
        attrs={"axis": 1},
    )
    sc_step = b.add_step("runtime_indexed_scatter_add", (out_32, dst), shape=("N", 32))
    fwd_steps = tuple(s for s in range(sc_step) if s not in (dst, ctbl, w16, w3, tab))
    m = b.make_match(
        edge_vec_step=ev,
        dst_idx_step=dst,
        dst_type_e_step=ti,
        src_type_e_step=tj,
        fwd_scatters=(EdgeDematScatterSpec(sc_step, out_32, 32, "float32"),),
        fwd_edge_steps=fwd_steps,
    )
    sw_plan = _analyze_subwarp_plan(
        m, plan=b.plan, sym_shapes=b.sym_shapes, ew=4, fwd_only=True
    )
    assert sw_plan is not None
    assert sw_plan.fwd_placements[sp] == LanePlacement("sharded", 1, 0)
    assert sw_plan.fwd_placements[gate_sl] == LanePlacement("replicated")
    assert sw_plan.fwd_placements[gate_bc] == LanePlacement("replicated")

    # 6. Targeted forward rejection cases.
    def _check_fwd_reject(build_fn: Any) -> None:
        bb = _FakeSubwarpBuilder()
        ev_, dst_, ti_, tj_ = _base_edge_inputs(bb)
        payload, extra_fwd = build_fn(bb, ev_, ti_, tj_)
        w_out = int(np.prod([d.factor for d in bb.sym_shapes[payload][1:]]))
        sc_ = bb.add_step(
            "runtime_indexed_scatter_add", (payload, dst_), shape=("N", w_out)
        )
        mm = bb.make_match(
            edge_vec_step=ev_,
            dst_idx_step=dst_,
            dst_type_e_step=ti_,
            src_type_e_step=tj_,
            fwd_scatters=(EdgeDematScatterSpec(sc_, payload, w_out, "float32"),),
            fwd_edge_steps=(ev_, ti_, tj_, *extra_fwd),
        )
        assert (
            _analyze_subwarp_plan(
                mm, plan=bb.plan, sym_shapes=bb.sym_shapes, ew=4, fwd_only=True
            )
            is None
        )

    # 6a. Unsupported op in sharded forward path.
    def _rej_unknown(
        bb: _FakeSubwarpBuilder, ev_: int, *_: int
    ) -> tuple[int, tuple[int, ...]]:
        bad = bb.add_step("mystery_op", (ev_,), shape=("E", 20))
        return bad, (bad,)

    _check_fwd_reject(_rej_unknown)

    # 6b. Reshape changing trailing dimension (wrap with tanh so scatter peeling doesn't peel rs).
    def _rej_reshape(
        bb: _FakeSubwarpBuilder, ev_: int, ti_: int, *_: int
    ) -> tuple[int, tuple[int, ...]]:
        ct = bb.add_step("input", shape=(4, 4, 10), static_arena=True)
        x = bb.add_step("runtime_indexed_select", (ct, ti_), shape=("E", 4, 10))
        rs = bb.add_step("reshape", (x,), shape=("E", 2, 20))
        out = bb.add_step("tanh", (rs,), shape=("E", 2, 20))
        return out, (x, rs, out)

    _check_fwd_reject(_rej_reshape)

    # 6c. Unaligned concat along sharded axis (wrap with tanh so scatter peeling doesn't peel concat).
    def _rej_concat_unaligned(
        bb: _FakeSubwarpBuilder, ev_: int, *_: int
    ) -> tuple[int, tuple[int, ...]]:
        sq_, r2_, r_ = _add_r_scalar(bb, ev_)
        c1 = bb.add_step("input", shape=(4, 3, 4), static_arena=True)
        c2 = bb.add_step("input", shape=(4, 17, 4), static_arena=True)
        s1 = bb.add_step(
            "cubic_spline_1d",
            (r_, c1),
            shape=("E", 3),
            attrs={"lower": (0, 1), "inv_step": (1, 1)},
        )
        s2 = bb.add_step(
            "cubic_spline_1d",
            (r_, c2),
            shape=("E", 17),
            attrs={"lower": (0, 1), "inv_step": (1, 1)},
        )
        cat = bb.add_step("concat", (s1, s2), shape=("E", 20), attrs={"axis": 1})
        out = bb.add_step("tanh", (cat,), shape=("E", 20))
        return out, (sq_, r2_, r_, s1, s2, cat, out)

    _check_fwd_reject(_rej_concat_unaligned)

    # 6d. Einsum with K > 64.
    def _rej_einsum_big_k(
        bb: _FakeSubwarpBuilder, ev_: int, *_: int
    ) -> tuple[int, tuple[int, ...]]:
        sq_, r2_, r_ = _add_r_scalar(bb, ev_)
        c80 = bb.add_step("input", shape=(4, 80, 4), static_arena=True)
        sp80 = bb.add_step(
            "cubic_spline_1d",
            (r_, c80),
            shape=("E", 80),
            attrs={"lower": (0, 1), "inv_step": (1, 1)},
        )
        w = bb.add_step("input", shape=(80, 20), static_arena=True)
        em = bb.add_step(
            "einsum",
            (sp80, w),
            shape=("E", 20),
            attrs={"labels": ((0, 1), (1, 2)), "output": (0, 2)},
        )
        return em, (sq_, r2_, r_, sp80, em)

    _check_fwd_reject(_rej_einsum_big_k)

    # 6e. Conflicting sharded phases on same tensor via two slices with different alignments + transpose.
    def _rej_phase_conflict(
        bb: _FakeSubwarpBuilder, ev_: int, *_: int
    ) -> tuple[int, tuple[int, ...]]:
        sq_, r2_, r_ = _add_r_scalar(bb, ev_)
        c16 = bb.add_step("input", shape=(4, 24, 4), static_arena=True)
        sp24 = bb.add_step(
            "cubic_spline_1d",
            (r_, c16),
            shape=("E", 24),
            attrs={"lower": (0, 1), "inv_step": (1, 1)},
        )
        # Request sp24 with axis 1 (from add) and also as replicated > 32 (triggers _request_fwd False).
        c40 = bb.add_step("input", shape=(4, 40, 4), static_arena=True)
        sp40 = bb.add_step(
            "cubic_spline_1d",
            (r_, c40),
            shape=("E", 40),
            attrs={"lower": (0, 1), "inv_step": (1, 1)},
        )
        # Non-slice replicated consumer (tanh -> reduce) forces sp40 replicated while wide scatter wants sharded.
        sl_big = bb.add_step(
            "slice", (sp40,), shape=("E", 12), attrs={"ranges": ((0, 4), (0, 12))}
        )
        red_s = bb.add_step("reduce", (sl_big,), shape=("E",), attrs={"axes": (1,)})
        bc_s = bb.add_step("broadcast", (red_s,), shape=("E", 40), attrs={"axes": (0,)})
        out = bb.add_step("multiply", (sp40, bc_s), shape=("E", 40))
        return out, (sq_, r2_, r_, sp24, sp40, sl_big, red_s, bc_s, out)

    _check_fwd_reject(_rej_phase_conflict)

    # 6f. Broadcast-only scatter piece (all replicated inputs -> scatter downgraded -> None).
    def _rej_broadcast_only(
        bb: _FakeSubwarpBuilder, ev_: int, *_: int
    ) -> tuple[int, tuple[int, ...]]:
        sq_, r2_, r_ = _add_r_scalar(bb, ev_)
        bc = bb.add_step("broadcast", (r_,), shape=("E", 20), attrs={"axes": (0,)})
        doubled = bb.add_step(
            "add", (bc, bc), shape=("E", 20), attrs={"coefficients": ((1, 1), (1, 1))}
        )
        return doubled, (sq_, r2_, r_, bc, doubled)

    _check_fwd_reject(_rej_broadcast_only)

    # 6g. Small (<= 32) tensor shared by both replicated and sharded consumer upgrades to replicated
    #     causing slice input not sharded -> cleanly rejected in step 4 verification.
    def _rej_upgraded_slice(
        bb: _FakeSubwarpBuilder, ev_: int, *_: int
    ) -> tuple[int, tuple[int, ...]]:
        sq_, r2_, r_ = _add_r_scalar(bb, ev_)
        c24 = bb.add_step("input", shape=(4, 24, 4), static_arena=True)
        sp24 = bb.add_step(
            "cubic_spline_1d",
            (r_, c24),
            shape=("E", 24),
            attrs={"lower": (0, 1), "inv_step": (1, 1)},
        )
        sl_mid = bb.add_step(
            "slice", (sp24,), shape=("E", 10), attrs={"ranges": ((0, 4), (0, 10))}
        )
        red_s = bb.add_step("reduce", (sl_mid,), shape=("E",), attrs={"axes": (1,)})
        bc_s = bb.add_step("broadcast", (red_s,), shape=("E", 20), attrs={"axes": (0,)})
        sl_w = bb.add_step(
            "slice", (sp24,), shape=("E", 20), attrs={"ranges": ((0, 4), (0, 20))}
        )
        out = bb.add_step("multiply", (sl_w, bc_s), shape=("E", 20))
        return out, (sq_, r2_, r_, sp24, sl_mid, red_s, bc_s, sl_w, out)

    _check_fwd_reject(_rej_upgraded_slice)

    # 6h. Sharded request reaching ext_fwd (edge_vec) directly -> False.
    def _rej_ext_fwd_sharded(
        bb: _FakeSubwarpBuilder, ev_: int, *_: int
    ) -> tuple[int, tuple[int, ...]]:
        # edge_vec has width 3; with ew=2, width 3 >= 2 tries to shard edge_vec!
        sg = bb.add_step("stop_gradient", (ev_,), shape=("E", 3))
        return sg, (sg,)

    bb = _FakeSubwarpBuilder()
    ev_, dst_, _ti, _tj = _base_edge_inputs(bb)
    sg_ = bb.add_step("stop_gradient", (ev_,), shape=("E", 3))
    sc_ = bb.add_step("runtime_indexed_scatter_add", (sg_, dst_), shape=("N", 3))
    mm = bb.make_match(
        edge_vec_step=ev_,
        dst_idx_step=dst_,
        fwd_scatters=(EdgeDematScatterSpec(sc_, sg_, 3, "float32"),),
        fwd_edge_steps=(ev_, sg_),
    )
    assert (
        _analyze_subwarp_plan(
            mm, plan=bb.plan, sym_shapes=bb.sym_shapes, ew=2, fwd_only=True
        )
        is None
    )


def test_subwarp_backward_analysis_paths_and_rejections() -> None:
    """Exercise backward gather peeling, every backward op placement rule, and rejections."""

    def _build_full_fwd_bwd(
        *,
        include_extra_ops: bool = True,
        max_regs: int = 64,
        break_mode: str | None = None,
    ) -> tuple[_FakeSubwarpBuilder, GeneralEdgeDematMatch, Any]:
        b = _FakeSubwarpBuilder()
        ev, dst, ti, tj = _base_edge_inputs(b)
        sq, r2, r = _add_r_scalar(b, ev)
        ctbl = b.add_step("input", shape=(8, 40, 4), static_arena=True)
        sp = b.add_step(
            "cubic_spline_1d",
            (r, ctbl),
            shape=("E", 40),
            attrs={"lower": (0, 1), "inv_step": (2, 1), "deriv": 0},
        )
        # Forward scatter: wide 40 f32 + narrow 1 f64.
        # Include a sharded bool predicate in forward so backward can reuse it in sharded where().
        sp_sl8_fwd = b.add_step(
            "slice", (sp,), shape=("E", 8), attrs={"ranges": ((0, 4), (0, 8))}
        )
        r_bc8_fwd = b.add_step("broadcast", (r,), shape=("E", 8), attrs={"axes": (0,)})
        sh_cond = b.add_step(
            "greater", (sp_sl8_fwd, r_bc8_fwd), shape=("E", 8), dtype="bool"
        )
        sp_gated = b.add_step(
            "where", (sh_cond, sp_sl8_fwd, sp_sl8_fwd), shape=("E", 8)
        )
        sp_tail = b.add_step(
            "slice", (sp,), shape=("E", 32), attrs={"ranges": ((0, 4), (8, 40))}
        )
        sp_out = b.add_step(
            "concat", (sp_gated, sp_tail), shape=("E", 40), attrs={"axis": 1}
        )
        r_f64 = b.add_step("cast", (r,), shape=("E",), dtype="float64")
        sc0 = b.add_step("runtime_indexed_scatter_add", (sp_out, dst), shape=("N", 40))
        sc1 = b.add_step(
            "runtime_indexed_scatter_add", (r_f64, dst), shape=("N",), dtype="float64"
        )
        fwd_steps = (
            ev,
            ti,
            tj,
            sq,
            r2,
            r,
            sp,
            sp_sl8_fwd,
            r_bc8_fwd,
            sh_cond,
            sp_gated,
            sp_tail,
            sp_out,
            r_f64,
        )

        # Backward gathers:
        # g0: wide 40 f32 -> slice [0:32] -> reshape (E, 2, 16) [sharded],
        #                 -> slice [32:40] [sharded without reshape],
        #                 -> slice [39:40] -> reshape (E,) [partial_sum 1D].
        # g1: narrow f64 (uniform const)
        # g2: narrow f32 (<= 16, non-uniform)
        # g3: unused gather (no consumers)
        dout0 = b.add_step("input", shape=("N", 40))
        dout2 = b.add_step("input", shape=("N", 2))
        dout3 = b.add_step("input", shape=("N", 4))
        g0 = b.add_step("runtime_indexed_select", (dout0, dst), shape=("E", 40))
        g1 = b.add_step("input", shape=("E",), dtype="float64")
        g2 = b.add_step("runtime_indexed_select", (dout2, dst), shape=("E", 2))
        g3 = b.add_step("runtime_indexed_select", (dout3, dst), shape=("E", 4))

        bwd_steps: list[int] = []

        def _b(
            op: str, inputs: tuple[int, ...], shape: tuple[int | str, ...], **kw: Any
        ) -> int:
            sid = b.add_step(op, inputs, shape=shape, **kw)
            bwd_steps.append(sid)
            return sid

        if break_mode == "non_slice_consumer":
            bad_c = _b(
                "add", (g0, sp), ("E", 40), attrs={"coefficients": ((1, 1), (1, 1))}
            )
            red_b = _b("reduce", (bad_c,), ("E",), attrs={"axes": (1,)})
            eg = _b(
                "multiply",
                (ev, _b("broadcast", (red_b,), ("E", 3), attrs={"axes": (0,)})),
                ("E", 3),
            )
        elif break_mode == "non_2d_slice":
            bad_sl = _b("slice", (g0,), ("E", 40), attrs={"ranges": ((0, 4),)})
            red_b = _b("reduce", (bad_sl,), ("E",), attrs={"axes": (1,)})
            eg = _b(
                "multiply",
                (ev, _b("broadcast", (red_b,), ("E", 3), attrs={"axes": (0,)})),
                ("E", 3),
            )
        elif break_mode == "reshape_mismatch":
            sl0 = _b("slice", (g0,), ("E", 32), attrs={"ranges": ((0, 4), (0, 32))})
            bad_rs = _b("reshape", (sl0,), ("E", 3, 16))
            red_b = _b("reduce", (bad_rs,), ("E",), attrs={"axes": (1, 2)})
            eg = _b(
                "multiply",
                (ev, _b("broadcast", (red_b,), ("E", 3), attrs={"axes": (0,)})),
                ("E", 3),
            )
        else:
            sl0 = _b("slice", (g0,), ("E", 32), attrs={"ranges": ((0, 4), (0, 32))})
            rs0 = _b("reshape", (sl0,), ("E", 2, 16))
            sl1 = _b("slice", (g0,), ("E", 8), attrs={"ranges": ((0, 4), (32, 40))})
            sl_one = _b("slice", (g0,), ("E", 1), attrs={"ranges": ((0, 4), (39, 40))})
            rs_one = _b("reshape", (sl_one,), ("E",))

            # Backward cubic_spline_1d (deriv=1) sharded + narrow replicated.
            sp_d1 = _b(
                "cubic_spline_1d",
                (r, ctbl),
                ("E", 40),
                attrs={"lower": (0, 1), "inv_step": (2, 1), "deriv": 1},
            )
            c_small = b.add_step("input", shape=(8, 2, 4), static_arena=True)
            sp_d1_small = _b(
                "cubic_spline_1d",
                (r, c_small),
                ("E", 2),
                attrs={"lower": (0, 1), "inv_step": (2, 1), "deriv": 1},
            )
            # Backward runtime_indexed_select wide sharded + narrow replicated.
            tab16 = b.add_step("input", shape=(4, 16), static_arena=True)
            sel16 = _b("runtime_indexed_select", (tab16, ti), ("E", 16))
            tab2 = b.add_step("input", shape=(4, 2), static_arena=True)
            sel2 = _b("runtime_indexed_select", (tab2, tj), ("E", 2))

            # Sharded ops: stop_gradient, cast, transpose, broadcast, slice (aligned),
            # concat (along axis & non-axis), scatter_add (sharded aligned), reduce
            # (non-collapsing & collapsing), einsum (sharded & partial_sum), add,
            # multiply (sharded*sharded, sharded*rep, partial_sum*rep, partial_sum*sharded),
            # divide, where, scaled_bilinear, gather/indexed_gather on partial_sum.
            t0 = _b("stop_gradient", (rs0,), ("E", 2, 16))
            t0_tr = _b("transpose", (t0,), ("E", 16, 2), attrs={"axes": (0, 2, 1)})
            t0_back = _b("transpose", (t0_tr,), ("E", 2, 16), attrs={"axes": (0, 2, 1)})
            t0_red = _b("reduce", (t0_back,), ("E", 16), attrs={"axes": (1,)})
            t0_sl = _b("slice", (t0_red,), ("E", 8), attrs={"ranges": ((0, 4), (0, 8))})
            t0_cat = _b("concat", (t0_sl, sl1), ("E", 16), attrs={"axis": 1})
            t0_cat_non = _b(
                "concat",
                (
                    _b("reshape", (t0_cat,), ("E", 1, 16)),
                    _b("reshape", (sel16,), ("E", 1, 16)),
                ),
                ("E", 2, 16),
                attrs={"axis": 1},
            )
            t0_flat = _b("reduce", (t0_cat_non,), ("E", 16), attrs={"axes": (1,)})
            t0_sc = _b(
                "scatter_add",
                (t0_sl,),
                ("E", 16),
                attrs={"axis": 1, "positions": tuple(range(8))},
            )
            t0_merged = _b(
                "add",
                (t0_sc, t0_flat),
                ("E", 16),
                attrs={"coefficients": ((1, 1), (1, 1))},
            )
            w_bwd = b.add_step("input", shape=(16, 8), static_arena=True)
            t0_em = _b(
                "einsum",
                (t0_merged, w_bwd),
                ("E", 8),
                attrs={"labels": ((0, 1), (1, 2)), "output": (0, 2)},
            )
            sp_d1_sl = _b(
                "slice", (sp_d1,), ("E", 8), attrs={"ranges": ((0, 4), (0, 8))}
            )
            sh_mul = _b("multiply", (t0_em, sp_d1_sl), ("E", 8))
            r_bc8 = _b("broadcast", (r,), ("E", 8), attrs={"axes": (0,)})
            sh_mul_rep = _b("multiply", (sh_mul, r_bc8), ("E", 8))
            sh_div = _b("divide", (sh_mul_rep, r_bc8), ("E", 8))
            sh_wh1 = _b("where", (sh_cond, sh_div, sh_mul), ("E", 8))
            rep_cond = _b("greater", (r, r), ("E",), dtype="bool")
            rep_cond8 = _b("broadcast", (rep_cond,), ("E", 8), attrs={"axes": (0,)})
            sh_wh2 = _b("where", (rep_cond8, sh_wh1, sh_div), ("E", 8))
            sh_sb = _b(
                "scaled_bilinear",
                (sh_wh2, r_bc8, sh_mul, r_bc8, r_bc8, r_bc8),
                ("E", 8),
            )
            sh_add = _b(
                "add",
                (sh_sb, t0_em),
                ("E", 8),
                attrs={"coefficients": ((1, 1), (1, 1))},
            )
            # Collapse sharded axis -> PartialSum!
            ps0 = _b("reduce", (sh_add,), ("E",), attrs={"axes": (1,)})
            # Combine with partial_sum * sharded (materializes partial_sum!).
            ps0_bc8 = _b("broadcast", (ps0,), ("E", 8), attrs={"axes": (0,)})
            ps_x_sh = _b("multiply", (ps0_bc8, sp_d1_sl), ("E", 8))
            ps_from_mat = _b("reduce", (ps_x_sh,), ("E",), attrs={"axes": (1,)})

            # PartialSum chain exercising reshape, transpose, slice, gather, scatter_add,
            # concat (mixing partial_sum + replicated), einsum, where, divide, scaled_bilinear, cast.
            g1_f32 = _b("cast", (g1,), ("E",), dtype="float32")
            ps_mix = _b(
                "add",
                (ps0, ps_from_mat, rs_one, g1_f32, r),
                ("E",),
                attrs={"coefficients": ((1, 1), (1, 1), (1, 1), (1, 1), (1, 1))},
            )
            ps_2 = _b(
                "multiply",
                (
                    g2,
                    _b(
                        "add",
                        (sp_d1_small, sel2),
                        ("E", 2),
                        attrs={"coefficients": ((1, 1), (1, 1))},
                    ),
                ),
                ("E", 2),
            )
            ps_2_rs = _b("reshape", (ps_2,), ("E", 1, 2))
            ps_2_tr = _b(
                "transpose", (ps_2_rs,), ("E", 2, 1), attrs={"axes": (0, 2, 1)}
            )
            ps_2_flat = _b("reshape", (ps_2_tr,), ("E", 2))
            ps_2_sl = _b(
                "slice", (ps_2_flat,), ("E", 1), attrs={"ranges": ((0, 4), (0, 1))}
            )
            ps_2_ga = _b(
                "gather", (ps_2_flat,), ("E", 2), attrs={"axis": 1, "positions": (1, 0)}
            )
            ps_2_sc = _b(
                "scatter_add",
                (ps_2_ga,),
                ("E", 2),
                attrs={"axis": 1, "positions": (0, 1)},
            )
            ps_cat = _b(
                "concat",
                (ps_2_sl, _b("reshape", (r,), ("E", 1))),
                ("E", 2),
                attrs={"axis": 1},
            )
            w_ps = b.add_step("input", shape=(2, 3), static_arena=True)
            ps_em = _b(
                "einsum",
                (
                    _b(
                        "add",
                        (ps_2_sc, ps_cat),
                        ("E", 2),
                        attrs={"coefficients": ((1, 1), (1, 1))},
                    ),
                    w_ps,
                ),
                ("E", 3),
                attrs={"labels": ((0, 1), (1, 2)), "output": (0, 2)},
            )
            r_bc3 = _b("broadcast", (r,), ("E", 3), attrs={"axes": (0,)})
            ps_div = _b("divide", (ps_em, r_bc3), ("E", 3))
            rep_c3 = _b("broadcast", (rep_cond,), ("E", 3), attrs={"axes": (0,)})
            ps_wh = _b("where", (rep_c3, ps_div, ev), ("E", 3))
            ps_sb = _b(
                "scaled_bilinear",
                (ps_wh, r_bc3, ev, r_bc3, r_bc3, r_bc3),
                ("E", 3),
            )
            ps_mix3 = _b("broadcast", (ps_mix,), ("E", 3), attrs={"axes": (0,)})
            eg = _b(
                "add",
                (ps_sb, _b("multiply", (ps_mix3, ev), ("E", 3))),
                ("E", 3),
                attrs={"coefficients": ((1, 1), (1, 1))},
            )
            if break_mode == "eg_sharded":
                eg = sh_add
            elif break_mode == "bwd_unknown_op":
                eg = _b("mystery_bwd", (ps_sb,), ("E", 3))
            elif break_mode == "bwd_unaligned_slice":
                bad_s = _b(
                    "slice", (t0_red,), ("E", 8), attrs={"ranges": ((0, 4), (1, 9))}
                )
                eg = _b(
                    "broadcast",
                    (_b("reduce", (bad_s,), ("E",), attrs={"axes": (1,)}),),
                    ("E", 3),
                    attrs={"axes": (0,)},
                )
            elif break_mode == "bwd_gather_sharded":
                bad_g = _b(
                    "gather",
                    (t0_red,),
                    ("E", 4),
                    attrs={"axis": 1, "positions": (0, 1, 2, 3)},
                )
                eg = _b(
                    "broadcast",
                    (_b("reduce", (bad_g,), ("E",), attrs={"axes": (1,)}),),
                    ("E", 3),
                    attrs={"axes": (0,)},
                )
            elif break_mode == "bwd_scatter_unaligned":
                bad_sc = _b(
                    "scatter_add",
                    (t0_sl,),
                    ("E", 16),
                    attrs={"axis": 1, "positions": tuple(range(1, 9))},
                )
                eg = _b(
                    "broadcast",
                    (_b("reduce", (bad_sc,), ("E",), attrs={"axes": (1,)}),),
                    ("E", 3),
                    attrs={"axes": (0,)},
                )
            elif break_mode == "bwd_reshape_mismatch":
                bad_r = _b("reshape", (t0_red,), ("E", 4, 4))
                eg = _b(
                    "broadcast",
                    (_b("reduce", (bad_r,), ("E",), attrs={"axes": (1, 2)}),),
                    ("E", 3),
                    attrs={"axes": (0,)},
                )
            elif break_mode == "bwd_einsum_big_m":
                w_big = b.add_step("input", shape=(8, 80), static_arena=True)
                bad_e = _b(
                    "einsum",
                    (t0_sl, w_big),
                    ("E", 80),
                    attrs={"labels": ((0, 1), (1, 2)), "output": (0, 2)},
                )
                eg = _b(
                    "broadcast",
                    (_b("reduce", (bad_e,), ("E",), attrs={"axes": (1,)}),),
                    ("E", 3),
                    attrs={"axes": (0,)},
                )
            elif break_mode == "bwd_add_sharded_partial":
                bad_a = _b(
                    "add",
                    (t0_sl, ps0_bc8),
                    ("E", 8),
                    attrs={"coefficients": ((1, 1), (1, 1))},
                )
                eg = _b(
                    "broadcast",
                    (_b("reduce", (bad_a,), ("E",), attrs={"axes": (1,)}),),
                    ("E", 3),
                    attrs={"axes": (0,)},
                )
            elif break_mode == "bwd_mul_ps_ps":
                bad_m = _b("multiply", (ps0, ps0), ("E",))
                eg = _b("broadcast", (bad_m,), ("E", 3), attrs={"axes": (0,)})
            elif break_mode == "bwd_div_nonrep_denom":
                bad_d = _b("divide", (t0_sl, t0_sl), ("E", 8))
                eg = _b(
                    "broadcast",
                    (_b("reduce", (bad_d,), ("E",), attrs={"axes": (1,)}),),
                    ("E", 3),
                    attrs={"axes": (0,)},
                )
            elif break_mode == "bwd_where_ps_cond":
                ps_c = _b("cast", (ps0,), ("E",), dtype="bool")
                bad_w = _b("where", (ps_c, r, r), ("E",))
                eg = _b("broadcast", (bad_w,), ("E", 3), attrs={"axes": (0,)})
            elif break_mode == "bwd_where_sharded_ps":
                bad_w = _b("where", (sh_cond, sh_div, ps0_bc8), ("E", 8))
                eg = _b(
                    "broadcast",
                    (_b("reduce", (bad_w,), ("E",), attrs={"axes": (1,)}),),
                    ("E", 3),
                    attrs={"axes": (0,)},
                )
            elif break_mode == "bwd_where_rep_sharded_ps":
                bad_w = _b("where", (rep_cond8, sh_div, ps0_bc8), ("E", 8))
                eg = _b(
                    "broadcast",
                    (_b("reduce", (bad_w,), ("E",), attrs={"axes": (1,)}),),
                    ("E", 3),
                    attrs={"axes": (0,)},
                )
            elif break_mode == "bwd_sb_nonrep_denom":
                bad_sb = _b(
                    "scaled_bilinear",
                    (sh_wh2, r_bc8, sh_mul, r_bc8, ps0_bc8, r_bc8),
                    ("E", 8),
                )
                eg = _b(
                    "broadcast",
                    (_b("reduce", (bad_sb,), ("E",), attrs={"axes": (1,)}),),
                    ("E", 3),
                    attrs={"axes": (0,)},
                )
            elif break_mode == "bwd_sb_sharded_ps":
                bad_sb = _b(
                    "scaled_bilinear",
                    (sh_wh2, r_bc8, ps0_bc8, r_bc8, r_bc8, r_bc8),
                    ("E", 8),
                )
                eg = _b(
                    "broadcast",
                    (_b("reduce", (bad_sb,), ("E",), attrs={"axes": (1,)}),),
                    ("E", 3),
                    attrs={"axes": (0,)},
                )
            elif break_mode == "bwd_sb_ps_ps":
                bad_sb = _b(
                    "scaled_bilinear", (ps_wh, ps_wh, ev, r_bc3, r_bc3, r_bc3), ("E", 3)
                )
                eg = bad_sb
            elif break_mode == "bwd_concat_unaligned":
                sl_3 = _b(
                    "slice", (t0_red,), ("E", 3), attrs={"ranges": ((0, 4), (0, 3))}
                )
                bad_c = _b("concat", (sl_3, t0_sl), ("E", 11), attrs={"axis": 1})
                eg = _b(
                    "broadcast",
                    (_b("reduce", (bad_c,), ("E",), attrs={"axes": (1,)}),),
                    ("E", 3),
                    attrs={"axes": (0,)},
                )
            elif break_mode == "bwd_spline_bad_in":
                bad_sp = _b(
                    "cubic_spline_1d",
                    (ps0, ctbl),
                    ("E", 40),
                    attrs={"lower": (0, 1), "inv_step": (1, 1)},
                )
                eg = _b(
                    "broadcast",
                    (_b("reduce", (bad_sp,), ("E",), attrs={"axes": (1,)}),),
                    ("E", 3),
                    attrs={"axes": (0,)},
                )
            elif break_mode == "bwd_select_bad_in":
                ps_i = _b("cast", (ps0,), ("E",), dtype="int64")
                bad_sel = _b("runtime_indexed_select", (tab16, ps_i), ("E", 16))
                eg = _b(
                    "broadcast",
                    (_b("reduce", (bad_sel,), ("E",), attrs={"axes": (1,)}),),
                    ("E", 3),
                    attrs={"axes": (0,)},
                )

        m = b.make_match(
            edge_vec_step=ev,
            dst_idx_step=dst,
            dst_type_e_step=ti,
            src_type_e_step=tj,
            fwd_scatters=(
                EdgeDematScatterSpec(sc0, sp_out, 40, "float32"),
                EdgeDematScatterSpec(sc1, r_f64, 1, "float64"),
            ),
            bwd_gathers=(
                EdgeDematBwdGatherSpec(g0, dout0, None, 40, "float32"),
                EdgeDematBwdGatherSpec(g1, None, 1.0, 1, "float64"),
                EdgeDematBwdGatherSpec(g2, dout2, None, 2, "float32"),
                EdgeDematBwdGatherSpec(g3, dout3, None, 4, "float32"),
            ),
            edge_grad_step=eg,
            fwd_edge_steps=fwd_steps,
            bwd_edge_steps=tuple(bwd_steps),
        )
        sw_plan = _analyze_subwarp_plan(
            m,
            plan=b.plan,
            sym_shapes=b.sym_shapes,
            ew=4,
            max_acc_regs_per_lane=max_regs,
            fwd_only=False,
        )
        return b, m, sw_plan

    # Full happy path: analyze AND emit both fwd + bwd CUDA kernels!
    b_ok, m_ok, sw_ok = _build_full_fwd_bwd()
    assert sw_ok is not None
    assert sw_ok.bwd_placements[m_ok.edge_grad_step] == LanePlacement("partial_sum")
    emitted = try_emit_subwarp_edge_demat_kernels(
        m_ok,
        plan=b_ok.plan,
        sym_shapes=b_ok.sym_shapes,
        prefix="swfull_",
        uniform_constants=b_ok.uniform_constants,
        static_offsets=b_ok.static_offsets,
        fwd_out_dyn_slots=(0, 1),
        bwd_in_dyn_slots=(2, None, 3, 4),
        target=cuda_target_info("sm_120"),
        fwd_only=False,
    )
    assert emitted is not None
    code, fwd_launch, bwd_launch, extra = emitted
    assert "swfull_edge_demat_fwd_csr" in code
    assert "swfull_edge_demat_bwd_csr" in code
    assert "__shfl_xor_sync" in code
    assert "swfull_edge_demat_fwd_csr<16>" in fwd_launch
    assert "swfull_edge_demat_bwd_csr<16, true, true>" in bwd_launch
    assert extra == ""

    # Exceeding bwd register budget -> None.
    _, _, sw_oom = _build_full_fwd_bwd(max_regs=12)
    assert sw_oom is None

    # Every backward rejection path returns None cleanly.
    for mode in (
        "non_slice_consumer",
        "non_2d_slice",
        "reshape_mismatch",
        "eg_sharded",
        "bwd_unknown_op",
        "bwd_unaligned_slice",
        "bwd_gather_sharded",
        "bwd_scatter_unaligned",
        "bwd_reshape_mismatch",
        "bwd_einsum_big_m",
        "bwd_add_sharded_partial",
        "bwd_mul_ps_ps",
        "bwd_div_nonrep_denom",
        "bwd_where_ps_cond",
        "bwd_where_sharded_ps",
        "bwd_where_rep_sharded_ps",
        "bwd_sb_nonrep_denom",
        "bwd_sb_sharded_ps",
        "bwd_sb_ps_ps",
        "bwd_concat_unaligned",
        "bwd_spline_bad_in",
        "bwd_select_bad_in",
    ):
        _, _, sw_rej = _build_full_fwd_bwd(break_mode=mode)
        assert sw_rej is None, f"expected None for break_mode={mode}"


def test_subwarp_emit_sharded_subgraph_all_ops() -> None:
    """Exercise every operator and edge branch inside ``_emit_sharded_subgraph``."""
    b = _FakeSubwarpBuilder()
    ev, _dst, ti, tj = _base_edge_inputs(b)
    sq, r2, r = _add_r_scalar(b, ev)

    # Static constants / tables for lookups, splines, einsums, divides.
    c_zero = b.add_step(
        "constant", shape=(1, 6), attrs={"values": ((0, 1),) * 6}, uniform_const=(0, 1)
    )
    c_one = b.add_step(
        "constant", shape=(1, 6), attrs={"values": ((1, 1),) * 6}, uniform_const=(1, 1)
    )
    c_two_f32 = b.add_step("constant", shape=(1, 3), attrs={"values": ((2, 1),) * 3})
    c_two_u = b.add_step(
        "constant", shape=(1,), attrs={"values": ((2, 1),)}, uniform_const=(2, 1)
    )
    c_two_f64 = b.add_step(
        "constant",
        shape=(1,),
        dtype="float64",
        attrs={"values": ((2, 1),)},
        uniform_const=(2, 1),
    )
    # Non-uniform static table of shape (1, 6) to trigger _read_for_sharded_elem `_lu_` lookup!
    c_nonunif = b.add_step(
        "constant",
        shape=(1, 6),
        attrs={"values": tuple((i + 1, 1) for i in range(6))},
    )
    c_unif_tab = b.add_step("input", shape=(4, 6), uniform_const=(3, 2))
    c_unif_tab_f64 = b.add_step(
        "input", shape=(4, 2), dtype="float64", uniform_const=(3, 2)
    )
    c_tab_2idx = b.add_step("input", shape=(4, 4, 6, 2), static_arena=True)
    # Non-contiguous static view (transposed table) for runtime_indexed_select view path!
    c_tab_raw = b.add_step("input", shape=(6, 4), static_arena=True)
    c_tab_view = b.add_step(
        "transpose", (c_tab_raw,), shape=(4, 6), attrs={"axes": (1, 0)}
    )

    # Spline table with C=6 (non-multiple of EW=4 -> exercises guard!) + duplicate lookup for cache hit.
    c_spl6 = b.add_step("input", shape=(8, 6, 4), static_arena=True)
    c_spl4 = b.add_step("input", shape=(8, 4, 4), static_arena=True)

    # Einsum weights: shrinking (K=6 -> M=5), expanding (K=5 -> M=6), small (K=3 -> M=2).
    w_shrink = b.add_step("input", shape=(6, 5), static_arena=True)
    w_expand_mk = b.add_step("input", shape=(6, 5), static_arena=True)
    w_small = b.add_step("input", shape=(3, 2), static_arena=True)

    topo: list[int] = [sq, r2, r]
    pl: dict[int, LanePlacement] = {
        ev: LanePlacement("replicated"),
        ti: LanePlacement("replicated"),
        tj: LanePlacement("replicated"),
        sq: LanePlacement("replicated"),
        r2: LanePlacement("replicated"),
        r: LanePlacement("replicated"),
    }

    def _add(
        op: str,
        inputs: tuple[int, ...],
        shape: tuple[int | str, ...],
        placement: LanePlacement,
        dtype: str = "float32",
        attrs: dict[str, Any] | None = None,
    ) -> int:
        sid = b.add_step(op, inputs, shape=shape, dtype=dtype, attrs=attrs)
        topo.append(sid)
        pl[sid] = placement
        return sid

    sh1 = LanePlacement("sharded", axis=1, phase=0)
    rep = LanePlacement("replicated")
    ps = LanePlacement("partial_sum")

    # 1. Splines: guarded sharded, unguarded sharded, replicated, deriv=1, cache hit.
    sp6_0 = _add(
        "cubic_spline_1d",
        (r, c_spl6),
        ("E", 6),
        sh1,
        attrs={"lower": (0, 1), "inv_step": (2, 1), "deriv": 0},
    )
    sp6_1 = _add(
        "cubic_spline_1d",
        (r, c_spl6),
        ("E", 6),
        sh1,
        attrs={"lower": (0, 1), "inv_step": (2, 1), "deriv": 1},
    )
    sp4_0 = _add(
        "cubic_spline_1d",
        (r, c_spl4),
        ("E", 4),
        sh1,
        attrs={"lower": (0, 1), "inv_step": (2, 1), "deriv": 0},
    )
    sp4_rep = _add(
        "cubic_spline_1d",
        (r, c_spl4),
        ("E", 4),
        rep,
        attrs={"lower": (0, 1), "inv_step": (2, 1), "deriv": 0},
    )

    # 2. runtime_indexed_select: uniform f32/f64, 2-index sharded with tail_st=2 + guard,
    #    replicated contiguous, and non-contiguous view sharded & replicated.
    sel_uf32 = _add("runtime_indexed_select", (c_unif_tab, ti), ("E", 6), sh1)
    sel_uf64 = _add(
        "runtime_indexed_select", (c_unif_tab_f64, ti), ("E", 2), rep, dtype="float64"
    )
    sel_2idx = _add("runtime_indexed_select", (c_tab_2idx, ti, tj), ("E", 6, 2), sh1)
    sel_rep_c = _add("runtime_indexed_select", (c_tab_raw, ti), ("E", 4), rep)
    sel_view_sh = _add("runtime_indexed_select", (c_tab_view, ti), ("E", 6), sh1)
    sel_view_rep = _add("runtime_indexed_select", (c_tab_view, ti), ("E", 6), rep)

    # 3. Slices: unaligned sharded (with base_t+1 >= ch_lsh AND < ch_lsh), replicated slice
    #    of sharded (__shfl_sync), aligned sharded slice with guard.
    sl_unaligned = _add(
        "slice", (sp6_0,), ("E", 5), sh1, attrs={"ranges": ((0, 4), (1, 6))}
    )
    sl_rep_of_sh = _add(
        "slice", (sp6_0,), ("E", 2), rep, attrs={"ranges": ((0, 4), (1, 3))}
    )
    sl_aligned_g = _add(
        "slice", (sp6_0,), ("E", 5), sh1, attrs={"ranges": ((0, 4), (0, 5))}
    )

    # 4. scatter_add: sharded with guard & out-of-range slots, plus non-sharded (empty, 1, multi).
    sc_sh = _add(
        "scatter_add",
        (sl_aligned_g,),
        ("E", 10),
        sh1,
        attrs={"axis": 1, "positions": (4, 5, 6, 7, 8)},
    )
    sc_rep = _add(
        "scatter_add", (ev,), ("E", 4), rep, attrs={"axis": 1, "positions": (0, 0, 2)}
    )

    # 5. einsum: shrinking sharded (K=6->M=5, coef!=1, guarded), expanding sharded (in1 dynamic,
    #    w_is_km=False, coef!=1, guarded), expanding from replicated, small replicated (coef!=1).
    em_shrink = _add(
        "einsum",
        (sp6_0, w_shrink),
        ("E", 5),
        sh1,
        attrs={"labels": ((0, 1), (1, 2)), "output": (0, 2), "coefficient": (3, 2)},
    )
    em_expand = _add(
        "einsum",
        (w_expand_mk, em_shrink),
        ("E", 6),
        sh1,
        attrs={"labels": ((2, 1), (0, 1)), "output": (0, 2), "coefficient": (1, 2)},
    )
    w_rep_exp = b.add_step("input", shape=(3, 5), static_arena=True)
    em_rep_exp = _add(
        "einsum",
        (ev, w_rep_exp),
        ("E", 5),
        sh1,
        attrs={"labels": ((0, 1), (1, 2)), "output": (0, 2)},
    )
    em_small = _add(
        "einsum",
        (ev, w_small),
        ("E", 2),
        rep,
        attrs={"labels": ((0, 1), (1, 2)), "output": (0, 2), "coefficient": (2, 1)},
    )

    # 6. reduce: collapses sharded -> replicated (__shfl_xor_sync + guard),
    #    collapses sharded -> partial_sum, >8 terms loop, empty terms (all 0.0f).
    red_rep = _add("reduce", (sp6_0,), ("E",), rep, attrs={"axes": (1,)})
    red_ps = _add("reduce", (sp6_1,), ("E",), ps, attrs={"axes": (1,)})
    z_vec = _add("broadcast", (c_zero,), ("E", 6), rep, attrs={"axes": (0, 1)})
    red_zero = _add("reduce", (z_vec,), ("E",), rep, attrs={"axes": (1,)})
    bc10 = _add("broadcast", (r,), ("E", 10), rep, attrs={"axes": (0,)})
    red_many = _add("reduce", (bc10,), ("E",), rep, attrs={"axes": (1,)})

    # 7. _materialize_replicated (two uses for cache hit!) + _read_for_sharded_elem non-uniform table!
    ps_bc6 = _add("broadcast", (red_ps,), ("E", 6), ps, attrs={"axes": (0,)})
    mat_mul1 = _add("multiply", (sp6_0, ps_bc6), ("E", 6), sh1)
    mat_mul2 = _add("multiply", (sp6_1, ps_bc6), ("E", 6), sh1)
    lu_add = _add(
        "add",
        (mat_mul1, mat_mul2, c_nonunif, c_zero, c_one),
        ("E", 6),
        sh1,
        attrs={"coefficients": ((1, 1), (-1, 1), (3, 2), (1, 1), (0, 1))},
    )
    add_all_zero = _add(
        "add", (c_zero,), ("E", 6), sh1, attrs={"coefficients": ((0, 1),)}
    )
    # partial_sum + replicated add -> (l_ch == 0) guard.
    ps_add_rep = _add(
        "add", (red_ps, r), ("E",), ps, attrs={"coefficients": ((1, 1), (1, 1))}
    )

    # 8. multiply simplifications (0, 1 left/right) and divide branches:
    #    - replicated divide with sqrt denom -> shared_inv_var rsqrtf
    #    - replicated divide with non-sqrt uniform denom -> shared_inv_var gqc_safe_div
    #    - replicated divide with 1.0f / sqrt (non-uniform vector) -> rsqrtf
    #    - constant node denom (f32), uniform const denom (f64), zero numerator, sharded divide
    mul_z = _add("multiply", (c_zero, sp6_0), ("E", 6), sh1)
    mul_1l = _add("multiply", (c_one, sp6_0), ("E", 6), sh1)
    mul_1r = _add("multiply", (sp6_0, c_one), ("E", 6), sh1)

    r_bc3 = _add("broadcast", (r,), ("E", 3), rep, attrs={"axes": (0,)})
    r2_bc3 = _add("broadcast", (r2,), ("E", 3), rep, attrs={"axes": (0,)})
    sqrt_r2_bc3 = _add("sqrt", (r2_bc3,), ("E", 3), rep)
    div_shared_rsqrt = _add("divide", (ev, sqrt_r2_bc3), ("E", 3), rep)
    div_shared_safe = _add("divide", (ev, r_bc3), ("E", 3), rep)
    sqrt_sq = _add("sqrt", (sq,), ("E", 3), rep)
    c_one3 = b.add_step(
        "constant", shape=(1, 3), attrs={"values": ((1, 1),) * 3}, uniform_const=(1, 1)
    )
    div_1_rsqrt = _add("divide", (c_one3, sqrt_sq), ("E", 3), rep)
    div_const_f32 = _add("divide", (ev, c_two_f32), ("E", 3), rep)
    r_f64 = _add("cast", (r,), ("E",), rep, dtype="float64")
    div_const_f64 = _add("divide", (r_f64, c_two_f64), ("E",), rep, dtype="float64")
    div_zero = _add("divide", (c_zero, sp6_0), ("E", 6), sh1)
    div_sh = _add("divide", (sp6_0, c_nonunif), ("E", 6), sh1)
    div_plain = _add("divide", (ev, sq), ("E", 3), rep)

    # 9. power (0, 1, 2, -1, 0.5, 3), unary activations, clip, maximum/minimum (sharded & rep).
    for exp_frac in ((0, 1), (1, 1), (2, 1), (-1, 1), (1, 2), (3, 1)):
        _add("power", (r,), ("E",), rep, attrs={"exponent": exp_frac})
    for unary_op in ("tanh", "exp", "expm1", "log", "log1p", "sin", "cos", "abs"):
        _add(unary_op, (r,), ("E",), rep)
    _add("clip", (r,), ("E",), rep, attrs={"lower": (0, 1), "upper": (1, 1)})
    _add("maximum", (sp6_0, sp6_1), ("E", 6), sh1)
    _add("minimum", (r, r2), ("E",), rep)

    # 10. Comparisons (sharded & rep), logical ops, where (sharded, rep, partial_sum with rep arms).
    cmp_sh = _add(
        "compare", (sp6_0, sp6_1), ("E", 6), sh1, dtype="bool", attrs={"operator": "le"}
    )
    cmp_rep = _add("less", (r, r2), ("E",), rep, dtype="bool")
    cmp_gt = _add("greater_equal", (r, r2), ("E",), rep, dtype="bool")
    log_not = _add("logical_not", (cmp_rep,), ("E",), rep, dtype="bool")
    log_and = _add("logical_and", (cmp_rep, cmp_gt), ("E",), rep, dtype="bool")
    log_or = _add("logical_or", (log_not, log_and), ("E",), rep, dtype="bool")
    _add("where", (cmp_sh, sp6_0, sp6_1), ("E", 6), sh1)
    _add("where", (log_or, r, r2), ("E",), rep)
    _add("where", (log_or, red_ps, r), ("E",), ps)
    _add("where", (log_or, r, red_ps), ("E",), ps)

    # 11. scaled_bilinear: sharded, partial_sum with rep arms, z01&z23, z01 only, z23 only, full.
    c_zero1 = b.add_step(
        "constant", shape=(1,), attrs={"values": ((0, 1),)}, uniform_const=(0, 1)
    )
    _add(
        "scaled_bilinear", (sp6_0, sp6_1, c_nonunif, sp6_0, c_one, c_one), ("E", 6), sh1
    )
    _add("scaled_bilinear", (c_zero1, r, c_zero1, r, c_two_u, c_two_u), ("E",), rep)
    _add("scaled_bilinear", (c_zero1, r, r, r, c_two_u, c_two_u), ("E",), rep)
    _add("scaled_bilinear", (r, r, c_zero1, r, c_two_u, c_two_u), ("E",), rep)
    _add("scaled_bilinear", (r, r, red_ps, r, c_two_u, c_two_u), ("E",), ps)
    _add("scaled_bilinear", (red_ps, r, r, r, c_two_u, c_two_u), ("E",), ps)

    # Keep unused variables referenced so ruff doesn't complain.
    _ = (
        sp4_0,
        sp4_rep,
        sel_uf32,
        sel_uf64,
        sel_2idx,
        sel_rep_c,
        sel_view_sh,
        sel_view_rep,
        sl_unaligned,
        sl_rep_of_sh,
        sc_sh,
        sc_rep,
        em_expand,
        em_rep_exp,
        em_small,
        red_rep,
        red_zero,
        red_many,
        lu_add,
        add_all_zero,
        ps_add_rep,
        mul_z,
        mul_1l,
        mul_1r,
        div_shared_rsqrt,
        div_shared_safe,
        div_1_rsqrt,
        div_const_f32,
        div_const_f64,
        div_zero,
        div_sh,
        div_plain,
    )

    stmts, exprs = _emit_sharded_subgraph(
        b.plan,
        b.sym_shapes,
        tuple(topo),
        pl,
        ew=4,
        edge_vec_step=ev,
        dst_type_e_step=ti,
        src_type_e_step=tj,
        extra_exprs={},
        uniform_constants=b.uniform_constants,
        static_offsets=b.static_offsets,
        var_prefix="ut",
    )
    joined = "\n".join(stmts)
    assert "__shfl_xor_sync" in joined
    assert "__shfl_sync" in joined
    assert "rsqrtf" in joined
    assert "gqc_safe_div" in joined
    assert "gqc_scaled_bilinear" in joined
    assert "gqc_sb_half" in joined
    assert "ut_lu_" in joined
    assert "tanhf" in joined and "__expf" in joined and "expm1f" in joined
    assert "logf" in joined and "log1pf" in joined and "powf" in joined
    assert "fminf(fmaxf(" in joined
    assert ev in exprs

    # Unsupported op raises ValueError.
    bad_s = b.add_step("not_a_real_op", (r,), shape=("E",))
    with pytest.raises(ValueError, match="unsupported op"):
        _emit_sharded_subgraph(
            b.plan,
            b.sym_shapes,
            (bad_s,),
            {r: rep, bad_s: rep},
            ew=4,
            edge_vec_step=ev,
            dst_type_e_step=None,
            src_type_e_step=None,
            extra_exprs={r: ["r_val"]},
            uniform_constants={},
            static_offsets={},
            var_prefix="err",
        )


def test_subwarp_ew8_ultra_wide_and_fwd_threshold_and_real_mlip() -> None:
    """Test EW=8 (>224 width), ``try_emit_subwarp_edge_demat_fwd`` gating, and real MLIP."""
    # 1. Ultra-wide (245 > 224) triggers EW=8 candidate and non-multiple-of-8 guards.
    b = _FakeSubwarpBuilder()
    ev, dst, ti, tj = _base_edge_inputs(b)
    sq, r2, r = _add_r_scalar(b, ev)
    w_big = 245
    ctbl = b.add_step("input", shape=(8, w_big, 4), static_arena=True)
    sp = b.add_step(
        "cubic_spline_1d",
        (r, ctbl),
        shape=("E", w_big),
        attrs={"lower": (0, 1), "inv_step": (2, 1), "deriv": 0},
    )
    sc0 = b.add_step("runtime_indexed_scatter_add", (sp, dst), shape=("N", w_big))
    dout = b.add_step("input", shape=("N", w_big))
    g0 = b.add_step("runtime_indexed_select", (dout, dst), shape=("E", w_big))
    sl0 = b.add_step(
        "slice", (g0,), shape=("E", w_big), attrs={"ranges": ((0, 4), (0, w_big))}
    )
    sp_d1 = b.add_step(
        "cubic_spline_1d",
        (r, ctbl),
        shape=("E", w_big),
        attrs={"lower": (0, 1), "inv_step": (2, 1), "deriv": 1},
    )
    prod_b = b.add_step("multiply", (sl0, sp_d1), shape=("E", w_big))
    dr = b.add_step("reduce", (prod_b,), shape=("E",), attrs={"axes": (1,)})
    dr_bc = b.add_step("broadcast", (dr,), shape=("E", 3), attrs={"axes": (0,)})
    eg = b.add_step("multiply", (dr_bc, ev), shape=("E", 3))

    m_wide = b.make_match(
        edge_vec_step=ev,
        dst_idx_step=dst,
        dst_type_e_step=ti,
        src_type_e_step=tj,
        fwd_scatters=(EdgeDematScatterSpec(sc0, sp, w_big, "float32"),),
        bwd_gathers=(EdgeDematBwdGatherSpec(g0, dout, None, w_big, "float32"),),
        edge_grad_step=eg,
        fwd_edge_steps=(ev, ti, tj, sq, r2, r, sp),
        bwd_edge_steps=(sl0, sp_d1, prod_b, dr, dr_bc, eg),
    )
    res_wide = try_emit_subwarp_edge_demat_kernels(
        m_wide,
        plan=b.plan,
        sym_shapes=b.sym_shapes,
        prefix="w8_",
        uniform_constants=b.uniform_constants,
        static_offsets=b.static_offsets,
        fwd_out_dyn_slots=(0,),
        bwd_in_dyn_slots=(1,),
        target=cuda_target_info("sm_120"),
        fwd_only=False,
    )
    assert res_wide is not None
    assert "constexpr int kEW = 8;" in res_wide[0]
    assert "< 245" in res_wide[0]

    # Small width (<= 32) returns None from try_emit_subwarp_edge_demat_kernels.
    m_small = b.make_match(
        edge_vec_step=ev,
        dst_idx_step=dst,
        fwd_scatters=(EdgeDematScatterSpec(sc0, sp, 16, "float32"),),
        fwd_edge_steps=(ev, sq, r2, r, sp),
    )
    assert (
        try_emit_subwarp_edge_demat_kernels(
            m_small,
            plan=b.plan,
            sym_shapes=b.sym_shapes,
            prefix="sm_",
            uniform_constants={},
            static_offsets=b.static_offsets,
            fwd_out_dyn_slots=(0,),
            bwd_in_dyn_slots=(),
        )
        is None
    )

    # try_emit_subwarp_edge_demat_fwd: below SMEM threshold -> None; above -> emits fwd.
    low_smem_target = SimpleNamespace(
        shared_memory_per_block=49152,
        multiprocessor_count=128,
        registers_per_sm=65536,
        maximum_blocks_per_sm=16,
    )
    huge_smem_target = SimpleNamespace(
        shared_memory_per_block=1024 * 1024,
        multiprocessor_count=128,
        registers_per_sm=65536,
        maximum_blocks_per_sm=16,
    )
    assert (
        try_emit_subwarp_edge_demat_fwd(
            m_wide,
            plan=b.plan,
            sym_shapes=b.sym_shapes,
            prefix="fwd_",
            uniform_constants={},
            static_offsets=b.static_offsets,
            fwd_out_dyn_slots=(0,),
            target=huge_smem_target,
        )
        is None
    )
    fwd_only_res = try_emit_subwarp_edge_demat_fwd(
        m_wide,
        plan=b.plan,
        sym_shapes=b.sym_shapes,
        prefix="fwd_",
        uniform_constants={},
        static_offsets=b.static_offsets,
        fwd_out_dyn_slots=(0,),
        target=low_smem_target,
    )
    assert fwd_only_res is not None
    assert "fwd_edge_demat_fwd_csr" in fwd_only_res[0]
    assert "fwd_edge_demat_bwd_csr" not in fwd_only_res[0]

    # try_emit_subwarp_edge_demat_fwd returns None if inner analysis rejects.
    m_rej = b.make_match(
        edge_vec_step=ev,
        dst_idx_step=dst,
        fwd_scatters=(EdgeDematScatterSpec(sc0, ev, 245, "float32"),),
        fwd_edge_steps=(ev,),
    )
    assert (
        try_emit_subwarp_edge_demat_fwd(
            m_rej,
            plan=b.plan,
            sym_shapes=b.sym_shapes,
            prefix="rej_",
            uniform_constants={},
            static_offsets={},
            fwd_out_dyn_slots=(0,),
            target=low_smem_target,
        )
        is None
    )

    # 2. Real traced edge-MLIP graph (128-channel radial spline + scatter + AD) ->
    #    compile_dynamic_program(backend="cuda") automatically triggers subwarp fwd emission!
    rng = np.random.default_rng(42)
    w_ch = 128
    spl_np = rng.standard_normal((16, w_ch, 4)).astype(np.float32) * 0.1
    node_w = rng.standard_normal((w_ch,)).astype(np.float32) * 0.1

    def _energy_fn(g: EdgeGraphInputs) -> tuple[Any, Any]:
        tr = g.tracer
        r2_ = tr.sum(g.edge_vec * g.edge_vec, axis=-1)
        r_ = tr.sqrt(tr.maximum(r2_, 1e-12))
        rad = tr.cubic_spline_1d(
            r_, tr.asarray(spl_np, dtype="float32"), lower=0, inv_step=Fraction(3)
        )
        acc = tr.scatter_add(
            tr.zeros((g.n_atoms, w_ch), dtype="float32"), g.dst_idx, rad, axis=0
        )
        w_t = tr.asarray(node_w, dtype="float32")
        atom_e = 0.5 * tr.sum(acc * acc * w_t[None, :], axis=-1)
        return tr.sum(atom_e), atom_e

    traced, _ = trace_edge_mlip(
        _energy_fn,
        rcut=5.0,
        species=("Si",),
        architecture="test-subwarp-real-mlip",
        edge_dtype="float32",
        trace_n_atoms=4,
        trace_n_edges=12,
        include_src_idx=False,
    )
    from generative_compiler.tensor.dynamic_compile import compile_dynamic_program

    bundle = compile_dynamic_program(
        traced.program,
        backend="cuda",
        dynamic_axes=traced.dynamic_axes,
        symbol_order=traced.symbol_order,
        weight_feeds=traced.weight_feeds,
        index_target_symbols=traced.index_target_symbols,
        target="sm_120",
        enable_csr_edge_fusion=True,
    )
    assert "constexpr int kEW = 4;" in bundle.cuda_source
    assert "edge_demat_fwd_csr" in bundle.cuda_source


# =============================================================================
# Part 2: Pure Python / NumPy Tests for native_jit.py
# =============================================================================


class _FakeCFunc:
    """Callable mimicking a ctypes function object with mutable ``argtypes``/``restype``."""

    def __init__(self, impl: Any) -> None:
        self._impl = impl
        self.argtypes: Any = None
        self.restype: Any = None

    def __call__(self, *args: Any) -> Any:
        return self._impl(*args)


class _FakeNativeLib:
    """In-memory mock CDLL supporting both CUDA (``jit_*``) and CPU (``model_*``) ABIs.

    Allows exercising every lifecycle, budgeting, shared-arena, external-callback,
    and error-handling branch of ``_CudaVariantRuntime`` and
    ``CompiledDynamicProgram`` without requiring an NVIDIA GPU.
    """

    def __init__(
        self,
        prefix: str = "gcjit_",
        *,
        backend: str = "cuda",
        include_optional: bool = True,
        include_run_bound: bool = True,
        slot_bytes: dict[int, int] | None = None,
    ) -> None:
        self.prefix = prefix
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.create_ret: int = 0x1000
        self.load_weights_rc: int = 0
        self.prepare_rc: int = 0
        self.prepare_rcs: list[int] = []
        self.register_ext_rc: int = 0
        self.run_bound_rc: int = 0
        self.copy_in_rc: int = 0
        self.run_rc: int = 0
        self.copy_out_rc: int = 0
        self.sync_rc: int = 0
        self.set_ext_arena_rc: int = 0
        self.workspace_bytes: int = 1024
        self.capacity_bytes: int = 2048
        self.last_prepare_peak: int = 8192
        self.graph_hits: int = 3
        self.graph_captures: int = 1
        self.slot_bytes: dict[int, int] = dict(slot_bytes or {0: 16, 1: 16})
        self.slot_ptrs: dict[int, int] = {}

        def _rec(name: str, fn: Any) -> _FakeCFunc:
            def _wrapped(*args: Any) -> Any:
                self.calls.append((name, args))
                return fn(*args)

            return _FakeCFunc(_wrapped)

        def _next_prepare_rc() -> int:
            if self.prepare_rcs:
                return self.prepare_rcs.pop(0)
            return self.prepare_rc

        if backend == "cuda":
            setattr(
                self, f"{prefix}jit_create", _rec("create", lambda: self.create_ret)
            )
            setattr(self, f"{prefix}jit_destroy", _rec("destroy", lambda _ctx: None))
            setattr(
                self,
                f"{prefix}jit_load_weights",
                _rec("load_weights", lambda _ctx, _buf, _n: self.load_weights_rc),
            )
            setattr(
                self,
                f"{prefix}jit_prepare",
                _rec("prepare", lambda _ctx, _arr, _n: _next_prepare_rc()),
            )
            setattr(
                self,
                f"{prefix}jit_slot_bytes",
                _rec(
                    "slot_bytes", lambda _ctx, slot: self.slot_bytes.get(int(slot), 0)
                ),
            )
            setattr(
                self,
                f"{prefix}jit_copy_in",
                _rec("copy_in", lambda *_a: self.copy_in_rc),
            )
            setattr(
                self,
                f"{prefix}jit_copy_out",
                _rec("copy_out", lambda *_a: self.copy_out_rc),
            )
            setattr(self, f"{prefix}jit_run", _rec("run", lambda *_a: self.run_rc))
            setattr(self, f"{prefix}jit_sync", _rec("sync", lambda *_a: self.sync_rc))
            if include_optional:
                setattr(
                    self,
                    f"{prefix}jit_prepare_budgeted",
                    _rec("prepare_budgeted", lambda *_a: _next_prepare_rc()),
                )

                def _release(_ctx: Any) -> None:
                    self.capacity_bytes = 0
                    self.workspace_bytes = 0

                setattr(
                    self,
                    f"{prefix}jit_release_workspace",
                    _rec("release_workspace", _release),
                )
                setattr(
                    self,
                    f"{prefix}jit_dynamic_workspace_bytes",
                    _rec("workspace_bytes", lambda _ctx: self.workspace_bytes),
                )
                setattr(
                    self,
                    f"{prefix}jit_dynamic_capacity",
                    _rec("capacity_bytes", lambda _ctx: self.capacity_bytes),
                )
                setattr(
                    self,
                    f"{prefix}jit_set_external_dynamic_arena",
                    _rec("set_ext_arena", lambda *_a: self.set_ext_arena_rc),
                )
                setattr(
                    self,
                    f"{prefix}jit_last_prepare_peak_bytes",
                    _rec("last_prepare_peak", lambda _ctx: self.last_prepare_peak),
                )
                setattr(
                    self,
                    f"{prefix}jit_graph_cache_hits",
                    _rec("graph_hits", lambda _ctx: self.graph_hits),
                )
                setattr(
                    self,
                    f"{prefix}jit_graph_cache_captures",
                    _rec("graph_captures", lambda _ctx: self.graph_captures),
                )
                setattr(
                    self,
                    f"{prefix}jit_register_external_fn",
                    _rec("register_ext", lambda *_a: self.register_ext_rc),
                )
            if include_run_bound:
                setattr(
                    self,
                    f"{prefix}jit_run_bound",
                    _rec("run_bound", lambda *_a: self.run_bound_rc),
                )
        else:
            setattr(
                self, f"{prefix}model_create", _rec("create", lambda: self.create_ret)
            )
            setattr(self, f"{prefix}model_destroy", _rec("destroy", lambda _ctx: None))
            setattr(
                self,
                f"{prefix}model_load_weights",
                _rec("load_weights", lambda _ctx, _buf, _n: self.load_weights_rc),
            )
            setattr(
                self,
                f"{prefix}model_prepare",
                _rec("prepare", lambda _ctx, _arr, _n: _next_prepare_rc()),
            )
            setattr(
                self,
                f"{prefix}model_slot_ptr",
                _rec("slot_ptr", lambda _ctx, slot: self.slot_ptrs.get(int(slot), 0)),
            )
            setattr(
                self,
                f"{prefix}model_slot_bytes",
                _rec(
                    "slot_bytes", lambda _ctx, slot: self.slot_bytes.get(int(slot), 0)
                ),
            )
            setattr(self, f"{prefix}model_run", _rec("run", lambda _ctx: self.run_rc))
            if include_optional:
                setattr(
                    self,
                    f"{prefix}model_register_external_fn",
                    _rec("register_ext", lambda *_a: self.register_ext_rc),
                )
            if include_run_bound:
                setattr(
                    self,
                    f"{prefix}model_run_bound",
                    _rec("run_bound", lambda *_a: self.run_bound_rc),
                )


def _make_cuda_manifest(
    *,
    bpu: int = 1024,
    include_workspace_layout: bool = True,
    sym_order: tuple[str, ...] = ("N",),
) -> dict[str, Any]:
    """Build a minimal valid CUDA manifest for mocked runtime tests."""
    m: dict[str, Any] = {
        "dynamic_inputs": {"x": {"slot": 0, "dtype": "float32", "sym_shape": ["N", 4]}},
        "outputs": {"y": {"slot": 1, "dtype": "float32", "sym_shape": ["N", 4]}},
        "symbol_order": list(sym_order),
        "external_call_symbols": ["my_ext_op"],
    }
    if include_workspace_layout:
        m["workspace_layout"] = {
            "version": 1,
            "alignment": 256,
            "symbol_order": list(sym_order),
            "storage_precision": "fp32",
            "use_lowp_gemm": False,
            "lowp_dtype": "none",
            "dyn_slots": [
                {
                    "slot_id": 0,
                    "sym_id": 0,
                    "sym": sym_order[0] if sym_order else "N",
                    "bytes_per_unit": bpu,
                    "first_step": 0,
                    "last_step": 1,
                }
            ]
            if sym_order
            else [],
        }
    return m


def test_native_jit_env_and_compiler_helpers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Exercise nvcc probing, arch flags, cache dir, compiler discovery, dtypes, and build."""
    # _probe_nvcc_version: parsed version, cache hit, unparseable output, subprocess OSError.
    orig_cache = dict(native_jit._NVCC_VER_CACHE)
    try:
        native_jit._NVCC_VER_CACHE.clear()
        calls = {"n": 0}

        def _fake_run(cmd: list[str], **_kw: Any) -> Any:
            calls["n"] += 1
            if cmd[0] == "/fake/nvcc126":
                return SimpleNamespace(
                    stdout="Cuda compilation tools, release 12.6, V12.6.0", stderr=""
                )
            if cmd[0] == "/fake/nvcc128":
                return SimpleNamespace(stdout="release 12.8", stderr="")
            if cmd[0] == "/fake/nvcc_weird":
                return SimpleNamespace(stdout="unknown version", stderr="")
            raise OSError("missing binary")

        monkeypatch.setattr(subprocess, "run", _fake_run)
        assert _probe_nvcc_version("/fake/nvcc126") == (12, 6)
        assert _probe_nvcc_version("/fake/nvcc126") == (12, 6)
        assert calls["n"] == 1  # second call hit cache
        assert _probe_nvcc_version("/fake/nvcc_weird") == (12, 0)
        assert _probe_nvcc_version("/fake/nvcc_missing") == (12, 0)

        # _resolve_nvcc_arch_flags
        assert _resolve_nvcc_arch_flags("/fake/nvcc126", "sm_120") == [
            "-gencode=arch=compute_89,code=compute_89"
        ]
        assert _resolve_nvcc_arch_flags("/fake/nvcc128", "sm_120") == ["-arch=sm_120"]
        assert _resolve_nvcc_arch_flags("/fake/nvcc126", "sm_80") == ["-arch=sm_80"]
        assert _resolve_nvcc_arch_flags("/fake/nvcc126", "sm_custom") == [
            "-arch=sm_custom"
        ]
    finally:
        native_jit._NVCC_VER_CACHE.clear()
        native_jit._NVCC_VER_CACHE.update(orig_cache)

    # _default_cache_dir: env override and default tempdir.
    custom_dir = tmp_path / "custom_jit_cache"
    monkeypatch.setenv("GENERATIVE_COMPILER_JIT_CACHE_DIR", str(custom_dir))
    assert _default_cache_dir() == custom_dir
    assert custom_dir.is_dir()
    monkeypatch.delenv("GENERATIVE_COMPILER_JIT_CACHE_DIR", raising=False)
    default_dir = _default_cache_dir()
    assert default_dir.name == "generative_compiler_native_jit"

    # _find_cxx_compiler: CXX override and None fallback.
    monkeypatch.setenv("CXX", "custom-cxx")
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: "/usr/bin/custom-cxx" if name == "custom-cxx" else None,
    )
    assert _find_cxx_compiler() == "/usr/bin/custom-cxx"
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert _find_cxx_compiler() is None

    # _find_nvcc: NVCC env var, shutil.which, /usr/local/cuda* glob, and None.
    fake_nvcc = tmp_path / "nvcc"
    fake_nvcc.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("NVCC", str(fake_nvcc))
    assert _find_nvcc() == str(fake_nvcc)
    monkeypatch.delenv("NVCC", raising=False)
    monkeypatch.setattr(
        shutil, "which", lambda name: "/opt/bin/nvcc" if name == "nvcc" else None
    )
    assert _find_nvcc() == "/opt/bin/nvcc"
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    fake_cuda_dir = tmp_path / "cuda-12.8"
    (fake_cuda_dir / "bin").mkdir(parents=True)
    (fake_cuda_dir / "bin" / "nvcc").write_text("", encoding="utf-8")
    orig_glob = Path.glob
    monkeypatch.setattr(
        Path,
        "glob",
        lambda self, pat: (
            [fake_cuda_dir]
            if str(self) == "/usr/local" and pat == "cuda*"
            else orig_glob(self, pat)
        ),
    )
    assert _find_nvcc() == str(fake_cuda_dir / "bin" / "nvcc")
    monkeypatch.setattr(
        Path,
        "glob",
        lambda self, pat: (
            [] if str(self) == "/usr/local" and pat == "cuda*" else orig_glob(self, pat)
        ),
    )
    assert _find_nvcc() is None

    # _dtype_to_numpy
    for dt in ("float32", "float64", "int64", "bool", "complex64", "complex128"):
        assert isinstance(_dtype_to_numpy(dt), np.dtype)
    with pytest.raises(ValueError, match="Unsupported native JIT dtype"):
        _dtype_to_numpy("bfloat16")

    # _atomic_build_shared: success, cache hit, and compile failure.
    def _mock_build_ok(cmd: list[str], **_kw: Any) -> Any:
        out_path = Path(cmd[-1])
        out_path.write_bytes(b"ELF_FAKE")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(subprocess, "run", _mock_build_ok)
    build_calls = {"n": 0}

    def _cmd_fn(src: Path, out: Path) -> list[str]:
        build_calls["n"] += 1
        return ["fake-cc", str(src), str(out)]

    so1 = _atomic_build_shared(
        source_text="int x = 1;",
        suffix=".cpp",
        build_key="unit_key_1",
        cache_dir=tmp_path,
        compile_cmd_fn=_cmd_fn,
    )
    so2 = _atomic_build_shared(
        source_text="int x = 1;",
        suffix=".cpp",
        build_key="unit_key_1",
        cache_dir=tmp_path,
        compile_cmd_fn=_cmd_fn,
    )
    assert so1 == so2 and build_calls["n"] == 1

    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=2, stderr="syntax error"),
    )
    with pytest.raises(RuntimeError, match="Native JIT compilation failed"):
        _atomic_build_shared(
            source_text="bad",
            suffix=".cpp",
            build_key="unit_key_fail",
            cache_dir=tmp_path,
            compile_cmd_fn=_cmd_fn,
        )

    # _load_cdll cache miss + hit using monkeypatched ctypes.CDLL.
    fake_cdll_obj = object()
    load_count = {"n": 0}

    def _fake_cdll(_path: str) -> Any:
        load_count["n"] += 1
        return fake_cdll_obj

    monkeypatch.setattr(ctypes, "CDLL", _fake_cdll)
    native_jit._LIB_CACHE.pop(str(so1.resolve()), None)
    try:
        assert _load_cdll(so1) is fake_cdll_obj
        assert _load_cdll(so1) is fake_cdll_obj
        assert load_count["n"] == 1
    finally:
        native_jit._LIB_CACHE.pop(str(so1.resolve()), None)


def test_cuda_variant_runtime_lifecycle_and_errors(tmp_path: Path) -> None:
    """Exercise all methods and error paths of ``_CudaVariantRuntime``."""
    manifest = _make_cuda_manifest()

    # 1. Full optional-symbol runtime: deferred external_fn, weights, budgeted prepare,
    #    bound run_raw_ptrs, stats, release, and close.
    lib = _FakeNativeLib(
        "p_", backend="cuda", include_optional=True, include_run_bound=True
    )
    rt = _CudaVariantRuntime(
        name="baseline",
        lib=lib,  # type: ignore[arg-type]
        so_path=tmp_path / "base.so",
        prefix="p_",
        manifest=manifest,
        weights_blob=b"\x01\x02\x03\x04",
        symbol_order=("N",),
    )
    assert rt.actual_workspace_bytes == 0
    assert rt.actual_capacity_bytes == 0
    assert rt.graph_cache_stats() == {"hits": 0, "captures": 0}
    with pytest.raises(RuntimeError, match="not initialized"):
        rt.run_raw_ptrs({"x": (1, 16, False)}, {"y": (2, 16, False)})

    # Register before init -> applied during ensure_initialized().
    rt.register_external_fn("my_ext_op", 0xDEAD)
    ws, cap = rt.prepare((4,), max_workspace_bytes=4096, variant_tag=1, bucket_hash=11)
    assert (ws, cap) == (1024, 2048)
    assert rt.graph_cache_stats() == {"hits": 3, "captures": 1}
    assert any(c[0] == "register_ext" for c in lib.calls)
    # Repeat prepare with identical args -> no native call.
    n_before = len(lib.calls)
    rt.prepare((4,), max_workspace_bytes=4096, variant_tag=1, bucket_hash=11)
    assert not any(c[0] == "prepare_budgeted" for c in lib.calls[n_before:])
    # Post-init register_external_fn: ok, -42 unknown, other error.
    rt.register_external_fn("my_ext_op", 0xBEEF)
    lib.register_ext_rc = -42
    with pytest.raises(ValueError, match="unknown external_call symbol"):
        rt.register_external_fn("nope", 1)
    lib.register_ext_rc = -9
    with pytest.raises(RuntimeError, match="register_external_fn"):
        rt.register_external_fn("my_ext_op", 1)
    lib.register_ext_rc = 0

    # Prepare failure: pre-mutation (-5) preserves _last_syms; allocation (-3) clears it.
    lib.prepare_rc = -5
    with pytest.raises(RuntimeError, match="rc=-5"):
        rt.prepare((8,), max_workspace_bytes=4096, bucket_hash=22)
    assert rt._last_syms == (4,)
    lib.prepare_rc = -3
    with pytest.raises(RuntimeError, match="rc=-3"):
        rt.prepare((8,), max_workspace_bytes=4096, bucket_hash=22)
    assert rt._last_syms is None
    lib.prepare_rc = 0
    rt.prepare((4,), max_workspace_bytes=4096, bucket_hash=11)

    # Bound run_raw_ptrs: ok, rc=-21 input mismatch, rc=-22 output mismatch, rc=-9 error.
    rt.run_raw_ptrs(
        {"x": (100, 16, True), "unused": (0, 0, False)},
        {"y": (200, 16, True)},
        sync=False,
    )
    lib.run_bound_rc = -21
    with pytest.raises(ValueError, match="CUDA input 'x' byte size mismatch"):
        rt.run_raw_ptrs({"x": (100, 8, False)}, {"y": (200, 16, False)})
    lib.run_bound_rc = -22
    with pytest.raises(ValueError, match="CUDA output 'y' byte size mismatch"):
        rt.run_raw_ptrs({"x": (100, 16, False)}, {"y": (200, 8, False)})
    lib.run_bound_rc = -9
    with pytest.raises(RuntimeError, match="Native CUDA bound execution failed"):
        rt.run_raw_ptrs({"x": (100, 16, False)}, {"y": (200, 16, False)})
    lib.run_bound_rc = 0

    rt.release_workspace()
    assert rt.actual_capacity_bytes == 0
    rt.close()
    rt.close()  # idempotent

    # 2. Minimal runtime (no optional symbols, no run_bound, empty weights, empty sym_values).
    lib_min = _FakeNativeLib(
        "m_", backend="cuda", include_optional=False, include_run_bound=False
    )
    rt_min = _CudaVariantRuntime(
        name="minimal",
        lib=lib_min,  # type: ignore[arg-type]
        so_path=tmp_path / "min.so",
        prefix="m_",
        manifest=manifest,
        weights_blob=b"",
        symbol_order=(),
    )
    rt_min.prepare(())
    assert rt_min.graph_cache_stats() == {"hits": 0, "captures": 0}
    with pytest.raises(RuntimeError, match="does not export register_external_fn"):
        rt_min.register_external_fn("my_ext_op", 1)

    # Unbound run_raw_ptrs: ok (sync=True & False), input/output mismatch, copy_in/run/copy_out/sync errors.
    rt_min.run_raw_ptrs(
        {"x": (10, 16, False), "extra": (0, 0, False)}, {"y": (20, 16, True)}, sync=True
    )
    rt_min.run_raw_ptrs({"x": (10, 16, False)}, {"y": (20, 16, False)}, sync=False)
    with pytest.raises(ValueError, match="CUDA input 'x' byte size mismatch"):
        rt_min.run_raw_ptrs({"x": (10, 4, False)}, {"y": (20, 16, False)})
    lib_min.copy_in_rc = -1
    with pytest.raises(RuntimeError, match="CUDA copy-in failed"):
        rt_min.run_raw_ptrs({"x": (10, 16, False)}, {"y": (20, 16, False)})
    lib_min.copy_in_rc = 0
    lib_min.run_rc = -2
    with pytest.raises(RuntimeError, match="Native CUDA execution failed"):
        rt_min.run_raw_ptrs({"x": (10, 16, False)}, {"y": (20, 16, False)})
    lib_min.run_rc = 0
    with pytest.raises(ValueError, match="CUDA output 'y' byte size mismatch"):
        rt_min.run_raw_ptrs({"x": (10, 16, False)}, {"y": (20, 4, False)})
    lib_min.copy_out_rc = -3
    with pytest.raises(RuntimeError, match="CUDA copy-out failed"):
        rt_min.run_raw_ptrs({"x": (10, 16, False)}, {"y": (20, 16, False)})
    lib_min.copy_out_rc = 0
    lib_min.sync_rc = -4
    with pytest.raises(RuntimeError, match="CUDA synchronize"):
        rt_min.run_raw_ptrs({"x": (10, 16, False)}, {"y": (20, 16, False)}, sync=True)
    rt_min.close()

    # 3. ensure_initialized failure paths: create=0, load_weights!=0 (non-empty & empty).
    for blob, create_ret, lw_rc, pat in (
        (b"\x01", 0, 0, "Failed to create native cuda context"),
        (b"\x01", 0x10, -1, "Failed to load weights"),
        (b"", 0x10, -1, "Failed to initialize empty weights"),
    ):
        lf = _FakeNativeLib("f_", backend="cuda")
        lf.create_ret = create_ret
        lf.load_weights_rc = lw_rc
        rtf = _CudaVariantRuntime(
            name="bad",
            lib=lf,  # type: ignore[arg-type]
            so_path=tmp_path / "bad.so",
            prefix="f_",
            manifest=manifest,
            weights_blob=blob,
            symbol_order=("N",),
        )
        with pytest.raises(RuntimeError, match=pat):
            rtf.ensure_initialized()


def test_compiled_dynamic_program_cuda_single_and_multivariant_mocked(
    tmp_path: Path,
) -> None:
    """Exercise single-variant and multi-variant CUDA paths in ``CompiledDynamicProgram``."""
    # --- A. Multi-variant CUDA (baseline=4096 B/unit, min_cut=512 B/unit) ---
    lib_base = _FakeNativeLib("mv_", backend="cuda")
    lib_mc = _FakeNativeLib("mv_", backend="cuda")
    m_base = _make_cuda_manifest(bpu=4096)
    m_mc = _make_cuda_manifest(bpu=512)
    rt_base = _CudaVariantRuntime(
        name="baseline",
        lib=lib_base,  # type: ignore[arg-type]
        so_path=tmp_path / "b.so",
        prefix="mv_",
        manifest=m_base,
        weights_blob=b"",
        symbol_order=("N",),
    )
    rt_mc = _CudaVariantRuntime(
        name="min_cut",
        lib=lib_mc,  # type: ignore[arg-type]
        so_path=tmp_path / "m.so",
        prefix="mv_",
        manifest=m_mc,
        weights_blob=b"",
        symbol_order=("N",),
    )
    prog_mv = CompiledDynamicProgram(
        backend="cuda",
        lib=lib_base,  # type: ignore[arg-type]
        so_path=tmp_path / "b.so",
        prefix="mv_",
        manifest=m_base,
        weights_blob=b"",
        program_hash="h_mv",
        input_specs={"x": ((4, 4), "float32")},
        output_specs={"y": ((4, 4), "float32")},
        dynamic_axes={"x": {0: ("N", 1)}},
        symbol_order=("N",),
        variant_runtimes={"baseline": rt_base, "min_cut": rt_mc},
        deduplicated=False,
    )
    assert prog_mv.variants_available == ("baseline", "min_cut")
    assert prog_mv.selected_variant == "baseline"
    assert prog_mv.cuda_graph_cache_key is None
    assert prog_mv.external_call_symbols == ("my_ext_op",)

    # register_external_fn validation + forwarding to all variants.
    with pytest.raises(ValueError, match="non-empty string"):
        prog_mv.register_external_fn("", 1)
    with pytest.raises(TypeError, match="non-negative integer"):
        prog_mv.register_external_fn("my_ext_op", -1)
    with pytest.raises(TypeError, match="non-negative integer"):
        prog_mv.register_external_fn("my_ext_op", True)  # type: ignore[arg-type]
    prog_mv.register_external_fn("my_ext_op", 0x1234)

    # Prepare baseline at N=1 (4096 B fits 8192 B budget).
    st1 = prog_mv.prepare({"N": 1}, workspace_budget_bytes=8192)
    assert st1 is not None and prog_mv.selected_variant == "baseline"
    assert prog_mv.last_execution_diagnostics is st1
    assert prog_mv.cuda_graph_cache_key is not None
    assert prog_mv.actual_workspace_bytes == 1024
    assert prog_mv.actual_capacity_bytes == 2048
    assert prog_mv.total_live_capacity_bytes == 2048
    assert prog_mv.graph_cache_stats() == {"hits": 3, "captures": 1}
    assert prog_mv.graph_cache_stats("missing") == {"hits": 0, "captures": 0}

    # Repeat prepare with identical args hits `else` branch (not need_rt).
    prog_mv.prepare({"N": 1}, workspace_budget_bytes=8192)

    # Switch to min_cut at N=4 (baseline=16384 > 8192, min_cut=2048 <= 8192):
    # releases inactive baseline workspace!
    lib_mc.capacity_bytes = 2048
    prog_mv.prepare({"N": 4}, workspace_budget_bytes=8192)
    assert prog_mv.selected_variant == "min_cut"
    assert rt_base.actual_capacity_bytes == 0

    # Budget too small for both variants -> WorkspaceBudgetExceededError.
    with pytest.raises(WorkspaceBudgetExceededError):
        prog_mv.prepare({"N": 4}, workspace_budget_bytes=128)

    # Failure during variant switch clears prepared_state when prev active was released.
    lib_base.prepare_rc = -5
    with pytest.raises(RuntimeError, match="rc=-5"):
        prog_mv.prepare({"N": 1}, workspace_budget_bytes=8192, prefer_baseline=True)
    assert prog_mv.prepared_state is None
    lib_base.prepare_rc = 0
    prog_mv.prepare({"N": 1}, workspace_budget_bytes=8192, prefer_baseline=True)

    # Non-fast run() path: validation errors + successful dispatch through run_raw_ptrs.
    with pytest.raises(KeyError, match="Missing required runtime input"):
        prog_mv.run({})
    with pytest.raises(ValueError, match="rank mismatch"):
        prog_mv.run({"x": np.zeros((4,), dtype=np.float32)})
    with pytest.raises(ValueError, match="static axis 1 mismatch"):
        prog_mv.run({"x": np.zeros((1, 5), dtype=np.float32)})
    out_mv = prog_mv.run({"x": np.asfortranarray(np.zeros((1, 4), dtype=np.float32))})
    assert out_mv["y"].shape == (1, 4)

    prog_mv.close()
    with pytest.raises(RuntimeError, match="closed"):
        prog_mv.prepare({"N": 1})
    with pytest.raises(RuntimeError, match="closed"):
        prog_mv.run_raw_ptrs({}, {})

    # Multi-variant with empty symbol_order auto-prepares in __init__.
    lib_s0 = _FakeNativeLib("s0_", backend="cuda")
    m_s0 = _make_cuda_manifest(sym_order=())
    rt_s0 = _CudaVariantRuntime(
        name="baseline",
        lib=lib_s0,  # type: ignore[arg-type]
        so_path=tmp_path / "s0.so",
        prefix="s0_",
        manifest=m_s0,
        weights_blob=b"",
        symbol_order=(),
    )
    prog_s0 = CompiledDynamicProgram(
        backend="cuda",
        lib=lib_s0,  # type: ignore[arg-type]
        so_path=tmp_path / "s0.so",
        prefix="s0_",
        manifest=m_s0,
        weights_blob=b"",
        program_hash="h_s0",
        input_specs={"x": ((4, 4), "float32")},
        output_specs={"y": ((4, 4), "float32")},
        dynamic_axes={},
        symbol_order=(),
        variant_runtimes={"baseline": rt_s0},
    )
    assert prog_s0.prepared_state is not None
    prog_s0.close()

    # --- B. Single-variant CUDA (with workspace_layout selector & shared_workspace) ---
    lib_sv = _FakeNativeLib(
        "sv_", backend="cuda", include_optional=True, include_run_bound=True
    )
    m_sv = _make_cuda_manifest(bpu=1024, include_workspace_layout=True)
    prog_sv = CompiledDynamicProgram(
        backend="cuda",
        lib=lib_sv,  # type: ignore[arg-type]
        so_path=tmp_path / "sv.so",
        prefix="sv_",
        manifest=m_sv,
        weights_blob=b"\x01\x02",
        program_hash="h_sv",
        input_specs={"x": ((4, 4), "float32")},
        output_specs={"y": ((4, 4), "float32")},
        dynamic_axes={"x": {0: ("N", 1)}},
        symbol_order=("N",),
    )
    assert prog_sv.actual_workspace_bytes == 1024
    assert prog_sv.actual_capacity_bytes == 2048
    assert prog_sv.total_live_capacity_bytes == 2048
    assert prog_sv.graph_cache_stats() == {"hits": 3, "captures": 1}

    # Single-variant selector prepare: ok, cache hit, pre-mutation rc=-5, alloc rc=-3.
    prog_sv.prepare({"N": 2})
    prog_sv.prepare({"N": 2})
    lib_sv.prepare_rc = -5
    with pytest.raises(RuntimeError, match="rc=-5"):
        prog_sv.prepare({"N": 3})
    assert prog_sv._last_syms == (2,)
    lib_sv.prepare_rc = -3
    with pytest.raises(RuntimeError, match="rc=-3"):
        prog_sv.prepare({"N": 3})
    assert prog_sv._last_syms is None and prog_sv.prepared_state is None
    lib_sv.prepare_rc = 0

    # shared_workspace: rc=-7 triggers ensure() growth & retry; rc=-8 detaches external arena.
    class _FakeSharedWorkspace:
        def __init__(self) -> None:
            self.ptr = 0x5000
            self.cap = 1024
            self.ensured: list[int] = []

        def current(self) -> tuple[int, int]:
            return self.ptr, self.cap

        def ensure(self, need: int) -> tuple[int, int]:
            self.ensured.append(need)
            self.ptr += 0x1000
            self.cap = max(self.cap, need)
            return self.ptr, self.cap

    sw = _FakeSharedWorkspace()
    lib_sv.prepare_rcs = [-7, 0]
    prog_sv.run_raw_ptrs(
        {"x": (10, 16, True)},
        {"y": (20, 16, True)},
        sym_extents=(1,),
        shared_workspace=sw,
    )
    assert sw.ensured == [8192]

    # rc=-8 detaches shared arena and retries with owned allocation.
    lib_sv.prepare_rcs = [-8, 0]
    prog_sv.run_raw_ptrs(
        {"x": (10, 16, True)},
        {"y": (20, 16, True)},
        sym_extents=(2,),
        shared_workspace=sw,
    )
    assert prog_sv._external_arena_supported is False

    # Re-enable to test bind error & persistent -7 error.
    prog_sv._external_arena_supported = True
    lib_sv.set_ext_arena_rc = -1
    with pytest.raises(
        RuntimeError, match="Failed to bind external CUDA dynamic arena"
    ):
        prog_sv._bind_external_arena(0x9999, 4096)
    lib_sv.set_ext_arena_rc = 0
    lib_sv.prepare_rcs = [-7, -7]
    with pytest.raises(RuntimeError, match="shared-arena prepare failed"):
        prog_sv.run_raw_ptrs(
            {"x": (10, 16, True)},
            {"y": (20, 16, True)},
            sym_extents=(4,),
            shared_workspace=sw,
        )

    # Single-variant CUDA bound run_raw_ptrs errors (-21, -22, -9).
    lib_sv.run_bound_rc = -21
    with pytest.raises(ValueError, match="CUDA input 'x' byte size mismatch"):
        prog_sv.run_raw_ptrs(
            {"x": (10, 8, False)}, {"y": (20, 16, False)}, sym_extents=(2,)
        )
    lib_sv.run_bound_rc = -22
    with pytest.raises(ValueError, match="CUDA output 'y' byte size mismatch"):
        prog_sv.run_raw_ptrs(
            {"x": (10, 16, False)}, {"y": (20, 8, False)}, sym_extents=(2,)
        )
    lib_sv.run_bound_rc = -9
    with pytest.raises(RuntimeError, match="Native CUDA bound execution failed"):
        prog_sv.run_raw_ptrs(
            {"x": (10, 16, False)}, {"y": (20, 16, False)}, sym_extents=(2,)
        )
    lib_sv.run_bound_rc = 0

    # register_external_fn on single-variant CUDA: ok, -42, -9, closed.
    prog_sv.register_external_fn("my_ext_op", 0xABCD)
    lib_sv.register_ext_rc = -42
    with pytest.raises(ValueError, match="unknown external_call symbol"):
        prog_sv.register_external_fn("bad_sym", 1)
    lib_sv.register_ext_rc = -9
    with pytest.raises(RuntimeError, match="register_external_fn"):
        prog_sv.register_external_fn("my_ext_op", 1)
    prog_sv.close()
    assert prog_sv.graph_cache_stats() == {"hits": 0, "captures": 0}
    with pytest.raises(RuntimeError, match="closed"):
        prog_sv.register_external_fn("my_ext_op", 1)

    # --- C. Single-variant CUDA WITHOUT selector / optional fns / run_bound ---
    lib_nb = _FakeNativeLib(
        "nb_", backend="cuda", include_optional=False, include_run_bound=False
    )
    m_nb = _make_cuda_manifest(include_workspace_layout=False, sym_order=())
    prog_nb = CompiledDynamicProgram(
        backend="cuda",
        lib=lib_nb,  # type: ignore[arg-type]
        so_path=tmp_path / "nb.so",
        prefix="nb_",
        manifest=m_nb,
        weights_blob=b"",
        program_hash="h_nb",
        input_specs={"x": ((4, 4), "float32")},
        output_specs={"y": ((4, 4), "float32")},
        dynamic_axes={},
        symbol_order=(),
    )
    assert prog_nb._external_arena_supported is False
    with pytest.raises(RuntimeError, match="does not export register_external_fn"):
        prog_nb.register_external_fn("my_ext_op", 1)
    prog_nb.run_raw_ptrs(
        {"x": (10, 16, False), "ignored": (0, 0, False)},
        {"y": (20, 16, False)},
        sync=True,
    )
    prog_nb.run_raw_ptrs({"x": (10, 16, False)}, {"y": (20, 16, False)}, sync=False)
    with pytest.raises(ValueError, match="CUDA input 'x' byte size mismatch"):
        prog_nb.run_raw_ptrs({"x": (10, 4, False)}, {"y": (20, 16, False)})
    lib_nb.copy_in_rc = -1
    with pytest.raises(RuntimeError, match="CUDA copy-in failed"):
        prog_nb.run_raw_ptrs({"x": (10, 16, False)}, {"y": (20, 16, False)})
    lib_nb.copy_in_rc = 0
    lib_nb.run_rc = -2
    with pytest.raises(RuntimeError, match="Native CUDA execution failed"):
        prog_nb.run_raw_ptrs({"x": (10, 16, False)}, {"y": (20, 16, False)})
    lib_nb.run_rc = 0
    with pytest.raises(ValueError, match="CUDA output 'y' byte size mismatch"):
        prog_nb.run_raw_ptrs({"x": (10, 16, False)}, {"y": (20, 4, False)})
    lib_nb.copy_out_rc = -3
    with pytest.raises(RuntimeError, match="CUDA copy-out failed"):
        prog_nb.run_raw_ptrs({"x": (10, 16, False)}, {"y": (20, 16, False)})
    lib_nb.copy_out_rc = 0
    lib_nb.sync_rc = -4
    with pytest.raises(RuntimeError, match="CUDA synchronize"):
        prog_nb.run_raw_ptrs({"x": (10, 16, False)}, {"y": (20, 16, False)}, sync=True)

    # Non-selector CUDA prepare rc=-7 returns -7; other rc raises RuntimeError.
    prog_nb._last_syms = None
    lib_nb.prepare_rc = -7
    assert prog_nb._ensure_prepared(()) == -7
    lib_nb.prepare_rc = -9
    with pytest.raises(RuntimeError, match="Native cuda prepare failed"):
        prog_nb._ensure_prepared(())
    prog_nb.close()

    # _init_context failure paths on single-variant CUDA (create=0, load_weights!=0, empty weights!=0).
    for blob, create_ret, lw_rc, pat in (
        (b"\x01", 0, 0, "Failed to create native cuda context"),
        (b"\x01", 0x10, -1, "Failed to load weights"),
        (b"", 0x10, -1, "Failed to initialize empty weights"),
    ):
        lf = _FakeNativeLib("ci_", backend="cuda")
        lf.create_ret = create_ret
        lf.load_weights_rc = lw_rc
        with pytest.raises(RuntimeError, match=pat):
            CompiledDynamicProgram(
                backend="cuda",
                lib=lf,  # type: ignore[arg-type]
                so_path=tmp_path / "ci.so",
                prefix="ci_",
                manifest=m_nb,
                weights_blob=blob,
                program_hash="h_ci",
                input_specs={"x": ((4, 4), "float32")},
                output_specs={"y": ((4, 4), "float32")},
                dynamic_axes={},
                symbol_order=(),
            )


def _build_dynamic_cpu_program() -> tuple[
    Program,
    dict[str, dict[int, str | tuple[str, int]]],
    tuple[str, ...],
    dict[str, np.ndarray],
]:
    """Build a small dynamic multi-output CPU TensorIR program with static weights."""
    n_sp = IndexSpace("n", "batch", 4)
    n2_sp = IndexSpace("n2", "batch", 8)
    c_sp = IndexSpace("c", "batch", 4)
    x = input_tensor(
        "x", TensorSpec((Index("n", n_sp), Index("c", c_sp)), "float32", role="input")
    )
    z = input_tensor("z", TensorSpec((Index("n2", n2_sp),), "float32", role="input"))
    w = input_tensor("w", TensorSpec((Index("c", c_sp),), "float32", role="input"))
    w_bc = add(x, multiply(x, x))
    y1 = add(w_bc, multiply(x, x))
    # Combine weight w via simple broadcast-free multiply on static axis by indexing or adding z.
    z_out = add(z, z)
    prog = Program(
        {"y": y1, "z2": z_out},
        provenance={
            "math_optimization": {"cache_identity": "math_v1"},
            "contraction_egraph": {"cache_identity": "eg_v1"},
        },
    )
    _ = w  # kept non-live to test filtered_weights
    return (
        prog,
        {"x": {0: "N"}, "z": {0: ("N", 2)}},
        ("N",),
        {"w": np.ones((4,), dtype=np.float32)},
    )


def test_compiled_dynamic_program_cpu_end_to_end_and_edge_cases(tmp_path: Path) -> None:
    """Test real CPU JIT compilation, tiny & >4 KiB bound paths, validation, raw ptrs, and shapes."""
    prog, dyn_axes, sym_order, weights = _build_dynamic_cpu_program()
    compiled = compile_and_load(
        prog,
        backend="cpu",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        weight_feeds=weights,
        cache_dir=tmp_path,
        threaded_cpu=True,
    )
    try:
        assert compiled.graph_cache_stats() == {"hits": 0, "captures": 0}
        assert compiled.actual_workspace_bytes == 0
        assert compiled.actual_capacity_bytes == 0

        # 1. Tiny payload (<= 4 KiB -> cached slot-view path) + non-contiguous input.
        x_small = np.asfortranarray(np.arange(12, dtype=np.float32).reshape(3, 4))
        z_small = np.arange(6, dtype=np.float32)
        out_small = compiled.run({"x": x_small, "z": z_small}, sym_extents={"N": 3})
        np.testing.assert_allclose(out_small["y"], x_small + 2.0 * x_small * x_small)
        np.testing.assert_allclose(out_small["z2"], 2.0 * z_small)

        # 2. Large payload (> 4 KiB -> zero-copy model_run_bound path inside _run_cpu_ordered!).
        x_big = np.ones((512, 4), dtype=np.float32) * 2.0
        z_big = np.ones((1024,), dtype=np.float32) * 3.0
        out_big = compiled.run({"x": x_big, "z": z_big})
        np.testing.assert_allclose(out_big["y"], x_big + 2.0 * x_big * x_big)
        np.testing.assert_allclose(out_big["z2"], 2.0 * z_big)

        # 3. Zero-extent dynamic dimension (0-byte buffers).
        out_zero = compiled.run(
            {
                "x": np.empty((0, 4), dtype=np.float32),
                "z": np.empty((0,), dtype=np.float32),
            }
        )
        assert out_zero["y"].shape == (0, 4) and out_zero["z2"].shape == (0,)

        # 4. CPU fast-path run() validation errors.
        with pytest.raises(KeyError, match="Missing required runtime input"):
            compiled.run({"x": x_small})
        with pytest.raises(ValueError, match="rank mismatch"):
            compiled.run({"x": np.zeros((3,), dtype=np.float32), "z": z_small})
        with pytest.raises(ValueError, match="static axis 1 mismatch"):
            compiled.run({"x": np.zeros((3, 5), dtype=np.float32), "z": z_small})
        with pytest.raises(ValueError, match="not divisible by symbolic factor"):
            compiled.run({"x": x_small, "z": np.zeros((5,), dtype=np.float32)})
        with pytest.raises(ValueError, match="Inconsistent runtime extent"):
            compiled.run({"x": x_small, "z": np.zeros((8,), dtype=np.float32)})

        # 5. CPU run_raw_ptrs: bound path (ok, device ptr rejected, -21, -22) & unbound fallback.
        y_buf = np.empty((3, 4), dtype=np.float32)
        z2_buf = np.empty((6,), dtype=np.float32)
        x_c = np.ascontiguousarray(x_small)
        compiled.run_raw_ptrs(
            {
                "x": (x_c.ctypes.data, x_c.nbytes, False),
                "z": (z_small.ctypes.data, z_small.nbytes, False),
            },
            {
                "y": (y_buf.ctypes.data, y_buf.nbytes, False),
                "z2": (z2_buf.ctypes.data, z2_buf.nbytes, False),
            },
            sym_extents=(3,),
        )
        np.testing.assert_allclose(y_buf, x_c + 2.0 * x_c * x_c)
        with pytest.raises(ValueError, match="device pointer for input"):
            compiled.run_raw_ptrs(
                {
                    "x": (x_c.ctypes.data, x_c.nbytes, True),
                    "z": (z_small.ctypes.data, z_small.nbytes, False),
                },
                {
                    "y": (y_buf.ctypes.data, y_buf.nbytes, False),
                    "z2": (z2_buf.ctypes.data, z2_buf.nbytes, False),
                },
                sym_extents=(3,),
            )
        with pytest.raises(ValueError, match="device pointer for output"):
            compiled.run_raw_ptrs(
                {
                    "x": (x_c.ctypes.data, x_c.nbytes, False),
                    "z": (z_small.ctypes.data, z_small.nbytes, False),
                },
                {
                    "y": (y_buf.ctypes.data, y_buf.nbytes, True),
                    "z2": (z2_buf.ctypes.data, z2_buf.nbytes, False),
                },
                sym_extents=(3,),
            )
        with pytest.raises(ValueError, match="Input 'x' byte size mismatch"):
            compiled.run_raw_ptrs(
                {
                    "x": (x_c.ctypes.data, 4, False),
                    "z": (z_small.ctypes.data, z_small.nbytes, False),
                },
                {
                    "y": (y_buf.ctypes.data, y_buf.nbytes, False),
                    "z2": (z2_buf.ctypes.data, z2_buf.nbytes, False),
                },
                sym_extents=(3,),
            )
        with pytest.raises(ValueError, match="Output 'y' byte size mismatch"):
            compiled.run_raw_ptrs(
                {
                    "x": (x_c.ctypes.data, x_c.nbytes, False),
                    "z": (z_small.ctypes.data, z_small.nbytes, False),
                },
                {
                    "y": (y_buf.ctypes.data, 4, False),
                    "z2": (z2_buf.ctypes.data, z2_buf.nbytes, False),
                },
                sym_extents=(3,),
            )

        # Unbound CPU fallback path (disable _fn_run_bound temporarily).
        saved_bound = compiled._fn_run_bound
        try:
            compiled._fn_run_bound = None
            y_buf.fill(0.0)
            compiled.run_raw_ptrs(
                {
                    "x": (x_c.ctypes.data, x_c.nbytes, False),
                    "z": (z_small.ctypes.data, z_small.nbytes, False),
                    "extra_unused": (0, 0, False),
                },
                {
                    "y": (y_buf.ctypes.data, y_buf.nbytes, False),
                    "z2": (z2_buf.ctypes.data, z2_buf.nbytes, False),
                },
                sym_extents=(3,),
            )
            np.testing.assert_allclose(y_buf, x_c + 2.0 * x_c * x_c)
            with pytest.raises(ValueError, match="device pointer for input"):
                compiled.run_raw_ptrs(
                    {"x": (x_c.ctypes.data, x_c.nbytes, True)},
                    {"y": (y_buf.ctypes.data, y_buf.nbytes, False)},
                    sym_extents=(3,),
                )
            with pytest.raises(ValueError, match="Input 'x' byte size mismatch"):
                compiled.run_raw_ptrs(
                    {"x": (x_c.ctypes.data, 4, False)},
                    {"y": (y_buf.ctypes.data, y_buf.nbytes, False)},
                    sym_extents=(3,),
                )
            with pytest.raises(RuntimeError, match="Null buffer pointer copying input"):
                compiled.run_raw_ptrs(
                    {
                        "x": (0, x_c.nbytes, False),
                        "z": (z_small.ctypes.data, z_small.nbytes, False),
                    },
                    {
                        "y": (y_buf.ctypes.data, y_buf.nbytes, False),
                        "z2": (z2_buf.ctypes.data, z2_buf.nbytes, False),
                    },
                    sym_extents=(3,),
                )
            with pytest.raises(ValueError, match="device pointer for output"):
                compiled.run_raw_ptrs(
                    {
                        "x": (x_c.ctypes.data, x_c.nbytes, False),
                        "z": (z_small.ctypes.data, z_small.nbytes, False),
                    },
                    {
                        "y": (y_buf.ctypes.data, y_buf.nbytes, True),
                        "z2": (z2_buf.ctypes.data, z2_buf.nbytes, False),
                    },
                    sym_extents=(3,),
                )
            with pytest.raises(ValueError, match="Output 'y' byte size mismatch"):
                compiled.run_raw_ptrs(
                    {
                        "x": (x_c.ctypes.data, x_c.nbytes, False),
                        "z": (z_small.ctypes.data, z_small.nbytes, False),
                    },
                    {
                        "y": (y_buf.ctypes.data, 4, False),
                        "z2": (z2_buf.ctypes.data, z2_buf.nbytes, False),
                    },
                    sym_extents=(3,),
                )
            with pytest.raises(
                RuntimeError, match="Null buffer pointer copying output"
            ):
                compiled.run_raw_ptrs(
                    {
                        "x": (x_c.ctypes.data, x_c.nbytes, False),
                        "z": (z_small.ctypes.data, z_small.nbytes, False),
                    },
                    {
                        "y": (0, y_buf.nbytes, False),
                        "z2": (z2_buf.ctypes.data, z2_buf.nbytes, False),
                    },
                    sym_extents=(3,),
                )
        finally:
            compiled._fn_run_bound = saved_bound

        # 6. infer_sym_extents & output_shape covering all sym_shape entry representations.
        assert compiled.infer_sym_extents({"x": (3, 4), "z": (6,)}) == (3,)
        with pytest.raises(ValueError, match="not divisible"):
            compiled.infer_sym_extents({"z": (5,)})
        with pytest.raises(ValueError, match="Inconsistent runtime extent"):
            compiled.infer_sym_extents({"x": (3, 4), "z": (8,)})
        with pytest.raises(ValueError, match="Could not infer runtime extents"):
            compiled.infer_sym_extents({})

        # Test all output_shape manifest formats temporarily.
        orig_out_meta = compiled.manifest["outputs"]["y"]
        try:
            compiled.manifest["outputs"]["y"] = {
                **orig_out_meta,
                "sym_shape": [
                    2,
                    "2*N",
                    "N",
                    "5",
                    {"sym": "N", "factor": 3},
                    {"sym": None, "factor": 7},
                    ("N", 4),
                    (None, 9),
                    np.int64(11),
                ],
            }
            assert compiled.output_shape("y", (3,)) == (2, 6, 3, 5, 9, 7, 12, 9, 11)
            compiled.manifest["outputs"]["y"] = {"slot": orig_out_meta["slot"]}
            assert compiled.output_shape("y", (3,)) == (4, 4)
        finally:
            compiled.manifest["outputs"]["y"] = orig_out_meta
    finally:
        compiled.close()

    # 7. Mocked CPU edge cases: _run_cpu_ordered byte mismatches, null slot ptr, rc!=0,
    #    bound rc=-23, unbound rc!=0, and missing uninferrable symbol.
    lib_cpu = _FakeNativeLib(
        "mc_", backend="cpu", include_optional=True, include_run_bound=True
    )
    lib_cpu.slot_bytes = {0: 8192, 1: 8192}
    lib_cpu.slot_ptrs = {0: 0, 1: 0}
    m_cpu = {
        "dynamic_inputs": {"x": {"slot": 0, "dtype": "float32", "sym_shape": ["N", 4]}},
        "outputs": {"y": {"slot": 1, "dtype": "float32", "sym_shape": ["N", 4]}},
        "symbol_order": ["N", "M"],
    }
    p_cpu = CompiledDynamicProgram(
        backend="cpu",
        lib=lib_cpu,  # type: ignore[arg-type]
        so_path=tmp_path / "mc.so",
        prefix="mc_",
        manifest=m_cpu,
        weights_blob=b"",
        program_hash="h_mc",
        input_specs={"x": ((4, 4), "float32")},
        output_specs={"y": ((4, 4), "float32")},
        dynamic_axes={"x": {0: ("N", 1)}},
        symbol_order=("N", "M"),
    )
    # Missing uninferrable symbol M on CPU fast path.
    with pytest.raises(ValueError, match="Could not infer runtime extents for symbols"):
        p_cpu.run({"x": np.zeros((2, 4), dtype=np.float32)})

    # Bound >4 KiB path: input byte mismatch, output byte mismatch, rc!=0.
    big_x = np.zeros((512, 4), dtype=np.float32)  # 8192 bytes
    with pytest.raises(ValueError, match="Input 'x' byte size mismatch"):
        p_cpu._run_cpu_ordered([np.zeros((10, 4), dtype=np.float32)], (512, 1))
    lib_cpu.slot_bytes[1] = 4096
    p_cpu._cpu_slot_cache = None
    with pytest.raises(ValueError, match="Output 'y' byte size mismatch"):
        p_cpu._run_cpu_ordered([big_x], (512, 1))
    lib_cpu.slot_bytes[1] = 8192
    p_cpu._cpu_slot_cache = None
    lib_cpu.run_bound_rc = -23
    with pytest.raises(
        RuntimeError, match="Null buffer pointer in CPU bound execution"
    ):
        p_cpu.run_raw_ptrs(
            {"x": (1, 8192, False)}, {"y": (2, 8192, False)}, sym_extents=(512, 1)
        )
    lib_cpu.run_bound_rc = -9
    with pytest.raises(RuntimeError, match="Native CPU execution failed"):
        p_cpu.run_raw_ptrs(
            {"x": (1, 8192, False)}, {"y": (2, 8192, False)}, sym_extents=(512, 1)
        )
    with pytest.raises(RuntimeError, match="Native CPU execution failed"):
        p_cpu._run_cpu_ordered([big_x], (512, 1))

    # Slot-view (<= 4 KiB) path: null input view, input mismatch, rc!=0, null output view, 0-byte mismatch.
    lib_cpu.run_bound_rc = 0
    lib_cpu.slot_bytes = {0: 16, 1: 16}
    p_cpu._cpu_slot_cache = None
    with pytest.raises(RuntimeError, match="Null buffer pointer copying input"):
        p_cpu._run_cpu_ordered([np.zeros((1, 4), dtype=np.float32)], (1, 1))
    with pytest.raises(ValueError, match="Input 'x' byte size mismatch"):
        p_cpu._run_cpu_ordered([np.zeros((2, 4), dtype=np.float32)], (1, 1))
    backing_in = np.zeros((1, 4), dtype=np.float32)
    lib_cpu.slot_ptrs = {0: backing_in.ctypes.data, 1: 0}
    p_cpu._cpu_slot_cache = None
    lib_cpu.run_rc = -5
    with pytest.raises(RuntimeError, match="Native CPU execution failed"):
        p_cpu._run_cpu_ordered([np.zeros((1, 4), dtype=np.float32)], (1, 1))
    lib_cpu.run_rc = 0
    with pytest.raises(RuntimeError, match="Null buffer pointer copying output"):
        p_cpu._run_cpu_ordered([np.zeros((1, 4), dtype=np.float32)], (1, 1))
    lib_cpu.slot_bytes = {0: 16, 1: 0}
    p_cpu._cpu_slot_cache = None
    with pytest.raises(ValueError, match="Output 'y' byte size mismatch"):
        p_cpu._run_cpu_ordered([np.zeros((1, 4), dtype=np.float32)], (1, 1))
    lib_cpu.slot_bytes = {0: 16, 1: 32}
    p_cpu._cpu_slot_cache = None
    with pytest.raises(ValueError, match="Output 'y' byte size mismatch"):
        p_cpu._run_cpu_ordered([np.zeros((1, 4), dtype=np.float32)], (1, 1))
    p_cpu.close()
    with pytest.raises(RuntimeError, match="closed"):
        p_cpu._run_cpu_ordered([np.zeros((1, 4), dtype=np.float32)], (1, 1))


def test_compile_and_load_dispatch_and_load_exported_program(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Exercise ``_compile_cuda_so``, ``compile_and_load`` dispatch, and ``load_exported_program``."""
    prog, dyn_axes, sym_order, weights = _build_dynamic_cpu_program()

    # 1. _compile_cuda_so: missing nvcc error + command building with cusolver & cache IDs.
    monkeypatch.setattr(native_jit, "_find_nvcc", lambda: None)
    with pytest.raises(RuntimeError, match="No nvcc compiler found"):
        _compile_cuda_so(
            source_text="",
            manifest={},
            target="sm_80",
            cache_dir=tmp_path,
            tensor_inc="/inc",
        )

    captured_cmds: list[list[str]] = []

    def _fake_atomic_build(**kw: Any) -> Path:
        captured_cmds.append(kw["compile_cmd_fn"](tmp_path / "m.cu", tmp_path / "m.so"))
        so_p = tmp_path / f"gc_jit_{kw['build_key']}.so"
        so_p.write_bytes(b"FAKE_CUDA_SO")
        return so_p

    monkeypatch.setattr(native_jit, "_find_nvcc", lambda: "/usr/local/cuda/bin/nvcc")
    monkeypatch.setattr(native_jit, "_probe_nvcc_version", lambda _nv: (12, 8))
    monkeypatch.setattr(native_jit, "_atomic_build_shared", _fake_atomic_build)
    so_cu = _compile_cuda_so(
        source_text="// cuda",
        manifest={"uses_cusolver": True},
        target="sm_80",
        cache_dir=tmp_path,
        tensor_inc="/inc",
        math_cache_id="math_id",
        contraction_cache_id="ce_id",
    )
    assert so_cu.is_file()
    assert "-lcusolver" in captured_cmds[-1]
    assert "-lcublas" in captured_cmds[-1]

    # 2. compile_and_load validation errors + DynamicProgramLike wrapper + mocked CUDA paths.
    with pytest.raises(ValueError, match="supports 'cpu' or 'cuda'"):
        compile_and_load(prog, backend="tpu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="supported only for backend='cuda'"):
        compile_and_load(prog, backend="cpu", workspace_budget_remat=True)

    # DynamicProgramLike wrapper object + missing C++ compiler error.
    wrapper = SimpleNamespace(
        program=prog,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        weight_feeds=weights,
        index_target_symbols=None,
    )
    monkeypatch.setattr(native_jit, "_find_cxx_compiler", lambda: None)
    with pytest.raises(RuntimeError, match="No C\\+\\+17 compiler"):
        compile_and_load(wrapper, backend="cpu", cache_dir=tmp_path)

    # Mocked single-variant and dual-variant (workspace_budget_remat=True) CUDA compile_and_load.
    monkeypatch.setattr(
        native_jit, "_load_cdll", lambda _p: _FakeNativeLib("gcjit_", backend="cuda")
    )
    cu_single = compile_and_load(
        wrapper,
        backend="cuda",
        cache_dir=tmp_path,
        enable_csr_edge_fusion=False,
    )
    assert cu_single.backend == "cuda" and cu_single.variants_available == ("baseline",)
    cu_single.close()

    cu_budgeted = compile_and_load(
        wrapper,
        backend="cuda",
        cache_dir=tmp_path,
        workspace_budget_remat=True,
        workspace_budget_bytes=1024 * 1024,
    )
    assert cu_budgeted.backend == "cuda"
    assert cu_budgeted._variant_runtimes is not None
    cu_budgeted.close()

    # 3. _reconstruct_specs_from_manifest: all sym_shape entry types + invalid entry.
    in_sp, out_sp, d_ax, s_ord = _reconstruct_specs_from_manifest(
        {
            "symbols": ["N"],
            "trace_extents": {"N": 3},
            "dynamic_inputs": {
                "a": {
                    "dtype": "float32",
                    "sym_shape": [
                        4,
                        "N",
                        {"symbol": "N", "factor": 5},
                        {"symbol": None, "factor": 7},
                    ],
                }
            },
            "outputs": {"b": {"dtype": "float32", "sym_shape": ["N", 4]}},
        }
    )
    assert s_ord == ("N",)
    assert in_sp["a"] == ((4, 3, 15, 7), "float32")
    assert d_ax["a"] == {1: ("N", 1), 2: ("N", 5)}
    assert out_sp["b"] == ((3, 4), "float32")
    with pytest.raises(ValueError, match="Unsupported manifest sym_shape entry"):
        _reconstruct_specs_from_manifest(
            {"dynamic_inputs": {"a": {"dtype": "float32", "sym_shape": [object()]}}}
        )

    # 4. load_exported_program: compile a real CPU .so, write export manifests (single & sharded
    #    weights), reload via dir / .so / manifest / ExportArtifact, and run end-to-end!
    monkeypatch.undo()
    # Build a small static-weight program so weights_blob is non-empty too.
    n_sp = IndexSpace("n", "batch", 4)
    c_sp = IndexSpace("c", "batch", 2)
    x_in = input_tensor(
        "x", TensorSpec((Index("n", n_sp), Index("c", c_sp)), "float32", role="input")
    )
    w_in = input_tensor("w", TensorSpec((Index("c", c_sp),), "float32", role="input"))
    # Use a 2D weight matching shape of static program (no dynamic axes) for tiny weights blob.
    s_prog = Program({"y": add(x_in, x_in)})
    real_cpu = compile_and_load(
        s_prog,
        backend="cpu",
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        cache_dir=tmp_path / "cpu_cache",
    )
    _ = w_in
    exp_dir = tmp_path / "exported"
    exp_dir.mkdir()
    so_dst = exp_dir / "mymodel.so"
    shutil.copy2(real_cpu.so_path, so_dst)
    (exp_dir / "weights.bin").write_bytes(b"")
    (exp_dir / "w_shard0.bin").write_bytes(b"")
    export_manifest = {
        **real_cpu.manifest,
        "name": "mymodel",
        "prefix": real_cpu.prefix,
        "targets": ["cpu"],
        "so_file": "mymodel.so",
        "weights_file": "weights.bin",
    }
    manifest_path = exp_dir / "mymodel.manifest.json"
    manifest_path.write_text(json.dumps(export_manifest), encoding="utf-8")
    real_cpu.close()

    # Load from directory, .so, manifest path, and ExportArtifact-like object!
    for arg in (
        exp_dir,
        so_dst,
        manifest_path,
        SimpleNamespace(
            manifest_path=manifest_path, out_dir=exp_dir, manifest=export_manifest
        ),
    ):
        reloaded = load_exported_program(arg, device="auto")  # type: ignore[arg-type]
        try:
            x_val = np.arange(10, dtype=np.float32).reshape(5, 2)
            np.testing.assert_allclose(reloaded.run({"x": x_val})["y"], 2.0 * x_val)
        finally:
            reloaded.close()

    # Sharded weights manifest branch.
    sharded_manifest = {
        **export_manifest,
        "weights": {"shards": [{"file": "w_shard0.bin"}]},
    }
    sharded_mp = tmp_path / "sharded_exp"
    sharded_mp.mkdir()
    shutil.copy2(so_dst, sharded_mp / "mymodel.so")
    (sharded_mp / "w_shard0.bin").write_bytes(b"")
    (sharded_mp / "mymodel.manifest.json").write_text(
        json.dumps(sharded_manifest), encoding="utf-8"
    )
    reloaded_sh = load_exported_program(sharded_mp, device="cpu")
    reloaded_sh.close()

    # All load_exported_program error paths.
    with pytest.raises(ValueError, match="device must be"):
        load_exported_program(exp_dir, device="rocm")  # type: ignore[arg-type]

    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="Expected exactly one"):
        load_exported_program(empty_dir)

    with pytest.raises(FileNotFoundError, match="Export manifest not found"):
        load_exported_program(tmp_path / "nonexistent.manifest.json")

    bad_targets_mp = tmp_path / "bad_targets.manifest.json"
    bad_targets_mp.write_text(
        json.dumps({**export_manifest, "targets": ["webgpu"]}), encoding="utf-8"
    )
    with pytest.raises(
        ValueError, match="do not include a loadable native shared library"
    ):
        load_exported_program(bad_targets_mp)

    cuda_only_mp = tmp_path / "cuda_only.manifest.json"
    cuda_only_mp.write_text(
        json.dumps({**export_manifest, "targets": ["cuda"]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="CUDA-only export artifact"):
        load_exported_program(cuda_only_mp, device="cpu")

    with pytest.raises(ValueError, match="CPU-only export artifact"):
        load_exported_program(manifest_path, device="cuda")

    no_so_mp = tmp_path / "no_so.manifest.json"
    no_so_mp.write_text(
        json.dumps({k: v for k, v in export_manifest.items() if k != "so_file"}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="has no compiled shared library"):
        load_exported_program(no_so_mp)

    missing_so_mp = tmp_path / "missing_so.manifest.json"
    missing_so_mp.write_text(
        json.dumps({**export_manifest, "so_file": "missing.so"}), encoding="utf-8"
    )
    with pytest.raises(FileNotFoundError, match="Exported shared library not found"):
        load_exported_program(missing_so_mp)

    bad_prefix_mp = exp_dir / "bad_prefix.manifest.json"
    bad_prefix_mp.write_text(
        json.dumps({**export_manifest, "prefix": "wrong_prefix_"}), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="does not export canonical"):
        load_exported_program(bad_prefix_mp)
