"""Tests for generalized compiler rules (ALG009/ALG010, FUS008, AFF004/AFF006, RuleScope)."""

from __future__ import annotations

import os
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler import rules
from generative_compiler.array_api import namespace as xp
from generative_compiler.mlip import ArrayApiTracer
from generative_compiler.mlip import (
    _prune_ad_zero_branches as mlip_prune_ad_zero_branches,
)
from generative_compiler.mlip import (
    fold_static_weight_subgraphs as mlip_fold_static_weight_subgraphs,
)
from generative_compiler.tensor import (
    AffineSchedulePolicy,
    AffineTargetConfig,
    AoAdjointTileGroup,
    AoAdjointTileSpec,
    Index,
    IndexSpace,
    PanelAdjointTileGroup,
    PanelAdjointTileSpec,
    Program,
    TensorSpec,
    add,
    compile_dynamic_program,
    constant,
    einsum,
    execute,
    fold_static_weight_subgraphs,
    input_tensor,
    optimize,
    plan_affine_schedule,
    prune_ad_zero_branches,
    transpose_program,
)
from generative_compiler.tensor.cuda_ao_adjoint_tile import (
    AoAdjointTile,
    emit_ao_tile_support,
)
from generative_compiler.tensor.cuda_panel_adjoint_tile import (
    PanelAdjointTile,
    emit_panel_adjoint_tile_support,
)
from generative_compiler.tensor.native_jit import _find_nvcc, compile_and_load

if TYPE_CHECKING:
    from pathlib import Path

    from generative_compiler.array_api.array import SymbolicArray


def _has_real_cuda_gpu() -> bool:
    """Return True only when nvcc and an explicit Slurm/CUDA GPU allocation are available."""
    if _find_nvcc() is None:
        return False
    return bool(
        os.environ.get("SLURM_JOB_GPUS")
        or os.environ.get("SLURM_STEP_GPUS")
        or os.environ.get("GPU_DEVICE_ORDINAL")
        or os.environ.get("GENERATIVEQC_TENSOR_CUDA_TEST") == "1"
    )


def test_alg009_and_alg010_canonical_tensor_optimize_and_reexports() -> None:
    """Verify ALG009/ALG010 live in tensor.optimize and work on generic TensorIR."""
    assert mlip_prune_ad_zero_branches is prune_ad_zero_branches
    assert mlip_fold_static_weight_subgraphs is fold_static_weight_subgraphs

    # ALG009: dead _zero_like AD branch is pruned while live branch survives.
    d_sp = IndexSpace("d", "matrix", 3)
    i = Index("i", IndexSpace("n", "batch", 4))
    j = Index("j", d_sp)
    j2 = Index("j2", d_sp)
    x = input_tensor("x", TensorSpec((i, j), dtype="float32", role="input"))
    w = input_tensor("w", TensorSpec((j, j2), dtype="float32", role="input"))
    z_zero = add(x, x, coefficients=(0, 0))
    dead_mm = einsum("ij,jk->ik", z_zero, w)
    out = add(x, dead_mm, coefficients=(1, 1))
    pruned = prune_ad_zero_branches(Program({"y": out}))
    assert all(nd.op != "einsum" for nd in pruned.live_nodes)
    rng = np.random.default_rng(7)
    x_val = rng.normal(size=(4, 3)).astype(np.float32)
    np.testing.assert_allclose(execute(pruned, {"x": x_val}).outputs["y"], x_val)

    # ALG010: static weight subgraph (w_raw @ w_proj) is precomputed at compile time.
    k = Index("k", IndexSpace("k", "matrix", 5))
    w_raw = input_tensor("w_raw", TensorSpec((j, k), dtype="float32", role="input"))
    w_proj = input_tensor("w_proj", TensorSpec((k, j2), dtype="float32", role="input"))
    w_eff = einsum("jk,kl->jl", w_raw, w_proj)
    y_dyn = einsum("ij,jl->il", x, w_eff)
    prog = Program({"y": y_dyn})
    wr_val = rng.normal(size=(3, 5)).astype(np.float32)
    wp_val = rng.normal(size=(5, 3)).astype(np.float32)
    folded, new_weights = fold_static_weight_subgraphs(
        prog, {"w_raw": wr_val, "w_proj": wp_val}
    )
    assert "w_raw" not in new_weights and "w_proj" not in new_weights
    assert len(new_weights) == 1
    expected = x_val @ (wr_val @ wp_val)
    got = execute(folded, {"x": x_val, **new_weights}).outputs["y"]
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)


def test_panel_adjoint_tile_generalizes_beyond_qc_space_names() -> None:
    """Verify AFF004/AFF006 PanelAdjointTile works for arbitrary (row, col) index spaces."""
    assert AoAdjointTile is PanelAdjointTile
    assert AoAdjointTileSpec is PanelAdjointTileSpec
    assert AoAdjointTileGroup is PanelAdjointTileGroup
    assert emit_ao_tile_support is emit_panel_adjoint_tile_support

    cfg = AffineTargetConfig()
    assert cfg.panel_tile_rows == cfg.ao_tile_rows == 32
    assert cfg.panel_tile_inner == cfg.ao_tile_inner == 16
    assert cfg.panel_tile_points == cfg.ao_tile_points == 2
    assert cfg.panel_tile_lanes == cfg.ao_tile_rights == 2
    assert cfg.panel_tile_threads == cfg.ao_tile_threads
    assert cfg.panel_tile_shared_words(2, 3) == cfg.ao_tile_shared_words(2, 3)

    # Non-QC domain spaces: ("sample", "basis") instead of ("point", "ao").
    row_sp = IndexSpace("sample", "batch", 8)
    col_sp = IndexSpace("basis", "matrix", 32)
    r = Index("r", row_sp)
    c0 = Index("c0", col_sp)
    c1 = Index("c1", col_sp)

    w = input_tensor("w", TensorSpec((r,), dtype="float64", role="input"))
    panel = input_tensor("panel", TensorSpec((r, c0), dtype="float64", role="input"))
    mat = input_tensor("mat", TensorSpec((c1, c0), dtype="float64", role="input"))
    adj = einsum("p,pk,qk->pq", w, panel, mat)
    out = add(adj, coefficients=(1,))
    prog = Program({"out": out})

    policy = AffineSchedulePolicy(
        fuse_elementwise=True,
        fuse_contraction_epilogues=True,
        tiled_ao_adjoints=True,
    )
    sched = plan_affine_schedule(
        prog,
        name="generic_panel",
        backend="cuda",
        extents={"sample": "nsamples", "basis": "nbasis"},
        policy=policy,
        right_inputs=("mat",),
    )
    assert out in sched.panel_tiles
    spec = sched.panel_tiles[out]
    assert spec.row_space == "sample"
    assert spec.col_space == "basis"
    assert len(sched.panel_tile_groups) == 1

    tile = PanelAdjointTile(
        "generic_tile",
        (w, panel, mat),
        varying=frozenset({mat}),
        row_extent_field="nsamples",
        col_extent_field="nbasis",
    )
    tile.add(adj, "acc0", "1.0")
    code, (m_cnt, p_cnt) = tile.emit(["  task.output[0] = acc0;"])
    assert "shape.nbasis" in code and "shape.nsamples" in code
    assert m_cnt == cfg.panel_tile_lanes and p_cnt == 1

    support = emit_panel_adjoint_tile_support(
        cfg, row_extent_field="nsamples", col_extent_field="nbasis"
    )
    assert "panel_tile_storage" in support
    assert "shape.nbasis" in support and "shape.nsamples" in support


def _build_mlp_fwd_bwd_program(
    activations: tuple[str, ...],
    *,
    n_rows: int = 16,
    d_in: int = 32,
    hidden: int = 64,
    residual: bool = True,
    seed: int = 42,
) -> tuple[Program, dict[str, np.ndarray], dict[str, dict[int, str]]]:
    """Build a dynamic-N residual MLP forward + exact Reverse-AD TensorIR program."""
    rng = np.random.default_rng(seed)
    tr = ArrayApiTracer()
    x_arr = tr.register_input("x", (n_rows, d_in), dtype="float32", differentiable=True)
    weights: dict[str, np.ndarray] = {}

    def _apply_act(z_arr: SymbolicArray, kind: str) -> SymbolicArray:
        if kind == "silu":
            sig = 1.0 / (1.0 + xp.exp(-z_arr))
            return z_arr * sig
        if kind == "tanh":
            return xp.tanh(z_arr)
        if kind == "sigmoid":
            return 1.0 / (1.0 + xp.exp(-z_arr))
        if kind == "relu":
            zero = xp.zeros_like(z_arr)
            return xp.where(z_arr > zero, z_arr, zero)
        if kind == "relu_ge":
            return xp.maximum(z_arr, 0.0)
        raise ValueError(kind)

    with tr.activate():
        cur = x_arr
        for l_idx, act_kind in enumerate(activations):
            in_w = d_in if l_idx == 0 else hidden
            w_val = rng.normal(scale=1.0 / np.sqrt(in_w), size=(in_w, hidden)).astype(
                np.float32
            )
            b_val = rng.normal(scale=0.1, size=(hidden,)).astype(np.float32)
            w_arr = tr.register_input(f"w{l_idx}", w_val.shape, dtype="float32")
            b_arr = tr.register_input(f"b{l_idx}", b_val.shape, dtype="float32")
            weights[f"w{l_idx}"] = w_val
            weights[f"b{l_idx}"] = b_val
            z = (cur @ w_arr) + b_arr
            y = _apply_act(z, act_kind)
            if residual and l_idx > 0:
                y = cur + y
            cur = y

        w_out_val = rng.normal(scale=0.25, size=(hidden,)).astype(np.float32)
        b_out_val = np.array(0.05, dtype=np.float32)
        w_out_arr = tr.register_input("w_out", w_out_val.shape, dtype="float32")
        b_out_arr = tr.register_input("b_out", (), dtype="float32")
        weights["w_out"] = w_out_val
        weights["b_out"] = b_out_val

        e_atom = (cur @ w_out_arr) + b_out_arr
        e_tot = xp.sum(e_atom)

    primal = Program({"e_atom": e_atom.node, "e_tot": e_tot.node})
    vjp = transpose_program(
        primal,
        ("e_tot",),
        inputs=("x",),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    cot_name = next(iter(vjp.input_map))
    grad_name = next(iter(vjp.output_map))
    primal_inputs_by_name = {
        nd.attrs["name"]: nd for nd in primal.nodes if nd.op == "input"
    }
    one_cot = constant(Fraction(1), TensorSpec((), dtype="float32", role="constant"))
    repl = {}
    for nd in vjp.program.nodes:
        if nd.op == "input":
            nm = nd.attrs["name"]
            if nm == cot_name:
                repl[nd] = one_cot
            elif nm in primal_inputs_by_name:
                repl[nd] = primal_inputs_by_name[nm]
            else:
                repl[nd] = nd
            continue
        new_in = tuple(repl[c] for c in nd.inputs)
        if new_in == nd.inputs:
            repl[nd] = nd
        else:
            from generative_compiler.tensor.ir import Node, _infer

            spec = _infer(nd.op, new_in, nd.attrs, nd.spec)
            repl[nd] = Node(nd.op, new_in, spec, nd.attributes)
    combined = optimize(
        prune_ad_zero_branches(
            Program(
                {
                    "e_atom": e_atom.node,
                    "e_tot": e_tot.node,
                    "dx": repl[vjp.program.outputs[grad_name]],
                }
            )
        )
    )
    dyn_axes = {"x": {0: "N"}}
    return combined, weights, dyn_axes


@pytest.mark.parametrize(
    "activations",
    [
        ("tanh", "tanh", "tanh"),
        ("sigmoid", "sigmoid"),
        ("relu", "relu", "relu"),
        ("relu_ge", "relu_ge"),
        ("tanh", "relu", "silu"),
    ],
)
@pytest.mark.parametrize("gemm_precision", ["fp32", "bf16"])
def test_fus008_generalized_mlp_activations_cuda_codegen(
    activations: tuple[str, ...],
    gemm_precision: str,
) -> None:
    """Verify FUS008 matches and emits fused CUDA MLP kernels for Tanh/Sigmoid/ReLU/mixed."""
    prog, weights, dyn_axes = _build_mlp_fwd_bwd_program(activations)
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=("N",),
        weight_feeds=weights,
        gemm_precision=gemm_precision,
    )
    assert bundle.manifest["fused_fp32_mlp"] is True
    if "tanh" in activations:
        assert "tanhf(" in bundle.cuda_source
    if "relu" in activations:
        assert "> 0.0f" in bundle.cuda_source
    if "relu_ge" in activations:
        assert ">= 0.0f" in bundle.cuda_source


@pytest.mark.gpu
@pytest.mark.skipif(
    not _has_real_cuda_gpu(),
    reason="requires nvcc and an allocated CUDA GPU (run via Slurm srun)",
)
@pytest.mark.parametrize(
    "activations",
    [
        ("tanh", "tanh", "tanh"),
        ("sigmoid", "sigmoid"),
        ("relu", "relu", "relu"),
        ("relu_ge", "relu_ge"),
        ("tanh", "relu", "silu"),
    ],
)
@pytest.mark.parametrize("n_eval", [64, 2048])
def test_fus008_generalized_mlp_activations_gpu_parity(
    activations: tuple[str, ...],
    n_eval: int,
    tmp_path: Path,
) -> None:
    """Verify real-GPU numerical parity (forward + backward) for generalized FUS008 activations."""
    prog, weights, dyn_axes = _build_mlp_fwd_bwd_program(
        activations, n_rows=16, d_in=32, hidden=64
    )
    exe = compile_and_load(
        prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=("N",),
        weight_feeds=weights,
        cache_dir=str(tmp_path),
    )
    try:
        assert exe.manifest["fused_fp32_mlp"] is True
        rng = np.random.default_rng(123)
        x_eval = rng.normal(size=(n_eval, 32)).astype(np.float32)
        got = exe.run({"x": x_eval})

        # Reference execution via pure NumPy forward + exact analytic backward.
        hs = [x_eval]
        zs = []
        for l_idx, act in enumerate(activations):
            z = hs[-1] @ weights[f"w{l_idx}"] + weights[f"b{l_idx}"]
            zs.append(z)
            if act == "silu":
                s = 1.0 / (1.0 + np.exp(-z))
                y = z * s
            elif act == "tanh":
                y = np.tanh(z)
            elif act == "sigmoid":
                y = 1.0 / (1.0 + np.exp(-z))
            elif act == "relu":
                y = np.where(z > 0.0, z, 0.0).astype(np.float32)
            elif act == "relu_ge":
                y = np.where(z >= 0.0, z, 0.0).astype(np.float32)
            else:
                raise AssertionError(act)
            if l_idx > 0:
                y = y + hs[-1]
            hs.append(y.astype(np.float32))

        ref_e_atom = hs[-1] @ weights["w_out"] + weights["b_out"]
        ref_e_tot = np.sum(ref_e_atom, dtype=np.float32)

        dh = np.broadcast_to(weights["w_out"], (n_eval, 64)).astype(np.float32)
        for l_idx in range(len(activations) - 1, -1, -1):
            z = zs[l_idx]
            act = activations[l_idx]
            if act == "silu":
                s = 1.0 / (1.0 + np.exp(-z))
                da = s * (1.0 + z * (1.0 - s))
            elif act == "tanh":
                t = np.tanh(z)
                da = 1.0 - t * t
            elif act == "sigmoid":
                s = 1.0 / (1.0 + np.exp(-z))
                da = s * (1.0 - s)
            elif act == "relu":
                da = (z > 0.0).astype(np.float32)
            elif act == "relu_ge":
                da = (z >= 0.0).astype(np.float32)
            else:
                raise AssertionError(act)
            dz = (dh * da).astype(np.float32)
            dx_prev = (dz @ weights[f"w{l_idx}"].T).astype(np.float32)
            if l_idx > 0:
                dh = dx_prev + dh
            else:
                ref_dx = dx_prev

        np.testing.assert_allclose(got["e_atom"], ref_e_atom, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(got["e_tot"], ref_e_tot, rtol=2e-4, atol=2e-3)
        np.testing.assert_allclose(got["dx"], ref_dx, rtol=1e-4, atol=1e-4)
    finally:
        exe.close()


def test_rules_scope_classification_metadata() -> None:
    """Confirm RuleScope metadata is exposed in public API and all active rules are general."""
    assert "RuleScope" in rules.__all__
    domain = {r.code for r in rules.list_rules(scope="domain-pattern")}
    general = {r.code for r in rules.list_rules(scope="general")}
    assert domain == set()
    assert "FUS005" in general
    assert rules.get_rule("FUS006") is rules.get_rule("FUS005")
    assert rules.get_rule("FUS007") is rules.get_rule("FUS005")
    assert "FUS008" in general
    assert "ALG009" in general and "ALG010" in general
    assert "AFF004" in general and "AFF006" in general
    assert domain.isdisjoint(general)


def test_smart_default_alg010_and_mem004_with_opt_out(tmp_path: Path) -> None:
    """Verify ALG010 and MEM004 smart defaults, companion weight preservation, and opt-outs."""
    from generative_compiler.common.cuda_target import cuda_target_info
    from generative_compiler.tensor.cuda_plan import (
        BASELINE_SCHEDULE,
        DEFAULT_DYNAMIC_SCHEDULE,
        TensorSchedule,
        plan_cuda,
    )
    from generative_compiler.tensor.cuda_workspace_budget import (
        DEFAULT_DYNAMIC_SCHEDULE as BUDGET_DEFAULT_SCHEDULE,
    )
    from generative_compiler.tensor.dynamic_compile import (
        DEFAULT_DYNAMIC_SCHEDULE as DYNAMIC_DEFAULT_SCHEDULE,
    )
    from generative_compiler.tensor.export import (
        CompanionProgram,
        DynamicProgram,
        export_program,
    )

    assert DEFAULT_DYNAMIC_SCHEDULE is DYNAMIC_DEFAULT_SCHEDULE
    assert DEFAULT_DYNAMIC_SCHEDULE is BUDGET_DEFAULT_SCHEDULE
    assert DEFAULT_DYNAMIC_SCHEDULE.inplace_donation is True
    assert BASELINE_SCHEDULE.inplace_donation is False
    assert rules.get_rule("ALG010").default_policy == "backend-default"
    assert rules.get_rule("MEM004").default_policy == "backend-default"
    assert rules.get_rule("FUS003").default_policy == "opt-in"

    # MEM004: DEFAULT_DYNAMIC_SCHEDULE donates an expired elementwise buffer in place.
    n_sp = IndexSpace("n", "batch", 16)
    d_sp = IndexSpace("d", "matrix", 8)
    i = Index("i", n_sp)
    j = Index("j", d_sp)
    j2 = Index("j2", d_sp)
    x = input_tensor("x", TensorSpec((i, j), dtype="float32", role="input"))
    w = input_tensor("w", TensorSpec((j, j2), dtype="float32", role="input"))
    h = einsum("ij,jk->ik", x, w)
    # Two materialized elementwise steps (with fuse=False) verify that in-place
    # donation reuses the expired buffer and shrinks peak arena_bytes.
    t1 = add(h, h, coefficients=(1, 1))
    t2 = add(t1, t1, coefficients=(2, 1))
    mem_prog = Program({"y": t2})
    plan_donated = plan_cuda(
        mem_prog,
        cuda_target_info("sm_80"),
        schedule=TensorSchedule(
            views=True, fuse=False, direct_gemm=True, inplace_donation=True
        ),
    )
    plan_no_donate = plan_cuda(
        mem_prog,
        cuda_target_info("sm_80"),
        schedule=TensorSchedule(
            views=True, fuse=False, direct_gemm=True, inplace_donation=False
        ),
    )
    assert any(step.donated_from is not None for step in plan_donated.steps)
    assert plan_donated.arena_bytes < plan_no_donate.arena_bytes
    plan_default = plan_cuda(
        mem_prog, cuda_target_info("sm_80"), schedule=DEFAULT_DYNAMIC_SCHEDULE
    )
    assert plan_default.schedule.inplace_donation is True

    # ALG010: compile_dynamic_program and export_program automatically fold pure
    # static weight subgraphs while respecting fold_static_weights=False and
    # companion-shared weights.
    k = Index("k", IndexSpace("k", "matrix", 5))
    w_raw = input_tensor("w_raw", TensorSpec((j, k), dtype="float32", role="input"))
    w_proj = input_tensor("w_proj", TensorSpec((k, j2), dtype="float32", role="input"))
    w_eff = einsum("jk,kl->jl", w_raw, w_proj)
    y_dyn = einsum("ij,jl->il", x, w_eff)
    prog = Program({"y": y_dyn})
    rng = np.random.default_rng(13)
    wr_val = rng.normal(size=(8, 5)).astype(np.float32)
    wp_val = rng.normal(size=(5, 8)).astype(np.float32)
    weights = {"w_raw": wr_val, "w_proj": wp_val}
    dyn_axes = {"x": {0: "N"}}

    bundle_auto = compile_dynamic_program(
        prog,
        backend="cpu",
        dynamic_axes=dyn_axes,
        symbol_order=("N",),
        weight_feeds=weights,
    )
    auto_weight_names = {
        entry["name"] for entry in bundle_auto.manifest["weights_bin"]["weights"]
    }
    assert "w_raw" not in auto_weight_names and "w_proj" not in auto_weight_names
    assert any(name.startswith("w_folded_") for name in auto_weight_names)

    bundle_optout = compile_dynamic_program(
        prog,
        backend="cpu",
        dynamic_axes=dyn_axes,
        symbol_order=("N",),
        weight_feeds=weights,
        fold_static_weights=False,
    )
    optout_weight_names = {
        entry["name"] for entry in bundle_optout.manifest["weights_bin"]["weights"]
    }
    assert {"w_raw", "w_proj"} <= optout_weight_names

    # export_program folds by default...
    art_folded = export_program(
        DynamicProgram(
            prog, dynamic_axes=dyn_axes, symbol_order=("N",), weight_feeds=weights
        ),
        tmp_path / "exp_folded",
        target="cpu",
        emit_only=True,
    )
    folded_entries = {
        entry["name"] for entry in art_folded.manifest["weights_bin"]["weights"]
    }
    assert "w_raw" not in folded_entries and "w_proj" not in folded_entries

    # ...and preserves weights referenced by a companion sharing weights.bin.
    comp_prog = Program({"c": einsum("ij,jk->ik", x, w_raw)})
    art_comp = export_program(
        DynamicProgram(
            prog, dynamic_axes=dyn_axes, symbol_order=("N",), weight_feeds=weights
        ),
        tmp_path / "exp_comp",
        target="cpu",
        emit_only=True,
        companions={
            "aux": CompanionProgram(
                DynamicProgram(
                    comp_prog,
                    dynamic_axes=dyn_axes,
                    symbol_order=("N",),
                    weight_feeds={"w_raw": wr_val},
                ),
                prefix="aux_",
            )
        },
    )
    comp_entries = {
        entry["name"] for entry in art_comp.manifest["weights_bin"]["weights"]
    }
    assert "w_raw" in comp_entries


def test_mem004_inplace_donation_isolates_macro_tile_phases() -> None:
    """MEM004 keeps intra-phase donation intact while blocking cross-phase dynamic aliasing."""
    from generative_compiler.common.cuda_target import cuda_target_info
    from generative_compiler.tensor.cuda_plan import TensorSchedule, plan_cuda
    from generative_compiler.tensor.ir import (
        runtime_indexed_scatter_add,
        runtime_indexed_select,
    )

    n_sp = IndexSpace("n", "batch", 8)
    e_sp = IndexSpace("e", "batch", 24)
    c_sp = IndexSpace("c", "matrix", 16)
    e_in = input_tensor(
        "e_in",
        TensorSpec((Index("e", e_sp), Index("c", c_sp)), dtype="float32", role="input"),
    )
    dst_idx = input_tensor(
        "dst_idx", TensorSpec((Index("e", e_sp),), dtype="int64", role="input")
    )
    src_idx = input_tensor(
        "src_idx", TensorSpec((Index("e", e_sp),), dtype="int64", role="input")
    )

    # Phase 0 (hop 0): two consecutive elementwise edge ops (intra-phase donation OK).
    p0_a = add(e_in, e_in, coefficients=(2, 1))
    p0_b = add(p0_a, p0_a, coefficients=(3, 1))
    # Cross-hop barrier: scatter onto N via dst_idx, then gather via src_idx (hop 1!).
    n_state = runtime_indexed_scatter_add(
        p0_b,
        ((0, dst_idx),),
        (Index("n", n_sp), Index("c", c_sp)),
    )
    p1_g = runtime_indexed_select(n_state, ((0, src_idx),), Index("e", e_sp))
    # Phase 1 (hop 1): consumes p0_b as its last use across the hop boundary!
    # Cross-phase donation of p0_b into p1_out MUST be blocked.
    p1_out = add(p1_g, p0_b, coefficients=(1, 1))
    prog = Program({"y": p1_out})

    dyn_axes = {
        "e_in": {0: "E"},
        "dst_idx": {0: "E"},
        "src_idx": {0: "E"},
    }
    sym_order = ("N", "E")
    idx_targets = {"dst_idx": "N", "src_idx": "N"}
    remat_spec = (dyn_axes, sym_order, idx_targets, "fp32", True)

    plan_iso = plan_cuda(
        prog,
        cuda_target_info("sm_120"),
        schedule=TensorSchedule(
            views=True, fuse=False, direct_gemm=True, inplace_donation=True
        ),
        dynamic_remat_spec=remat_spec,
    )
    step_by_node = {st.node: idx for idx, st in enumerate(plan_iso.steps)}
    idx_p0_a = step_by_node[p0_a]
    idx_p0_b = step_by_node[p0_b]
    idx_p1_out = step_by_node[p1_out]
    # Intra-phase donation within hop 0 remains active.
    assert plan_iso.steps[idx_p0_b].donated_from == idx_p0_a
    # Cross-phase donation from hop 0 (p0_b) into hop 1 (p1_out) is blocked.
    assert plan_iso.steps[idx_p1_out].donated_from != idx_p0_b


def test_dynamic_cuda_fusion_is_symbol_name_agnostic() -> None:
    """FUS004, FUS005, and FUS008 trigger on arbitrary dynamic symbol names (not only N/E)."""
    from generative_compiler.common.cuda_target import cuda_target_info
    from generative_compiler.tensor.cuda_plan import (
        DEFAULT_DYNAMIC_SCHEDULE,
        plan_cuda,
    )
    from generative_compiler.tensor.cuda_resident_dynamic_plan import (
        infer_dynamic_symbol_roles,
    )
    from generative_compiler.tensor.dynamic_symbolic import propagate_symbolic_shapes

    # 1. Residual MLP fwd+bwd with batch symbol "B" (no "N") must still match FUS008.
    prog_mlp, weights_mlp, _dyn_n = _build_mlp_fwd_bwd_program(
        ("silu", "silu"), n_rows=16, d_in=32, hidden=64, residual=True
    )
    bundle_b = compile_dynamic_program(
        prog_mlp,
        backend="cuda",
        dynamic_axes={"x": {0: "B"}},
        symbol_order=("B",),
        weight_feeds=weights_mlp,
        target="sm_80",
    )
    assert "fused_mlp" in bundle_b.cuda_source.lower()

    # 2. Bilinear-spline scatter graph using ("V", "K") and "target_idx" (no "N"/"E"/"dst_idx")
    #    must infer DynamicSymbolRoles(primary_row_sym="V", scatter_src_sym="K") and match FUS005 BSS!
    rng = np.random.default_rng(77)
    tr = ArrayApiTracer(weight_min_elements=1)
    x_k = tr.register_input("x_k", (6,), dtype="float32", differentiable=True)
    b_km = tr.register_input("b_km", (6, 4), dtype="float32", differentiable=True)
    tgt_idx = tr.register_input("target_idx", (6,), dtype="int64")
    with tr.activate():
        coeffs = tr.asarray(
            rng.normal(size=(8, 4 * 8, 4)).astype(np.float32), dtype="float32"
        )
        r_spl = tr.cubic_spline_1d(x_k, coeffs, lower=0, inv_step=1, deriv=0)
        r_3d = tr.reshape(r_spl, (6, 4, 8))
        b_3d = tr.reshape(b_km, (6, 4, 1))
        msg = r_3d * b_3d
        acc = tr.scatter_add(tr.zeros((4, 4, 8), dtype="float32"), tgt_idx, msg, axis=0)
        loss = tr.sum(acc * acc)

    fwd_prog = Program({"loss": loss.node, "acc": acc.node})
    vjp = transpose_program(
        fwd_prog,
        ("loss",),
        inputs=("x_k", "b_km"),
        allow_comparison_where=True,
    )
    full_prog = optimize(
        Program(
            {
                "loss": loss.node,
                "dx": vjp.program.outputs["bar_x_k"],
                "db": vjp.program.outputs["bar_b_km"],
            }
        )
    )
    dyn_vk = {
        "x_k": {0: "K"},
        "b_km": {0: "K"},
        "target_idx": {0: "K"},
    }
    idx_vk = {"target_idx": "V"}
    plan_vk = plan_cuda(
        full_prog, cuda_target_info("sm_80"), schedule=DEFAULT_DYNAMIC_SCHEDULE
    )
    shapes_vk, _ = propagate_symbolic_shapes(
        plan_vk, dyn_vk, ("V", "K"), index_target_symbols=idx_vk
    )
    roles = infer_dynamic_symbol_roles(plan_vk, shapes_vk, ("V", "K"))
    assert roles.primary_row_sym == "V"
    assert roles.scatter_src_sym == "K"
    assert roles.canonical_dst_idx_step is not None
    assert (
        plan_vk.steps[roles.canonical_dst_idx_step].node.attrs["name"] == "target_idx"
    )

    bundle_vk = compile_dynamic_program(
        full_prog,
        backend="cuda",
        dynamic_axes=dyn_vk,
        symbol_order=("V", "K"),
        index_target_symbols=idx_vk,
        weight_feeds=tr.weights,
        target="sm_80",
    )
    assert "bss_0_fwd" in bundle_vk.cuda_source


def _build_pure_forward_mlp_program(
    layer_widths: tuple[int, ...],
    activations: tuple[str, ...],
    *,
    d_in: int = 24,
    d_out: int | None = 16,
    scalar_row_dot: bool = False,
    with_bias: bool = True,
    residual: bool = False,
    cast_f64: bool = False,
    row_sym: str = "B",
    n_rows: int = 16,
    seed: int = 123,
) -> tuple[Program, dict[str, np.ndarray], dict[str, dict[int, str]]]:
    """Build a pure-forward (inference-only) dynamic-row MLP TensorIR program."""
    assert len(layer_widths) == len(activations)
    rng = np.random.default_rng(seed)
    tr = ArrayApiTracer()
    x_arr = tr.register_input("x", (n_rows, d_in), dtype="float32")
    weights: dict[str, np.ndarray] = {}

    def _apply_act(z_arr: SymbolicArray, kind: str) -> SymbolicArray:
        if kind == "silu":
            return z_arr * (1.0 / (1.0 + xp.exp(-z_arr)))
        if kind == "tanh":
            return xp.tanh(z_arr)
        if kind == "sigmoid":
            return 1.0 / (1.0 + xp.exp(-z_arr))
        if kind == "relu":
            zero = xp.zeros_like(z_arr)
            return xp.where(z_arr > zero, z_arr, zero)
        if kind == "relu_ge":
            return xp.maximum(z_arr, 0.0)
        if kind == "softplus":
            return xp.where(z_arr > 20.0, z_arr, xp.log(1.0 + xp.exp(z_arr)))
        if kind == "softplus_unclamped":
            return xp.log(1.0 + xp.exp(z_arr))
        raise ValueError(kind)

    with tr.activate():
        cur = x_arr
        prev_w = d_in
        for l_idx, (out_w, act_kind) in enumerate(
            zip(layer_widths, activations, strict=True)
        ):
            w_val = rng.normal(
                scale=1.0 / np.sqrt(prev_w), size=(prev_w, out_w)
            ).astype(np.float32)
            w_arr = tr.register_input(f"w{l_idx}", w_val.shape, dtype="float32")
            weights[f"w{l_idx}"] = w_val
            z = cur @ w_arr
            if with_bias:
                b_val = rng.normal(scale=0.1, size=(out_w,)).astype(np.float32)
                b_arr = tr.register_input(f"b{l_idx}", b_val.shape, dtype="float32")
                weights[f"b{l_idx}"] = b_val
                z = z + b_arr
            y = _apply_act(z, act_kind)
            if residual and l_idx > 0 and prev_w == out_w:
                y = cur + y
            cur = y
            prev_w = out_w

        if scalar_row_dot:
            w_out_val = rng.normal(scale=0.25, size=(prev_w,)).astype(np.float32)
            w_out_arr = tr.register_input("w_out", w_out_val.shape, dtype="float32")
            weights["w_out"] = w_out_val
            out = cur @ w_out_arr
            if with_bias:
                b_out_val = np.array(0.125, dtype=np.float32)
                b_out_arr = tr.register_input("b_out", (), dtype="float32")
                weights["b_out"] = b_out_val
                out = out + b_out_arr
        elif d_out is not None:
            w_out_val = rng.normal(
                scale=1.0 / np.sqrt(prev_w), size=(prev_w, d_out)
            ).astype(np.float32)
            w_out_arr = tr.register_input("w_out", w_out_val.shape, dtype="float32")
            weights["w_out"] = w_out_val
            out = cur @ w_out_arr
            if with_bias:
                b_out_val = rng.normal(scale=0.1, size=(d_out,)).astype(np.float32)
                b_out_arr = tr.register_input("b_out", b_out_val.shape, dtype="float32")
                weights["b_out"] = b_out_val
                out = out + b_out_arr
        else:
            out = cur

        if cast_f64:
            out = xp.astype(out, "float64")

    prog = optimize(Program({"out": out.node}))
    return prog, weights, {"x": {0: row_sym}}


@pytest.mark.parametrize(
    "case_name,layer_widths,activations,d_in,d_out,scalar_row_dot,with_bias,residual,cast_f64",
    [
        (
            "multi_output_residual_mixed_softplus",
            (64, 64, 64),
            ("silu", "relu", "softplus"),
            32,
            16,
            False,
            True,
            True,
            False,
        ),
        (
            "pyramid_biasfree_tanh_softplus",
            (64, 32),
            ("tanh", "softplus_unclamped"),
            24,
            10,
            False,
            False,
            False,
            False,
        ),
        (
            "scalar_row_dot_head_f64",
            (48, 48),
            ("silu", "sigmoid"),
            20,
            None,
            True,
            True,
            True,
            True,
        ),
        (
            "activated_tail_no_head",
            (32, 32),
            ("relu_ge", "tanh"),
            16,
            None,
            False,
            True,
            True,
            False,
        ),
    ],
)
def test_fus008_pure_forward_multi_output_mlp_codegen_and_nvcc(
    tmp_path: Path,
    case_name: str,
    layer_widths: tuple[int, ...],
    activations: tuple[str, ...],
    d_in: int,
    d_out: int | None,
    scalar_row_dot: bool,
    with_bias: bool,
    residual: bool,
    cast_f64: bool,
) -> None:
    """Verify FUS008 fuses pure-forward MLPs with arbitrary d_out >= 1 on arbitrary row_sym."""
    prog, weights, dyn_axes = _build_pure_forward_mlp_program(
        layer_widths,
        activations,
        d_in=d_in,
        d_out=d_out,
        scalar_row_dot=scalar_row_dot,
        with_bias=with_bias,
        residual=residual,
        cast_f64=cast_f64,
        row_sym="B",
    )
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=("B",),
        weight_feeds=weights,
        target="sm_80",
        gemm_precision="fp32",
        prefix=f"fwd_{case_name}_",
    )
    assert bundle.manifest["fused_fp32_mlp"] is True
    assert bundle.manifest["fused_mlp_implementation"] == "fp32_forward_smem"
    assert bundle.manifest["workspace_layout"]["persistent"]["mlp_wt_bytes"] == 0
    assert f"fwd_{case_name}_fused_fwd_mlp_fp32" in bundle.cuda_source
    assert "cublasGemmEx(" not in bundle.cuda_source

    nvcc = _find_nvcc()
    if nvcc is not None:
        import subprocess

        # Verify the generated pure-forward fused CUDA kernel compiles cleanly under nvcc.
        cu_path = tmp_path / f"{case_name}.cu"
        obj_path = tmp_path / f"{case_name}.o"
        cu_path.write_text(bundle.cuda_source, encoding="utf-8")
        proc = subprocess.run(
            [
                nvcc,
                "-O3",
                "-std=c++17",
                "-arch=sm_80",
                "-c",
                str(cu_path),
                "-o",
                str(obj_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"nvcc failed:\n{proc.stderr}"
        assert obj_path.exists()

    if _has_real_cuda_gpu():
        exe = compile_and_load(
            prog,
            backend="cuda",
            dynamic_axes=dyn_axes,
            symbol_order=("B",),
            weight_feeds=weights,
            gemm_precision="fp32",
            cache_dir=str(tmp_path),
        )
        try:
            assert exe.manifest["fused_fp32_mlp"] is True
            assert exe.manifest["fused_mlp_implementation"] == "fp32_forward_smem"
            rng = np.random.default_rng(999)
            for n_rows in (1, 13, 32, 75, 256):
                x_in = rng.normal(size=(n_rows, d_in)).astype(np.float32)
                cur_ref = x_in
                for l_idx, act_kind in enumerate(activations):
                    z_ref = cur_ref @ weights[f"w{l_idx}"]
                    if with_bias:
                        z_ref = z_ref + weights[f"b{l_idx}"]
                    if act_kind == "silu":
                        y_ref = z_ref / (1.0 + np.exp(-z_ref))
                    elif act_kind == "tanh":
                        y_ref = np.tanh(z_ref)
                    elif act_kind == "sigmoid":
                        y_ref = 1.0 / (1.0 + np.exp(-z_ref))
                    elif act_kind == "relu":
                        y_ref = np.where(z_ref > 0.0, z_ref, 0.0)
                    elif act_kind == "relu_ge":
                        y_ref = np.where(z_ref >= 0.0, z_ref, 0.0)
                    elif act_kind in ("softplus", "softplus_unclamped"):
                        y_ref = np.where(
                            z_ref > 20.0,
                            z_ref,
                            np.log1p(np.exp(np.minimum(z_ref, 20.0))),
                        )
                    else:
                        raise AssertionError(act_kind)
                    if residual and l_idx > 0 and cur_ref.shape == y_ref.shape:
                        y_ref = cur_ref + y_ref
                    cur_ref = y_ref.astype(np.float32)
                if scalar_row_dot or d_out is not None:
                    ref = cur_ref @ weights["w_out"]
                    if with_bias:
                        ref = ref + weights["b_out"]
                else:
                    ref = cur_ref
                ref = ref.astype(np.float64 if cast_f64 else np.float32)
                got = exe.run({"x": x_in})["out"]
                np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)
        finally:
            exe.close()


def test_fus008_pure_forward_mlp_respects_mutable_weights() -> None:
    """Verify mutable weights are never absorbed into immutable pure-forward fused MLP."""
    prog, weights, dyn_axes = _build_pure_forward_mlp_program(
        (32, 32),
        ("silu", "tanh"),
        d_in=16,
        d_out=8,
        row_sym="B",
    )
    # Omit w0 from weight_feeds so it remains a mutable runtime static input.
    partial_weights = {k: v for k, v in weights.items() if k != "w0"}
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=("B",),
        weight_feeds=partial_weights,
        target="sm_80",
        gemm_precision="fp32",
    )
    assert bundle.manifest["fused_fp32_mlp"] is False
    assert "fused_fwd_mlp_fp32" not in bundle.cuda_source


def test_domain_agnostic_aliases_env_vars_and_array_api_tracer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify domain-agnostic ArrayApiTracer export, panel_tile_* fields, and GC/GENERATIVE_COMPILER env vars."""
    from generative_compiler.array_api import ArrayApiTracer as CanonicalTracer
    from generative_compiler.common.env import env_flag_enabled, env_get
    from generative_compiler.tensor.cuda_dynamic_mlp_fusion import (
        FusedFp32MlpMatch,
        FusedMlpLayer,
    )
    from generative_compiler.tensor.dynamic_remat import _is_fused_einsum_remat_enabled
    from generative_compiler.tensor.graph_macro_tile import is_macro_tile_enabled

    # 1. Canonical ArrayApiTracer is exported directly from generative_compiler.array_api.
    assert CanonicalTracer is ArrayApiTracer

    # 2. Primary panel_tile_* and tiled_panel_adjoints work alongside legacy ao_tile_* aliases.
    cfg_new = AffineTargetConfig(
        panel_tile_rows=16, panel_tile_inner=8, panel_tile_points=4, panel_tile_lanes=4
    )
    cfg_old = AffineTargetConfig(
        ao_tile_rows=16, ao_tile_inner=8, ao_tile_points=4, ao_tile_rights=4
    )
    assert cfg_new == cfg_old
    assert cfg_new.panel_tile_rows == cfg_new.ao_tile_rows == 16
    assert cfg_new.panel_tile_lanes == cfg_new.ao_tile_rights == 4
    with pytest.raises(ValueError, match="conflicting"):
        AffineTargetConfig(panel_tile_rows=16, ao_tile_rows=32)

    pol_new = AffineSchedulePolicy(tiled_panel_adjoints=True)
    pol_old = AffineSchedulePolicy(tiled_ao_adjoints=True)
    assert pol_new == pol_old
    assert pol_new.tiled_panel_adjoints is True
    assert pol_new.tiled_ao_adjoints is True
    with pytest.raises(ValueError, match="conflicting"):
        AffineSchedulePolicy(tiled_panel_adjoints=True, tiled_ao_adjoints=False)

    # 3. Canonical GC_* / GENERATIVE_COMPILER_* env vars take precedence over legacy fallbacks.
    monkeypatch.setenv("GQC_MACRO_TILE", "0")
    monkeypatch.delenv("GC_MACRO_TILE", raising=False)
    assert is_macro_tile_enabled() is False
    monkeypatch.setenv("GC_MACRO_TILE", "1")
    assert is_macro_tile_enabled() is True

    monkeypatch.setenv("GQC_FUSED_EINSUM_REMAT", "0")
    monkeypatch.delenv("GC_FUSED_EINSUM_REMAT", raising=False)
    assert _is_fused_einsum_remat_enabled() is False
    monkeypatch.setenv("GC_FUSED_EINSUM_REMAT", "1")
    assert _is_fused_einsum_remat_enabled() is True

    monkeypatch.setenv("LEGACY_TEST_VAR", "old")
    monkeypatch.setenv("CANONICAL_TEST_VAR", "new")
    assert env_get("CANONICAL_TEST_VAR", "LEGACY_TEST_VAR") == "new"
    assert env_flag_enabled("UNSET_CANONICAL", "UNSET_LEGACY", default=False) is False

    # 4. Domain-neutral property aliases on FusedFp32MlpMatch.
    m = FusedFp32MlpMatch(
        x_step=0,
        dx_step=1,
        d_in=16,
        hidden_width=64,
        layers=(
            FusedMlpLayer(
                fwd_gemm_step=2,
                bwd_gemm_step=3,
                weight_step=4,
                bias_step=5,
                in_width=16,
                out_width=64,
                has_residual=False,
            ),
        ),
        w_out_step=6,
        w_out_bwd_step=7,
        w_out_alpha=1.0,
        b_out_step=None,
        e_bias_step=8,
        atom_energy_step=9,
        atom_energy_dtype="float64",
        total_energy_step=10,
        first_step=2,
        anchor_step=10,
        absorbed_steps=frozenset(),
        hbm_keep_steps=frozenset(),
    )
    assert m.row_bias_step == 8
    assert m.row_scalar_step == 9
    assert m.row_scalar_dtype == "float64"
    assert m.total_scalar_step == 10


def test_edge_gemm_csr_and_hessian_block_granularity_symbol_agnostic() -> None:
    """Verify edge_gemm_csr fires on non-N/E symbols and hessian_coloring supports block granularity."""
    from generative_compiler.tensor.hessian_coloring import (
        plan_hessian_coloring,
        validate_explicit_hessian_support,
    )

    # 1. Fused edge-GEMM + CSR scatter on arbitrary dynamic symbols ("V", "K") + "target_idx".
    rng = np.random.default_rng(77)
    tr = ArrayApiTracer()
    feat_k = tr.register_input("feat_k", (24, 4), dtype="float32")
    tgt_idx = tr.register_input("target_idx", (24,), dtype="int64")
    w1_val = rng.normal(scale=0.3, size=(4, 16)).astype(np.float32)
    b1_val = rng.normal(scale=0.1, size=(16,)).astype(np.float32)
    w2_val = rng.normal(scale=0.3, size=(16, 8)).astype(np.float32)
    w1 = tr.register_input("w1", w1_val.shape, dtype="float32")
    b1 = tr.register_input("b1", b1_val.shape, dtype="float32")
    w2 = tr.register_input("w2", w2_val.shape, dtype="float32")
    with tr.activate():
        h = xp.tanh((feat_k @ w1) + b1)
        msg = xp.tanh(h @ w2)
        agg = tr.scatter_add(tr.zeros((6, 8), dtype="float32"), tgt_idx, msg, axis=0)
    prog = optimize(Program({"agg": agg.node}))
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={"feat_k": {0: "K"}, "target_idx": {0: "K"}},
        symbol_order=("V", "K"),
        index_target_symbols={"target_idx": "V"},
        weight_feeds={"w1": w1_val, "b1": b1_val, "w2": w2_val},
        target="sm_80",
        gemm_precision="fp32",
    )
    assert bundle.manifest["edge_gemm_csr_fused"] is True
    assert bundle.manifest["edge_gemm_csr_rejection_reason"] is None

    # 2. Domain-neutral granularity="block" on arbitrary trailing block_size=4 (coord_shape=(8, 4)).
    adj = np.eye(8, dtype=bool)
    for i in range(7):
        adj[i, i + 1] = adj[i + 1, i] = True
    sup_block = validate_explicit_hessian_support(adj, (8, 4), granularity="block")
    sup_atom = validate_explicit_hessian_support(adj, (8, 4), granularity="atom")
    assert sup_block.granularity == "block"
    assert sup_block.n_blocks == sup_block.n_atoms == 8
    assert sup_block.block_size == sup_block.coord_axis_size == 4
    assert np.array_equal(sup_block.to_coord_mask(), sup_atom.to_coord_mask())

    plan_block = plan_hessian_coloring(
        explicit_support=adj, coord_shape=(8, 4), granularity="block", use_cache=False
    )
    plan_atom = plan_hessian_coloring(
        explicit_support=adj, coord_shape=(8, 4), granularity="atom", use_cache=False
    )
    assert plan_block.granularity == "block"
    assert plan_block.used_coloring is True
    assert plan_block.num_block_colors == plan_atom.num_atom_colors == 3
    assert plan_block.num_colors == 12
    assert plan_block.full_directions == 32
    assert np.array_equal(plan_block.build_directions(), plan_atom.build_directions())


def test_fus008_pure_forward_fp64_multi_output_mlp(tmp_path: Path) -> None:
    """Verify FUS008 pure-forward SMEM fusion also supports uniform float64 MLPs."""
    rng = np.random.default_rng(2027)
    tr = ArrayApiTracer()
    x_arr = tr.register_input("x", (16, 20), dtype="float64")
    weights: dict[str, np.ndarray] = {}
    with tr.activate():
        w0 = rng.normal(scale=0.25, size=(20, 32)).astype(np.float64)
        b0 = rng.normal(scale=0.1, size=(32,)).astype(np.float64)
        w1 = rng.normal(scale=0.25, size=(32, 32)).astype(np.float64)
        b1 = rng.normal(scale=0.1, size=(32,)).astype(np.float64)
        wo = rng.normal(scale=0.25, size=(32, 6)).astype(np.float64)
        bo = rng.normal(scale=0.1, size=(6,)).astype(np.float64)
        weights.update({"w0": w0, "b0": b0, "w1": w1, "b1": b1, "wo": wo, "bo": bo})
        w0_a = tr.register_input("w0", w0.shape, dtype="float64")
        b0_a = tr.register_input("b0", b0.shape, dtype="float64")
        w1_a = tr.register_input("w1", w1.shape, dtype="float64")
        b1_a = tr.register_input("b1", b1.shape, dtype="float64")
        wo_a = tr.register_input("wo", wo.shape, dtype="float64")
        bo_a = tr.register_input("bo", bo.shape, dtype="float64")
        h0 = xp.tanh((x_arr @ w0_a) + b0_a)
        z1 = (h0 @ w1_a) + b1_a
        h1 = h0 + xp.log(1.0 + xp.exp(z1))
        out = (h1 @ wo_a) + bo_a

    prog = optimize(Program({"out": out.node}))
    bundle = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={"x": {0: "B"}},
        symbol_order=("B",),
        weight_feeds=weights,
        target="sm_80",
        prefix="fwd64_",
    )
    assert bundle.manifest["fused_fp32_mlp"] is True
    assert bundle.manifest["fused_mlp_implementation"] == "fp64_forward_smem"
    assert bundle.manifest["fused_mlp_operand_precision"] == "fp64"
    assert "fwd64_fused_fwd_mlp_fp64" in bundle.cuda_source
    assert "cublasGemmEx(" not in bundle.cuda_source

    nvcc = _find_nvcc()
    if nvcc is not None:
        import subprocess

        cu_path = tmp_path / "fwd64.cu"
        obj_path = tmp_path / "fwd64.o"
        cu_path.write_text(bundle.cuda_source, encoding="utf-8")
        proc = subprocess.run(
            [
                nvcc,
                "-O3",
                "-std=c++17",
                "-arch=sm_80",
                "-c",
                str(cu_path),
                "-o",
                str(obj_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"nvcc failed:\n{proc.stderr}"

    if _has_real_cuda_gpu():
        exe = compile_and_load(
            prog,
            backend="cuda",
            dynamic_axes={"x": {0: "B"}},
            symbol_order=("B",),
            weight_feeds=weights,
            cache_dir=str(tmp_path),
        )
        try:
            assert exe.manifest["fused_mlp_implementation"] == "fp64_forward_smem"
            for n_rows in (1, 17, 64):
                x_in = rng.normal(size=(n_rows, 20)).astype(np.float64)
                h0_r = np.tanh(x_in @ w0 + b0)
                z1_r = h0_r @ w1 + b1
                h1_r = h0_r + np.log1p(np.exp(z1_r))
                ref = h1_r @ wo + bo
                got = exe.run({"x": x_in})["out"]
                np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)
        finally:
            exe.close()
