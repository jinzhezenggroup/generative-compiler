"""Regression tests for GitHub issue #79: never statically fold or freeze trainable MLIP parameters."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from generative_compiler.mlip import (
    ArrayApiTracer,
    TracedMlipProgram,
    build_edge_training_program,
    fold_static_weight_subgraphs,
)
from generative_compiler.mlip._graph_builders import auto_tabulate_1d_radial_subgraphs
from generative_compiler.tensor import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    execute,
)
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    CudaResidentDynamicBundle,
)
from generative_compiler.tensor.dynamic_compile import compile_dynamic_program
from generative_compiler.tensor.ir import (
    einsum,
    exp,
    input_tensor,
    multiply,
    reduce_sum,
    runtime_indexed_select,
    sqrt,
)
from generative_compiler.tensor.native_jit import compile_and_load

if TYPE_CHECKING:
    from pathlib import Path

    from generative_compiler.array_api.array import SymbolicArray


def _make_training_tracer(
    n_atoms: int = 2,
    n_edges: int = 1,
    *,
    dtype: str = "float32",
) -> tuple[
    ArrayApiTracer,
    SymbolicArray,
    SymbolicArray,
    SymbolicArray,
    SymbolicArray,
    SymbolicArray,
    SymbolicArray,
    SymbolicArray,
    SymbolicArray,
]:
    """Create a fresh tracer and standard edge-training symbolic inputs."""
    tr = ArrayApiTracer()
    ev = tr.register_input("edge_vec", (n_edges, 3), dtype=dtype, differentiable=True)
    dst_idx = tr.register_input("dst_idx", (n_edges,), dtype="int64")
    src_idx = tr.register_input("src_idx", (n_edges,), dtype="int64")
    e_ref = tr.register_input("e_ref", (), dtype=dtype)
    f_ref = tr.register_input("f_ref", (n_atoms, 3), dtype=dtype)
    inv_n = tr.register_input("inv_n", (), dtype=dtype)
    w_e = tr.register_input("w_e", (), dtype=dtype)
    w_f = tr.register_input("w_f", (), dtype=dtype)
    return tr, ev, dst_idx, src_idx, e_ref, f_ref, inv_n, w_e, w_f


def _build_issue_79_mixed_program(
    *,
    fold_static_weights: bool,
    w_differentiable: bool = False,
) -> tuple[TracedMlipProgram, dict[str, str]]:
    """Build the exact issue #79 reproducer E = w * sum(v) + (w * w) * sum(v * v)."""
    tr, ev, dst_idx, src_idx, e_ref, f_ref, inv_n, w_e, w_f = _make_training_tracer(
        n_atoms=2, n_edges=1
    )
    w = tr.register_input("w", (), dtype="float32", differentiable=w_differentiable)
    with tr.activate():
        sum_v = tr.sum(ev)
        sum_v2 = tr.sum(ev * ev)
        energy = w * sum_v + (w * w) * sum_v2

    return build_edge_training_program(
        energy,
        trainable_param_names=("w",),
        dst_idx_node=dst_idx,
        src_idx_node=src_idx,
        e_ref_node=e_ref,
        f_ref_node=f_ref,
        inv_n_node=inv_n,
        w_e_node=w_e,
        w_f_node=w_f,
        weight_feeds={"w": np.array(2.0, dtype=np.float32)},
        dynamic_axes={
            "edge_vec": {0: "E"},
            "dst_idx": {0: "E"},
            "src_idx": {0: "E"},
            "f_ref": {0: "N"},
        },
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N", "src_idx": "N"},
        fold_static_weights=fold_static_weights,
    )


@pytest.mark.parametrize("w_differentiable", [False, True])
def test_issue_79_mixed_direct_and_derived_reproducer(
    w_differentiable: bool,
) -> None:
    """E = w*sum(v) + (w*w)*sum(v*v) must not fold w*w when w is trainable and in weight_feeds."""
    traced_folded, grad_folded = _build_issue_79_mixed_program(
        fold_static_weights=True, w_differentiable=w_differentiable
    )
    traced_unfolded, grad_unfolded = _build_issue_79_mixed_program(
        fold_static_weights=False, w_differentiable=w_differentiable
    )

    assert grad_folded == {"w": "g_w"}
    assert grad_unfolded == {"w": "g_w"}
    # Trainable parameter w must never leak into static weight_feeds or w_folded_*.
    assert "w" not in traced_folded.weight_feeds
    assert "w" not in traced_unfolded.weight_feeds
    assert not any(k.startswith("w_folded_") for k in traced_folded.weight_feeds)

    base_feeds = {
        "edge_vec": np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        "dst_idx": np.array([0], dtype=np.int64),
        "src_idx": np.array([1], dtype=np.int64),
        "e_ref": np.array(0.0, dtype=np.float32),
        "f_ref": np.zeros((2, 3), dtype=np.float32),
        "inv_n": np.array(0.5, dtype=np.float32),
        "w_e": np.array(1.0, dtype=np.float32),
        "w_f": np.array(0.0, dtype=np.float32),
    }

    # Exact closed-form checks: E(w) = w + w^2, L(w) = (0.5*E)^2, dL/dw = 0.5*E*(1 + 2*w).
    for w_val, exp_e, exp_l, exp_g in [
        (2.0, 6.0, 9.0, 15.0),
        (3.0, 12.0, 36.0, 42.0),
    ]:
        w_arr = np.array(w_val, dtype=np.float32)
        out_f = execute(
            traced_folded.program,
            {**traced_folded.weight_feeds, **base_feeds, "w": w_arr},
        ).outputs
        out_u = execute(
            traced_unfolded.program,
            {**traced_unfolded.weight_feeds, **base_feeds, "w": w_arr},
        ).outputs

        np.testing.assert_allclose(out_f["energy"], exp_e, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(out_f["loss"], exp_l, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(out_f["g_w"], exp_g, rtol=1e-6, atol=1e-6)
        for key in ("energy", "forces", "loss", "g_w"):
            np.testing.assert_allclose(out_f[key], out_u[key], rtol=1e-6, atol=1e-6)


def test_issue_79_entirely_derived_trainable_not_dropped() -> None:
    """E = (w*w)*sum(v*v) with w in both trainable_param_names and weight_feeds keeps w live."""
    tr, ev, dst_idx, src_idx, e_ref, f_ref, inv_n, w_e, w_f = _make_training_tracer(
        n_atoms=2, n_edges=1
    )
    w = tr.register_input("w", (), dtype="float32", differentiable=False)
    with tr.activate():
        energy = (w * w) * tr.sum(ev * ev)

    traced_folded, grad_folded = build_edge_training_program(
        energy,
        trainable_param_names=("w",),
        dst_idx_node=dst_idx,
        src_idx_node=src_idx,
        e_ref_node=e_ref,
        f_ref_node=f_ref,
        inv_n_node=inv_n,
        w_e_node=w_e,
        w_f_node=w_f,
        weight_feeds={"w": np.array(2.0, dtype=np.float32)},
        dynamic_axes={
            "edge_vec": {0: "E"},
            "dst_idx": {0: "E"},
            "src_idx": {0: "E"},
            "f_ref": {0: "N"},
        },
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N", "src_idx": "N"},
        fold_static_weights=True,
    )
    traced_unfolded, grad_unfolded = build_edge_training_program(
        energy,
        trainable_param_names=("w",),
        dst_idx_node=dst_idx,
        src_idx_node=src_idx,
        e_ref_node=e_ref,
        f_ref_node=f_ref,
        inv_n_node=inv_n,
        w_e_node=w_e,
        w_f_node=w_f,
        weight_feeds={"w": np.array(2.0, dtype=np.float32)},
        dynamic_axes={
            "edge_vec": {0: "E"},
            "dst_idx": {0: "E"},
            "src_idx": {0: "E"},
            "f_ref": {0: "N"},
        },
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N", "src_idx": "N"},
        fold_static_weights=False,
    )

    assert grad_folded == {"w": "g_w"}
    assert grad_unfolded == {"w": "g_w"}
    assert "w" not in traced_folded.weight_feeds
    assert not any(k.startswith("w_folded_") for k in traced_folded.weight_feeds)

    base_feeds = {
        "edge_vec": np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        "dst_idx": np.array([0], dtype=np.int64),
        "src_idx": np.array([1], dtype=np.int64),
        "e_ref": np.array(0.0, dtype=np.float32),
        "f_ref": np.zeros((2, 3), dtype=np.float32),
        "inv_n": np.array(0.5, dtype=np.float32),
        "w_e": np.array(1.0, dtype=np.float32),
        "w_f": np.array(0.0, dtype=np.float32),
    }

    # E(w) = w^2, L(w) = (0.5 * w^2)^2 = 0.25 * w^4, dL/dw = w^3.
    for w_val in (2.0, 3.0):
        w_arr = np.array(w_val, dtype=np.float32)
        out_f = execute(
            traced_folded.program,
            {**traced_folded.weight_feeds, **base_feeds, "w": w_arr},
        ).outputs
        out_u = execute(
            traced_unfolded.program,
            {**traced_unfolded.weight_feeds, **base_feeds, "w": w_arr},
        ).outputs

        np.testing.assert_allclose(out_f["energy"], w_val**2, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(
            out_f["loss"], 0.25 * (w_val**4), rtol=1e-6, atol=1e-6
        )
        np.testing.assert_allclose(out_f["g_w"], w_val**3, rtol=1e-6, atol=1e-6)
        for key in ("energy", "forces", "loss", "g_w"):
            np.testing.assert_allclose(out_f[key], out_u[key], rtol=1e-6, atol=1e-6)


def test_issue_79_frozen_only_folds_while_trainable_and_mixed_stay_dynamic() -> None:
    """Frozen-only expressions still fold while w and w * frozen_u remain dynamic & differentiable."""
    tr, ev, dst_idx, src_idx, e_ref, f_ref, inv_n, w_e, w_f = _make_training_tracer(
        n_atoms=2, n_edges=2
    )
    w = tr.register_input("w", (), dtype="float32", differentiable=False)
    frozen_u = tr.register_input("frozen_u", (), dtype="float32", differentiable=False)
    frozen_only = tr.register_input(
        "frozen_only", (), dtype="float32", differentiable=False
    )

    with tr.activate():
        sum_v = tr.sum(ev)
        sum_v2 = tr.sum(ev * ev)
        # frozen_only * frozen_only depends purely on non-trainable weight_feeds -> MUST fold.
        # w, w * w, and w * frozen_u depend on trainable w -> MUST NOT fold.
        energy = (w + w * frozen_u) * sum_v + (
            w * w + frozen_only * frozen_only
        ) * sum_v2

    weight_feeds = {
        "w": np.array(2.0, dtype=np.float32),
        "frozen_u": np.array(5.0, dtype=np.float32),
        "frozen_only": np.array(7.0, dtype=np.float32),
    }

    traced_folded, grad_folded = build_edge_training_program(
        energy,
        trainable_param_names=("w",),
        dst_idx_node=dst_idx,
        src_idx_node=src_idx,
        e_ref_node=e_ref,
        f_ref_node=f_ref,
        inv_n_node=inv_n,
        w_e_node=w_e,
        w_f_node=w_f,
        weight_feeds=weight_feeds,
        dynamic_axes={
            "edge_vec": {0: "E"},
            "dst_idx": {0: "E"},
            "src_idx": {0: "E"},
            "f_ref": {0: "N"},
        },
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N", "src_idx": "N"},
        fold_static_weights=True,
    )
    traced_unfolded, grad_unfolded = build_edge_training_program(
        energy,
        trainable_param_names=("w",),
        dst_idx_node=dst_idx,
        src_idx_node=src_idx,
        e_ref_node=e_ref,
        f_ref_node=f_ref,
        inv_n_node=inv_n,
        w_e_node=w_e,
        w_f_node=w_f,
        weight_feeds=weight_feeds,
        dynamic_axes={
            "edge_vec": {0: "E"},
            "dst_idx": {0: "E"},
            "src_idx": {0: "E"},
            "f_ref": {0: "N"},
        },
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N", "src_idx": "N"},
        fold_static_weights=False,
    )

    assert grad_folded == {"w": "g_w"}
    assert grad_unfolded == {"w": "g_w"}
    assert "w" not in traced_folded.weight_feeds
    assert "w" not in traced_unfolded.weight_feeds
    # frozen_only * frozen_only = 49.0 MUST have folded into w_folded_0, eliminating frozen_only.
    folded_keys = [k for k in traced_folded.weight_feeds if k.startswith("w_folded_")]
    assert len(folded_keys) == 1
    np.testing.assert_allclose(
        traced_folded.weight_feeds[folded_keys[0]], 49.0, rtol=1e-6, atol=1e-6
    )
    assert "frozen_only" not in traced_folded.weight_feeds
    # frozen_u is still live because w * frozen_u was NOT folded.
    assert "frozen_u" in traced_folded.weight_feeds

    base_feeds = {
        "edge_vec": np.array([[1.5, -0.5, 0.25], [-0.25, 0.75, 1.0]], dtype=np.float32),
        "dst_idx": np.array([0, 1], dtype=np.int64),
        "src_idx": np.array([1, 0], dtype=np.int64),
        "e_ref": np.array(10.0, dtype=np.float32),
        "f_ref": np.array([[0.5, -1.0, 0.25], [-0.5, 1.0, -0.25]], dtype=np.float32),
        "inv_n": np.array(0.5, dtype=np.float32),
        "w_e": np.array(1.0, dtype=np.float32),
        "w_f": np.array(0.5, dtype=np.float32),
    }

    for w_val in (2.0, -1.25, 3.5):
        w_arr = np.array(w_val, dtype=np.float32)
        out_f = execute(
            traced_folded.program,
            {**traced_folded.weight_feeds, **base_feeds, "w": w_arr},
        ).outputs
        out_u = execute(
            traced_unfolded.program,
            {**traced_unfolded.weight_feeds, **base_feeds, "w": w_arr},
        ).outputs
        for key in ("energy", "forces", "loss", "g_w"):
            np.testing.assert_allclose(out_f[key], out_u[key], rtol=1e-5, atol=1e-5)


def test_issue_79_nonzero_force_loss_interpreter_and_native_cpu_jit(
    tmp_path: Path,
) -> None:
    """Nonzero force loss matches unfused reference across param updates in interpreter & CPU JIT."""
    n_t, e_t = 3, 4
    tr, ev, dst_idx, src_idx, e_ref, f_ref, inv_n, w_e, w_f = _make_training_tracer(
        n_atoms=n_t, n_edges=e_t
    )
    # Include both a scalar trainable parameter (with direct + derived + mixed uses)
    # and a matrix trainable parameter (with derived quadratic weight transform), plus
    # a frozen-only weight whose square folds into weights.bin.
    w = tr.register_input("w", (), dtype="float32", differentiable=False)
    p_mat = tr.register_input("p_mat", (3, 4), dtype="float32", differentiable=False)
    frozen_u = tr.register_input("frozen_u", (), dtype="float32", differentiable=False)
    frozen_bias = tr.register_input(
        "frozen_bias", (4,), dtype="float32", differentiable=False
    )

    with tr.activate():
        # Derived trainable parameter expressions: w * w, w * frozen_u, p_mat * p_mat
        proj = tr.matmul(ev, p_mat + p_mat * p_mat) + frozen_bias * frozen_bias
        h = tr.tanh(proj)
        energy = (
            tr.sum(h * h) + w * tr.sum(ev) + (w * w + w * frozen_u) * tr.sum(ev * ev)
        )

    rng = np.random.default_rng(79)
    init_w = np.array(2.0, dtype=np.float32)
    init_p = rng.normal(scale=0.3, size=(3, 4)).astype(np.float32)
    frozen_u_arr = np.array(1.75, dtype=np.float32)
    frozen_bias_arr = np.array([0.2, -0.3, 0.4, -0.1], dtype=np.float32)

    weight_feeds = {
        "w": init_w,
        "p_mat": init_p,
        "frozen_u": frozen_u_arr,
        "frozen_bias": frozen_bias_arr,
    }

    common_kwargs: dict[str, Any] = {
        "trainable_param_names": ("w", "p_mat"),
        "dst_idx_node": dst_idx,
        "src_idx_node": src_idx,
        "e_ref_node": e_ref,
        "f_ref_node": f_ref,
        "inv_n_node": inv_n,
        "w_e_node": w_e,
        "w_f_node": w_f,
        "weight_feeds": weight_feeds,
        "dynamic_axes": {
            "edge_vec": {0: "E"},
            "dst_idx": {0: "E"},
            "src_idx": {0: "E"},
            "f_ref": {0: "N"},
        },
        "symbol_order": ("N", "E"),
        "index_target_symbols": {"dst_idx": "N", "src_idx": "N"},
    }

    traced_folded, grad_folded = build_edge_training_program(
        energy, fold_static_weights=True, **common_kwargs
    )
    traced_unfolded, grad_unfolded = build_edge_training_program(
        energy, fold_static_weights=False, **common_kwargs
    )

    assert grad_folded == {"w": "g_w", "p_mat": "g_p_mat"}
    assert grad_unfolded == {"w": "g_w", "p_mat": "g_p_mat"}
    assert "w" not in traced_folded.weight_feeds
    assert "p_mat" not in traced_folded.weight_feeds
    # frozen_bias * frozen_bias folds into a folded static weight.
    assert any(k.startswith("w_folded_") for k in traced_folded.weight_feeds)
    assert "frozen_bias" not in traced_folded.weight_feeds

    # Compile folded training program with native CPU JIT once, then evaluate at two
    # distinct parameter sets to confirm no stale packed/cached weights survive updates.
    compiled_cpu = compile_and_load(
        traced_folded.program,
        backend="cpu",
        dynamic_axes=traced_folded.dynamic_axes,
        symbol_order=traced_folded.symbol_order,
        weight_feeds=traced_folded.weight_feeds,
        index_target_symbols=traced_folded.index_target_symbols,
        cache_dir=tmp_path,
    )
    try:
        dyn_inputs = compiled_cpu.manifest["dynamic_inputs"]
        packed_weights = {
            e["name"] for e in compiled_cpu.manifest["weights_bin"]["weights"]
        }
        assert "w" in dyn_inputs and "w" not in packed_weights
        assert "p_mat" in dyn_inputs and "p_mat" not in packed_weights
        assert any(name.startswith("w_folded_") for name in packed_weights)

        batch = {
            "edge_vec": rng.normal(scale=0.6, size=(e_t, 3)).astype(np.float32),
            "dst_idx": np.array([0, 1, 2, 0], dtype=np.int64),
            "src_idx": np.array([1, 2, 0, 2], dtype=np.int64),
            "e_ref": np.array(1.25, dtype=np.float32),
            "f_ref": rng.normal(scale=0.5, size=(n_t, 3)).astype(np.float32),
            "inv_n": np.array(1.0 / n_t, dtype=np.float32),
            "w_e": np.array(1.5, dtype=np.float32),
            "w_f": np.array(2.25, dtype=np.float32),
        }

        param_sets = [
            (init_w, init_p),
            (
                np.array(3.25, dtype=np.float32),
                (init_p * 1.4 - 0.15).astype(np.float32),
            ),
        ]
        prev_loss: float | None = None
        for w_val, p_val in param_sets:
            runtime_feeds = {**batch, "w": w_val, "p_mat": p_val}
            ref_out = execute(
                traced_unfolded.program,
                {**traced_unfolded.weight_feeds, **runtime_feeds},
            ).outputs
            interp_out = execute(
                traced_folded.program,
                {**traced_folded.weight_feeds, **runtime_feeds},
            ).outputs
            jit_out = compiled_cpu.run(runtime_feeds)

            for key in ("energy", "forces", "loss", "g_w", "g_p_mat"):
                np.testing.assert_allclose(
                    interp_out[key], ref_out[key], rtol=1e-5, atol=1e-5
                )
                np.testing.assert_allclose(
                    jit_out[key], ref_out[key], rtol=1e-5, atol=1e-5
                )

            # Confirm finite-difference directional derivative matches AD gradients.
            eps = 1e-3
            loss_plus = float(
                compiled_cpu.run({**runtime_feeds, "w": np.float32(w_val + eps)})[
                    "loss"
                ]
            )
            loss_minus = float(
                compiled_cpu.run({**runtime_feeds, "w": np.float32(w_val - eps)})[
                    "loss"
                ]
            )
            fd_gw = (loss_plus - loss_minus) / (2.0 * eps)
            np.testing.assert_allclose(jit_out["g_w"], fd_gw, rtol=1e-2, atol=1e-2)

            cur_loss = float(jit_out["loss"])
            if prev_loss is not None:
                assert not np.isclose(cur_loss, prev_loss)
            prev_loss = cur_loss

        # Verify dynamic-size execution (larger N, E than trace) also uses updated w/p_mat.
        n_big, e_big = 5, 6
        big_batch = {
            "edge_vec": rng.normal(scale=0.5, size=(e_big, 3)).astype(np.float32),
            "dst_idx": np.array([0, 1, 2, 3, 4, 0], dtype=np.int64),
            "src_idx": np.array([1, 2, 3, 4, 0, 2], dtype=np.int64),
            "e_ref": np.array(0.75, dtype=np.float32),
            "f_ref": rng.normal(scale=0.4, size=(n_big, 3)).astype(np.float32),
            "inv_n": np.array(1.0 / n_big, dtype=np.float32),
            "w_e": np.array(1.0, dtype=np.float32),
            "w_f": np.array(2.0, dtype=np.float32),
        }
        w_big, p_big = param_sets[1]
        big_out = compiled_cpu.run({**big_batch, "w": w_big, "p_mat": p_big})
        assert big_out["forces"].shape == (n_big, 3)
        assert big_out["g_p_mat"].shape == (3, 4)
        eps = 1e-3
        big_plus = float(
            compiled_cpu.run(
                {**big_batch, "w": np.float32(w_big + eps), "p_mat": p_big}
            )["loss"]
        )
        big_minus = float(
            compiled_cpu.run(
                {**big_batch, "w": np.float32(w_big - eps), "p_mat": p_big}
            )["loss"]
        )
        np.testing.assert_allclose(
            big_out["g_w"], (big_plus - big_minus) / (2.0 * eps), rtol=1e-2, atol=1e-2
        )
    finally:
        compiled_cpu.close()

    # Also verify CUDA BF16 dynamic emission keeps trainable params out of weights.bin
    # (so they are never baked into static load-time FP16/BF16 weight caches).
    cuda_bundle = compile_dynamic_program(
        traced_folded.program,
        backend="cuda",
        dynamic_axes=traced_folded.dynamic_axes,
        symbol_order=traced_folded.symbol_order,
        weight_feeds=traced_folded.weight_feeds,
        index_target_symbols=traced_folded.index_target_symbols,
        gemm_precision="bf16",
        target="sm_120",
    )
    assert isinstance(cuda_bundle, CudaResidentDynamicBundle)
    cuda_packed = {e["name"] for e in cuda_bundle.manifest["weights_bin"]["weights"]}
    assert "w" in cuda_bundle.manifest["dynamic_inputs"] and "w" not in cuda_packed
    assert (
        "p_mat" in cuda_bundle.manifest["dynamic_inputs"] and "p_mat" not in cuda_packed
    )
    # Inspect generated CUDA source to verify no load-time or topo-eval hoisting/caching
    # runs on trainable parameters (load_weights and topo_eval must launch zero kernels).
    load_fn = cuda_bundle.cuda_source.split("static int gqc_cuda_load_weights(", 1)[
        1
    ].split("ctx->weights_loaded = true;", 1)[0]
    assert "<<<" not in load_fn
    assert "cast_f32_to_bf16_vec" not in load_fn
    topo_fn = cuda_bundle.cuda_source.split("static int gqc_cuda_topo_eval(", 1)[
        1
    ].split("return 0;", 1)[0]
    assert "<<<" not in topo_fn


def test_issue_79_array_api_tracer_externalized_trainable_weight() -> None:
    """Weights externalized into tracer.weights stay differentiable when named in trainable_param_names."""
    tr, ev, dst_idx, src_idx, e_ref, f_ref, inv_n, w_e, w_f = _make_training_tracer(
        n_atoms=2, n_edges=1
    )
    w_init = np.array([2.0, -1.5, 0.5], dtype=np.float32)
    frozen_init = np.array([3.0, 4.0, 0.0], dtype=np.float32)
    with tr.activate():
        w_sym = tr.asarray(w_init, dtype="float32")
        frozen_sym = tr.asarray(frozen_init, dtype="float32")
        w_name = w_sym.node.attrs["name"]
        frozen_name = frozen_sym.node.attrs["name"]
        energy = tr.sum(ev * w_sym) + tr.sum(
            (ev * ev) * (w_sym * w_sym + frozen_sym * frozen_sym)
        )

    assert w_name in tr.weights
    assert frozen_name in tr.weights

    traced, grad_map = build_edge_training_program(
        energy,
        trainable_param_names=(w_name,),
        dst_idx_node=dst_idx,
        src_idx_node=src_idx,
        e_ref_node=e_ref,
        f_ref_node=f_ref,
        inv_n_node=inv_n,
        w_e_node=w_e,
        w_f_node=w_f,
        weight_feeds=tr.weights,
        dynamic_axes={
            "edge_vec": {0: "E"},
            "dst_idx": {0: "E"},
            "src_idx": {0: "E"},
            "f_ref": {0: "N"},
        },
        symbol_order=("N", "E"),
        index_target_symbols={"dst_idx": "N", "src_idx": "N"},
        fold_static_weights=True,
    )

    assert grad_map == {w_name: f"g_{w_name}"}
    assert w_name not in traced.weight_feeds
    assert frozen_name not in traced.weight_feeds
    folded_keys = [k for k in traced.weight_feeds if k.startswith("w_folded_")]
    assert len(folded_keys) == 1
    np.testing.assert_allclose(
        traced.weight_feeds[folded_keys[0]],
        frozen_init * frozen_init,
        rtol=1e-6,
        atol=1e-6,
    )

    ev_val = np.array([[1.0, 2.0, -0.5]], dtype=np.float32)
    base_feeds = {
        "edge_vec": ev_val,
        "dst_idx": np.array([0], dtype=np.int64),
        "src_idx": np.array([1], dtype=np.int64),
        "e_ref": np.array(0.0, dtype=np.float32),
        "f_ref": np.zeros((2, 3), dtype=np.float32),
        "inv_n": np.array(0.5, dtype=np.float32),
        "w_e": np.array(1.0, dtype=np.float32),
        "w_f": np.array(0.0, dtype=np.float32),
    }
    v0 = ev_val[0]
    for w_vec in (
        w_init,
        np.array([3.0, 0.25, -2.0], dtype=np.float32),
    ):
        exp_e = float(np.sum(v0 * w_vec + (v0**2) * (w_vec**2 + frozen_init**2)))
        exp_l = (0.5 * exp_e) ** 2
        exp_g = 0.5 * exp_e * (v0 + 2.0 * (v0**2) * w_vec)
        out = execute(
            traced.program,
            {**traced.weight_feeds, **base_feeds, w_name: w_vec},
        ).outputs
        np.testing.assert_allclose(out["energy"], exp_e, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(out["loss"], exp_l, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(out[f"g_{w_name}"], exp_g, rtol=1e-5, atol=1e-5)


def test_fold_static_weight_subgraphs_respects_exclude_names_and_differentiable() -> (
    None
):
    """Direct fold_static_weight_subgraphs excludes both exclude_names and differentiable inputs."""
    w_excl = input_tensor("w_excl", TensorSpec((), dtype="float32", role="input"))
    w_diff = input_tensor(
        "w_diff", TensorSpec((), dtype="float32", role="parameter", differentiable=True)
    )
    w_frozen = input_tensor("w_frozen", TensorSpec((), dtype="float32", role="input"))
    x = input_tensor("x", TensorSpec((), dtype="float32", role="input"))

    y = multiply(
        x,
        multiply(
            multiply(w_excl, w_excl),
            multiply(multiply(w_diff, w_diff), multiply(w_frozen, w_frozen)),
        ),
    )
    prog = Program({"y": y})
    feeds = {
        "w_excl": np.array(2.0, dtype=np.float32),
        "w_diff": np.array(3.0, dtype=np.float32),
        "w_frozen": np.array(5.0, dtype=np.float32),
    }

    folded, folded_feeds = fold_static_weight_subgraphs(
        prog, feeds, exclude_names=("w_excl",)
    )
    live_in = {nd.attrs["name"] for nd in folded.nodes if nd.op == "input"}
    assert "w_excl" in live_in
    assert "w_diff" in live_in
    assert "w_frozen" not in live_in
    folded_keys = [k for k in folded_feeds if k.startswith("w_folded_")]
    assert len(folded_keys) == 1
    np.testing.assert_allclose(folded_feeds[folded_keys[0]], 25.0, rtol=1e-6, atol=1e-6)

    # Updating w_excl and w_diff at runtime updates both squared factors.
    out = execute(
        folded,
        {
            **folded_feeds,
            "x": np.array(1.0, dtype=np.float32),
            "w_excl": np.array(4.0, dtype=np.float32),
            "w_diff": np.array(6.0, dtype=np.float32),
        },
    ).outputs["y"]
    np.testing.assert_allclose(out, (4.0**2) * (6.0**2) * 25.0, rtol=1e-5, atol=1e-5)


def test_auto_tabulate_1d_skips_differentiable_and_excluded_weights() -> None:
    """auto_tabulate_1d_radial_subgraphs never bakes differentiable or excluded weights into splines."""
    e_i = Index("e", IndexSpace("_array_extent_8", "matrix", 8))
    v3_i = Index("v3", IndexSpace("_array_extent_3", "matrix", 3))
    c4_i = Index("c4", IndexSpace("_array_extent_4", "matrix", 4))

    ev = input_tensor(
        "edge_vec", TensorSpec((e_i, v3_i), dtype="float32", role="input")
    )
    r = sqrt(reduce_sum(multiply(ev, ev), (1,)))
    w_diff = input_tensor(
        "w_diff",
        TensorSpec((c4_i,), dtype="float32", role="parameter", differentiable=True),
    )
    w_excl = input_tensor(
        "w_excl",
        TensorSpec((c4_i,), dtype="float32", role="input", differentiable=False),
    )

    out_diff = exp(einsum("e,c->ec", r, w_diff))
    out_excl = exp(einsum("e,c->ec", r, w_excl))
    w_arr = np.array([0.2, 0.4, 0.6, 0.8], dtype=np.float32)

    tab_d, _ = auto_tabulate_1d_radial_subgraphs(
        Program({"out": out_diff}), {"w_diff": w_arr}, rcut=5.0
    )
    assert not any(nd.op == "cubic_spline_1d" for nd in tab_d.live_nodes)

    tab_e, _ = auto_tabulate_1d_radial_subgraphs(
        Program({"out": out_excl}),
        {"w_excl": w_arr},
        rcut=5.0,
        exclude_names=("w_excl",),
    )
    assert not any(nd.op == "cubic_spline_1d" for nd in tab_e.live_nodes)


def test_exclude_names_avoids_synthesized_weight_name_collisions() -> None:
    """Synthesized w_folded_* and w_auto_rad_spline* names never collide with exclude_names."""
    u = input_tensor("u", TensorSpec((), dtype="float32", role="input"))
    x = input_tensor("x", TensorSpec((), dtype="float32", role="input"))
    folded, folded_feeds = fold_static_weight_subgraphs(
        Program({"y": multiply(x, multiply(u, u))}),
        {"u": np.array(3.0, dtype=np.float32)},
        exclude_names=("w_folded_0",),
    )
    assert "w_folded_0" not in folded_feeds
    assert "w_folded_1" in folded_feeds
    assert "w_folded_1" in {nd.attrs["name"] for nd in folded.nodes if nd.op == "input"}

    e_i = Index("e", IndexSpace("_array_extent_8", "matrix", 8))
    v3_i = Index("v3", IndexSpace("_array_extent_3", "matrix", 3))
    c4_i = Index("c4", IndexSpace("_array_extent_4", "matrix", 4))
    ev = input_tensor(
        "edge_vec", TensorSpec((e_i, v3_i), dtype="float32", role="input")
    )
    r = sqrt(reduce_sum(multiply(ev, ev), (1,)))
    w_rad = input_tensor("w_rad", TensorSpec((c4_i,), dtype="float32", role="input"))
    tab_prog, tab_feeds = auto_tabulate_1d_radial_subgraphs(
        Program({"out": exp(einsum("e,c->ec", r, w_rad))}),
        {"w_rad": np.array([0.2, 0.4, 0.6, 0.8], dtype=np.float32)},
        rcut=5.0,
        exclude_names=("w_auto_rad_spline",),
    )
    assert "w_auto_rad_spline" not in tab_feeds
    assert "w_auto_rad_spline_1" in tab_feeds
    assert "w_auto_rad_spline_1" in {
        nd.attrs["name"] for nd in tab_prog.nodes if nd.op == "input"
    }


def test_cuda_topo_eval_does_not_hoist_trainable_type_embedding() -> None:
    """dst_type lookup into trainable type_emb or (type_emb*type_emb) stays out of cuda_topo_eval."""
    n_i = Index("n", IndexSpace("_array_extent_64", "matrix", 64))
    t_i = Index("t", IndexSpace("_array_extent_4", "matrix", 4))
    d_i = Index("d", IndexSpace("_array_extent_64", "matrix", 64))
    k_i = Index("k", IndexSpace("_array_extent_64", "matrix", 64))

    dst_type = input_tensor("dst_type", TensorSpec((n_i,), dtype="int64", role="input"))
    w_proj = input_tensor(
        "w_proj", TensorSpec((d_i, k_i), dtype="float32", role="input")
    )
    type_emb = input_tensor(
        "type_emb",
        TensorSpec((t_i, d_i), dtype="float32", role="parameter", differentiable=True),
    )
    type_emb_sq = multiply(type_emb, type_emb)
    # Disable NodeLocalRegion fusion so the runtime_indexed_select steps are not absorbed
    # into a fused region and directly exercise topo_invariant_steps classification.
    direct_sel = runtime_indexed_select(type_emb, ((0, dst_type),), n_i)
    derived_sel = runtime_indexed_select(type_emb_sq, ((0, dst_type),), n_i)
    out_direct = einsum("nd,dk->nk", direct_sel, w_proj)
    out_derived = einsum("nd,dk->nk", derived_sel, w_proj)
    prog = Program({"out_direct": out_direct, "out_derived": out_derived})
    w_proj_arr = np.ones((64, 64), dtype=np.float32)

    # 1. Trainable (runtime-supplied) type_emb: omitted from weight_feeds -> MUST NOT hoist
    #    either type_emb[dst_type] or (type_emb * type_emb)[dst_type] into gqc_cuda_topo_eval!
    bundle_trainable = compile_dynamic_program(
        prog,
        backend="cuda",
        dynamic_axes={"dst_type": {0: "N"}},
        symbol_order=("N",),
        weight_feeds={"w_proj": w_proj_arr},
        target="sm_120",
        enable_node_local_fusion=False,
    )
    assert isinstance(bundle_trainable, CudaResidentDynamicBundle)
    assert "type_emb" in bundle_trainable.manifest["dynamic_inputs"]
    topo_trainable = bundle_trainable.cuda_source.split(
        "static int gqc_cuda_topo_eval(", 1
    )[1].split("return 0;", 1)[0]
    assert "<<<" not in topo_trainable
    load_trainable = bundle_trainable.cuda_source.split(
        "static int gqc_cuda_load_weights(", 1
    )[1].split("ctx->weights_loaded = true;", 1)[0]
    assert "<<<" not in load_trainable

    # 2. Frozen (inference) type_emb in weight_feeds: MUST still hoist into gqc_cuda_topo_eval
    #    so inference keeps zero performance regression.
    type_emb_frozen = input_tensor(
        "type_emb",
        TensorSpec((t_i, d_i), dtype="float32", role="input", differentiable=False),
    )
    sel_frozen = runtime_indexed_select(type_emb_frozen, ((0, dst_type),), n_i)
    out_frozen = einsum("nd,dk->nk", sel_frozen, w_proj)
    bundle_frozen = compile_dynamic_program(
        Program({"out": out_frozen}),
        backend="cuda",
        dynamic_axes={"dst_type": {0: "N"}},
        symbol_order=("N",),
        weight_feeds={
            "type_emb": np.ones((4, 64), dtype=np.float32),
            "w_proj": w_proj_arr,
        },
        target="sm_120",
        enable_node_local_fusion=False,
    )
    assert isinstance(bundle_frozen, CudaResidentDynamicBundle)
    topo_frozen = bundle_frozen.cuda_source.split("static int gqc_cuda_topo_eval(", 1)[
        1
    ].split("return 0;", 1)[0]
    assert "<<<" in topo_frozen
