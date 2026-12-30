"""Tests for bound-shape dynamic CUDA workspace estimation and budget-driven remat (#74)."""

from __future__ import annotations

import ctypes
import time

import numpy as np
import pytest
from generative_compiler.tensor import (
    BudgetedDynamicCudaBundle,
    DynamicCudaSlotLayout,
    DynamicCudaVariantSelector,
    DynamicCudaWorkspaceLayout,
    WorkspaceBudgetExceededError,
    compile_and_load,
    compile_dynamic_cuda_budgeted,
    compile_dynamic_program,
    estimate_dynamic_cuda_workspace,
    execute,
    select_dynamic_cuda_variant,
)
from generative_compiler.tensor.ad_program import transpose_program
from generative_compiler.tensor.cuda_resident_dynamic_emit import (
    CudaResidentDynamicBundle,
)
from generative_compiler.tensor.ir import (
    add,
    einsum,
    input_tensor,
    multiply,
    reduce_sum,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    tanh,
)
from generative_compiler.tensor.native_jit import _cuda_extern_c_shim, _find_nvcc
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec


def _sp(name: str, size: int) -> IndexSpace:
    return IndexSpace(name, "batch", size)


def _build_five_layer_mincut_fixture(
    *,
    n_trace: int = 5,
    e_trace: int = 13,
    c_dim: int = 64,
    w_dim: int = 16,
    extra_weight_dim: int = 0,
):
    """Build the 5-layer E->N->E min-cut AD fixture from test_dynamic_cuda_general_passes."""
    n_sp = _sp("n", n_trace)
    e_sp = _sp("e", e_trace)
    c_sp = _sp("c", c_dim)
    w_sp = _sp("w", w_dim)
    h0 = input_tensor(
        "h0",
        TensorSpec(
            (Index("n", n_sp), Index("c", c_sp)),
            dtype="float32",
            role="input",
            differentiable=True,
        ),
    )
    e_in = input_tensor(
        "e_in",
        TensorSpec(
            (Index("e", e_sp), Index("w", w_sp)),
            dtype="float32",
            role="input",
            differentiable=True,
        ),
    )
    w_up = input_tensor(
        "w_up",
        TensorSpec(
            (Index("w", w_sp), Index("c", c_sp)),
            dtype="float32",
            role="input",
            differentiable=True,
        ),
    )
    src = input_tensor(
        "src_idx", TensorSpec((Index("e", e_sp),), dtype="int64", role="input")
    )
    dst = input_tensor(
        "dst_idx", TensorSpec((Index("e", e_sp),), dtype="int64", role="input")
    )

    h = h0
    e_proj = einsum("ew,wc->ec", e_in, w_up)
    acc = None
    for _ in range(5):
        gi = runtime_indexed_select(h, ((0, dst),), Index("e", e_sp))
        gj = runtime_indexed_select(h, ((0, src),), Index("e", e_sp))
        e_wide = tanh(add(add(gi, gj), e_proj))
        e_gate = multiply(e_wide, add(gi, e_proj))
        h = add(
            h,
            runtime_indexed_scatter_add(
                e_gate, ((0, dst),), (Index("n", n_sp), Index("c", c_sp))
            ),
        )
        loss_l = reduce_sum(multiply(h, h), (0, 1))
        acc = loss_l if acc is None else add(acc, loss_l)
    assert acc is not None

    if extra_weight_dim > 0:
        big_sp = _sp("big", extra_weight_dim)
        w_big = input_tensor(
            "w_big",
            TensorSpec(
                (Index("c", c_sp), Index("big", big_sp)),
                dtype="float32",
                role="input",
                differentiable=False,
            ),
        )
        proj_big = einsum("nc,cb->nb", h, w_big)
        acc = add(acc, reduce_sum(multiply(proj_big, proj_big), (0, 1)))

    grad_prog = transpose_program(
        Program({"loss": acc}), ("loss",), inputs=("h0", "e_in", "w_up")
    ).program
    dyn_axes = {
        "h0": {0: "N"},
        "e_in": {0: "E"},
        "src_idx": {0: "E"},
        "dst_idx": {0: "E"},
    }
    sym_order = ("N", "E")
    idx_targets = {"src_idx": "N", "dst_idx": "N"}
    return grad_prog, dyn_axes, sym_order, idx_targets


def _cuda_gpu_available() -> bool:
    if _find_nvcc() is None:
        return False
    try:
        cudart = ctypes.CDLL("libcudart.so")
        cnt = ctypes.c_int(0)
        rc = cudart.cudaGetDeviceCount(ctypes.byref(cnt))
        return rc == 0 and cnt.value > 0
    except OSError:
        return False


def test_same_graph_two_extents_selects_baseline_then_min_cut() -> None:
    """Same compiled dual-variant graph selects baseline at small E and min_cut at large E."""
    grad_prog, dyn_axes, sym_order, idx_targets = _build_five_layer_mincut_fixture()
    budgeted = compile_dynamic_cuda_budgeted(
        grad_prog,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        target="sm_80",
        gemm_precision="bf16",
    )
    assert isinstance(budgeted, BudgetedDynamicCudaBundle)
    assert not budgeted.deduplicated
    assert budgeted.variants_available == ("baseline", "min_cut")

    small_ext = {"N": 50, "E": 500}
    large_ext = {"N": 500, "E": 50_000}

    base_small = budgeted.estimate(small_ext, variant="baseline")
    base_large = budgeted.estimate(large_ext, variant="baseline")
    mc_large = budgeted.estimate(large_ext, variant="min_cut")

    # Min-cut must materially reduce required workspace at large edge count.
    assert mc_large.required_workspace_bytes < base_large.required_workspace_bytes
    assert base_small.required_workspace_bytes < mc_large.required_workspace_bytes

    # Choose a fixed workspace budget that fits baseline@small and min_cut@large
    # but is smaller than baseline@large.
    budget = (mc_large.required_workspace_bytes + base_large.required_workspace_bytes) // 2
    assert base_small.required_workspace_bytes <= budget
    assert mc_large.required_workspace_bytes <= budget < base_large.required_workspace_bytes

    sel_small = budgeted.select(small_ext, workspace_budget_bytes=budget)
    assert sel_small.selected_variant == "baseline"
    assert sel_small.decision_reason == "both_fit_preserve_incumbent"
    assert sel_small.estimated_workspace_bytes == base_small.required_workspace_bytes
    assert sel_small.workspace_budget_bytes == budget
    assert sel_small.variants_available == ("baseline", "min_cut")
    assert not sel_small.deduplicated

    sel_large = budgeted.select(large_ext, workspace_budget_bytes=budget)
    assert sel_large.selected_variant == "min_cut"
    assert sel_large.decision_reason == "budget_requires_min_cut"
    assert sel_large.estimated_workspace_bytes == mc_large.required_workspace_bytes
    assert sel_large.graph_cache_key != sel_small.graph_cache_key


def test_exact_workspace_budget_boundaries_and_infeasible_error() -> None:
    """Exact byte-boundary selection and fail-closed WorkspaceBudgetExceededError."""
    grad_prog, dyn_axes, sym_order, idx_targets = _build_five_layer_mincut_fixture()
    budgeted = compile_dynamic_cuda_budgeted(
        grad_prog,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        target="sm_80",
        gemm_precision="bf16",
    )
    assert not budgeted.deduplicated

    ext = {"N": 200, "E": 20_000}
    base_bytes = budgeted.estimate(ext, variant="baseline").required_workspace_bytes
    mc_bytes = budgeted.estimate(ext, variant="min_cut").required_workspace_bytes
    assert mc_bytes < base_bytes

    # 1. budget == baseline_bytes -> baseline fits, preserve incumbent baseline.
    s_eq_base = budgeted.select(ext, workspace_budget_bytes=base_bytes)
    assert s_eq_base.selected_variant == "baseline"
    assert s_eq_base.decision_reason == "both_fit_preserve_incumbent"
    assert s_eq_base.estimates["baseline"].fits_budget is True
    assert s_eq_base.estimates["min_cut"].fits_budget is True

    # 2. budget == baseline_bytes - 1 -> baseline exceeds budget, switch to min_cut.
    s_below_base = budgeted.select(ext, workspace_budget_bytes=base_bytes - 1)
    assert s_below_base.selected_variant == "min_cut"
    assert s_below_base.decision_reason == "budget_requires_min_cut"
    assert s_below_base.estimates["baseline"].fits_budget is False
    assert s_below_base.estimates["min_cut"].fits_budget is True

    # 3. budget == min_cut_bytes -> min_cut fits exactly.
    s_eq_mc = budgeted.select(ext, workspace_budget_bytes=mc_bytes)
    assert s_eq_mc.selected_variant == "min_cut"
    assert s_eq_mc.decision_reason == "budget_requires_min_cut"
    assert s_eq_mc.estimated_workspace_bytes == mc_bytes

    # 4. budget == min_cut_bytes - 1 -> neither fits, raises before launch.
    with pytest.raises(WorkspaceBudgetExceededError) as exc_info:
        budgeted.select(ext, workspace_budget_bytes=mc_bytes - 1)
    err = exc_info.value
    assert isinstance(err, MemoryError)
    assert isinstance(err, ValueError)
    assert err.available_workspace_bytes == mc_bytes - 1
    assert err.required_by_variant == {"baseline": base_bytes, "min_cut": mc_bytes}
    assert err.min_required_workspace_bytes == mc_bytes
    assert str(mc_bytes - 1) in str(err)
    assert str(mc_bytes) in str(err)
    assert str(base_bytes) in str(err)


def test_deduplication_when_baseline_and_min_cut_coincide() -> None:
    """When baseline and min-cut coincide or save no memory, emit only one variant."""
    # Case 1: Simple single-phase dynamic elementwise graph (no cross-phase intermediates).
    n_sp = _sp("n", 8)
    c_sp = _sp("c", 16)
    x = input_tensor(
        "x", TensorSpec((Index("n", n_sp), Index("c", c_sp)), "float32", role="input")
    )
    y = tanh(add(multiply(x, x), x))
    simple_prog = Program({"y": y})

    simple_budgeted = compile_dynamic_cuda_budgeted(
        simple_prog,
        dynamic_axes={"x": {0: "N"}},
        symbol_order=("N",),
        target="sm_80",
    )
    assert simple_budgeted.deduplicated is True
    assert simple_budgeted.variants_available == ("baseline",)
    assert simple_budgeted.min_cut is None
    assert simple_budgeted.dedup_reason in ("identical_plan", "identical_cuda_source")

    # Case 2: Complex graph where baseline and min-cut thresholds are identical.
    grad_prog, dyn_axes, sym_order, idx_targets = _build_five_layer_mincut_fixture()
    same_thresh = compile_dynamic_cuda_budgeted(
        grad_prog,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        target="sm_80",
        baseline_tier1_bpu=81920,
        baseline_tier2_bpu=163840,
        min_cut_tier1_bpu=81920,
        min_cut_tier2_bpu=163840,
    )
    assert same_thresh.deduplicated is True
    assert same_thresh.variants_available == ("baseline",)
    assert same_thresh.dedup_reason == "identical_plan"


def test_dynamic_shape_changes_incumbent_preservation_and_graph_cache_keys() -> None:
    """Dynamic shape updates reuse compatible bindings and keep variant graph keys distinct."""
    grad_prog, dyn_axes, sym_order, idx_targets = _build_five_layer_mincut_fixture()
    budgeted = compile_dynamic_cuda_budgeted(
        grad_prog,
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        target="sm_80",
        gemm_precision="bf16",
    )
    selector = DynamicCudaVariantSelector(budgeted)

    small_ext = {"N": 50, "E": 500}
    med_ext = {"N": 100, "E": 1_000}
    large_ext = {"N": 500, "E": 50_000}
    huge_ext = {"N": 2_000, "E": 500_000}

    base_large = budgeted.estimate(large_ext, variant="baseline").required_workspace_bytes
    mc_large = budgeted.estimate(large_ext, variant="min_cut").required_workspace_bytes
    budget = (base_large + mc_large) // 2

    # 1. Initial small extent -> selects baseline.
    st1, need1 = selector.prepare(small_ext, workspace_budget_bytes=budget)
    assert need1 is True
    assert st1.selected_variant == "baseline"
    assert st1.decision_reason == "both_fit_preserve_incumbent"
    assert st1.shape_bucket == (("N", 50), ("E", 500))
    assert selector.prepare_calls == 1
    assert selector.cache_hits == 0

    # 2. Replay identical shape & compatible budget -> cache hit (no re-prepare!).
    st2, need2 = selector.prepare(small_ext, workspace_budget_bytes=budget)
    assert need2 is False
    assert st2.selected_variant == "baseline"
    assert st2.graph_cache_key == st1.graph_cache_key
    assert selector.prepare_calls == 1
    assert selector.cache_hits == 1

    # 3. Medium extent where both fit -> preserves baseline, new shape bucket & graph key.
    st3, need3 = selector.prepare(med_ext, workspace_budget_bytes=budget)
    assert need3 is True
    assert st3.selected_variant == "baseline"
    assert st3.decision_reason == "both_fit_preserve_incumbent"
    assert st3.shape_bucket == (("N", 100), ("E", 1000))
    assert st3.graph_cache_key != st1.graph_cache_key
    key_med_baseline = st3.graph_cache_key

    # 4. Large extent exceeding baseline -> switches to min_cut without recompiling.
    st4, need4 = selector.prepare(large_ext, workspace_budget_bytes=budget)
    assert need4 is True
    assert st4.selected_variant == "min_cut"
    assert st4.decision_reason == "budget_requires_min_cut"
    assert st4.shape_bucket == (("N", 500), ("E", 50000))
    assert st4.graph_cache_key[0] == "min_cut"

    # 5. Return to medium extent where both fit -> preserves incumbent min_cut!
    #    Graph cache key for (min_cut, med) MUST NOT alias (baseline, med)!
    st5, need5 = selector.prepare(med_ext, workspace_budget_bytes=budget)
    assert need5 is True
    assert st5.selected_variant == "min_cut"
    assert st5.decision_reason == "both_fit_preserve_incumbent"
    assert st5.shape_bucket == st3.shape_bucket
    assert st5.graph_cache_key != key_med_baseline

    # 6. Explicit prefer_baseline=True resets to baseline on medium extent.
    st6, need6 = selector.prepare(
        med_ext, workspace_budget_bytes=budget, prefer_baseline=True
    )
    assert need6 is True
    assert st6.selected_variant == "baseline"
    assert st6.graph_cache_key == key_med_baseline

    # 7. Huge extent exceeding both variants -> fails closed, preserving prior state.
    with pytest.raises(WorkspaceBudgetExceededError):
        selector.prepare(huge_ext, workspace_budget_bytes=budget)
    assert selector.prepared_state == st6


def test_fp32_vs_bf16_dynamic_arena_storage_and_scratch_accounting() -> None:
    """Estimator reflects FP32 vs BF16 storage precision and FP16/BF16 scratch accurately."""
    grad_prog, dyn_axes, sym_order, idx_targets = _build_five_layer_mincut_fixture()

    b_fp32 = compile_dynamic_program(
        grad_prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        target="sm_80",
        gemm_precision="fp32",
    )
    b_bf16 = compile_dynamic_program(
        grad_prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        target="sm_80",
        gemm_precision="bf16",
    )
    assert isinstance(b_fp32, CudaResidentDynamicBundle)
    assert isinstance(b_bf16, CudaResidentDynamicBundle)

    ext = {"N": 200, "E": 10_000}
    est_fp32 = estimate_dynamic_cuda_workspace(b_fp32, ext)
    est_bf16 = estimate_dynamic_cuda_workspace(b_bf16, ext)

    assert est_fp32.storage_precision == "fp32"
    assert est_bf16.storage_precision == "bf16"
    assert est_fp32.required_workspace_bytes == (
        est_fp32.peak_arena_bytes + est_fp32.scratch_bytes
    )
    assert est_bf16.required_workspace_bytes == (
        est_bf16.peak_arena_bytes + est_bf16.scratch_bytes
    )
    assert est_fp32.breakdown["fp16_scratch_bytes"] == 0
    assert est_fp32.breakdown["lowp_dyn_slot_count"] == 0
    # BF16 mode either lowers dynamic arena activations to 2-byte bfloat16 or
    # allocates explicit BF16 GEMM activation scratch (or both).
    assert (
        est_bf16.breakdown["lowp_dyn_slot_count"] > 0
        or est_bf16.breakdown["fp16_scratch_bytes"] > 0
    )
    if est_bf16.breakdown["lowp_dyn_slot_count"] > 0:
        assert "bfloat16" in est_bf16.breakdown["slot_bytes_by_dtype"]
        assert est_bf16.peak_arena_bytes < est_fp32.peak_arena_bytes


def test_persistent_weights_separated_from_workspace_budget() -> None:
    """Persistent static weights are reported separately and never consume workspace budget."""
    grad_prog, dyn_axes, sym_order, idx_targets = _build_five_layer_mincut_fixture(
        extra_weight_dim=4096
    )
    rng = np.random.default_rng(42)
    weight_feeds = {
        "w_big": rng.normal(size=(64, 4096)).astype(np.float32) * 0.01,
    }
    bundle = compile_dynamic_program(
        grad_prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        weight_feeds=weight_feeds,
        index_target_symbols=idx_targets,
        target="sm_80",
        gemm_precision="fp32",
    )
    assert isinstance(bundle, CudaResidentDynamicBundle)

    tiny_ext = {"N": 4, "E": 8}
    # Budget far smaller than the 1 MiB persistent weight tensor, yet enough for tiny dynamic arena.
    est_no_budget = estimate_dynamic_cuda_workspace(bundle, tiny_ext)
    expected_w_bytes = 64 * 4096 * 4  # 1,048,576 bytes
    assert est_no_budget.persistent_weight_bytes >= expected_w_bytes
    assert est_no_budget.required_workspace_bytes < expected_w_bytes // 4

    tight_budget = est_no_budget.required_workspace_bytes
    assert tight_budget < est_no_budget.persistent_weight_bytes
    est_budgeted = estimate_dynamic_cuda_workspace(
        bundle, tiny_ext, workspace_budget_bytes=tight_budget
    )
    assert est_budgeted.fits_budget is True
    assert est_budgeted.persistent_weight_bytes >= expected_w_bytes
    assert est_budgeted.breakdown["persistent_non_workspace_bytes"] >= expected_w_bytes


def test_l2_chunk_cap_interval_packing_and_scratch_exact_model() -> None:
    """Pure estimator models interval reuse, L2 chunk caps, pinned buffers, and all scratches."""
    layout = DynamicCudaWorkspaceLayout(
        symbol_order=("N", "E"),
        storage_precision="bf16",
        use_lowp_gemm=True,
        lowp_dtype="bfloat16",
        alignment=256,
        dyn_slots=(
            # Pinned dynamic input (full life [0, 10])
            DynamicCudaSlotLayout(
                slot_id=0,
                sym_id=1,
                sym="E",
                bytes_per_unit=64,
                first_step=0,
                last_step=10,
                max_extent_cap=0,
                storage_dtype="float32",
                logical_dtype="float32",
                pinned=True,
                is_public_io=True,
            ),
            # Chunk-capped transient BF16 buffer [1, 3]
            DynamicCudaSlotLayout(
                slot_id=1,
                sym_id=1,
                sym="E",
                bytes_per_unit=128,
                first_step=1,
                last_step=3,
                max_extent_cap=1024,
                storage_dtype="bfloat16",
                logical_dtype="float32",
                lowp_lowered=True,
            ),
            # Non-overlapping transient buffer [4, 6] that reuses slot 1's memory!
            DynamicCudaSlotLayout(
                slot_id=2,
                sym_id=1,
                sym="E",
                bytes_per_unit=128,
                first_step=4,
                last_step=6,
                max_extent_cap=1024,
                storage_dtype="bfloat16",
                logical_dtype="float32",
                lowp_lowered=True,
            ),
            # Pinned auxiliary buffer [0, 10]
            DynamicCudaSlotLayout(
                slot_id=3,
                sym_id=0,
                sym="N",
                bytes_per_unit=32,
                first_step=0,
                last_step=10,
                max_extent_cap=0,
                storage_dtype="float32",
                logical_dtype="float32",
                pinned=True,
                is_topo_invariant=True,
            ),
        ),
        fp16_scratch_enabled=True,
        fp16_scratch_element_bytes=2,
        fp16_scratch_static_elements=0,
        fp16_scratch_pad_elements=16,
        fp16_scratch_by_sym=(("N", 64),),
        mlp_scratch_enabled=True,
        mlp_scratch_sym="N",
        mlp_scratch_num_bufs=2,
        mlp_scratch_width=32,
        mlp_scratch_element_bytes=4,
        auto_csr_scratch_enabled=True,
        auto_csr_scratch_sym="N",
        chunk_offsets_scratch_enabled=True,
        chunk_offsets_scratch_sym="E",
        chunk_size=1024,
        chunk_offsets_entry_bytes=8,
        static_arena_bytes=4096,
        fp16_weights_bytes=2048,
        mlp_wt_bytes=1024,
        csr_spline_bytes=512,
        weight_entries_arena_bytes=3072,
        static_constants_and_tables_bytes=512,
        static_io_bytes=512,
    )

    est = estimate_dynamic_cuda_workspace(layout, {"N": 100, "E": 4096})

    # Slot 0: 4096 * 64 = 262,144 (pinned, full life)
    # Slot 3: 100 * 32 = 3,200 -> aligned 3,328 (pinned, full life)
    # Slot 1: capped to 1024 * 128 = 131,072 (live [1, 3])
    # Slot 2: capped to 1024 * 128 = 131,072 (live [4, 6]) -> REUSES Slot 1!
    expected_peak_arena = 262_144 + 3_328 + 131_072
    assert est.peak_arena_bytes == expected_peak_arena
    assert est.pinned_bytes == 262_144 + 3_328
    assert est.persistent_weight_bytes == 3072 + 2048 + 1024 + 512
    assert est.io_buffer_bytes == 262_144 + 512

    # Check L2 chunk cap diagnostics: both slot 1 and slot 2 capped from 4096 -> 1024.
    assert len(est.chunk_capped_buffers) == 2
    assert all(c["cap_active"] is True for c in est.chunk_capped_buffers)
    assert est.breakdown["chunk_capped_saved_bytes"] == 2 * (4096 - 1024) * 128

    # Check all 4 scratches contributed accurately.
    assert est.breakdown["fp16_scratch_bytes"] > 0
    assert est.breakdown["mlp_scratch_bytes"] > 0
    assert est.breakdown["auto_csr_scratch_bytes"] > 0
    assert est.breakdown["chunk_offsets_scratch_bytes"] > 0
    assert est.required_workspace_bytes == est.peak_arena_bytes + est.scratch_bytes


def test_default_compile_path_unchanged_and_shim_graph_cache_keys() -> None:
    """Default compile_dynamic_program remains single-bundle; shim keys include variant+bucket."""
    grad_prog, dyn_axes, sym_order, idx_targets = _build_five_layer_mincut_fixture()
    default_bundle = compile_dynamic_program(
        grad_prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        target="sm_80",
    )
    assert isinstance(default_bundle, CudaResidentDynamicBundle)
    assert "workspace_layout" in default_bundle.manifest

    # Opt-in flag on compile_dynamic_program returns BudgetedDynamicCudaBundle.
    opt_in = compile_dynamic_program(
        grad_prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        target="sm_80",
        gemm_precision="bf16",
        workspace_budget_remat=True,
    )
    assert isinstance(opt_in, BudgetedDynamicCudaBundle)

    # Verify C++ CUDA Graph LRU shim encodes variant_id & shape_bucket_hash.
    shim_src = _cuda_extern_c_shim("gcjit_")
    assert "gcjit_jit_prepare_budgeted" in shim_src
    assert "gcjit_jit_dynamic_workspace_bytes" in shim_src
    assert "gcjit_jit_dynamic_capacity" in shim_src
    assert "ge.variant_id == h->variant_id" in shim_src
    assert "ge.shape_bucket_hash == h->shape_bucket_hash" in shim_src


def test_select_dynamic_cuda_variant_rejects_invalid_budget() -> None:
    """Negative or boolean workspace budgets raise ValueError cleanly."""
    grad_prog, dyn_axes, sym_order, idx_targets = _build_five_layer_mincut_fixture()
    bundle = compile_dynamic_program(
        grad_prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        target="sm_80",
    )
    with pytest.raises(ValueError, match="non-negative integer"):
        estimate_dynamic_cuda_workspace(
            bundle, {"N": 5, "E": 13}, workspace_budget_bytes=-1
        )
    with pytest.raises(ValueError, match="non-negative integer"):
        select_dynamic_cuda_variant(
            {"baseline": bundle},
            {"N": 5, "E": 13},
            workspace_budget_bytes=True,  # type: ignore[arg-type]
        )


def _detect_cuda_arch() -> str:
    try:
        cudart = ctypes.CDLL("libcudart.so")
        dev = ctypes.c_int(0)
        if cudart.cudaGetDevice(ctypes.byref(dev)) != 0:
            return "sm_80"
        maj = ctypes.c_int(0)
        minor = ctypes.c_int(0)
        # cudaDevAttrComputeCapabilityMajor = 75, Minor = 76
        if (
            cudart.cudaDeviceGetAttribute(ctypes.byref(maj), 75, dev.value) == 0
            and cudart.cudaDeviceGetAttribute(ctypes.byref(minor), 76, dev.value) == 0
            and maj.value > 0
        ):
            return f"sm_{maj.value}{minor.value}"
    except OSError:
        pass
    return "sm_80"


@pytest.mark.gpu
@pytest.mark.skipif(not _cuda_gpu_available(), reason="CUDA GPU / nvcc unavailable")
@pytest.mark.parametrize("gemm_precision", ["fp32", "bf16"])
def test_gpu_dual_variant_workspace_budget_parity_allocation_and_latency(
    gemm_precision: str,
    tmp_path,
) -> None:
    """End-to-end real GPU test: exact parity, exact device workspace match, switching & latency."""
    grad_prog, dyn_axes, sym_order, idx_targets = _build_five_layer_mincut_fixture()
    cuda_arch = _detect_cuda_arch()

    t_compile0 = time.perf_counter()
    prog = compile_and_load(
        grad_prog,
        backend="cuda",
        dynamic_axes=dyn_axes,
        symbol_order=sym_order,
        index_target_symbols=idx_targets,
        target=cuda_arch,
        gemm_precision=gemm_precision,
        prefix=f"wb_{gemm_precision}_",
        cache_dir=tmp_path / f"jit_cache_{gemm_precision}",
        workspace_budget_remat=True,
    )
    cold_compile_s = time.perf_counter() - t_compile0

    try:
        assert not prog.deduplicated
        assert prog.variants_available == ("baseline", "min_cut")

        rng = np.random.default_rng(123)

        def _make_feeds(n_nodes: int, n_edges: int) -> dict[str, np.ndarray]:
            # Keep activations well-conditioned (O(1)) across all 5 E->N->E layers.
            return {
                "h0": rng.normal(size=(n_nodes, 64)).astype(np.float32) * 0.05,
                "e_in": rng.normal(size=(n_edges, 16)).astype(np.float32) * 0.05,
                "w_up": rng.normal(size=(16, 64)).astype(np.float32) * 0.05,
                "src_idx": rng.integers(0, n_nodes, size=(n_edges,), dtype=np.int64),
                "dst_idx": rng.integers(0, n_nodes, size=(n_edges,), dtype=np.int64),
                "bar_loss": np.array(1.0, dtype=np.float32),
            }

        # 1. Small extent parity against CPU reference + exact predicted vs actual device bytes.
        n_small, e_small = 16, 128
        feeds_small = _make_feeds(n_small, e_small)
        ref_prog_small, _, _, _ = _build_five_layer_mincut_fixture(
            n_trace=n_small, e_trace=e_small
        )
        ref_small = execute(ref_prog_small, feeds_small).outputs

        out_base_small = prog.run(feeds_small, prefer_baseline=True)
        diag_base_small = prog.last_execution_diagnostics
        assert diag_base_small is not None
        assert diag_base_small.selected_variant == "baseline"
        assert (
            diag_base_small.actual_workspace_bytes
            == diag_base_small.estimated_workspace_bytes
        )
        tol_ref = 1e-5 if gemm_precision == "fp32" else 3e-2
        for name, ref_arr in ref_small.items():
            scale = max(1.0, float(np.max(np.abs(ref_arr))))
            np.testing.assert_allclose(
                out_base_small[name],
                ref_arr,
                rtol=tol_ref,
                atol=tol_ref * scale,
            )

        # Also verify min_cut parity against CPU reference at small extent.
        mc_small_est = estimate_dynamic_cuda_workspace(
            prog._variant_runtimes["min_cut"].manifest,  # type: ignore[index]
            {"N": n_small, "E": e_small},
        )
        out_mc_small = prog.run(
            feeds_small, workspace_budget_bytes=mc_small_est.required_workspace_bytes
        )
        diag_mc_small = prog.last_execution_diagnostics
        assert diag_mc_small is not None
        assert diag_mc_small.selected_variant == "min_cut"
        assert (
            diag_mc_small.actual_workspace_bytes
            == mc_small_est.required_workspace_bytes
        )
        for name, ref_arr in ref_small.items():
            scale = max(1.0, float(np.max(np.abs(ref_arr))))
            np.testing.assert_allclose(
                out_mc_small[name],
                ref_arr,
                rtol=tol_ref,
                atol=tol_ref * scale,
            )

        # 2. Large extent: compare baseline (generous budget) vs min_cut (tight budget).
        n_large, e_large = 256, 32_768
        feeds_large = _make_feeds(n_large, e_large)

        # Probe predicted bytes for both variants at large extent.
        base_est = estimate_dynamic_cuda_workspace(
            prog._variant_runtimes["baseline"].manifest,  # type: ignore[index]
            {"N": n_large, "E": e_large},
        )
        mc_est = estimate_dynamic_cuda_workspace(
            prog._variant_runtimes["min_cut"].manifest,  # type: ignore[index]
            {"N": n_large, "E": e_large},
        )
        assert mc_est.required_workspace_bytes < base_est.required_workspace_bytes

        # 2a. Generous budget -> baseline selected, exact workspace byte match.
        generous_budget = base_est.required_workspace_bytes + 4 * 1024 * 1024
        out_base_large = prog.run(
            feeds_large,
            workspace_budget_bytes=generous_budget,
            prefer_baseline=True,
        )
        diag_base_large = prog.last_execution_diagnostics
        assert diag_base_large is not None
        assert diag_base_large.selected_variant == "baseline"
        assert diag_base_large.decision_reason == "both_fit_preserve_incumbent"
        assert (
            diag_base_large.actual_workspace_bytes
            == base_est.required_workspace_bytes
        )
        assert diag_base_large.actual_capacity_bytes is not None
        assert diag_base_large.actual_capacity_bytes <= generous_budget

        # Warm steady-state baseline replays -> CUDA Graph hits must increase.
        stats_base_before = prog.graph_cache_stats("baseline")
        t0 = time.perf_counter()
        for _ in range(10):
            prog.run(
                feeds_large,
                workspace_budget_bytes=generous_budget,
                prefer_baseline=True,
            )
        base_steady_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
        stats_base_after = prog.graph_cache_stats("baseline")
        assert stats_base_after["hits"] > stats_base_before["hits"]

        # 2b. Tight budget (exact min_cut boundary) -> switches to min_cut without recompiling!
        tight_budget = mc_est.required_workspace_bytes
        assert tight_budget < base_est.required_workspace_bytes
        out_mc_large = prog.run(feeds_large, workspace_budget_bytes=tight_budget)
        diag_mc_large = prog.last_execution_diagnostics
        assert diag_mc_large is not None
        assert diag_mc_large.selected_variant == "min_cut"
        assert diag_mc_large.decision_reason == "budget_requires_min_cut"
        assert diag_mc_large.actual_workspace_bytes == mc_est.required_workspace_bytes
        assert diag_mc_large.actual_capacity_bytes == tight_budget
        assert diag_mc_large.graph_cache_key != diag_base_large.graph_cache_key

        # Numerical parity between baseline and min_cut on GPU!
        tol_pair = 1e-5 if gemm_precision == "fp32" else 3e-2
        max_rel_l2 = 0.0
        for name in out_base_large:
            base_arr = out_base_large[name]
            mc_arr = out_mc_large[name]
            scale = max(1.0, float(np.max(np.abs(base_arr))))
            np.testing.assert_allclose(
                mc_arr, base_arr, rtol=tol_pair, atol=tol_pair * scale
            )
            denom = max(1e-12, float(np.linalg.norm(base_arr.astype(np.float64))))
            max_rel_l2 = max(
                max_rel_l2,
                float(np.linalg.norm((mc_arr - base_arr).astype(np.float64))) / denom,
            )

        # Warm steady-state min_cut replays -> min_cut's OWN CUDA Graph cache hits increase.
        stats_mc_before = prog.graph_cache_stats("min_cut")
        t1 = time.perf_counter()
        for _ in range(10):
            prog.run(feeds_large, workspace_budget_bytes=tight_budget)
        mc_steady_ms = (time.perf_counter() - t1) * 1000.0 / 10.0
        stats_mc_after = prog.graph_cache_stats("min_cut")
        assert stats_mc_after["hits"] > stats_mc_before["hits"]

        # 2c. Infeasible budget (min_cut_bytes - 1) -> fails before kernel launch.
        with pytest.raises(WorkspaceBudgetExceededError) as exc_info:
            prog.run(feeds_large, workspace_budget_bytes=tight_budget - 1)
        assert exc_info.value.available_workspace_bytes == tight_budget - 1
        assert exc_info.value.required_by_variant == {
            "baseline": base_est.required_workspace_bytes,
            "min_cut": mc_est.required_workspace_bytes,
        }

        print(
            f"\n[RTX 5090 Issue #74 {gemm_precision}] cold_compile={cold_compile_s:.2f}s | "
            f"baseline={base_est.required_workspace_bytes / 1024**2:.2f} MiB "
            f"({base_steady_ms:.3f} ms, hits={stats_base_after['hits']}) | "
            f"min_cut={mc_est.required_workspace_bytes / 1024**2:.2f} MiB "
            f"({mc_steady_ms:.3f} ms, hits={stats_mc_after['hits']}) | "
            f"max_rel_l2={max_rel_l2:.3e}"
        )
    finally:
        prog.close()
