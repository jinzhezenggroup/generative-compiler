"""Tests for register-spill-aware CUDA cost advisors and separable 1D Hankel lowering."""

from __future__ import annotations

import numpy as np
import pytest
from generative_compiler.common.cuda_cost_model import (
    advise_cuda_2d_grid_expansion,
    advise_cuda_inline_boundary,
)
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.tensor import execute, linearize, transpose_program
from generative_compiler.tensor.cuda_emit import emit_cuda
from generative_compiler.tensor.cuda_plan import plan_cuda
from generative_compiler.tensor.separable_contraction import (
    build_separable_hankel_contraction_program,
    naive_hankel_flops,
    separable_hankel_flops,
)


def test_advise_cuda_inline_boundary_detects_register_spill_and_dynamic_arrays() -> (
    None
):
    target = cuda_target_info("sm_120")

    # Small static helper fits easily -> forceinline.
    ok = advise_cuda_inline_boundary(
        target,
        block_threads=128,
        caller_registers=64,
        callee_local_array_bytes=64,
        callee_scalar_registers=12,
        dynamic_local_indexing=False,
        target_resident_blocks=2,
    )
    assert ok.should_inline is True
    assert ok.recommended_qualifier == "__device__ __forceinline__"

    # Dynamically indexed local array (e.g. Jet<2> buf[7] / double s[5]) -> __noinline__.
    dyn = advise_cuda_inline_boundary(
        target,
        block_threads=128,
        caller_registers=80,
        callee_local_array_bytes=40,
        dynamic_local_indexing=True,
        target_resident_blocks=2,
    )
    assert dyn.should_inline is False
    assert dyn.recommended_qualifier == "__device__ __noinline__"
    assert "dynamically indexed" in dyn.reason

    # Huge local array exceeding register budget -> __noinline__ to avoid caller spills.
    heavy = advise_cuda_inline_boundary(
        target,
        block_threads=128,
        caller_registers=120,
        callee_local_array_bytes=1040,  # 130 doubles = 260 32-bit regs
        dynamic_local_indexing=False,
        target_resident_blocks=2,
    )
    assert heavy.should_inline is False
    assert heavy.recommended_qualifier == "__device__ __noinline__"
    assert heavy.estimated_combined_registers > heavy.register_budget


def test_advise_cuda_2d_grid_expansion_saturates_low_batch_kernels() -> None:
    target = cuda_target_info("sm_120")

    # Low batch (e.g. 64 shell pairs on 170-SM RTX 5090) with 36 components -> expand 2D!
    low = advise_cuda_2d_grid_expansion(
        target,
        block_threads=128,
        batch_count=64,
        inner_work_items=36,
        sm_count=170,
        registers_per_thread=96,
        min_inner_tile=2,
    )
    assert low.expand_2d is True
    assert low.grid_x == 64
    assert low.grid_y > 1
    assert low.saturation_after > low.saturation_before
    assert low.inner_tile >= 2

    # Already saturated batch (2000 blocks > one wave) -> keep 1D grid.
    high = advise_cuda_2d_grid_expansion(
        target,
        block_threads=128,
        batch_count=2000,
        inner_work_items=36,
        sm_count=170,
        registers_per_thread=96,
    )
    assert high.expand_2d is False
    assert high.grid_y == 1
    assert high.saturation_before == pytest.approx(1.0)


@pytest.mark.parametrize(
    "extents,batch_shape",
    [
        ((5, 6), ()),
        ((5, 4, 6), ()),
        ((7, 5, 4), (3,)),
        ((4, 3, 5, 3), (2,)),
    ],
)
def test_separable_hankel_contraction_parity_and_ad(
    extents: tuple[int, ...], batch_shape: tuple[int, ...]
) -> None:
    rng = np.random.default_rng(909)
    k_len = 1 + sum(ext - 1 for ext in extents)
    factors = [rng.standard_normal((*batch_shape, ext)) for ext in extents]
    kernel = rng.standard_normal((*batch_shape, k_len))

    # Independent naive reference O(prod(L_a)) contraction.
    expected = np.zeros(batch_shape, dtype=np.float64)
    for idx in np.ndindex(*extents):
        term = kernel[..., sum(idx)]
        for axis, pos in enumerate(idx):
            term = term * factors[axis][..., pos]
        expected = expected + term

    prog = build_separable_hankel_contraction_program(extents, batch_shape=batch_shape)
    feeds = {f"p_{i}": arr for i, arr in enumerate(factors)}
    feeds["kernel"] = kernel
    actual = execute(prog, feeds).outputs["out"]
    np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-11)

    # Exact JVP + VJP dot test verifying automatic O(L^2) adjoint synthesis!
    keys = list(feeds)
    tangents = {f"d_{name}": rng.standard_normal(feeds[name].shape) for name in keys}
    bar_out = rng.standard_normal(actual.shape)
    jvp_prog = linearize(prog, keys).program
    vjp_prog = transpose_program(prog, ["out"], inputs=keys).program
    dout = execute(jvp_prog, {**feeds, **tangents}).outputs["d_out"]
    vjp_out = execute(vjp_prog, {**feeds, "bar_out": bar_out}).outputs
    lhs = float(np.sum(bar_out * dout))
    rhs = sum(
        float(np.sum(vjp_out[f"bar_{name}"] * tangents[f"d_{name}"])) for name in keys
    )
    np.testing.assert_allclose(lhs, rhs, atol=1e-11, rtol=1e-11)


def test_separable_hankel_asymptotic_work_reduction_and_cuda_emit() -> None:
    # For order-12 3D Cartesian integrals (13x13x13), factored work is >15x lower!
    extents = (13, 13, 13)
    assert separable_hankel_flops(extents) * 10 < naive_hankel_flops(extents)
    prog = build_separable_hankel_contraction_program(extents, batch_shape=(8,))
    plan = plan_cuda(prog, cuda_target_info("sm_120"))
    src = emit_cuda(plan)
    assert "tensor_" in src
