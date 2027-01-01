"""Tests for packed lower-triangular symmetric TensorIR views and lowering."""

from __future__ import annotations

import shutil
import subprocess
from typing import TYPE_CHECKING

import numpy as np
import pytest
from generative_compiler.common.cuda_target import cuda_target_info
from generative_compiler.tensor import execute, linearize, transpose_program
from generative_compiler.tensor.cuda_emit import emit_cuda
from generative_compiler.tensor.cuda_plan import plan_cuda
from generative_compiler.tensor.packed_symmetric import (
    PackedSymmetricSpec,
    build_pack_symmetric_program,
    build_packed_symmetric_contraction_program,
    build_unpack_symmetric_program,
    emit_packed_symmetric_cuda_helpers,
    lower_triangle_gather_tables,
    lower_triangle_pair_index,
    packed_symmetric_bytes,
    packed_symmetric_size,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_packed_symmetric_spec_and_tables() -> None:
    spec = PackedSymmetricSpec(order=10, batch_shape=(3, 4))
    assert spec.packed_extent == 55
    assert spec.dense_shape == (3, 4, 10, 10)
    assert spec.packed_shape == (3, 4, 55)
    assert spec.compression_ratio == pytest.approx(100 / 55)
    assert packed_symmetric_bytes(spec) == 3 * 4 * 55 * 8

    lower, upper, d2p, weights = lower_triangle_gather_tables(5)
    assert len(lower) == len(upper) == len(weights) == packed_symmetric_size(5) == 15
    assert len(d2p) == 25
    assert sum(weights) == 25
    for i in range(5):
        for j in range(5):
            assert d2p[i * 5 + j] == lower_triangle_pair_index(i, j)
            assert d2p[i * 5 + j] == d2p[j * 5 + i]


@pytest.mark.parametrize("batch_shape", ((), (3,), (2, 3)))
def test_pack_unpack_roundtrip_and_exact_ad(batch_shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(701)
    n = 7
    raw = rng.standard_normal((*batch_shape, n, n))
    sym = 0.5 * (raw + np.swapaxes(raw, -1, -2))

    pack_prog = build_pack_symmetric_program(n, batch_shape=batch_shape)
    unpack_prog = build_unpack_symmetric_program(n, batch_shape=batch_shape)

    packed = execute(pack_prog, {"dense": sym}).outputs["packed"]
    assert packed.shape == (*batch_shape, packed_symmetric_size(n))
    unpacked = execute(unpack_prog, {"packed": packed}).outputs["dense"]
    np.testing.assert_allclose(unpacked, sym, atol=1e-14, rtol=1e-14)

    # Exact VJP of unpack must equal weighted symmetrized pack of bar_dense!
    bar_dense = rng.standard_normal(sym.shape)
    vjp_unpack = transpose_program(unpack_prog, ["dense"], inputs=["packed"]).program
    bar_packed = execute(
        vjp_unpack, {"packed": packed, "bar_dense": bar_dense}
    ).outputs["bar_packed"]
    weighted_sym_pack = build_pack_symmetric_program(
        n, batch_shape=batch_shape, symmetrize=True, weight_off_diagonal=True
    )
    expected_bar_packed = execute(weighted_sym_pack, {"dense": bar_dense}).outputs[
        "packed"
    ]
    np.testing.assert_allclose(bar_packed, expected_bar_packed, atol=1e-13, rtol=1e-13)


def test_packed_symmetric_contraction_exact_frobenius_and_ad() -> None:
    """Packed symmetric GEMM matches dense Frobenius contraction & its JVP/VJP."""
    rng = np.random.default_rng(808)
    n, left_c, right_c, batches = 9, 5, 6, 4
    l_raw = rng.standard_normal((left_c, batches, n, n))
    r_raw = rng.standard_normal((right_c, batches, n, n))
    l_sym = 0.5 * (l_raw + np.swapaxes(l_raw, -1, -2))
    r_sym = 0.5 * (r_raw + np.swapaxes(r_raw, -1, -2))

    expected = np.einsum("abij,cbij->ac", l_sym, r_sym)

    pack_l = build_pack_symmetric_program(n, batch_shape=(left_c, batches))
    pack_r = build_pack_symmetric_program(n, batch_shape=(right_c, batches))
    l_packed = execute(pack_l, {"dense": l_sym}).outputs["packed"]
    r_packed = execute(pack_r, {"dense": r_sym}).outputs["packed"]

    contract_prog = build_packed_symmetric_contraction_program(
        n, left_c, right_c, batch_size=batches
    )
    actual = execute(contract_prog, {"left": l_packed, "right": r_packed}).outputs[
        "out"
    ]
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)

    # JVP + VJP dot-test on packed contraction.
    dl = rng.standard_normal(l_packed.shape)
    dr = rng.standard_normal(r_packed.shape)
    bar_out = rng.standard_normal(actual.shape)
    jvp_prog = linearize(contract_prog, ["left", "right"]).program
    vjp_prog = transpose_program(
        contract_prog, ["out"], inputs=["left", "right"]
    ).program
    dout = execute(
        jvp_prog, {"left": l_packed, "right": r_packed, "d_left": dl, "d_right": dr}
    ).outputs["d_out"]
    vjp_out = execute(
        vjp_prog, {"left": l_packed, "right": r_packed, "bar_out": bar_out}
    ).outputs
    lhs = float(np.sum(bar_out * dout))
    rhs = float(np.sum(vjp_out["bar_left"] * dl) + np.sum(vjp_out["bar_right"] * dr))
    np.testing.assert_allclose(lhs, rhs, atol=1e-12, rtol=1e-12)

    # Verify CUDA plan lowers the contraction to a single direct GEMM.
    plan = plan_cuda(contract_prog, cuda_target_info("sm_120"))
    direct_gemms = [s for s in plan.steps if s.gemm.startswith("direct-")]
    assert len(direct_gemms) == 1
    assert "gemm(" in emit_cuda(plan)


def test_packed_symmetric_cuda_helpers_cpp17_exact_inverse(tmp_path: Path) -> None:
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    assert compiler is not None
    header = tmp_path / "packed_sym.hpp"
    header.write_text(emit_packed_symmetric_cuda_helpers())
    probe = tmp_path / "probe.cpp"
    probe.write_text(
        r"""
#include <cassert>
#include <cstddef>
#include <initializer_list>
#include "packed_sym.hpp"

int main() {
  using namespace generativeqc_tensor;
  for (std::size_t n : {1UL, 2UL, 7UL, 64UL, 257UL}) {
    const std::size_t pairs = (n * (n + 1)) / 2;
    for (std::size_t p = 0; p < pairs; ++p) {
      std::size_t r = 0, c = 0;
      unpack_lower_triangle_index(p, r, c);
      assert(r < n && c <= r);
      assert(pack_lower_triangle_index(r, c) == p);
      assert(pack_lower_triangle_index(c, r) == p);
      assert(lower_triangle_weight(r, c) == (r == c ? 1.0 : 2.0));
    }
  }
  return 0;
}
"""
    )
    exe = tmp_path / "probe"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic-errors",
            f"-I{tmp_path}",
            str(probe),
            "-o",
            str(exe),
        ],
        check=True,
        timeout=30,
    )
    subprocess.run([str(exe)], check=True, timeout=15)
