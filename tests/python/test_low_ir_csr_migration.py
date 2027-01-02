"""Tests for verified ``low_ir`` CSR scan and transpose-CSR builder kernel migration."""

from __future__ import annotations

import shutil
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest
from generative_compiler.backends.cuda._cuda_dynamic.low_ir_csr_emitters import (
    build_auto_csr_scan_blk_kernel,
    build_tcsr_builder_kernels,
    emit_auto_csr_scan_blk_via_low_ir,
    emit_tcsr_builder_kernels_via_low_ir,
)
from generative_compiler.low_ir import (
    AMD_MI300X_CAPABILITIES,
    APPLE_M3_CAPABILITIES,
    LowIrModule,
    compile_low_ir_for_target,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_csr_builder_kernels_compile_across_all_five_targets(tmp_path: Path) -> None:
    """Verify auto_csr_scan_blk and all 7 TCSR builder kernels emit cleanly on all 5 backends."""
    scan_k = build_auto_csr_scan_blk_kernel("gc_")
    tcsr_ks = build_tcsr_builder_kernels("gc_", max_nodes=1048576, heavy_deg=512)
    assert len(tcsr_ks) == 7

    mod = LowIrModule(kernels=(scan_k, *tcsr_ks))

    art_cuda = compile_low_ir_for_target(mod, "cuda", emit_launch_wrappers=False)
    assert "gc_auto_csr_scan_blk(" in art_cuda.source
    assert "gc_tcsr_excl_scan_blk(" in art_cuda.source
    assert "__shfl_up_sync(" in art_cuda.source
    assert "__ldg(" in art_cuda.source
    assert "atomicAdd(" in art_cuda.source

    art_hip = compile_low_ir_for_target(
        mod, "hip", capabilities=AMD_MI300X_CAPABILITIES, emit_launch_wrappers=False
    )
    assert "__shfl_up(" in art_hip.source
    assert "gc_tcsr_excl_scan_blk(" in art_hip.source

    art_metal = compile_low_ir_for_target(
        mod, "metal", capabilities=APPLE_M3_CAPABILITIES, emit_launch_wrappers=False
    )
    assert "simd_prefix_inclusive_sum(" in art_metal.source
    assert "simd_shuffle_up(" in art_metal.source

    art_wgsl = compile_low_ir_for_target(mod, "wgsl", emit_launch_wrappers=False)
    assert "fn gc_auto_csr_scan_blk(" in art_wgsl.source
    assert "fn gc_tcsr_excl_scan_blk(" in art_wgsl.source

    # Verify helper CUDA string wrappers match expected kernel names
    scan_src, scan_name = emit_auto_csr_scan_blk_via_low_ir("p_")
    assert (
        scan_name == "p_auto_csr_scan_blk"
        and "__global__ __launch_bounds__(256)" in scan_src
    )
    tcsr_src = emit_tcsr_builder_kernels_via_low_ir("p_", max_nodes=1024, heavy_deg=16)
    for suf in (
        "p_tcsr_init_counts",
        "p_tcsr_histogram_i32",
        "p_tcsr_histogram_i64",
        "p_tcsr_excl_scan_blk",
        "p_tcsr_apply_scan_and_cursor",
        "p_tcsr_scatter_perm_i32",
        "p_tcsr_scatter_perm_i64",
    ):
        assert f"void {suf}(" in tcsr_src

    # Real NVCC compile check when available
    nvcc = shutil.which("nvcc")
    if nvcc is not None:
        cu_p = tmp_path / "csr_lowir.cu"
        obj_p = tmp_path / "csr_lowir.o"
        cu_p.write_text(art_cuda.source, encoding="utf-8")
        res = subprocess.run(
            [
                nvcc,
                "-std=c++17",
                "-arch=sm_80",
                "-O2",
                "-c",
                str(cu_p),
                "-o",
                str(obj_p),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"nvcc compile failed:\n{res.stderr}"

    # Real Apple Metal compile check on macOS runners
    if sys.platform == "darwin" and shutil.which("xcrun") is not None:
        xcrun = shutil.which("xcrun")
        assert xcrun is not None
        probe = subprocess.run(
            [xcrun, "-sdk", "macosx", "metal", "--version"],
            check=False,
            capture_output=True,
            text=True,
        )
        if probe.returncode == 0:
            msl_p = tmp_path / "csr_lowir.metal"
            air_p = tmp_path / "csr_lowir.air"
            msl_p.write_text(art_metal.source, encoding="utf-8")
            mres = subprocess.run(
                [xcrun, "-sdk", "macosx", "metal", "-c", str(msl_p), "-o", str(air_p)],
                check=False,
                capture_output=True,
                text=True,
            )
            assert mres.returncode == 0, f"Metal compile failed:\n{mres.stderr}"


def test_csr_builder_pipeline_executes_bit_exact_on_cpu_spmd(tmp_path: Path) -> None:
    """Compile and execute auto_csr_scan_blk + full 5-stage TCSR build on CPU SPMD."""
    cxx = shutil.which("c++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No C++17 compiler available")
        return

    scan_k = build_auto_csr_scan_blk_kernel("gc_")
    tcsr_ks = build_tcsr_builder_kernels("gc_", max_nodes=1024, heavy_deg=3)
    mod = LowIrModule(kernels=(scan_k, *tcsr_ks))
    art_cpp = compile_low_ir_for_target(mod, "cpp", emit_launch_wrappers=False)

    driver = tmp_path / "run_csr_spmd.cpp"
    driver.write_text(
        art_cpp.source
        + r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>

int main() {
  // 1. Test auto_csr_scan_blk (inclusive prefix max over 200 elements in 1 CTA of 256 threads)
  const int32_t m_max = 200;
  std::vector<int32_t> arr(m_max, 0);
  arr[0] = 3;
  arr[17] = 9;
  arr[64] = 12;
  arr[129] = 7;
  arr[150] = 25;
  int32_t blk_max = -1;
  int32_t valid_flag = 1;
  gc_auto_csr_scan_blk(arr.data(), m_max, &blk_max, &valid_flag);
  int32_t run_m = 0;
  std::vector<int32_t> orig(m_max, 0);
  orig[0] = 3; orig[17] = 9; orig[64] = 12; orig[129] = 7; orig[150] = 25;
  for (int i = 0; i < m_max; ++i) {
    if (orig[i] > run_m) run_m = orig[i];
    assert(arr[i] == run_m);
  }
  assert(blk_max == 25);

  // 2. Test full 5-stage TCSR build (N=8 nodes, E=12 unsorted edges, heavy_deg=3)
  // Destinations: node 2 gets 4 edges (heavy! > 3), node 0 gets 2, node 5 gets 3, node 7 gets 3
  const int32_t n_nodes = 8;
  const int64_t n_edges = 12;
  std::vector<int64_t> map_idx = {2, 7, 0, 5, 2, 7, 2, 5, 0, 2, 5, 7};
  std::vector<int32_t> counts(n_nodes + 1, -1);
  std::vector<int32_t> row_ptr(n_nodes + 1, -1);
  std::vector<int32_t> d_valid(2, -1);
  std::vector<int32_t> heavy_rows(n_nodes, -1);
  std::vector<int32_t> perm(n_edges, -1);
  int32_t blk_sum = -1;

  gc_tcsr_init_counts(counts.data(), n_nodes, n_edges, d_valid.data());
  assert(d_valid[0] == 1 && d_valid[1] == 0);
  gc_tcsr_histogram_i64(map_idx.data(), n_edges, n_nodes, counts.data(), d_valid.data());
  gc_tcsr_excl_scan_blk(counts.data(), row_ptr.data(), n_nodes + 1, &blk_sum, d_valid.data());
  assert(blk_sum == 12);
  gc_tcsr_apply_scan_and_cursor(
      row_ptr.data(), counts.data(), n_nodes + 1, nullptr, d_valid.data(), heavy_rows.data());
  // Exactly 1 heavy row: node 2 (degree 4 > 3)
  assert(d_valid[1] == 1);
  assert(heavy_rows[0] == 2);

  std::vector<int32_t> expected_rp = {0, 2, 2, 6, 6, 6, 9, 9, 12};
  assert(row_ptr == expected_rp);

  gc_tcsr_scatter_perm_i64(
      map_idx.data(), n_edges, n_nodes, counts.data(), perm.data(), d_valid.data());
  // Verify every edge in row_ptr[u]..row_ptr[u+1] maps to destination u and all edges are a permutation
  std::vector<int32_t> seen(n_edges, 0);
  for (int u = 0; u < n_nodes; ++u) {
    for (int p = row_ptr[u]; p < row_ptr[u + 1]; ++p) {
      int32_t e = perm[p];
      assert(e >= 0 && e < n_edges);
      assert(map_idx[e] == u);
      seen[e] += 1;
    }
  }
  for (int e = 0; e < n_edges; ++e) assert(seen[e] == 1);
  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "run_csr_spmd"
    res = subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(driver),
            "-o",
            str(exe),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"CPU SPMD compile failed:\n{res.stderr}"
    run = subprocess.run([str(exe)], check=False, capture_output=True, text=True)
    assert run.returncode == 0, f"CPU SPMD execution failed:\n{run.stderr}"
