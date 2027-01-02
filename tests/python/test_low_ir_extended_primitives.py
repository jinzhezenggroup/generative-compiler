"""Tests for extended low_ir primitives, dual GPU header emitter, and keyed CounterRngSpec."""

from __future__ import annotations

import shutil
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest
from generative_compiler.low_ir import (
    AMD_MI300X_CAPABILITIES,
    AMD_RDNA3_CAPABILITIES,
    APPLE_M3_CAPABILITIES,
    Assign,
    AtomicOp,
    BinaryOp,
    BitCastOp,
    BreakStmt,
    BufferParam,
    CastOp,
    Const,
    DeclVar,
    ForLoop,
    IfStmt,
    IntrinsicIdx,
    IsNull,
    KernelFunc,
    Let,
    Load,
    LowIrModule,
    MathCall,
    ReturnStmt,
    ScalarParam,
    SharedBuffer,
    Store,
    Var,
    WarpBallot,
    WarpShuffle,
    compile_low_ir_for_target,
    emit_low_ir_dual_header,
)
from generative_compiler.tensor.fused_loop import (
    BufferBinding,
    CounterRngSpec,
    LoopStageSpec,
    ScalarBinding,
    emit_fused_loop_header,
    fuse_loop_stages,
)
from generative_compiler.tensor.ir import add, input_tensor, multiply
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.types import TensorSpec

if TYPE_CHECKING:
    from pathlib import Path


def _build_extended_primitives_module() -> LowIrModule:
    """Build a domain-agnostic LowIrModule exercising all extended primitives."""
    # Kernel 1: u8 flags, IsNull, BitCastOp, AtomicOp (add/or/max with return), Break, Return
    k_compact = KernelFunc(
        name="compact_and_flag",
        params=(
            ScalarParam("n", "i32"),
            BufferParam("vals", "f32", readonly=True),
            BufferParam("roles", "u8", readonly=True),
            BufferParam("out_idx", "i32"),
            BufferParam("counter", "i32"),
            BufferParam("flags", "i32"),
            BufferParam("max_bits", "u32"),
        ),
        body=(
            Let("tid", "i32", IntrinsicIdx("global_id", 0, "i32")),
            IfStmt(
                BinaryOp(">=", Var("tid", "i32"), Var("n", "i32"), "bool"),
                (ReturnStmt(),),
            ),
            DeclVar("role", "u32", Const(1, "u32")),
            IfStmt(
                BinaryOp("==", IsNull("roles"), Const(False, "bool"), "bool"),
                (
                    Assign(
                        "role",
                        CastOp(Load("roles", Var("tid", "i32"), "u8"), "u32"),
                    ),
                ),
            ),
            IfStmt(
                BinaryOp("==", Var("role", "u32"), Const(0, "u32"), "bool"),
                (ReturnStmt(),),
            ),
            DeclVar("slot", "i32", Const(0, "i32")),
            AtomicOp(
                "add",
                "counter",
                Const(0, "i32"),
                Const(1, "i32"),
                dst="slot",
                dtype="i32",
            ),
            Store("out_idx", Var("slot", "i32"), Var("tid", "i32")),
            AtomicOp(
                "or",
                "flags",
                Const(0, "i32"),
                CastOp(Var("role", "u32"), "i32"),
                dtype="i32",
            ),
            Let(
                "v", "f32", Load("vals", Var("tid", "i32"), "f32", readonly_cache=True)
            ),
            Let("bits", "u32", BitCastOp(Var("v", "f32"), "u32")),
            AtomicOp(
                "max", "max_bits", Const(0, "i32"), Var("bits", "u32"), dtype="u32"
            ),
            DeclVar("found", "i32", Const(0, "i32")),
            ForLoop(
                "k",
                Const(0, "i32"),
                Const(4, "i32"),
                (
                    IfStmt(
                        BinaryOp("==", Var("k", "i32"), Const(2, "i32"), "bool"),
                        (Assign("found", Const(1, "i32")), BreakStmt()),
                    ),
                ),
                step=Const(1, "i32"),
                var_dtype="i32",
            ),
        ),
        launch_bounds=(256,),
        workgroup_size=(256, 1, 1),
    )

    # Kernel 2: WarpBallot, WarpShuffle (idx/down/xor), popc, dynamic shared buffer
    k_warp = KernelFunc(
        name="warp_compact_demo",
        params=(
            ScalarParam("n", "i32"),
            BufferParam("src", "f32", readonly=True),
            BufferParam("dst", "f32"),
        ),
        shared_buffers=(SharedBuffer("dyn_smem", "f32", dynamic=True),),
        body=(
            Let("tid", "i32", IntrinsicIdx("global_id", 0, "i32")),
            Let("lane", "i32", IntrinsicIdx("lane_id", 0, "i32")),
            Let(
                "active",
                "bool",
                BinaryOp("<", Var("tid", "i32"), Var("n", "i32"), "bool"),
            ),
            DeclVar("val", "f32", Const(0.0, "f32")),
            IfStmt(
                Var("active", "bool"),
                (Assign("val", Load("src", Var("tid", "i32"), "f32")),),
            ),
            DeclVar("bmask", "u32", Const(0, "u32")),
            WarpBallot("bmask", Var("active", "bool"), width=32),
            Let("pop", "i32", MathCall("popc", (Var("bmask", "u32"),), "i32")),
            DeclVar("shfl_v", "f32", Const(0.0, "f32")),
            WarpShuffle(
                "xor",
                "shfl_v",
                Var("val", "f32"),
                Const(1, "i32"),
                width=8,
                dtype="f32",
            ),
            IfStmt(
                BinaryOp(
                    "&&",
                    Var("active", "bool"),
                    BinaryOp(">", Var("pop", "i32"), Const(0, "i32"), "bool"),
                    "bool",
                ),
                (Store("dst", Var("tid", "i32"), Var("shfl_v", "f32")),),
            ),
        ),
        launch_bounds=(128,),
        workgroup_size=(128, 1, 1),
    )
    return LowIrModule(kernels=(k_compact, k_warp))


def test_extended_low_ir_primitives_all_five_targets_and_dual_header(
    tmp_path: Path,
) -> None:
    """Verify extended low_ir primitives emit cleanly across all 5 targets and dual header."""
    mod = _build_extended_primitives_module()

    art_cuda = compile_low_ir_for_target(mod, "cuda")
    assert "__float_as_uint(" in art_cuda.source
    assert "atomicOr(" in art_cuda.source
    assert "atomicMax(" in art_cuda.source
    assert "__ballot_sync(0xFFFFFFFFu" in art_cuda.source
    assert "__shfl_xor_sync(" in art_cuda.source
    assert "__popc(" in art_cuda.source
    assert "extern __shared__ float dyn_smem[];" in art_cuda.source

    art_hip64 = compile_low_ir_for_target(
        mod, "hip", capabilities=AMD_MI300X_CAPABILITIES
    )
    assert "#include <hip/hip_runtime.h>" in art_hip64.source
    assert "__shfl_xor(" in art_hip64.source
    assert "__ballot(" in art_hip64.source

    art_hip32 = compile_low_ir_for_target(
        mod, "hip", capabilities=AMD_RDNA3_CAPABILITIES
    )
    assert "#include <hip/hip_runtime.h>" in art_hip32.source

    art_metal = compile_low_ir_for_target(
        mod, "metal", capabilities=APPLE_M3_CAPABILITIES
    )
    assert "as_type<uint>(" in art_metal.source
    assert "atomic_fetch_add_explicit(" in art_metal.source
    assert "atomic_fetch_or_explicit(" in art_metal.source
    assert "simd_ballot(" in art_metal.source
    assert "simd_shuffle_xor(" in art_metal.source
    assert "popcount(" in art_metal.source
    assert "threadgroup float* dyn_smem [[threadgroup(0)]]" in art_metal.source

    art_wgsl = compile_low_ir_for_target(mod, "wgsl")
    assert "bitcast<u32>(" in art_wgsl.source
    assert "countOneBits(" in art_wgsl.source

    # Dual CUDA + HIP header verification
    dual_hdr = emit_low_ir_dual_header(mod, namespace="test_ns::lowir")
    assert "#if defined(__HIPCC__)" in dual_hdr
    assert "#elif defined(__CUDACC__)" in dual_hdr
    assert "launch_compact_and_flag(" in dual_hdr
    assert "launch_warp_compact_demo(" in dual_hdr
    assert "hipLaunchKernelGGL(" in dual_hdr

    hip_only = emit_low_ir_dual_header(
        mod, namespace="test_ns::lowir", device_target="hip"
    )
    assert "#include <hip/hip_runtime.h>" in hip_only
    assert "#include <cuda_runtime.h>" not in hip_only

    # Verify host C++17 compilation of the dual header under -Wall -Wextra -Werror
    cxx = shutil.which("c++") or shutil.which("g++")
    if cxx is not None:
        hdr_p = tmp_path / "dual_lowir.hpp"
        hdr_p.write_text(dual_hdr, encoding="utf-8")
        tu_p = tmp_path / "check_dual.cpp"
        tu_p.write_text('#include "dual_lowir.hpp"\nint main() { return 0; }\n')
        res = subprocess.run(
            [
                cxx,
                "-std=c++17",
                "-fsyntax-only",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{tmp_path}",
                str(tu_p),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Dual header host C++17 failed:\n{res.stderr}"

    # Verify real Apple Metal shader compilation on macOS runners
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
            msl_p = tmp_path / "ext_prims.metal"
            air_p = tmp_path / "ext_prims.air"
            msl_p.write_text(art_metal.source, encoding="utf-8")
            mres = subprocess.run(
                [xcrun, "-sdk", "macosx", "metal", "-c", str(msl_p), "-o", str(air_p)],
                check=False,
                capture_output=True,
                text=True,
            )
            assert mres.returncode == 0, f"Metal compile failed:\n{mres.stderr}"


def test_fused_loop_keyed_counter_rng_partition_invariance(tmp_path: Path) -> None:
    """Verify CounterRngSpec(key_buffer=..., key_offset=-1) is invariant to item permutation."""
    s_in = TensorSpec((), dtype="float64", role="input")
    outs = {
        f"v_{c}": add(
            multiply(input_tensor("c1", s_in), input_tensor(f"v_{c}", s_in)),
            multiply(input_tensor("c2", s_in), input_tensor(f"rng_g{c}", s_in)),
        )
        for c in range(3)
    }
    stage = LoopStageSpec(
        name="keyed_noise",
        program=Program(outs),
        buffers=(
            BufferBinding("v", dtype="float64", components=3, access="readwrite"),
        ),
        scalars=(
            ScalarBinding("c1", dtype="float64"),
            ScalarBinding("c2", dtype="float64"),
        ),
        rng=CounterRngSpec(
            seed_scalar="rng_seed",
            counter_ptr="d_rng_step",
            num_normals=3,
            fast_fp32=False,
            key_buffer="item_keys",
            key_offset=-1,
        ),
    )
    spec = fuse_loop_stages("keyed_noise", (stage,))
    hdr, _ = emit_fused_loop_header((spec,), namespace="test_rng", symbol_prefix="trng")
    assert "item_keys" in hdr

    cxx = shutil.which("c++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No C++17 compiler available")
        return

    (tmp_path / "keyed_rng.hpp").write_text(hdr, encoding="utf-8")
    driver = tmp_path / "run_keyed_rng.cpp"
    driver.write_text(
        r"""
#include "keyed_rng.hpp"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>

int main() {
  std::vector<double> v_orig = {1.0, 2.0, 3.0,  4.0, 5.0, 6.0,  7.0, 8.0, 9.0};
  std::vector<int32_t> k_orig = {1, 2, 3};

  // Permute items: [2, 0, 1] with matching 1-based keys [3, 1, 2].
  std::vector<double> v_perm = {7.0, 8.0, 9.0,  1.0, 2.0, 3.0,  4.0, 5.0, 6.0};
  std::vector<int32_t> k_perm = {3, 1, 2};

  uint64_t step = 7ULL;
  test_rng::eval_keyed_noise(3, 0.9, 0.25, 123456789ULL, &step, k_orig.data(), v_orig.data());
  test_rng::eval_keyed_noise(3, 0.9, 0.25, 123456789ULL, &step, k_perm.data(), v_perm.data());

  for (int c = 0; c < 3; ++c) {
    assert(v_perm[0 * 3 + c] == v_orig[2 * 3 + c]);
    assert(v_perm[1 * 3 + c] == v_orig[0 * 3 + c]);
    assert(v_perm[2 * 3 + c] == v_orig[1 * 3 + c]);
  }
  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "run_keyed_rng"
    subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{tmp_path}",
            str(driver),
            "-o",
            str(exe),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run([str(exe)], check=True, capture_output=True, text=True)
