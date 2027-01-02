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
    AtomicAdd,
    AtomicOp,
    BinaryOp,
    BitCastOp,
    BreakStmt,
    BufferParam,
    CastOp,
    Const,
    DeclVar,
    FmaOp,
    ForLoop,
    IfStmt,
    IntrinsicIdx,
    IsNull,
    KernelFunc,
    Let,
    Load,
    LowIrModule,
    LowIrVerificationError,
    MathCall,
    ReturnStmt,
    ScalarParam,
    SharedBuffer,
    Store,
    Var,
    WarpBallot,
    WarpScan,
    WarpShuffle,
    WarpVote,
    compile_low_ir_for_target,
    emit_cuda_kernel,
    emit_low_ir_dual_header,
    lower_fp64_to_fp32,
    optimize_kernel,
    verify_kernel,
)
from generative_compiler.tensor._runtime_aot_lowir import (
    build_aot_helper_kernels,
    emit_ordered_outer_sum_cuda_kernel,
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


def _build_complete_hw_primitives_module() -> LowIrModule:
    """Build a module exercising exch/and/cas, WarpVote, WarpScan, shfl_up, clz/ffs, rounding='rn'."""
    k_atomics_bits = KernelFunc(
        name="atomics_bits_and_rn",
        params=(
            ScalarParam("n", "i32"),
            BufferParam("xs", "f64", readonly=True),
            BufferParam("ys", "f64", readonly=True),
            BufferParam("zs", "f64", readonly=True),
            BufferParam("u_in", "u32", readonly=True),
            BufferParam("out_f32", "f32"),
            BufferParam("out_clz", "i32"),
            BufferParam("out_ffs", "i32"),
            BufferParam("flag_exch", "i32"),
            BufferParam("mask_and", "u32"),
            BufferParam("lock_cas", "i32"),
            BufferParam("cas_prev", "i32"),
        ),
        body=(
            Let("tid", "i32", IntrinsicIdx("global_id", 0, "i32")),
            IfStmt(
                BinaryOp(">=", Var("tid", "i32"), Var("n", "i32"), "bool"),
                (ReturnStmt(),),
            ),
            Let("x", "f64", Load("xs", Var("tid", "i32"), "f64")),
            Let("y", "f64", Load("ys", Var("tid", "i32"), "f64")),
            Let("z", "f64", Load("zs", Var("tid", "i32"), "f64")),
            Let(
                "prod",
                "f64",
                BinaryOp("*", Var("x", "f64"), Var("y", "f64"), "f64", rounding="rn"),
            ),
            Let(
                "sum_rn",
                "f64",
                BinaryOp(
                    "+", Var("prod", "f64"), Var("z", "f64"), "f64", rounding="rn"
                ),
            ),
            Let(
                "fma_rn",
                "f64",
                FmaOp(
                    Var("x", "f64"),
                    Var("y", "f64"),
                    Var("sum_rn", "f64"),
                    "f64",
                    rounding="rn",
                ),
            ),
            Store(
                "out_f32",
                Var("tid", "i32"),
                CastOp(Var("fma_rn", "f64"), "f32", rounding="rn"),
            ),
            Let("u", "u32", Load("u_in", Var("tid", "i32"), "u32")),
            Store(
                "out_clz", Var("tid", "i32"), MathCall("clz", (Var("u", "u32"),), "i32")
            ),
            Store(
                "out_ffs", Var("tid", "i32"), MathCall("ffs", (Var("u", "u32"),), "i32")
            ),
            AtomicOp(
                "exch", "flag_exch", Const(0, "i32"), Const(1, "i32"), dtype="i32"
            ),
            AtomicOp("and", "mask_and", Const(0, "i32"), Var("u", "u32"), dtype="u32"),
            DeclVar("prev", "i32", Const(0, "i32")),
            AtomicOp(
                "cas",
                "lock_cas",
                Const(0, "i32"),
                BinaryOp("+", Var("tid", "i32"), Const(1, "i32"), "i32"),
                dst="prev",
                dtype="i32",
                compare=Const(0, "i32"),
            ),
            Store("cas_prev", Var("tid", "i32"), Var("prev", "i32")),
        ),
        launch_bounds=(64,),
        workgroup_size=(64, 1, 1),
    )

    k_subgroup = KernelFunc(
        name="subgroup_vote_scan_shfl_up",
        params=(
            BufferParam("vals", "i32", readonly=True),
            BufferParam("out_inc32", "i32"),
            BufferParam("out_exc32", "i32"),
            BufferParam("out_inc8", "i32"),
            BufferParam("out_exc8", "i32"),
            BufferParam("out_up8", "i32"),
            BufferParam("out_any32", "i32"),
            BufferParam("out_all32", "i32"),
            BufferParam("out_any8", "i32"),
            BufferParam("out_all8", "i32"),
            BufferParam("out_ballot", "u32"),
        ),
        body=(
            Let("tid", "i32", IntrinsicIdx("global_id", 0, "i32")),
            Let("v", "i32", Load("vals", Var("tid", "i32"), "i32")),
            Let("pos", "bool", BinaryOp(">", Var("v", "i32"), Const(0, "i32"), "bool")),
            DeclVar("inc32", "i32", Const(0, "i32")),
            DeclVar("exc32", "i32", Const(0, "i32")),
            DeclVar("inc8", "i32", Const(0, "i32")),
            DeclVar("exc8", "i32", Const(0, "i32")),
            DeclVar("up8", "i32", Const(0, "i32")),
            DeclVar("v_any32", "bool", Const(False, "bool")),
            DeclVar("v_all32", "bool", Const(False, "bool")),
            DeclVar("v_any8", "bool", Const(False, "bool")),
            DeclVar("v_all8", "bool", Const(False, "bool")),
            DeclVar("bmask", "u32", Const(0, "u32")),
            WarpScan("inclusive_sum", "v", "inc32", width=32, dtype="i32"),
            WarpScan("exclusive_sum", "v", "exc32", width=32, dtype="i32"),
            WarpScan("inclusive_sum", "v", "inc8", width=8, dtype="i32"),
            WarpScan("exclusive_sum", "v", "exc8", width=8, dtype="i32"),
            WarpShuffle(
                "up", "up8", Var("v", "i32"), Const(1, "i32"), width=8, dtype="i32"
            ),
            WarpVote("any", "v_any32", Var("pos", "bool"), width=32),
            WarpVote("all", "v_all32", Var("pos", "bool"), width=32),
            WarpVote("any", "v_any8", Var("pos", "bool"), width=8),
            WarpVote("all", "v_all8", Var("pos", "bool"), width=8),
            WarpBallot("bmask", Var("pos", "bool"), width=32),
            Store("out_inc32", Var("tid", "i32"), Var("inc32", "i32")),
            Store("out_exc32", Var("tid", "i32"), Var("exc32", "i32")),
            Store("out_inc8", Var("tid", "i32"), Var("inc8", "i32")),
            Store("out_exc8", Var("tid", "i32"), Var("exc8", "i32")),
            Store("out_up8", Var("tid", "i32"), Var("up8", "i32")),
            Store(
                "out_any32", Var("tid", "i32"), CastOp(Var("v_any32", "bool"), "i32")
            ),
            Store(
                "out_all32", Var("tid", "i32"), CastOp(Var("v_all32", "bool"), "i32")
            ),
            Store("out_any8", Var("tid", "i32"), CastOp(Var("v_any8", "bool"), "i32")),
            Store("out_all8", Var("tid", "i32"), CastOp(Var("v_all8", "bool"), "i32")),
            Store("out_ballot", Var("tid", "i32"), Var("bmask", "u32")),
        ),
        grid_dims=(Const(1, "i32"), Const(1, "i32"), Const(1, "i32")),
        workgroup_size=(32, 1, 1),
    )
    return LowIrModule(kernels=(k_atomics_bits, k_subgroup))


def test_complete_hw_primitives_all_five_targets_and_metal_compile(
    tmp_path: Path,
) -> None:
    """Verify exch/and/cas, WarpVote, WarpScan, shfl_up, clz/ffs, rounding='rn' on all 5 targets."""
    mod = _build_complete_hw_primitives_module()

    art_cuda = compile_low_ir_for_target(mod, "cuda")
    assert "__dmul_rn(" in art_cuda.source
    assert "__dadd_rn(" in art_cuda.source
    assert "__fma_rn(" in art_cuda.source
    assert "__double2float_rn(" in art_cuda.source
    assert "__clz(" in art_cuda.source
    assert "__ffs(" in art_cuda.source
    assert "atomicExch(" in art_cuda.source
    assert "atomicAnd(" in art_cuda.source
    assert "atomicCAS(" in art_cuda.source
    assert "__shfl_up_sync(" in art_cuda.source
    assert "__any_sync(" in art_cuda.source
    assert "__all_sync(" in art_cuda.source

    art_hip64 = compile_low_ir_for_target(
        mod, "hip", capabilities=AMD_MI300X_CAPABILITIES
    )
    assert "__dmul_rn(" in art_hip64.source
    assert "atomicExch(" in art_hip64.source
    assert "atomicAnd(" in art_hip64.source
    assert "atomicCAS(" in art_hip64.source
    assert "__shfl_up(" in art_hip64.source
    assert "__clz(" in art_hip64.source
    assert "__ffs(" in art_hip64.source

    art_hip32 = compile_low_ir_for_target(
        mod, "hip", capabilities=AMD_RDNA3_CAPABILITIES
    )
    assert "__shfl_up(" in art_hip32.source

    art_metal = compile_low_ir_for_target(
        mod, "metal", capabilities=APPLE_M3_CAPABILITIES
    )
    assert "atomic_exchange_explicit(" in art_metal.source
    assert "atomic_fetch_and_explicit(" in art_metal.source
    assert "atomic_compare_exchange_weak_explicit(" in art_metal.source
    assert "simd_any(" in art_metal.source
    assert "simd_all(" in art_metal.source
    assert "simd_shuffle_up(" in art_metal.source
    assert "simd_prefix_inclusive_sum(" in art_metal.source
    assert "simd_prefix_exclusive_sum(" in art_metal.source
    assert "clz(" in art_metal.source
    assert "ctz(" in art_metal.source

    art_wgsl = compile_low_ir_for_target(mod, "wgsl")
    assert "countLeadingZeros(" in art_wgsl.source
    assert "countTrailingZeros(" in art_wgsl.source

    # Dual CUDA + HIP header compiles cleanly on host C++17
    dual_hdr = emit_low_ir_dual_header(mod, namespace="test_ns::complete_hw")
    cxx = shutil.which("c++") or shutil.which("g++")
    if cxx is not None:
        hdr_p = tmp_path / "complete_dual.hpp"
        hdr_p.write_text(dual_hdr, encoding="utf-8")
        tu_p = tmp_path / "check_complete_dual.cpp"
        tu_p.write_text('#include "complete_dual.hpp"\nint main() { return 0; }\n')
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
        assert res.returncode == 0, f"Dual header compile failed:\n{res.stderr}"

    # Real Apple Metal shader compilation on macOS runners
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
            msl_p = tmp_path / "complete_hw.metal"
            air_p = tmp_path / "complete_hw.air"
            msl_p.write_text(art_metal.source, encoding="utf-8")
            mres = subprocess.run(
                [xcrun, "-sdk", "macosx", "metal", "-c", str(msl_p), "-o", str(air_p)],
                check=False,
                capture_output=True,
                text=True,
            )
            assert mres.returncode == 0, f"Metal compile failed:\n{mres.stderr}"


def test_rounding_rn_prevents_fma_contraction_and_preserves_fp32_lowering() -> None:
    """Verify rounding='rn' blocks FMA contraction & zero-folding and survives FP32 lowering."""
    k = KernelFunc(
        name="rn_guard",
        params=(
            BufferParam("a", "f64", readonly=True),
            BufferParam("b", "f64", readonly=True),
            BufferParam("c", "f64", readonly=True),
            BufferParam("out_rn", "f64"),
            BufferParam("out_def", "f64"),
        ),
        body=(
            Let("tid", "i32", IntrinsicIdx("global_id", 0, "i32")),
            Let("va", "f64", Load("a", Var("tid", "i32"), "f64")),
            Let("vb", "f64", Load("b", Var("tid", "i32"), "f64")),
            Let("vc", "f64", Load("c", Var("tid", "i32"), "f64")),
            # Must NOT contract into FmaOp and must NOT fold away +0.0 (preserves signed zero).
            Let(
                "rn_val",
                "f64",
                BinaryOp(
                    "+",
                    BinaryOp(
                        "+",
                        Const(0.0, "f64"),
                        BinaryOp(
                            "*",
                            Var("va", "f64"),
                            Var("vb", "f64"),
                            "f64",
                            rounding="rn",
                        ),
                        "f64",
                        rounding="rn",
                    ),
                    Var("vc", "f64"),
                    "f64",
                    rounding="rn",
                ),
            ),
            # Default rounding SHOULD contract into FmaOp.
            Let(
                "def_val",
                "f64",
                BinaryOp(
                    "+",
                    BinaryOp("*", Var("va", "f64"), Var("vb", "f64"), "f64"),
                    Var("vc", "f64"),
                    "f64",
                ),
            ),
            Store("out_rn", Var("tid", "i32"), Var("rn_val", "f64")),
            Store("out_def", Var("tid", "i32"), Var("def_val", "f64")),
        ),
        workgroup_size=(128, 1, 1),
    )
    opt_k, stats = optimize_kernel(k)
    assert stats.fmas_contracted == 1
    cu_f64 = emit_cuda_kernel(opt_k)
    assert "__dmul_rn(" in cu_f64
    assert "__dadd_rn(0.0," in cu_f64
    assert "fma(" in cu_f64

    k_f32, _ = lower_fp64_to_fp32(opt_k)
    cu_f32 = emit_cuda_kernel(k_f32)
    assert "__fmul_rn(" in cu_f32
    assert "__fadd_rn(0.0f," in cu_f32
    assert "fmaf(" in cu_f32


def test_verifier_rejects_invalid_atomic_cas_vote_scan() -> None:
    """Verify strict structural checks on AtomicOp('cas'), WarpVote, and WarpScan."""
    # CAS without compare
    k_bad_cas = KernelFunc(
        name="bad_cas",
        params=(BufferParam("buf", "i32"),),
        body=(AtomicOp("cas", "buf", Const(0, "i32"), Const(1, "i32"), dtype="i32"),),
    )
    with pytest.raises(LowIrVerificationError, match="requires compare"):
        verify_kernel(k_bad_cas)

    # Non-CAS with compare
    k_bad_exch = KernelFunc(
        name="bad_exch",
        params=(BufferParam("buf", "i32"),),
        body=(
            AtomicOp(
                "exch",
                "buf",
                Const(0, "i32"),
                Const(1, "i32"),
                dtype="i32",
                compare=Const(0, "i32"),
            ),
        ),
    )
    with pytest.raises(LowIrVerificationError, match="must not set compare"):
        verify_kernel(k_bad_exch)

    # WarpVote invalid width
    k_bad_vote = KernelFunc(
        name="bad_vote",
        params=(),
        body=(
            DeclVar("v", "bool", Const(False, "bool")),
            WarpVote("any", "v", Const(True, "bool"), width=3),
        ),
    )
    with pytest.raises(LowIrVerificationError, match="invalid WarpVote width"):
        verify_kernel(k_bad_vote)

    # WarpScan undeclared src
    k_bad_scan = KernelFunc(
        name="bad_scan",
        params=(),
        body=(
            DeclVar("dst", "i32", Const(0, "i32")),
            WarpScan("inclusive_sum", "missing_src", "dst", width=32, dtype="i32"),
        ),
    )
    with pytest.raises(LowIrVerificationError, match="WarpScan source"):
        verify_kernel(k_bad_scan)


def test_cpu_spmd_executes_warp_primitives_and_atomics_accurately(
    tmp_path: Path,
) -> None:
    """Compile and execute CPU C++17 SPMD kernels with WarpBallot/Vote/Shuffle/Scan & atomics."""
    cxx = shutil.which("c++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No C++17 compiler available")
        return

    mod = _build_complete_hw_primitives_module()
    art_cpp = compile_low_ir_for_target(mod, "cpp", emit_launch_wrappers=False)

    src_p = tmp_path / "hw_prims_cpu.cpp"
    src_p.write_text(
        art_cpp.source
        + r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>

int main() {
  // 1. Test atomics_bits_and_rn (n=4, 1D grid launch)
  std::vector<double> xs = {1.5, 2.0, -3.0, 4.0};
  std::vector<double> ys = {2.0, 3.0, 0.5, 1.25};
  std::vector<double> zs = {0.25, 1.0, 2.0, -1.0};
  std::vector<uint32_t> u_in = {0u, 1u, 8u, 0x80000000u};
  std::vector<float> out_f32(4, 0.0f);
  std::vector<int32_t> out_clz(4, -1);
  std::vector<int32_t> out_ffs(4, -1);
  int32_t flag_exch = 0;
  uint32_t mask_and = 0xFFFFFFFFu;
  int32_t lock_cas = 0;
  std::vector<int32_t> cas_prev(4, -1);

  atomics_bits_and_rn(
      4, xs.data(), ys.data(), zs.data(), u_in.data(),
      out_f32.data(), out_clz.data(), out_ffs.data(),
      &flag_exch, &mask_and, &lock_cas, cas_prev.data());

  assert(out_clz[0] == 32);
  assert(out_clz[1] == 31);
  assert(out_clz[2] == 28);
  assert(out_clz[3] == 0);
  assert(out_ffs[0] == 0);
  assert(out_ffs[1] == 1);
  assert(out_ffs[2] == 4);
  assert(out_ffs[3] == 32);
  assert(flag_exch == 1);
  assert(mask_and == 0u);  // bitwise AND with 0u -> 0u
  assert(lock_cas >= 1 && lock_cas <= 4);
  int cas_winners = 0;
  for (int i = 0; i < 4; ++i) {
    if (cas_prev[i] == 0) ++cas_winners;
  }
  assert(cas_winners == 1);
  // out_f32[0] = fma(1.5, 2.0, (1.5*2.0 + 0.25)) = 3.0 + 3.25 = 6.25
  assert(std::fabs(out_f32[0] - 6.25f) < 1e-6f);

  // 2. Test subgroup_vote_scan_shfl_up (32 lanes in 1 CTA)
  // Subwarp 0 (lanes 0..7): all positive (1..8) -> any8=1, all8=1
  // Subwarp 1 (lanes 8..15): all 0 -> any8=0, all8=0
  // Subwarp 2 (lanes 16..23): lane 16 is 5, rest 0 -> any8=1, all8=0
  // Subwarp 3 (lanes 24..31): all 1 -> any8=1, all8=1
  std::vector<int32_t> vals(32, 0);
  for (int i = 0; i < 8; ++i) vals[i] = i + 1;
  vals[16] = 5;
  for (int i = 24; i < 32; ++i) vals[i] = 1;

  std::vector<int32_t> inc32(32), exc32(32), inc8(32), exc8(32), up8(32);
  std::vector<int32_t> any32(32), all32(32), any8(32), all8(32);
  std::vector<uint32_t> ballot(32);

  subgroup_vote_scan_shfl_up(
      vals.data(), inc32.data(), exc32.data(), inc8.data(), exc8.data(),
      up8.data(), any32.data(), all32.data(), any8.data(), all8.data(),
      ballot.data());

  int32_t run32 = 0;
  uint32_t expected_mask = 0u;
  for (int i = 0; i < 32; ++i) {
    if (vals[i] > 0) expected_mask |= (1u << i);
  }
  for (int i = 0; i < 32; ++i) {
    assert(exc32[i] == run32);
    run32 += vals[i];
    assert(inc32[i] == run32);
    assert(any32[i] == 1);
    assert(all32[i] == 0);
    assert(ballot[i] == expected_mask);
  }
  // Subwarp-8 scans and votes
  for (int g = 0; g < 4; ++g) {
    int32_t run8 = 0;
    for (int l = 0; l < 8; ++l) {
      int idx = g * 8 + l;
      assert(exc8[idx] == run8);
      run8 += vals[idx];
      assert(inc8[idx] == run8);
      int32_t exp_up = (l == 0) ? vals[idx] : vals[idx - 1];
      assert(up8[idx] == exp_up);
    }
  }
  assert(any8[0] == 1 && all8[0] == 1);
  assert(any8[8] == 0 && all8[8] == 0);
  assert(any8[16] == 1 && all8[16] == 0);
  assert(any8[24] == 1 && all8[24] == 1);
  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "hw_prims_cpu"
    res = subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(src_p),
            "-o",
            str(exe),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, (
        f"CPU SPMD compile failed:\n{res.stderr}\nSource:\n{art_cpp.source}"
    )
    run = subprocess.run([str(exe)], check=False, capture_output=True, text=True)
    assert run.returncode == 0, f"CPU SPMD execution failed:\n{run.stderr}"


def test_runtime_aot_cuda_low_ir_helpers_verify() -> None:
    """Verify all 13 runtime_aot_cuda helper kernels + ordered_outer_sum pass low_ir verification."""
    for scalar_type, exp_mul, exp_add in (
        ("double", "__dmul_rn(", "__dadd_rn("),
        ("float", "__fmul_rn(", "__fadd_rn("),
    ):
        helpers = build_aot_helper_kernels(scalar_type)
        assert len(helpers) == 13
        by_name = {}
        for k in helpers:
            verify_kernel(k)
            by_name[k.name] = emit_cuda_kernel(k, static_linkage=True)
        assert "atomicExch(" in by_name["audit_finite_kernel"]
        assert (
            "static __global__ void transpose_32x32_batched_kernel("
            in by_name["transpose_32x32_batched_kernel"]
        )
        assert "__shfl_down_sync(" in by_name["reduce_trailing_sum_kernel"]

        outer_src = emit_ordered_outer_sum_cuda_kernel(
            "outer_test",
            (3, 1, 4, 2),
            {0: "aux", 1: "v", 2: "v", 3: "v", 4: "v"},
            ("v", "aux"),
            scalar_type,
        )
        assert exp_mul in outer_src
        assert exp_add in outer_src
        assert "static __global__ void outer_test(" in outer_src


def test_metal_subwarp_shuffle_and_df64_dynamic_shared_buffer(
    tmp_path: Path,
) -> None:
    """Verify sub-warp Metal simd_shuffle lane-base masking and df64 dynamic SharedBuffer."""
    from generative_compiler.low_ir.target_backend import APPLE_M3_DF64_CAPABILITIES

    k_subwarp = KernelFunc(
        name="subwarp8_shfl_and_ballot",
        params=(
            BufferParam("src", "f32", readonly=True),
            BufferParam("dst", "f32", readonly=False),
            BufferParam("masks", "u32", readonly=False),
            ScalarParam("n", "i32"),
        ),
        body=(
            Let("tid", "i32", IntrinsicIdx("global_id", 0, "i32")),
            IfStmt(
                BinaryOp(">=", Var("tid", "i32"), Var("n", "i32"), "bool"),
                (ReturnStmt(),),
            ),
            Let("v", "f32", Load("src", Var("tid", "i32"), "f32")),
            DeclVar("v0", "f32", Const(0.0, "f32")),
            WarpShuffle(
                "idx", "v0", Var("v", "f32"), Const(0, "i32"), width=8, dtype="f32"
            ),
            DeclVar("vd", "f32", Const(0.0, "f32")),
            WarpShuffle(
                "down", "vd", Var("v", "f32"), Const(2, "i32"), width=8, dtype="f32"
            ),
            DeclVar("vu", "f32", Const(0.0, "f32")),
            WarpShuffle(
                "up", "vu", Var("v", "f32"), Const(1, "i32"), width=8, dtype="f32"
            ),
            DeclVar("vx", "f32", Const(0.0, "f32")),
            WarpShuffle(
                "xor", "vx", Var("v", "f32"), Const(4, "i32"), width=8, dtype="f32"
            ),
            DeclVar("m8", "u32", Const(0, "u32")),
            WarpBallot(
                "m8", BinaryOp(">", Var("v", "f32"), Const(0.0, "f32"), "bool"), width=8
            ),
            Store(
                "dst",
                Var("tid", "i32"),
                BinaryOp(
                    "+",
                    BinaryOp("+", Var("v0", "f32"), Var("vd", "f32"), "f32"),
                    BinaryOp("+", Var("vu", "f32"), Var("vx", "f32"), "f32"),
                    "f32",
                ),
            ),
            Store("masks", Var("tid", "i32"), Var("m8", "u32")),
        ),
        workgroup_size=(128, 1, 1),
    )
    art_sw = compile_low_ir_for_target(
        LowIrModule(kernels=(k_subwarp,)), "metal", capabilities=APPLE_M3_CAPABILITIES
    )
    assert "((_tid3.x & 31u) & ~(8u - 1u))" in art_sw.source
    assert (
        "simd_shuffle(v, static_cast<ushort>(((_tid3.x & 31u) & ~(8u - 1u))"
        in art_sw.source
    )
    assert "(((_tid3.x & (8u - 1u)) + static_cast<uint>(2)) < 8u)" in art_sw.source
    assert "((_tid3.x & (8u - 1u)) >= static_cast<uint>(1))" in art_sw.source
    assert (
        "simd_shuffle_xor(v, static_cast<ushort>(static_cast<uint>(4) & (8u - 1u)))"
        in art_sw.source
    )

    k_dyn_df64 = KernelFunc(
        name="dyn_smem_df64_copy",
        params=(
            BufferParam("src", "f64", readonly=True),
            BufferParam("dst", "f64", readonly=False),
            ScalarParam("n", "i32"),
        ),
        shared_buffers=(SharedBuffer("sm_dyn", "f64", dynamic=True),),
        body=(
            Let("t", "i32", IntrinsicIdx("thread_id", 0, "i32")),
            IfStmt(
                BinaryOp("<", Var("t", "i32"), Var("n", "i32"), "bool"),
                (
                    Store(
                        "sm_dyn",
                        Var("t", "i32"),
                        Load("src", Var("t", "i32"), "f64"),
                        memspace="shared",
                    ),
                    Store(
                        "dst",
                        Var("t", "i32"),
                        Load("sm_dyn", Var("t", "i32"), "f64", memspace="shared"),
                    ),
                ),
            ),
        ),
        workgroup_size=(64, 1, 1),
    )
    art_df64 = compile_low_ir_for_target(
        LowIrModule(kernels=(k_dyn_df64,)),
        "metal",
        capabilities=APPLE_M3_DF64_CAPABILITIES,
    )
    assert "threadgroup float* sm_dyn [[threadgroup(0)]]" in art_df64.source

    if sys.platform == "darwin" and shutil.which("xcrun") is not None:
        xcrun = shutil.which("xcrun")
        assert xcrun is not None
        for tag, src in (("subwarp", art_sw.source), ("dyn_df64", art_df64.source)):
            msl = tmp_path / f"{tag}.metal"
            air = tmp_path / f"{tag}.air"
            msl.write_text(src, encoding="utf-8")
            res = subprocess.run(
                [xcrun, "-sdk", "macosx", "metal", "-c", str(msl), "-o", str(air)],
                check=False,
                capture_output=True,
                text=True,
            )
            assert res.returncode == 0, f"Metal compile ({tag}) failed:\n{res.stderr}"


def test_metal_threadsafe_f32_and_int_atomics(tmp_path: Path) -> None:
    """Verify Metal AtomicAdd and AtomicOp emit thread-safe atomic intrinsics/CAS (not raw +=)."""
    from generative_compiler.low_ir.target_backend import (
        APPLE_M3_CAPABILITIES,
        split_gpu_dual_header,
    )

    k_atom = KernelFunc(
        name="metal_atomics_smoke",
        params=(
            BufferParam("f_out", "f32", readonly=False),
            BufferParam("i_out", "i32", readonly=False),
            BufferParam("u_out", "u32", readonly=False),
            ScalarParam("n", "i32"),
        ),
        shared_buffers=(SharedBuffer("sm_f", "f32", 32),),
        body=(
            Let("tid", "i32", IntrinsicIdx("global_id", 0, "i32")),
            Let("lid", "i32", IntrinsicIdx("thread_id", 0, "i32")),
            IfStmt(
                BinaryOp(">=", Var("tid", "i32"), Var("n", "i32"), "bool"),
                (ReturnStmt(),),
            ),
            AtomicAdd("f_out", Const(0, "i32"), Const(1.5, "f32")),
            AtomicAdd("i_out", Const(0, "i32"), Const(1, "i32")),
            AtomicAdd("u_out", Const(0, "i32"), Const(2, "u32")),
            DeclVar("prev_f", "f32", Const(0.0, "f32")),
            AtomicOp(
                "add",
                "sm_f",
                BinaryOp("&", Var("lid", "i32"), Const(31, "i32"), "i32"),
                Const(0.25, "f32"),
                dst="prev_f",
                dtype="f32",
                memspace="shared",
            ),
            AtomicOp(
                "max",
                "f_out",
                Const(1, "i32"),
                Var("prev_f", "f32"),
                dtype="f32",
            ),
            AtomicOp(
                "cas",
                "f_out",
                Const(2, "i32"),
                Const(3.0, "f32"),
                dtype="f32",
                compare=Const(0.0, "f32"),
            ),
        ),
        workgroup_size=(64, 1, 1),
    )
    art = compile_low_ir_for_target(
        LowIrModule(kernels=(k_atom,)), "metal", capabilities=APPLE_M3_CAPABILITIES
    )
    assert "_gc_atomic_add_f32(&f_out[0], 1.5f);" in art.source
    assert "_gc_atomic_add_f32(&sm_f[" in art.source
    assert "_gc_atomic_max_f32(&f_out[1], prev_f);" in art.source
    assert "_gc_atomic_cas_f32(&f_out[2], 0.0f, 3.0f);" in art.source
    assert "atomic_fetch_add_explicit((device atomic<int>*)(&i_out[0]), 1" in art.source
    assert (
        "atomic_fetch_add_explicit((device atomic<uint>*)(&u_out[0]), 2u" in art.source
    )
    assert "f_out[0] +=" not in art.source

    if sys.platform == "darwin" and shutil.which("xcrun") is not None:
        xcrun = shutil.which("xcrun")
        assert xcrun is not None
        msl = tmp_path / "atomics.metal"
        air = tmp_path / "atomics.air"
        msl.write_text(art.source, encoding="utf-8")
        res = subprocess.run(
            [xcrun, "-sdk", "macosx", "metal", "-c", str(msl), "-o", str(air)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"Metal atomics compile failed:\n{res.stderr}"

    # Verify split_gpu_dual_header produces warning-free device TU + pure C++17 host header.
    dual_hdr = emit_low_ir_dual_header(
        LowIrModule(kernels=(k_atom,)), namespace="demo::compiled"
    )
    host_hdr, dev_tu = split_gpu_dual_header(
        dual_hdr,
        namespace="demo::compiled",
        cuda_macro="DEMO_HAS_CUDA",
        hip_macro="DEMO_HAS_HIP",
    )
    assert "#pragma once" not in dev_tu
    assert "cudaError_t launch_metal_atomics_smoke(" in dev_tu
    assert "inline cudaError_t launch_metal_atomics_smoke(" not in dev_tu
    assert (
        "#if (defined(DEMO_HAS_CUDA) || defined(DEMO_HAS_HIP)) "
        "&& !defined(__CUDACC__) && !defined(__HIPCC__)" in host_hdr
    )
    assert "cudaError_t launch_metal_atomics_smoke(" in host_hdr

    # Pure-HIP split must never leak cuda_runtime.h into the host header.
    hip_hdr = emit_low_ir_dual_header(
        LowIrModule(kernels=(k_atom,)), namespace="demo::compiled", device_target="hip"
    )
    hip_host, hip_dev = split_gpu_dual_header(
        hip_hdr, namespace="demo::compiled", hip_macro="DEMO_HAS_HIP"
    )
    assert "<cuda_runtime.h>" not in hip_host
    assert "<hip/hip_runtime.h>" in hip_host
    assert "hipError_t launch_metal_atomics_smoke(" in hip_host
    assert "#pragma once" not in hip_dev

    cxx = shutil.which("c++") or shutil.which("g++")
    if cxx is not None:
        hdr_path = tmp_path / "demo_atomics.cuh"
        src_path = tmp_path / "host_check.cpp"
        hdr_path.write_text(host_hdr, encoding="utf-8")
        src_path.write_text(
            '#include "demo_atomics.cuh"\nint main() { return 0; }\n',
            encoding="utf-8",
        )
        comp = subprocess.run(
            [cxx, "-std=c++17", "-fsyntax-only", "-Wall", "-Wextra", str(src_path)],
            check=False,
            capture_output=True,
            text=True,
        )
        assert comp.returncode == 0, f"Host C++17 check failed:\n{comp.stderr}"
