"""Multi-target CUDA / AMD ROCm HIP / C++17 header tests for all 7 tensor codegen emitters."""

from __future__ import annotations

import shutil
import subprocess
from fractions import Fraction
from typing import TYPE_CHECKING

import pytest
from generative_compiler.tensor._cuda_spatial_prelude import (
    DeviceGuardTarget,
    emit_spatial_prelude,
)
from generative_compiler.tensor.constraint_kernel import (
    ConstraintSuiteSpec,
    emit_constraint_header,
)
from generative_compiler.tensor.dense_fourier_pair import (
    DenseCrossPairSpec,
    FourierGramSpec,
    emit_dense_fourier_pair_header,
)
from generative_compiler.tensor.frame_pullback import (
    FrameModeSpec,
    FramePullbackSpec,
    emit_frame_pullback_header,
)
from generative_compiler.tensor.indexed_kernel import (
    IndexedStencilSpec,
    emit_indexed_stencil_header,
)
from generative_compiler.tensor.ir import (
    add,
    constant,
    exp,
    input_tensor,
    multiply,
    power,
)
from generative_compiler.tensor.particle_mesh import (
    ParticleMeshSpec,
    emit_particle_mesh_header,
)
from generative_compiler.tensor.periodic_spline_2d import (
    TwistSpline2DSpec,
    emit_periodic_spline_2d_header,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.rational_surrogate import emit_rat44_cpp_prelude
from generative_compiler.tensor.spatial_tile_pair import (
    CsrPairSpec,
    RadialLawSpec,
    Tile8x8PairSpec,
    emit_spatial_tile_pair_header,
)
from generative_compiler.tensor.types import TensorSpec

if TYPE_CHECKING:
    from pathlib import Path

_S_IN = TensorSpec((), dtype="float64", role="input")
_S_DIFF = TensorSpec((), dtype="float64", role="input", differentiable=True)
_S_CONST = TensorSpec((), dtype="float64", role="constant")


def _sample_indexed_spec() -> IndexedStencilSpec:
    r = input_tensor("r", _S_DIFF)
    k = input_tensor("k", _S_IN)
    r0 = input_tensor("r0", _S_IN)
    dr = add(r, r0, coefficients=(1, -1))
    val = multiply(multiply(constant(Fraction(1, 2), _S_CONST), k), multiply(dr, dr))
    return IndexedStencilSpec(
        name="spring2",
        geometry="pair_distance",
        param_names=("k", "r0"),
        objective_program=Program({"value": val}),
    )


def _sample_frame_spec() -> FramePullbackSpec:
    w1 = input_tensor("w1", _S_IN)
    mode = FrameModeSpec(
        mode_id=0,
        name="linear2",
        num_parents=2,
        offset_program=Program(
            {
                "dx": multiply(w1, input_tensor("u1_x", _S_DIFF)),
                "dy": multiply(w1, input_tensor("u1_y", _S_DIFF)),
                "dz": multiply(w1, input_tensor("u1_z", _S_DIFF)),
            }
        ),
        is_default=True,
    )
    return FramePullbackSpec(name="sites", modes=(mode,))


def _sample_radial_law() -> RadialLawSpec:
    r = input_tensor("r", _S_DIFF)
    tab0 = input_tensor("tab0", _S_IN)
    val = multiply(tab0, power(r, -1))
    return RadialLawSpec(
        name="inv_r",
        energy_program=Program({"value": val}),
    )


def _sample_dense_fourier_specs() -> tuple[
    tuple[FourierGramSpec, ...], tuple[DenseCrossPairSpec, ...]
]:
    r = input_tensor("r", _S_DIFF)
    alpha = input_tensor("param", _S_IN)
    radial = Program({"value": multiply(power(r, -1), exp(multiply(alpha, r)))})
    return (
        (FourierGramSpec(name="gram_op", radial_program=radial),),
        (DenseCrossPairSpec(name="cross_op", radial_program=radial),),
    )


def _emit_all_seven(
    device_target: DeviceGuardTarget,
) -> dict[str, str]:
    indexed_hdr, _, _ = emit_indexed_stencil_header(
        (_sample_indexed_spec(),),
        namespace="test_ns::indexed",
        symbol_prefix="t_idx",
        device_target=device_target,
    )
    pm_hdr = emit_particle_mesh_header(
        ParticleMeshSpec(precisions=("fp64", "fp32")),
        namespace="test_ns::pm",
        symbol_prefix="t_pm",
        device_target=device_target,
    )
    cons_hdr = emit_constraint_header(
        ConstraintSuiteSpec(precisions=("fp64", "fp32_local_frame")),
        namespace="test_ns::cons",
        symbol_prefix="t_cons",
        device_target=device_target,
    )
    law = _sample_radial_law()
    pair_hdr = emit_spatial_tile_pair_header(
        (
            Tile8x8PairSpec(name="tile_inv_r", law=law),
            CsrPairSpec(name="csr_inv_r", law=law),
        ),
        namespace="test_ns::pairs",
        symbol_prefix="t_pair",
        device_target=device_target,
    )
    frame_hdr = emit_frame_pullback_header(
        (_sample_frame_spec(),),
        namespace="test_ns::frames",
        symbol_prefix="t_frm",
        device_target=device_target,
    )
    spline_hdr = emit_periodic_spline_2d_header(
        (TwistSpline2DSpec(name="twist2d"),),
        namespace="test_ns::spline2d",
        symbol_prefix="t_sp2d",
        device_target=device_target,
    )
    f_specs, c_specs = _sample_dense_fourier_specs()
    dfp_hdr = emit_dense_fourier_pair_header(
        fourier_specs=f_specs,
        cross_pair_specs=c_specs,
        namespace="test_ns::dfp",
        symbol_prefix="t_dfp",
        device_target=device_target,
    )
    return {
        "indexed": indexed_hdr,
        "particle_mesh": pm_hdr,
        "constraints": cons_hdr,
        "spatial_tile_pair": pair_hdr,
        "frame_pullback": frame_hdr,
        "periodic_spline_2d": spline_hdr,
        "dense_fourier_pair": dfp_hdr,
    }


def test_all_seven_tensor_emitters_support_dual_hip_and_cuda_targets() -> None:
    """Verify all 7 tensor codegen emitters emit portable CUDA/HIP/C++17 headers."""
    dual_headers = _emit_all_seven("dual_gpu")
    hip_headers = _emit_all_seven("hip")
    cuda_headers = _emit_all_seven("cuda")

    for name, hdr in dual_headers.items():
        assert "#if defined(__HIPCC__)" in hdr, f"{name} dual missing __HIPCC__ include"
        assert "#include <hip/hip_runtime.h>" in hdr, (
            f"{name} dual missing hip_runtime.h"
        )
        assert "#elif defined(__CUDACC__)" in hdr, (
            f"{name} dual missing __CUDACC__ include"
        )
        assert "#include <cuda_runtime.h>" in hdr, f"{name} dual missing cuda_runtime.h"
        assert "#if defined(__CUDACC__) || defined(__HIPCC__)" in hdr, (
            f"{name} dual missing combined GPU guard"
        )
        assert "hipStream_t" in hdr, f"{name} dual missing hipStream_t alias"
        assert "hipGetLastError" in hdr, f"{name} dual missing hipGetLastError alias"

    for name, hdr in hip_headers.items():
        assert "#ifdef __HIPCC__" in hdr, f"{name} hip missing __HIPCC__ guard"
        assert "#include <hip/hip_runtime.h>" in hdr, (
            f"{name} hip missing hip_runtime.h"
        )
        assert "#include <cuda_runtime.h>" not in hdr, (
            f"{name} hip leaked cuda_runtime.h"
        )

    for name, hdr in cuda_headers.items():
        assert "#ifdef __CUDACC__" in hdr, f"{name} cuda missing __CUDACC__ guard"
        assert "#include <cuda_runtime.h>" in hdr, f"{name} cuda missing cuda_runtime.h"
        assert "#include <hip/hip_runtime.h>" not in hdr, (
            f"{name} cuda leaked hip_runtime.h"
        )


def test_all_seven_dual_headers_compile_cleanly_cpp17_and_hip_prelude_stub(
    tmp_path: Path,
) -> None:
    """Compile all 7 dual headers under strict C++17 and verify HIP prelude under mock HIP."""
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("No C++17 compiler available")
        return

    dual_headers = _emit_all_seven("dual_gpu")
    includes: list[str] = []
    for name, content in dual_headers.items():
        hdr_path = tmp_path / f"{name}.hpp"
        hdr_path.write_text(content, encoding="utf-8")
        includes.append(f'#include "{hdr_path.name}"')

    host_tu = tmp_path / "check_all_host.cpp"
    host_tu.write_text(
        "\n".join(includes) + "\nint main() { return 0; }\n", encoding="utf-8"
    )
    res_host = subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-fsyntax-only",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{tmp_path}",
            str(host_tu),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert res_host.returncode == 0, f"Host C++17 compile failed:\n{res_host.stderr}"

    # Verify HIP spatial prelude + Rat44 device helper parse cleanly under mock __HIPCC__.
    hip_dir = tmp_path / "hip"
    hip_dir.mkdir(exist_ok=True)
    (hip_dir / "hip_runtime.h").write_text(
        """
#pragma once
#include <cmath>
#include <cstdint>
#define __host__
#define __device__
#define __forceinline__ inline
#define __shared__ static
struct dim3 { unsigned x, y, z; };
extern dim3 threadIdx, blockIdx, blockDim, gridDim;
inline constexpr int warpSize = 64;
using hipStream_t = void*;
enum hipError_t { hipSuccess = 0, hipErrorInvalidValue = 1 };
inline hipError_t hipGetLastError() noexcept { return hipSuccess; }
inline void __syncthreads() {}
template <typename T> inline T atomicAdd(T* p, T v) { *p += v; return *p; }
inline unsigned long long int atomicCAS(unsigned long long int* p, unsigned long long int c, unsigned long long int v) { auto o = *p; if (o == c) *p = v; return o; }
inline unsigned long long int __double_as_longlong(double x) { union { double d; unsigned long long int u; } t{x}; return t.u; }
inline double __longlong_as_double(unsigned long long int x) { union { unsigned long long int u; double d; } t{x}; return t.d; }
template <typename T> inline T __shfl(T v, int, int = warpSize) { return v; }
template <typename T> inline T __shfl_down(T v, int, int = warpSize) { return v; }
template <typename T> inline T __shfl_xor(T v, int, int = warpSize) { return v; }
inline uint64_t __ballot(bool p) { return p ? 1ull : 0ull; }
""",
        encoding="utf-8",
    )
    hip_tu = tmp_path / "check_hip_prelude.cpp"
    hip_tu.write_text(
        emit_spatial_prelude(target="hip") + "\n" + emit_rat44_cpp_prelude() + "\n",
        encoding="utf-8",
    )
    res_hip = subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-fsyntax-only",
            "-Wall",
            "-Wextra",
            "-D__HIPCC__=1",
            "-D__HIP_DEVICE_COMPILE__=1",
            f"-I{tmp_path}",
            str(hip_tu),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert res_hip.returncode == 0, f"Mock HIP prelude check failed:\n{res_hip.stderr}"
