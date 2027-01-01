"""Tests for the domain-agnostic composable map-reduce loop fusion compiler."""

from __future__ import annotations

import ctypes
import ctypes.util
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from generative_compiler.tensor.fused_loop import (
    BufferBinding,
    CounterRngSpec,
    FusedLoopSpec,
    LoopStageSpec,
    ReductionSpec,
    ScalarBinding,
    compile_fused_loop_bundle,
    emit_fused_loop_header,
    fuse_loop_stages,
)
from generative_compiler.tensor.ir import (
    Node,
    add,
    constant,
    input_tensor,
    multiply,
    power,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.types import TensorSpec

_S_IN = TensorSpec((), dtype="float64", role="input")
_S_CONST = TensorSpec((), dtype="float64", role="constant")


def _in(name: str) -> Node:
    return input_tensor(name, _S_IN)


def _c(val: float | Fraction) -> Node:
    frac = val if isinstance(val, Fraction) else Fraction(str(val))
    return constant(frac, _S_CONST)


def _stage_merge_two_f32() -> LoopStageSpec:
    outs = {
        f"y_{c}": add(add(_in(f"y_{c}"), _in(f"a_{c}")), _in(f"b_{c}"))
        for c in range(3)
    }
    return LoopStageSpec(
        name="merge_two_f32",
        program=Program(outs),
        buffers=(
            BufferBinding("a", dtype="float32", components=3, access="readonly"),
            BufferBinding("b", dtype="float32", components=3, access="readonly"),
            BufferBinding("y", dtype="float64", components=3, access="readwrite"),
        ),
    )


def _stage_weighted_axpy() -> LoopStageSpec:
    step = multiply(_in("alpha"), _in("w"))
    outs = {
        f"u_{c}": add(_in(f"u_{c}"), multiply(step, _in(f"y_{c}"))) for c in range(3)
    }
    return LoopStageSpec(
        name="weighted_axpy",
        program=Program(outs),
        buffers=(
            BufferBinding(
                "w", dtype="float64", components=1, access="readonly", use_ldg=True
            ),
            BufferBinding("y", dtype="float64", components=3, access="readonly"),
            BufferBinding("u", dtype="float64", components=3, access="readwrite"),
        ),
        scalars=(ScalarBinding("alpha", dtype="float64"),),
    )


def _stage_ou_noise() -> LoopStageSpec:
    sigma = multiply(_in("c2"), power(_in("w"), Fraction(1, 2)))
    outs = {
        f"u_{c}": add(
            multiply(_in("c1"), _in(f"u_{c}")), multiply(sigma, _in(f"rng_g{c}"))
        )
        for c in range(3)
    }
    return LoopStageSpec(
        name="ou_noise",
        program=Program(outs),
        buffers=(
            BufferBinding(
                "w", dtype="float64", components=1, access="readonly", use_ldg=True
            ),
            BufferBinding("u", dtype="float64", components=3, access="readwrite"),
        ),
        scalars=(
            ScalarBinding("c1", dtype="float64"),
            ScalarBinding("c2", dtype="float64"),
        ),
        rng=CounterRngSpec(
            seed_scalar="rng_seed", counter_ptr="rng_counter", num_normals=3
        ),
    )


def _stage_quad_forms() -> LoopStageSpec:
    m_s = multiply(_in("q_scale"), _in("m"))
    u0, u1, u2 = _in("u_0"), _in("u_1"), _in("u_2")
    t0 = multiply(m_s, multiply(u0, u0))
    t1 = multiply(m_s, multiply(u1, u1))
    t2 = multiply(m_s, multiply(u2, u2))
    t3 = multiply(m_s, multiply(u0, u1))
    t4 = multiply(m_s, multiply(u0, u2))
    t5 = multiply(m_s, multiply(u1, u2))
    q_tot = multiply(_c(Fraction(1, 2)), add(add(t0, t1), t2))
    return LoopStageSpec(
        name="quad_forms",
        program=Program(
            {"q_tot": q_tot, "t0": t0, "t1": t1, "t2": t2, "t3": t3, "t4": t4, "t5": t5}
        ),
        buffers=(
            BufferBinding("m", dtype="float64", components=1, access="readonly"),
            BufferBinding("u", dtype="float64", components=3, access="readonly"),
        ),
        scalars=(ScalarBinding("q_scale", dtype="float64"),),
        reductions=(
            ReductionSpec("out_q", kind="sum", input_vars=("q_tot",)),
            ReductionSpec(
                "out_t6", kind="sum", input_vars=("t0", "t1", "t2", "t3", "t4", "t5")
            ),
        ),
    )


def _stage_drift_and_flag() -> LoopStageSpec:
    dx0 = add(_in("x_0"), _in("x_ref_0"), coefficients=(1, -1))
    dx1 = add(_in("x_1"), _in("x_ref_1"), coefficients=(1, -1))
    dx2 = add(_in("x_2"), _in("x_ref_2"), coefficients=(1, -1))
    d2 = add(add(multiply(dx0, dx0), multiply(dx1, dx1)), multiply(dx2, dx2))
    exceeded = add(d2, _in("thresh_sq"), coefficients=(1, -1))
    return LoopStageSpec(
        name="drift_flag",
        program=Program({"d2": d2, "exceeded": exceeded}),
        buffers=(
            BufferBinding("x", dtype="float64", components=3, access="readonly"),
            BufferBinding("x_ref", dtype="float64", components=3, access="readonly"),
        ),
        scalars=(ScalarBinding("thresh_sq", dtype="float64", device_override=True),),
        reductions=(
            ReductionSpec("out_max_d2", kind="max_pos", input_vars=("d2",)),
            ReductionSpec("out_flag", kind="flag_nonzero", input_vars=("exceeded",)),
        ),
        zero_on_tid0=("out_reset_zero",),
    )


def _build_fused_4stage(*, elide_y: bool = False) -> FusedLoopSpec:
    return fuse_loop_stages(
        "fused_4stage_elide" if elide_y else "fused_4stage",
        (
            _stage_merge_two_f32(),
            _stage_weighted_axpy(),
            _stage_ou_noise(),
            _stage_quad_forms(),
        ),
        elide_stores=frozenset({"y"}) if elide_y else frozenset(),
    )


def test_zero_domain_leak_and_stage_store_elision() -> None:
    """Enforce zero domain nouns in tensor/fused_loop.py and verify store elision."""
    repo_root = Path(__file__).resolve().parents[2]
    src_text = (
        repo_root / "python/generative_compiler/tensor/fused_loop.py"
    ).read_text(encoding="utf-8")
    forbidden_re = re.compile(
        r"\b(bond|bonds|bonded|dihedral|torsion|virial|amber|water|verlet|langevin|"
        r"coulomb|ewald|kinetic|thermostat|barostat|GmdBox|generativemd|kMvv2e)\b",
        re.IGNORECASE,
    )
    hits = forbidden_re.findall(src_text)
    assert not hits, f"Domain leak in tensor/fused_loop.py: {hits}"

    full = _build_fused_4stage(elide_y=False)
    elided = _build_fused_4stage(elide_y=True)
    y_full = next(b for b in full.buffers if b.name == "y")
    y_elided = next(b for b in elided.buffers if b.name == "y")
    assert y_full.access == "readwrite"
    assert y_elided.access == "readonly"
    assert "y_0" in full.output_vars
    assert "y_0" not in elided.output_vars


@pytest.mark.skipif(shutil.which("g++") is None, reason="Requires g++")
def test_emit_fused_loop_header_compiles_cleanly_cpp17(tmp_path: Path) -> None:
    """Dual header compiles cleanly with g++ -O3 -Wall -Wextra and matches NumPy oracle."""
    spec_4 = _build_fused_4stage(elide_y=False)
    spec_flag = fuse_loop_stages("drift_check", (_stage_drift_and_flag(),))
    hdr, _ = emit_fused_loop_header((spec_4, spec_flag), namespace="demo::loops")
    (tmp_path / "loops.hpp").write_text(hdr, encoding="utf-8")

    driver = tmp_path / "driver.cpp"
    driver.write_text(
        """#include "loops.hpp"
#include <cmath>

int main() {
  const double x[6] = {0.0, 0.0, 0.0, 3.0, 4.0, 0.0};
  const double xref[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  double thresh = 10.0;
  double max_d2 = 0.0;
  int32_t flag = 0;
  double z = 99.0;
  int rc = demo::loops::eval_drift_check(
      2, 0.0, &thresh, x, xref, &max_d2, &flag, &z);
  if (rc != 0) return 1;
  if (std::fabs(max_d2 - 25.0) > 1e-12) return 2;
  if (flag != 1) return 3;
  if (z != 0.0) return 4;
  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "driver"
    comp = subprocess.run(
        ["g++", "-O3", "-std=c++17", "-Wall", "-Wextra", str(driver), "-o", str(exe)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp.returncode == 0, comp.stderr
    assert comp.stderr.strip() == "", f"unexpected warnings: {comp.stderr}"
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"driver exited {run.returncode}"


def _load_cudart() -> ctypes.CDLL | None:
    candidates: list[str] = []
    found = ctypes.util.find_library("cudart")
    if found:
        candidates.append(found)
    candidates.extend(
        [
            "libcudart.so",
            "/usr/local/cuda/lib64/libcudart.so",
            "/usr/local/cuda-12.4/lib64/libcudart.so",
        ]
    )
    for cand in candidates:
        try:
            lib = ctypes.CDLL(cand)
        except OSError:
            continue
        lib.cudaGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
        lib.cudaGetDeviceCount.restype = ctypes.c_int
        lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        lib.cudaMalloc.restype = ctypes.c_int
        lib.cudaFree.argtypes = [ctypes.c_void_p]
        lib.cudaFree.restype = ctypes.c_int
        lib.cudaMemcpy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        lib.cudaMemcpy.restype = ctypes.c_int
        lib.cudaMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        lib.cudaMemset.restype = ctypes.c_int
        lib.cudaDeviceSynchronize.argtypes = []
        lib.cudaDeviceSynchronize.restype = ctypes.c_int
        return lib
    return None


def _has_cuda_device_and_nvcc() -> bool:
    if shutil.which("nvcc") is None:
        return False
    cudart = _load_cudart()
    if cudart is None:
        return False
    count = ctypes.c_int(0)
    return cudart.cudaGetDeviceCount(ctypes.byref(count)) == 0 and count.value > 0


@pytest.mark.skipif(
    not _has_cuda_device_and_nvcc() or shutil.which("g++") is None,
    reason="Requires visible CUDA GPU, nvcc, and g++",
)
def test_compiled_cuda_fused_4stage_and_drift_match_cpu_oracle_on_gpu(
    tmp_path: Path,
) -> None:
    """Verify 4-stage fused PRNG + reduction + device-override kernel on real GPU vs CPU."""
    cudart = _load_cudart()
    assert cudart is not None
    cuda_h2d = 1
    cuda_d2h = 2

    def _d_alloc(nbytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p()
        assert cudart.cudaMalloc(ctypes.byref(ptr), nbytes) == 0
        return ptr

    def _d_upload(arr: np.ndarray) -> ctypes.c_void_p:
        arr_c = np.ascontiguousarray(arr)
        ptr = _d_alloc(arr_c.nbytes)
        assert cudart.cudaMemcpy(ptr, arr_c.ctypes.data, arr_c.nbytes, cuda_h2d) == 0
        return ptr

    def _d_download(ptr: ctypes.c_void_p, out: np.ndarray) -> np.ndarray:
        assert cudart.cudaMemcpy(out.ctypes.data, ptr, out.nbytes, cuda_d2h) == 0
        return out

    spec_4 = _build_fused_4stage(elide_y=False)
    spec_flag = fuse_loop_stages("drift_check", (_stage_drift_and_flag(),))
    cpu_art = compile_fused_loop_bundle(
        (spec_4, spec_flag), tmp_path / "cpu", target="cpp", symbol_prefix="lc"
    )
    cuda_art = compile_fused_loop_bundle(
        (spec_4, spec_flag),
        tmp_path / "cuda",
        target="cuda",
        symbol_prefix="lg",
        cuda_archs=("89", "90-virtual"),
    )
    cpu_lib = ctypes.CDLL(str(cpu_art.so_path))
    gpu_lib = ctypes.CDLL(str(cuda_art.so_path))

    rng = np.random.default_rng(42)
    n = 1024
    a = rng.normal(size=(n, 3)).astype(np.float32)
    b = rng.normal(size=(n, 3)).astype(np.float32)
    y_init = rng.normal(size=(n, 3)).astype(np.float64)
    u_init = rng.normal(size=(n, 3)).astype(np.float64)
    m = rng.uniform(1.0, 16.0, size=n).astype(np.float64)
    w = (1.0 / m).astype(np.float64)
    alpha, c1, c2, q_scale = 0.0025, 0.985, 0.14, 1.0364269656262174e-4
    seed = 123456789
    counter = np.array([7], dtype=np.uint64)

    # CPU reference
    y_cpu = y_init.copy()
    u_cpu = u_init.copy()
    q_cpu = np.zeros(1, dtype=np.float64)
    t6_cpu = np.zeros(6, dtype=np.float64)
    fn_cpu = cpu_lib.lc_fused_4stage
    fn_cpu.argtypes = [
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    fn_cpu.restype = ctypes.c_int
    rc = fn_cpu(
        n,
        alpha,
        c1,
        c2,
        q_scale,
        seed,
        counter.ctypes.data,
        a.ctypes.data,
        b.ctypes.data,
        y_cpu.ctypes.data,
        w.ctypes.data,
        u_cpu.ctypes.data,
        m.ctypes.data,
        q_cpu.ctypes.data,
        t6_cpu.ctypes.data,
        None,
    )
    assert rc == 0

    # GPU execution
    d_cnt = _d_upload(counter)
    d_a = _d_upload(a)
    d_b = _d_upload(b)
    d_y = _d_upload(y_init)
    d_w = _d_upload(w)
    d_u = _d_upload(u_init)
    d_m = _d_upload(m)
    d_q = _d_alloc(8)
    d_t6 = _d_alloc(6 * 8)
    try:
        assert cudart.cudaMemset(d_q, 0, 8) == 0
        assert cudart.cudaMemset(d_t6, 0, 6 * 8) == 0
        fn_gpu = gpu_lib.lg_fused_4stage
        fn_gpu.argtypes = fn_cpu.argtypes
        fn_gpu.restype = ctypes.c_int
        rc = fn_gpu(
            n,
            alpha,
            c1,
            c2,
            q_scale,
            seed,
            d_cnt,
            d_a,
            d_b,
            d_y,
            d_w,
            d_u,
            d_m,
            d_q,
            d_t6,
            None,
        )
        assert rc == 0
        assert cudart.cudaDeviceSynchronize() == 0
        y_gpu = _d_download(d_y, np.empty_like(y_init))
        u_gpu = _d_download(d_u, np.empty_like(u_init))
        q_gpu = _d_download(d_q, np.empty(1, dtype=np.float64))
        t6_gpu = _d_download(d_t6, np.empty(6, dtype=np.float64))
        np.testing.assert_allclose(y_gpu, y_cpu, rtol=1e-13, atol=1e-13)
        # Fast FP32 __logf/__sincosf differs from libm by <= 1e-6.
        np.testing.assert_allclose(u_gpu, u_cpu, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(q_gpu, q_cpu, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(t6_gpu, t6_cpu, rtol=1e-5, atol=1e-6)
        # Check trace identity: q == 0.5 * (t0 + t1 + t2)
        assert float(q_gpu[0]) == pytest.approx(
            0.5 * float(t6_gpu[0] + t6_gpu[1] + t6_gpu[2]), rel=1e-12
        )
    finally:
        for ptr in (d_cnt, d_a, d_b, d_y, d_w, d_u, d_m, d_q, d_t6):
            cudart.cudaFree(ptr)
