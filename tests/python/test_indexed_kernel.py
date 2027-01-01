"""Tests for the domain-agnostic sparse indexed stencil compiler (TensorIR + AD -> CUDA/C++17)."""

from __future__ import annotations

import ctypes
import ctypes.util
import math
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from generative_compiler.tensor.ad_program import (
    COTANGENT_PREFIX,
    TANGENT_PREFIX,
    linearize,
    transpose_program,
)
from generative_compiler.tensor.indexed_kernel import (
    IndexedStencilSpec,
    compile_indexed_stencil_bundle,
    differentiate_stencil_ir,
    emit_indexed_stencil_header,
    emit_indexed_stencil_source,
)
from generative_compiler.tensor.interpreter import execute
from generative_compiler.tensor.ir import (
    Node,
    add,
    atan2,
    compare,
    constant,
    cos,
    divide,
    erf,
    erfc,
    exp,
    input_tensor,
    multiply,
    sin,
    where,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.types import Index, IndexSpace, TensorSpec


def _c_f64(val: float | Fraction) -> Node:
    exact = val if isinstance(val, (int, Fraction)) else Fraction.from_float(val)
    return constant(exact, TensorSpec((), dtype="float64", role="constant"))


def _pair_quadratic_spec(*, grad_sign: int = -1) -> IndexedStencilSpec:
    r = input_tensor(
        "r", TensorSpec((), dtype="float64", role="input", differentiable=True)
    )
    k = input_tensor("k", TensorSpec((), dtype="float64", role="input"))
    r0 = input_tensor("r0", TensorSpec((), dtype="float64", role="input"))
    dr = add(r, r0, coefficients=(1, -1))
    val = multiply(multiply(_c_f64(Fraction(1, 2)), k), multiply(dr, dr))
    return IndexedStencilSpec(
        name="pair_quad" if grad_sign == -1 else "pair_quad_pos",
        geometry="pair_distance",
        param_names=("k", "r0"),
        objective_program=Program({"value": val}),
        grad_sign=-1 if grad_sign == -1 else 1,
    )


def _pair_quartic_spec() -> IndexedStencilSpec:
    r = input_tensor(
        "r", TensorSpec((), dtype="float64", role="input", differentiable=True)
    )
    r0 = input_tensor("r0", TensorSpec((), dtype="float64", role="input"))
    k2 = input_tensor("k2", TensorSpec((), dtype="float64", role="input"))
    k3 = input_tensor("k3", TensorSpec((), dtype="float64", role="input"))
    k4 = input_tensor("k4", TensorSpec((), dtype="float64", role="input"))
    dr = add(r, r0, coefficients=(1, -1))
    dr2 = multiply(dr, dr)
    poly = add(k2, multiply(dr, add(k3, multiply(k4, dr))))
    return IndexedStencilSpec(
        name="pair_quartic",
        geometry="pair_distance",
        param_names=("r0", "k2", "k3", "k4"),
        objective_program=Program({"value": multiply(dr2, poly)}),
    )


def _pair_exp_well_spec() -> IndexedStencilSpec:
    r = input_tensor(
        "r", TensorSpec((), dtype="float64", role="input", differentiable=True)
    )
    d = input_tensor("d", TensorSpec((), dtype="float64", role="input"))
    a = input_tensor("a", TensorSpec((), dtype="float64", role="input"))
    r0 = input_tensor("r0", TensorSpec((), dtype="float64", role="input"))
    dr = add(r, r0, coefficients=(1, -1))
    one = constant(1, TensorSpec((), dtype="float64", role="constant"))
    u = add(
        one,
        exp(
            multiply(
                constant(-1, TensorSpec((), dtype="float64", role="constant")),
                multiply(a, dr),
            )
        ),
        coefficients=(1, -1),
    )
    return IndexedStencilSpec(
        name="pair_exp_well",
        geometry="pair_distance",
        param_names=("d", "a", "r0"),
        objective_program=Program({"value": multiply(d, multiply(u, u))}),
    )


def _triplet_pure_bend_spec() -> IndexedStencilSpec:
    theta = input_tensor(
        "theta", TensorSpec((), dtype="float64", role="input", differentiable=True)
    )
    k = input_tensor("k", TensorSpec((), dtype="float64", role="input"))
    t0 = input_tensor("t0", TensorSpec((), dtype="float64", role="input"))
    dt = add(theta, t0, coefficients=(1, -1))
    half = constant(Fraction(1, 2), TensorSpec((), dtype="float64", role="constant"))
    return IndexedStencilSpec(
        name="triplet_pure_bend",
        geometry="triplet_bend",
        param_names=("k", "t0"),
        objective_program=Program(
            {"value": multiply(multiply(half, k), multiply(dt, dt))}
        ),
    )


def _triplet_coupled_spec() -> IndexedStencilSpec:
    r1 = input_tensor(
        "r1", TensorSpec((), dtype="float64", role="input", differentiable=True)
    )
    r2 = input_tensor(
        "r2", TensorSpec((), dtype="float64", role="input", differentiable=True)
    )
    theta = input_tensor(
        "theta", TensorSpec((), dtype="float64", role="input", differentiable=True)
    )
    r10 = input_tensor("r10", TensorSpec((), dtype="float64", role="input"))
    r20 = input_tensor("r20", TensorSpec((), dtype="float64", role="input"))
    t0 = input_tensor("t0", TensorSpec((), dtype="float64", role="input"))
    k1 = input_tensor("k1", TensorSpec((), dtype="float64", role="input"))
    k2 = input_tensor("k2", TensorSpec((), dtype="float64", role="input"))
    s_rad = add(
        multiply(k1, add(r1, r10, coefficients=(1, -1))),
        multiply(k2, add(r2, r20, coefficients=(1, -1))),
    )
    dt = add(theta, t0, coefficients=(1, -1))
    return IndexedStencilSpec(
        name="triplet_coupled",
        geometry="triplet_bend",
        param_names=("r10", "r20", "t0", "k1", "k2"),
        objective_program=Program({"value": multiply(s_rad, dt)}),
    )


def _quad_cosine_spec() -> IndexedStencilSpec:
    phi = input_tensor(
        "phi", TensorSpec((), dtype="float64", role="input", differentiable=True)
    )
    k = input_tensor("k", TensorSpec((), dtype="float64", role="input"))
    n = input_tensor("n", TensorSpec((), dtype="float64", role="input"))
    phase = input_tensor("phase", TensorSpec((), dtype="float64", role="input"))
    one = constant(1, TensorSpec((), dtype="float64", role="constant"))
    arg = add(multiply(n, phi), phase, coefficients=(1, -1))
    return IndexedStencilSpec(
        name="quad_cosine",
        geometry="quad_twist",
        param_names=("k", "n", "phase"),
        objective_program=Program({"value": multiply(k, add(one, cos(arg)))}),
    )


def _quad_wrapped_quad_spec() -> IndexedStencilSpec:
    phi = input_tensor(
        "phi", TensorSpec((), dtype="float64", role="input", differentiable=True)
    )
    k = input_tensor("k", TensorSpec((), dtype="float64", role="input"))
    p0 = input_tensor("p0", TensorSpec((), dtype="float64", role="input"))
    raw = add(phi, p0, coefficients=(1, -1))
    wrapped = atan2(sin(raw), cos(raw))
    half = constant(Fraction(1, 2), TensorSpec((), dtype="float64", role="constant"))
    return IndexedStencilSpec(
        name="quad_wrapped_quad",
        geometry="quad_twist",
        param_names=("k", "p0"),
        objective_program=Program(
            {"value": multiply(multiply(half, k), multiply(wrapped, wrapped))}
        ),
    )


def _lattice_h_and_inv(
    h6: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lx, ly, lz, xy, xz, yz = (float(v) for v in h6)
    h_mat = np.array([[lx, xy, xz], [0.0, ly, yz], [0.0, 0.0, lz]], dtype=np.float64)
    hinv = np.linalg.inv(h_mat)
    hinv6 = np.array(
        [hinv[0, 0], hinv[1, 1], hinv[2, 2], hinv[0, 1], hinv[0, 2], hinv[1, 2]],
        dtype=np.float64,
    )
    return h_mat, hinv, hinv6


def _call_cpu_stencil(
    lib: ctypes.CDLL,
    sym: str,
    *,
    indices: np.ndarray,
    params: np.ndarray,
    coords: np.ndarray,
    h6: np.ndarray | None,
    hinv6: np.ndarray | None,
    periodic_mask: int,
    lattice_h12: np.ndarray | None = None,
    mixed: bool = False,
) -> tuple[float, np.ndarray, np.ndarray]:
    fn = getattr(lib, sym)
    g_dtype = np.float32 if mixed else np.float64
    g_ptr_t = ctypes.POINTER(ctypes.c_float if mixed else ctypes.c_double)
    fn.argtypes = [
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        g_ptr_t,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int

    idx_c = np.ascontiguousarray(indices, dtype=np.int32)
    params_c = np.ascontiguousarray(params, dtype=np.float64)
    coords_c = np.ascontiguousarray(coords, dtype=np.float64)
    h6_c = None if h6 is None else np.ascontiguousarray(h6, dtype=np.float64)
    hinv6_c = None if hinv6 is None else np.ascontiguousarray(hinv6, dtype=np.float64)
    h12_c = (
        None
        if lattice_h12 is None
        else np.ascontiguousarray(lattice_h12, dtype=np.float64)
    )
    out_grad = np.zeros_like(coords_c, dtype=g_dtype)
    out_val = np.zeros(1, dtype=np.float64)
    out_sym6 = np.zeros(6, dtype=np.float64)

    rc = fn(
        int(idx_c.shape[0]),
        None if h6_c is None else h6_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        None
        if hinv6_c is None
        else hinv6_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        periodic_mask,
        None
        if h12_c is None
        else h12_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        idx_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        params_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        coords_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_grad.ctypes.data_as(g_ptr_t),
        out_val.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_sym6.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        None,
    )
    assert rc == 0
    return float(out_val[0]), out_grad.astype(np.float64), out_sym6


def test_zero_domain_leak_dead_zero_pruning_and_sincos_fusion() -> None:
    """Enforce zero domain nouns in tensor/indexed_kernel & prelude, plus real IR passes."""
    repo_root = Path(__file__).resolve().parents[2]
    forbidden_re = re.compile(
        r"\b(bond|bonds|bonded|dihedral|torsion|virial|amber|water|verlet|langevin|"
        r"coulomb|ewald|GmdBox|generativemd|kMvv2e|kCoulombEvAng)\b",
        re.IGNORECASE,
    )
    for rel in (
        "python/generative_compiler/tensor/indexed_kernel.py",
        "python/generative_compiler/tensor/_cuda_spatial_prelude.py",
    ):
        src_text = (repo_root / rel).read_text(encoding="utf-8")
        hits = forbidden_re.findall(src_text)
        assert not hits, f"Domain leak in {rel}: {hits}"

    # Dead-zero AD branch pruning: pure bend prunes r1/r2; coupled stencil keeps all 3.
    pure_ir = differentiate_stencil_ir(_triplet_pure_bend_spec())
    assert pure_ir.active_grads == ("theta",)

    coupled_ir = differentiate_stencil_ir(_triplet_coupled_spec())
    assert coupled_ir.active_grads == ("r1", "r2", "theta")

    # Hardware CUDA sincos/sincosf pairing pass triggers on cosine + wrapped-twist stencils.
    cuda_src, _, n_sincos = emit_indexed_stencil_source(
        (
            _pair_quadratic_spec(),
            _triplet_pure_bend_spec(),
            _triplet_coupled_spec(),
            _quad_cosine_spec(),
            _quad_wrapped_quad_spec(),
        ),
        target="cuda",
        precisions=("fp64", "fp32_accum_fp64"),
    )
    assert n_sincos >= 4
    assert "sincos(" in cuda_src
    assert "sincosf(" in cuda_src


@pytest.mark.skipif(shutil.which("g++") is None, reason="Requires g++ for CPU AOT test")
def test_compiled_cpu_stencils_match_fd_gradients_and_affine_strain(
    tmp_path: Path,
) -> None:
    """Verify compiled CPU stencils against FD gradients, affine strain, conservation, & wrap invariance."""
    specs = (
        _pair_quadratic_spec(grad_sign=-1),
        _pair_quadratic_spec(grad_sign=1),
        _pair_quartic_spec(),
        _pair_exp_well_spec(),
        _triplet_pure_bend_spec(),
        _triplet_coupled_spec(),
        _quad_cosine_spec(),
        _quad_wrapped_quad_spec(),
    )
    art = compile_indexed_stencil_bundle(
        specs,
        tmp_path,
        target="cpp",
        precisions=("fp64", "fp32_accum_fp64"),
        symbol_prefix="t_st",
    )
    lib = ctypes.CDLL(str(art.so_path))

    h6 = np.array([12.5, 11.8, 13.1, 1.4, -0.9, 1.1], dtype=np.float64)
    h_mat, _, hinv6 = _lattice_h_and_inv(h6)
    h12 = np.concatenate([h6, hinv6]).astype(np.float64)
    rng = np.random.default_rng(20270102)
    base_coords = np.array(
        [
            [0.2, 0.3, 0.4],
            [1.6, 0.5, 0.7],
            [2.4, 1.8, 1.1],
            [3.7, 2.2, 0.3],
            [12.1, 11.5, 12.8],
            [13.4, 11.9, 13.2],
            [14.3, 13.0, 12.6],
            [15.6, 12.7, 13.7],
        ],
        dtype=np.float64,
    ) + rng.uniform(-0.08, 0.08, size=(8, 3))

    cases: list[tuple[str, int, np.ndarray, np.ndarray]] = [
        (
            "pair_quad",
            -1,
            np.array([[0, 1], [1, 2], [4, 5]], dtype=np.int32),
            np.array([[18.5, 1.45], [22.0, 1.52], [15.0, 1.38]], dtype=np.float64),
        ),
        (
            "pair_quad_pos",
            1,
            np.array([[0, 1], [4, 5]], dtype=np.int32),
            np.array([[18.5, 1.45], [15.0, 1.38]], dtype=np.float64),
        ),
        (
            "pair_quartic",
            -1,
            np.array([[0, 1], [4, 5]], dtype=np.int32),
            np.array(
                [[1.42, 14.0, -3.5, 2.2], [1.35, 11.0, -2.1, 1.7]], dtype=np.float64
            ),
        ),
        (
            "pair_exp_well",
            -1,
            np.array([[0, 1], [5, 6]], dtype=np.int32),
            np.array([[4.2, 1.9, 1.40], [3.5, 1.7, 1.48]], dtype=np.float64),
        ),
        (
            "triplet_pure_bend",
            -1,
            np.array([[0, 1, 2], [4, 5, 6]], dtype=np.int32),
            np.array([[6.4, 1.91], [5.1, 2.04]], dtype=np.float64),
        ),
        (
            "triplet_coupled",
            -1,
            np.array([[0, 1, 2], [4, 5, 6]], dtype=np.int32),
            np.array(
                [[1.45, 1.52, 1.91, 2.3, -1.7], [1.38, 1.50, 2.04, 1.8, 2.1]],
                dtype=np.float64,
            ),
        ),
        (
            "quad_cosine",
            -1,
            np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32),
            np.array(
                [[1.4, 3.0, 0.35], [0.9, 2.0, 3.141592653589793]], dtype=np.float64
            ),
        ),
        (
            "quad_wrapped_quad",
            -1,
            np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32),
            np.array([[8.5, 0.25], [6.0, -0.40]], dtype=np.float64),
        ),
    ]

    eps = 1e-6
    for name, grad_sign, idx, params in cases:
        sym64 = f"t_st_{name}_fp64"
        sym32 = f"t_st_{name}_fp32_accum_fp64"
        val, g_ana, sym6_ana = _call_cpu_stencil(
            lib,
            sym64,
            indices=idx,
            params=params,
            coords=base_coords,
            h6=h6,
            hinv6=hinv6,
            periodic_mask=7,
        )
        # lattice_h12 override matches host h6/hinv6 identically.
        val_h12, g_h12, sym6_h12 = _call_cpu_stencil(
            lib,
            sym64,
            indices=idx,
            params=params,
            coords=base_coords,
            h6=None,
            hinv6=None,
            periodic_mask=7,
            lattice_h12=h12,
        )
        assert val_h12 == pytest.approx(val, abs=1e-13)
        np.testing.assert_allclose(g_h12, g_ana, atol=1e-13)
        np.testing.assert_allclose(sym6_h12, sym6_ana, atol=1e-13)

        # Translational invariance: sum of vertex gradients == 0.
        np.testing.assert_allclose(g_ana.sum(axis=0), np.zeros(3), atol=1e-12)

        # Central finite-difference spatial gradient oracle.
        g_fd = np.zeros_like(base_coords)
        for v in range(base_coords.shape[0]):
            for d in range(3):
                xp = base_coords.copy()
                xm = base_coords.copy()
                xp[v, d] += eps
                xm[v, d] -= eps
                vp, _, _ = _call_cpu_stencil(
                    lib,
                    sym64,
                    indices=idx,
                    params=params,
                    coords=xp,
                    h6=h6,
                    hinv6=hinv6,
                    periodic_mask=7,
                )
                vm, _, _ = _call_cpu_stencil(
                    lib,
                    sym64,
                    indices=idx,
                    params=params,
                    coords=xm,
                    h6=h6,
                    hinv6=hinv6,
                    periodic_mask=7,
                )
                g_fd[v, d] = grad_sign * (vp - vm) / (2.0 * eps)
        np.testing.assert_allclose(g_ana, g_fd, rtol=1e-6, atol=1e-7, err_msg=name)

        # Affine periodic strain 6-tensor oracle (only for negative-gradient convention).
        if grad_sign == -1:
            sym6_fd = np.zeros(6, dtype=np.float64)
            pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
            for c_idx, (a, b) in enumerate(pairs):
                strain = np.zeros((3, 3), dtype=np.float64)
                strain[a, b] = eps
                if a != b:
                    strain[b, a] = eps
                fp = np.eye(3) + strain
                fm = np.eye(3) - strain

                def _strain_eval(f_mat: np.ndarray) -> float:
                    hs = f_mat @ h_mat
                    # Keep upper-triangular representation via QR rotation (invariants are SO(3)-invariant).
                    q_mat, r_mat = np.linalg.qr(hs)
                    signs = np.sign(np.diag(r_mat))
                    signs[signs == 0.0] = 1.0
                    q_mat = q_mat * signs[None, :]
                    r_mat = signs[:, None] * r_mat
                    if np.linalg.det(q_mat) < 0.0:
                        q_mat[:, 2] *= -1.0
                        r_mat[2, :] *= -1.0
                    h6_s = np.array(
                        [
                            r_mat[0, 0],
                            r_mat[1, 1],
                            r_mat[2, 2],
                            r_mat[0, 1],
                            r_mat[0, 2],
                            r_mat[1, 2],
                        ],
                        dtype=np.float64,
                    )
                    _, _, hinv6_s = _lattice_h_and_inv(h6_s)
                    coords_s = (base_coords @ f_mat.T) @ q_mat
                    v_s, _, _ = _call_cpu_stencil(
                        lib,
                        sym64,
                        indices=idx,
                        params=params,
                        coords=coords_s,
                        h6=h6_s,
                        hinv6=hinv6_s,
                        periodic_mask=7,
                    )
                    return v_s

                denom = 2.0 * eps if a == b else 4.0 * eps
                sym6_fd[c_idx] = -(_strain_eval(fp) - _strain_eval(fm)) / denom
            np.testing.assert_allclose(
                sym6_ana, sym6_fd, rtol=1e-5, atol=1e-6, err_msg=f"{name} sym6"
            )

        # Periodic lattice-image shift invariance.
        shifts = rng.integers(-2, 3, size=(base_coords.shape[0], 3))
        wrapped_coords = base_coords + shifts @ h_mat.T
        val_w, g_w, sym6_w = _call_cpu_stencil(
            lib,
            sym64,
            indices=idx,
            params=params,
            coords=wrapped_coords,
            h6=h6,
            hinv6=hinv6,
            periodic_mask=7,
        )
        assert val_w == pytest.approx(val, rel=1e-12, abs=1e-12)
        np.testing.assert_allclose(g_w, g_ana, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sym6_w, sym6_ana, rtol=1e-12, atol=1e-12)

        # Mixed-precision fp32_accum_fp64 parity.
        val_m, g_m, sym6_m = _call_cpu_stencil(
            lib,
            sym32,
            indices=idx,
            params=params,
            coords=base_coords,
            h6=h6,
            hinv6=hinv6,
            periodic_mask=7,
            mixed=True,
        )
        np.testing.assert_allclose(val_m, val, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(g_m, g_ana, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(sym6_m, sym6_ana, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(shutil.which("g++") is None, reason="Requires g++ for header test")
def test_emit_indexed_stencil_header_supports_host_step_and_eval(
    tmp_path: Path,
) -> None:
    """Dual header compiles cleanly as pure C++17 (-Wall -Wextra) with step_* TLS & eval_* APIs."""
    specs = (
        _pair_quadratic_spec(),
        _triplet_pure_bend_spec(),
        _triplet_coupled_spec(),
        _quad_cosine_spec(),
        _quad_wrapped_quad_spec(),
    )
    hdr, _, n_sc = emit_indexed_stencil_header(specs, namespace="demo::stencils")
    assert n_sc >= 4
    hdr_path = tmp_path / "stencils.hpp"
    hdr_path.write_text(hdr, encoding="utf-8")

    driver = tmp_path / "driver.cpp"
    driver.write_text(
        """#include "stencils.hpp"
#include <cmath>

int main() {
  const double h12[12] = {12.0, 12.0, 12.0, 0.0, 0.0, 0.0,
                          1.0/12.0, 1.0/12.0, 1.0/12.0, 0.0, 0.0, 0.0};
  const int32_t idx[2] = {0, 1};
  const double params[2] = {10.0, 1.5};
  const double coords[6] = {0.1, 0.2, 0.3, 12.1 + 1.8, 0.2, 0.3};
  // Test per-item zero-atomic step_* API (used inside OpenMP TLS loops).
  const auto lat = demo::stencils::make_lattice_host(nullptr, nullptr, 7, h12);
  double tls_g[6] = {};
  double val = 0.0;
  double sym6[6] = {};
  demo::stencils::step_pair_quad_fp64(0, lat, idx, params, coords, tls_g, val, sym6);
  if (std::fabs(val - 0.45) > 1e-12) return 1;
  if (std::fabs(tls_g[3] + 3.0) > 1e-12 || std::fabs(tls_g[0] - 3.0) > 1e-12) return 2;
  // Test batch eval_* API.
  double g2[6] = {}, val2 = 0.0, sym2[6] = {};
  int rc = demo::stencils::eval_pair_quad_fp64(
      1, nullptr, nullptr, 7, h12, idx, params, coords, g2, &val2, sym2);
  if (rc != 0 || std::fabs(val2 - val) > 1e-13) return 3;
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
    assert comp.stderr.strip() == "", f"unexpected compiler warnings: {comp.stderr}"
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"driver exited {run.returncode}"

    # Verify exact Euclidean Voronoi MIC on a 60-degree skewed hexagonal lattice
    # where naive fractional rounding gives |dr| ~= 7.794 instead of true 5.074.
    hex_driver = tmp_path / "hex_driver.cpp"
    hex_driver.write_text(
        """#include "stencils.hpp"
#include <cmath>

int main() {
  const double ly = 10.0 * std::sqrt(3.0) * 0.5;
  const double h6[6] = {10.0, ly, 10.0, 5.0, 0.0, 0.0};
  const double hinv6[6] = {0.1, 1.0 / ly, 0.1, -5.0 / (10.0 * ly), 0.0, 0.0};
  const int32_t idx[2] = {0, 1};
  const double params[2] = {10.0, 4.5};
  // ds = (0.45, 0.45, 0.0) -> cart = (4.5 + 2.25, 0.45*ly, 0) = (6.75, 0.45*ly, 0)
  // True Voronoi shift (-1, 0, 0) -> dr = (-3.25, 0.45*ly, 0), r = sqrt(3.25^2 + (0.45*ly)^2)
  const double coords[6] = {0.0, 0.0, 0.0, 6.75, 0.45 * ly, 0.0};
  double g[6] = {}, val = 0.0, sym6[6] = {};
  int rc = demo::stencils::eval_pair_quad_fp64(
      1, h6, hinv6, 7, nullptr, idx, params, coords, g, &val, sym6);
  const double r_ref = std::sqrt(3.25 * 3.25 + (0.45 * ly) * (0.45 * ly));
  const double val_ref = 0.5 * 10.0 * (r_ref - 4.5) * (r_ref - 4.5);
  if (rc != 0 || std::fabs(val - val_ref) > 1e-12) return 1;
  return 0;
}
""",
        encoding="utf-8",
    )
    hex_exe = tmp_path / "hex_driver"
    comp2 = subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            str(hex_driver),
            "-o",
            str(hex_exe),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp2.returncode == 0, comp2.stderr
    run2 = subprocess.run([str(hex_exe)], capture_output=True, text=True, check=False)
    assert run2.returncode == 0, f"hex_driver exited {run2.returncode}"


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
def test_compiled_cuda_stencils_match_cpu_oracle_on_gpu(tmp_path: Path) -> None:
    """Verify compiled CUDA stencils (fp64 + fp32_accum_fp64, host + d_lattice_h12) on real GPU."""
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

    specs = (
        _pair_quadratic_spec(),
        _pair_quartic_spec(),
        _pair_exp_well_spec(),
        _triplet_pure_bend_spec(),
        _triplet_coupled_spec(),
        _quad_cosine_spec(),
        _quad_wrapped_quad_spec(),
    )
    cpu_art = compile_indexed_stencil_bundle(
        specs, tmp_path / "cpu", target="cpp", precisions=("fp64",), symbol_prefix="sc"
    )
    cuda_art = compile_indexed_stencil_bundle(
        specs,
        tmp_path / "cuda",
        target="cuda",
        precisions=("fp64", "fp32_accum_fp64"),
        symbol_prefix="sg",
        cuda_archs=("89", "90-virtual"),
    )
    assert cuda_art.sincos_fused_count >= 4
    cpu_lib = ctypes.CDLL(str(cpu_art.so_path))
    gpu_lib = ctypes.CDLL(str(cuda_art.so_path))

    h6 = np.array([12.5, 11.8, 13.1, 1.4, -0.9, 1.1], dtype=np.float64)
    _, _, hinv6 = _lattice_h_and_inv(h6)
    h12 = np.concatenate([h6, hinv6]).astype(np.float64)
    base_coords = np.array(
        [
            [0.2, 0.3, 0.4],
            [1.6, 0.5, 0.7],
            [2.4, 1.8, 1.1],
            [3.7, 2.2, 0.3],
            [12.1, 11.5, 12.8],
            [13.4, 11.9, 13.2],
            [14.3, 13.0, 12.6],
            [15.6, 12.7, 13.7],
        ],
        dtype=np.float64,
    )
    cases: list[tuple[str, np.ndarray, np.ndarray]] = [
        (
            "pair_quad",
            np.array([[0, 1], [4, 5]], dtype=np.int32),
            np.array([[18.5, 1.45], [15.0, 1.38]], dtype=np.float64),
        ),
        (
            "pair_quartic",
            np.array([[0, 1], [4, 5]], dtype=np.int32),
            np.array(
                [[1.42, 14.0, -3.5, 2.2], [1.35, 11.0, -2.1, 1.7]], dtype=np.float64
            ),
        ),
        (
            "pair_exp_well",
            np.array([[0, 1], [5, 6]], dtype=np.int32),
            np.array([[4.2, 1.9, 1.40], [3.5, 1.7, 1.48]], dtype=np.float64),
        ),
        (
            "triplet_pure_bend",
            np.array([[0, 1, 2], [4, 5, 6]], dtype=np.int32),
            np.array([[6.4, 1.91], [5.1, 2.04]], dtype=np.float64),
        ),
        (
            "triplet_coupled",
            np.array([[0, 1, 2], [4, 5, 6]], dtype=np.int32),
            np.array(
                [[1.45, 1.52, 1.91, 2.3, -1.7], [1.38, 1.50, 2.04, 1.8, 2.1]],
                dtype=np.float64,
            ),
        ),
        (
            "quad_cosine",
            np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32),
            np.array(
                [[1.4, 3.0, 0.35], [0.9, 2.0, 3.141592653589793]], dtype=np.float64
            ),
        ),
        (
            "quad_wrapped_quad",
            np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32),
            np.array([[8.5, 0.25], [6.0, -0.40]], dtype=np.float64),
        ),
    ]

    d_coords = _d_upload(base_coords)
    d_h12 = _d_upload(h12)
    d_val = _d_alloc(8)
    d_sym6 = _d_alloc(6 * 8)
    h6_c = np.ascontiguousarray(h6, dtype=np.float64)
    hinv6_c = np.ascontiguousarray(hinv6, dtype=np.float64)
    try:
        for name, idx, params in cases:
            val_ref, g_ref, sym6_ref = _call_cpu_stencil(
                cpu_lib,
                f"sc_{name}_fp64",
                indices=idx,
                params=params,
                coords=base_coords,
                h6=h6,
                hinv6=hinv6,
                periodic_mask=7,
            )
            d_idx = _d_upload(idx)
            d_params = _d_upload(params)
            try:
                for prec, g_dt, rtol, atol in (
                    ("fp64", np.float64, 1e-11, 1e-11),
                    ("fp32_accum_fp64", np.float32, 1e-4, 1e-4),
                ):
                    g_bytes = int(base_coords.size * np.dtype(g_dt).itemsize)
                    d_g = _d_alloc(g_bytes)
                    try:
                        fn = getattr(gpu_lib, f"sg_{name}_{prec}")
                        fn.argtypes = [
                            ctypes.c_int32,
                            ctypes.POINTER(ctypes.c_double),
                            ctypes.POINTER(ctypes.c_double),
                            ctypes.c_int32,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                            ctypes.c_void_p,
                        ]
                        fn.restype = ctypes.c_int
                        for mode, use_dev_lat in (
                            ("host_lattice", False),
                            ("dev_lattice", True),
                        ):
                            assert cudart.cudaMemset(d_g, 0, g_bytes) == 0
                            assert cudart.cudaMemset(d_val, 0, 8) == 0
                            assert cudart.cudaMemset(d_sym6, 0, 6 * 8) == 0
                            rc = fn(
                                int(idx.shape[0]),
                                None
                                if use_dev_lat
                                else h6_c.ctypes.data_as(
                                    ctypes.POINTER(ctypes.c_double)
                                ),
                                None
                                if use_dev_lat
                                else hinv6_c.ctypes.data_as(
                                    ctypes.POINTER(ctypes.c_double)
                                ),
                                7,
                                d_h12 if use_dev_lat else None,
                                d_idx,
                                d_params,
                                d_coords,
                                d_g,
                                d_val,
                                d_sym6,
                                None,
                            )
                            assert rc == 0
                            assert cudart.cudaDeviceSynchronize() == 0
                            val_gpu = _d_download(d_val, np.empty(1, dtype=np.float64))
                            g_gpu = _d_download(
                                d_g, np.empty(base_coords.shape, dtype=g_dt)
                            )
                            sym6_gpu = _d_download(
                                d_sym6, np.empty(6, dtype=np.float64)
                            )
                            np.testing.assert_allclose(
                                float(val_gpu[0]),
                                val_ref,
                                rtol=rtol,
                                atol=atol,
                                err_msg=f"CUDA {prec} {mode} {name} val",
                            )
                            np.testing.assert_allclose(
                                g_gpu.astype(np.float64),
                                g_ref,
                                rtol=rtol,
                                atol=atol,
                                err_msg=f"CUDA {prec} {mode} {name} grad",
                            )
                            np.testing.assert_allclose(
                                sym6_gpu,
                                sym6_ref,
                                rtol=rtol,
                                atol=atol,
                                err_msg=f"CUDA {prec} {mode} {name} sym6",
                            )
                    finally:
                        cudart.cudaFree(d_g)
            finally:
                cudart.cudaFree(d_idx)
                cudart.cudaFree(d_params)
    finally:
        cudart.cudaFree(d_coords)
        cudart.cudaFree(d_h12)
        cudart.cudaFree(d_val)
        cudart.cudaFree(d_sym6)


def test_erf_and_erfc_symbolic_ad_and_interpreter() -> None:
    """Verify erf/erfc TensorIR interpreter, JVP, and VJP match central finite differences."""
    x = input_tensor(
        "x",
        TensorSpec(
            (Index("n", IndexSpace("N", "batch", 4)),),
            dtype="float64",
            role="input",
            differentiable=True,
        ),
    )
    prog = Program({"y_erf": erf(x), "y_erfc": erfc(x)})
    xs = np.array([-1.7, -0.25, 0.0, 1.35], dtype=np.float64)
    vals = execute(prog, {"x": xs}).outputs
    np.testing.assert_allclose(
        vals["y_erf"], np.array([math.erf(v) for v in xs]), atol=1e-14
    )
    np.testing.assert_allclose(
        vals["y_erfc"], np.array([math.erfc(v) for v in xs]), atol=1e-14
    )

    # Check VJP + JVP against exact analytical derivative +/- (2/sqrt(pi)) * exp(-x^2)
    cot = np.array([0.7, -1.2, 0.5, 1.9], dtype=np.float64)
    exact_d = (2.0 / np.sqrt(np.pi)) * np.exp(-(xs * xs))
    vjp_erf = transpose_program(prog, ("y_erf",), inputs=("x",))
    vjp_erfc = transpose_program(prog, ("y_erfc",), inputs=("x",))
    g_erf = execute(
        vjp_erf.program, {"x": xs, f"{COTANGENT_PREFIX}y_erf": cot}
    ).outputs[f"{COTANGENT_PREFIX}x"]
    g_erfc = execute(
        vjp_erfc.program, {"x": xs, f"{COTANGENT_PREFIX}y_erfc": cot}
    ).outputs[f"{COTANGENT_PREFIX}x"]
    np.testing.assert_allclose(g_erf, cot * exact_d, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(g_erfc, -cot * exact_d, rtol=1e-13, atol=1e-13)

    jvp_prog = linearize(prog, ("x",))
    jvp_out = execute(jvp_prog.program, {"x": xs, f"{TANGENT_PREFIX}x": cot}).outputs
    np.testing.assert_allclose(
        jvp_out[f"{TANGENT_PREFIX}y_erf"], cot * exact_d, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        jvp_out[f"{TANGENT_PREFIX}y_erfc"], -cot * exact_d, rtol=1e-13, atol=1e-13
    )


def _screened_erf_pair_spec() -> IndexedStencilSpec:
    """Domain-agnostic screened pair potential using erf + vertex_attr_names + uniform_names."""
    r = input_tensor(
        "r", TensorSpec((), dtype="float64", role="input", differentiable=True)
    )
    w_0 = input_tensor("w_0", TensorSpec((), dtype="float64", role="input"))
    w_1 = input_tensor("w_1", TensorSpec((), dtype="float64", role="input"))
    alpha = input_tensor("alpha", TensorSpec((), dtype="float64", role="input"))
    scale = input_tensor("scale", TensorSpec((), dtype="float64", role="input"))

    ww = multiply(scale, multiply(w_0, w_1))
    ar = multiply(alpha, r)
    ar2 = multiply(ar, ar)
    # Cancellation-free small-argument polynomial for ar < 0.15; exact -ww * erf(ar) / r otherwise.
    two_over_sqrt_pi = _c_f64(2.0 / math.sqrt(math.pi))
    poly_e = add(
        _c_f64(1.0),
        multiply(
            ar2,
            add(
                _c_f64(Fraction(-1, 3)),
                multiply(
                    ar2,
                    add(
                        _c_f64(Fraction(1, 10)),
                        multiply(
                            ar2,
                            add(
                                _c_f64(Fraction(-1, 42)),
                                multiply(ar2, _c_f64(Fraction(1, 216))),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    val_small = multiply(
        _c_f64(-1.0), multiply(ww, multiply(two_over_sqrt_pi, multiply(alpha, poly_e)))
    )
    val_large = multiply(_c_f64(-1.0), divide(multiply(ww, erf(ar)), r))
    val = where(compare("less", ar, _c_f64(0.15)), val_small, val_large)
    return IndexedStencilSpec(
        name="screened_erf_pair",
        geometry="pair_distance",
        param_names=(),
        vertex_attr_names=("w",),
        uniform_names=("alpha", "scale"),
        objective_program=Program({"value": val}),
    )


def _coord_graph_anisotropic_triplet_spec() -> IndexedStencilSpec:
    """Arbitrary 3-vertex coordinate-graph stencil (pure AD over dx_1..dz_2, zero preset templates)."""
    dx1 = input_tensor(
        "dx_1", TensorSpec((), dtype="float64", role="input", differentiable=True)
    )
    dy1 = input_tensor(
        "dy_1", TensorSpec((), dtype="float64", role="input", differentiable=True)
    )
    dz1 = input_tensor(
        "dz_1", TensorSpec((), dtype="float64", role="input", differentiable=True)
    )
    dx2 = input_tensor(
        "dx_2", TensorSpec((), dtype="float64", role="input", differentiable=True)
    )
    dy2 = input_tensor(
        "dy_2", TensorSpec((), dtype="float64", role="input", differentiable=True)
    )
    dz2 = input_tensor(
        "dz_2", TensorSpec((), dtype="float64", role="input", differentiable=True)
    )
    k = input_tensor("k", TensorSpec((), dtype="float64", role="input"))
    c0 = input_tensor("c0", TensorSpec((), dtype="float64", role="input"))
    dot12 = add(add(multiply(dx1, dx2), multiply(dy1, dy2)), multiply(dz1, dz2))
    diff = add(dot12, c0, coefficients=(1, -1))
    val = multiply(_c_f64(Fraction(1, 2)), multiply(k, multiply(diff, diff)))
    return IndexedStencilSpec(
        name="coord_triplet_dot",
        geometry="coord_graph",
        coord_arity=3,
        param_names=("k", "c0"),
        objective_program=Program({"value": val}),
    )


@pytest.mark.skipif(shutil.which("g++") is None, reason="Requires g++")
def test_coord_graph_vertex_attrs_uniforms_and_fp32_to_fp64_cpu(
    tmp_path: Path,
) -> None:
    """Verify coord_graph AD, vertex_attr_names, uniform_names, and fp32_to_fp64 on CPU."""
    specs = (_screened_erf_pair_spec(), _coord_graph_anisotropic_triplet_spec())
    art = compile_indexed_stencil_bundle(
        specs,
        tmp_path,
        target="cpp",
        precisions=("fp64", "fp32_to_fp64", "fp32_accum_fp64"),
        symbol_prefix="cg",
    )
    lib = ctypes.CDLL(str(art.so_path))

    h6 = np.array([12.0, 12.0, 12.0, 0.0, 0.0, 0.0], dtype=np.float64)
    _, _, hinv6 = _lattice_h_and_inv(h6)
    coords = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.04, 1.02, 1.01],  # small r -> tests small-ar polynomial branch!
            [3.2, 2.1, 1.8],  # large r -> tests erf(ar)/r branch!
            [4.1, 3.5, 2.4],
        ],
        dtype=np.float64,
    )
    weights = np.array([0.85, -0.42, -0.60, 0.35], dtype=np.float64)
    pair_idx = np.array([[0, 1], [0, 2], [2, 3]], dtype=np.int32)
    alpha = 0.32
    scale = 14.3996

    def eval_screened(
        prec: str, x_arr: np.ndarray
    ) -> tuple[float, np.ndarray, np.ndarray]:
        fn = getattr(lib, f"cg_screened_erf_pair_{prec}")
        is_f32_grad = prec == "fp32_accum_fp64"
        g_dt = np.float32 if is_f32_grad else np.float64
        g_ptr_t = ctypes.POINTER(ctypes.c_float if is_f32_grad else ctypes.c_double)
        fn.argtypes = [
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_double,
            g_ptr_t,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_void_p,
        ]
        fn.restype = ctypes.c_int
        out_g = np.zeros_like(x_arr, dtype=g_dt)
        out_v = np.zeros(1, dtype=np.float64)
        out_s = np.zeros(6, dtype=np.float64)
        rc = fn(
            int(pair_idx.shape[0]),
            h6.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            hinv6.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            7,
            None,
            pair_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            None,
            x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            weights.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            alpha,
            scale,
            out_g.ctypes.data_as(g_ptr_t),
            out_v.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            None,
        )
        assert rc == 0
        return float(out_v[0]), out_g.astype(np.float64), out_s

    v64, g64, s64 = eval_screened("fp64", coords)
    v32_64, g32_64, s32_64 = eval_screened("fp32_to_fp64", coords)
    v32_32, g32_32, s32_32 = eval_screened("fp32_accum_fp64", coords)
    np.testing.assert_allclose(v32_64, v64, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(g32_64, g64, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(s32_64, s64, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(v32_32, v64, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(g32_32, g64, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(s32_32, s64, rtol=1e-4, atol=1e-4)

    # Central FD check on both small-ar (vertex 0,1) and large-ar (vertex 2,3)
    eps = 1e-6
    fd_g = np.zeros_like(coords)
    for a in range(coords.shape[0]):
        for c in range(3):
            xp = coords.copy()
            xm = coords.copy()
            xp[a, c] += eps
            xm[a, c] -= eps
            fd_g[a, c] = -(
                eval_screened("fp64", xp)[0] - eval_screened("fp64", xm)[0]
            ) / (2.0 * eps)
    np.testing.assert_allclose(g64, fd_g, rtol=1e-7, atol=1e-7)

    # Verify coord_graph 3-vertex anisotropic stencil against FD + translation invariance + affine strain
    tri_idx = np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int32)
    tri_params = np.array([[3.5, 0.4], [2.1, -0.3]], dtype=np.float64)
    v_cg, g_cg, s_cg = _call_cpu_stencil(
        lib,
        "cg_coord_triplet_dot_fp64",
        indices=tri_idx,
        params=tri_params,
        coords=coords,
        h6=h6,
        hinv6=hinv6,
        periodic_mask=7,
    )
    assert np.isfinite(v_cg)
    np.testing.assert_allclose(np.sum(g_cg, axis=0), 0.0, atol=1e-12)
    fd_cg = np.zeros_like(coords)
    for a in range(coords.shape[0]):
        for c in range(3):
            xp = coords.copy()
            xm = coords.copy()
            xp[a, c] += eps
            xm[a, c] -= eps
            vp, _, _ = _call_cpu_stencil(
                lib,
                "cg_coord_triplet_dot_fp64",
                indices=tri_idx,
                params=tri_params,
                coords=xp,
                h6=h6,
                hinv6=hinv6,
                periodic_mask=7,
            )
            vm, _, _ = _call_cpu_stencil(
                lib,
                "cg_coord_triplet_dot_fp64",
                indices=tri_idx,
                params=tri_params,
                coords=xm,
                h6=h6,
                hinv6=hinv6,
                periodic_mask=7,
            )
            fd_cg[a, c] = -(vp - vm) / (2.0 * eps)
    np.testing.assert_allclose(g_cg, fd_cg, rtol=1e-7, atol=1e-7)

    # Affine strain check for coord_graph stress tensor
    strain_pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    for comp, (i_ax, j_ax) in enumerate(strain_pairs):
        d_mat = np.zeros((3, 3), dtype=np.float64)
        if i_ax == j_ax:
            d_mat[i_ax, i_ax] = 1.0
        else:
            d_mat[i_ax, j_ax] = 0.5
            d_mat[j_ax, i_ax] = 0.5
        e_p = np.eye(3) + eps * d_mat
        e_m = np.eye(3) - eps * d_mat
        vp, _, _ = _call_cpu_stencil(
            lib,
            "cg_coord_triplet_dot_fp64",
            indices=tri_idx,
            params=tri_params,
            coords=coords @ e_p.T,
            h6=None,
            hinv6=None,
            periodic_mask=0,
        )
        vm, _, _ = _call_cpu_stencil(
            lib,
            "cg_coord_triplet_dot_fp64",
            indices=tri_idx,
            params=tri_params,
            coords=coords @ e_m.T,
            h6=None,
            hinv6=None,
            periodic_mask=0,
        )
        np.testing.assert_allclose(
            s_cg[comp], -(vp - vm) / (2.0 * eps), rtol=1e-7, atol=1e-7
        )
