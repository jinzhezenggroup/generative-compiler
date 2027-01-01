"""Engine-agnostic Bonded / Few-Body Topology IR Compiler (AD + CSE + CUDA/CPU).

Compiles arbitrary 2-body (bond), 3-body (angle), and 4-body (torsion/improper)
scalar energy expressions expressed in TensorIR internal coordinates into
standalone, zero-dependency, bare-pointer C-ABI CUDA (FP64 & SPFP) and C++17
OpenMP kernels through genuine compiler passes:

1. **Symbolic Reverse-Mode Automatic Differentiation**
   (:func:`~generative_compiler.tensor.ad_program.transpose_program`) — derives
   exact internal-coordinate gradients (``dE/dr``, ``dE/d(r1,r2,theta)``,
   ``dE/dphi``) directly from the scalar energy IR with zero hand-written
   derivatives.
2. **Joint Energy+Gradient Optimization & Dead-Zero AD Pruning**
   (:func:`~generative_compiler.tensor.optimize.prune_ad_zero_branches`,
   :func:`~generative_compiler.tensor.optimize.optimize`) — merges primal and
   adjoint graphs, eliminates common subexpressions, and statically detects
   identically zero internal gradients (e.g., ``dE/dr1 == dE/dr2 == 0`` for a
   pure harmonic angle) so downstream chain-rule lowering elides dead force
   arithmetic.
3. **Register-Aware Scalar Lowering + Hardware ``sincos``/FMA Fusion**
   (:func:`~generative_compiler.tensor.scalar_cpp.emit_scalar_cpp`) — applies
   Sethi-Ullman live-set register scheduling (``schedule="min_register"``),
   FMA contraction, reciprocal CSE, and CUDA ``sincos``/``sincosf`` pairing.
4. **Singularity-Free Geometric Chain-Rule & Molecular Virial Lowering** —
   couples internal derivatives to exact Cartesian forces (radial 2-body,
   coupled radial+angular 3-body, singularity-free Blondel-Karplus 4-body)
   and exact 6-component molecular virials under general triclinic PBC using
   pure bare-pointer C ABI (zero downstream MD-engine struct dependencies).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import typing
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

from generative_compiler.common.cuda_target import (
    normalize_cuda_compile_architecture,
)
from generative_compiler.tensor.ad_program import COTANGENT_PREFIX, transpose_program
from generative_compiler.tensor.ir import (
    Node,
    add,
    atan2,
    constant,
    cos,
    exp,
    input_tensor,
    multiply,
    sin,
)
from generative_compiler.tensor.optimize import (
    optimize,
    prepare_for_backend,
    prune_ad_zero_branches,
)
from generative_compiler.tensor.program import Program
from generative_compiler.tensor.scalar_cpp import emit_scalar_cpp
from generative_compiler.tensor.types import TensorSpec

TopologyKind = typing.Literal["bond2", "angle3", "torsion4"]
BondedTarget = typing.Literal["cuda", "cpp"]
BondedPrecision = typing.Literal["fp64", "spfp"]

_COORD_NAMES: dict[TopologyKind, tuple[str, ...]] = {
    "bond2": ("r",),
    "angle3": ("r1", "r2", "theta"),
    "torsion4": ("phi",),
}

_ARITY: dict[TopologyKind, int] = {
    "bond2": 2,
    "angle3": 3,
    "torsion4": 4,
}

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_ident(name: str, label: str) -> str:
    if not _IDENT_RE.fullmatch(name):
        raise ValueError(f"{label} must be a valid C identifier, got {name!r}")
    return name


def _scalar_in(name: str, *, differentiable: bool = False) -> Node:
    return input_tensor(
        name,
        TensorSpec((), dtype="float64", role="input", differentiable=differentiable),
    )


def _scalar_const(val: float | Fraction) -> Node:
    frac = val if isinstance(val, Fraction) else Fraction(str(val))
    return constant(frac, TensorSpec((), dtype="float64", role="constant"))


def _is_zero_node(node: Node) -> bool:
    if node.op != "constant":
        return False
    vals = node.attrs["values"]
    return len(vals) == 1 and Fraction(*vals[0]) == 0


def _rebuild_with_replacements(
    program: Program, replacements: dict[Node, Node]
) -> Program:
    """Clone a scalar TensorIR Program while substituting selected nodes."""
    memo: dict[Node, Node] = {}

    def _visit(nd: Node) -> Node:
        if nd in memo:
            return memo[nd]
        if nd in replacements:
            memo[nd] = replacements[nd]
            return replacements[nd]
        new_inputs = tuple(_visit(ch) for ch in nd.inputs)
        if new_inputs == nd.inputs:
            memo[nd] = nd
            return nd
        cloned = Node(nd.op, new_inputs, nd.spec, nd.attributes)
        memo[nd] = cloned
        return cloned

    return Program(
        {k: _visit(v) for k, v in program.outputs.items()},
        provenance=program.provenance,
    )


@dataclass(frozen=True)
class BondedTermSpec:
    """Engine-agnostic scalar energy specification for a 2/3/4-body bonded term."""

    name: str
    kind: TopologyKind
    param_names: tuple[str, ...]
    energy_program: Program

    def __post_init__(self) -> None:
        _validate_ident(self.name, "BondedTermSpec.name")
        if self.kind not in _COORD_NAMES:
            raise ValueError(f"Unsupported topology kind: {self.kind!r}")
        for pname in self.param_names:
            _validate_ident(pname, "param_name")
        if len(set(self.param_names)) != len(self.param_names):
            raise ValueError(
                f"Duplicate param_names in {self.name!r}: {self.param_names}"
            )
        coord_set = set(_COORD_NAMES[self.kind])
        overlap = coord_set.intersection(self.param_names)
        if overlap:
            raise ValueError(
                f"param_names collide with internal coordinates {sorted(overlap)}"
            )
        if (
            "energy" not in self.energy_program.outputs
            or len(self.energy_program.outputs) != 1
        ):
            raise ValueError(
                f"energy_program must have exactly one output named 'energy', "
                f"got {sorted(self.energy_program.outputs)}"
            )
        e_node = self.energy_program.outputs["energy"]
        if e_node.spec.shape != () or e_node.spec.dtype != "float64":
            raise ValueError(f"energy output must be scalar float64, got {e_node.spec}")
        allowed = coord_set | set(self.param_names)
        for nd in self.energy_program.live_nodes:
            if nd.op == "input":
                nm = nd.attrs["name"]
                if nm not in allowed:
                    raise ValueError(
                        f"Unknown input {nm!r} in {self.name!r}; allowed={sorted(allowed)}"
                    )
                if nd.spec.shape != () or nd.spec.dtype != "float64":
                    raise ValueError(
                        f"Input {nm!r} must be scalar float64, got {nd.spec}"
                    )


@dataclass(frozen=True)
class DifferentiatedBondedIR:
    """Result of symbolic reverse-mode AD + optimization on a :class:`BondedTermSpec`."""

    spec: BondedTermSpec
    joint_program: Program
    active_grads: tuple[str, ...]
    live_inputs: tuple[str, ...]


@dataclass(frozen=True)
class BondedTopologyArtifact:
    """AOT-compiled standalone shared library and source for bonded topology kernels."""

    out_dir: Path
    source_path: Path
    so_path: Path
    target: BondedTarget
    precisions: tuple[BondedPrecision, ...]
    symbol_prefix: str
    differentiated: tuple[DifferentiatedBondedIR, ...]
    sincos_fused_count: int


def differentiate_bonded_term_ir(spec: BondedTermSpec) -> DifferentiatedBondedIR:
    """Derive optimized joint ``(energy, dE/dq...)`` TensorIR via reverse-mode AD."""
    coords = _COORD_NAMES[spec.kind]
    in_map = {
        nd.attrs["name"]: nd
        for nd in spec.energy_program.live_nodes
        if nd.op == "input"
    }

    # Ensure every internal coordinate used by the energy IR is marked differentiable.
    diff_repl: dict[Node, Node] = {}
    live_coords: list[str] = []
    for cname in coords:
        if cname in in_map:
            live_coords.append(cname)
            nd = in_map[cname]
            if not nd.spec.differentiable:
                diff_repl[nd] = input_tensor(
                    cname, replace(nd.spec, differentiable=True)
                )
    primal = (
        _rebuild_with_replacements(spec.energy_program, diff_repl)
        if diff_repl
        else spec.energy_program
    )

    out_map: dict[str, Node] = {"energy": primal.outputs["energy"]}
    if live_coords:
        vjp = transpose_program(primal, ("energy",), inputs=tuple(live_coords))
        seed_name = f"{COTANGENT_PREFIX}energy"
        one = _scalar_const(1)
        seed_repl = {
            nd: one
            for nd in vjp.program.live_nodes
            if nd.op == "input" and nd.attrs["name"] == seed_name
        }
        vjp_seeded = _rebuild_with_replacements(vjp.program, seed_repl)
        vjp_seeded = prune_ad_zero_branches(vjp_seeded)
        for cname in live_coords:
            out_map[f"dE_d{cname}"] = vjp_seeded.outputs[f"{COTANGENT_PREFIX}{cname}"]

    for cname in coords:
        key = f"dE_d{cname}"
        if key not in out_map:
            out_map[key] = _scalar_const(0)

    joint = Program(out_map, provenance=primal.provenance)
    joint = prune_ad_zero_branches(joint)
    joint = optimize(joint)
    joint = prepare_for_backend(joint, "scalar")

    active_grads = tuple(
        cname for cname in coords if not _is_zero_node(joint.outputs[f"dE_d{cname}"])
    )
    # Keep only active gradients plus energy in the lowered scalar function.
    pruned_outputs = {"energy": joint.outputs["energy"]}
    for cname in active_grads:
        pruned_outputs[f"dE_d{cname}"] = joint.outputs[f"dE_d{cname}"]
    compact_joint = prepare_for_backend(
        Program(pruned_outputs, provenance=primal.provenance), "scalar"
    )
    live_in_set = {
        nd.attrs["name"] for nd in compact_joint.live_nodes if nd.op == "input"
    }
    ordered_all = (*coords, *spec.param_names)
    live_inputs = tuple(nm for nm in ordered_all if nm in live_in_set)
    return DifferentiatedBondedIR(
        spec=spec,
        joint_program=compact_joint,
        active_grads=active_grads,
        live_inputs=live_inputs,
    )


# ---------------------------------------------------------------------------
# Engine-Agnostic Built-In Bonded Potential IR Builders (Pure Scalar Energy)
# ---------------------------------------------------------------------------


def harmonic_bond_spec(name: str = "harmonic_bond") -> BondedTermSpec:
    """2-body harmonic bond: ``E = 0.5 * k * (r - r0)^2``."""
    r = _scalar_in("r", differentiable=True)
    k = _scalar_in("k")
    r0 = _scalar_in("r0")
    dr = add(r, r0, coefficients=(1, -1))
    e = multiply(multiply(_scalar_const(Fraction(1, 2)), k), multiply(dr, dr))
    return BondedTermSpec(
        name=name,
        kind="bond2",
        param_names=("k", "r0"),
        energy_program=Program({"energy": e}),
    )


def quartic_bond_spec(name: str = "quartic_bond") -> BondedTermSpec:
    """2-body Class-II (COMPASS/PCFF) quartic bond: ``E = k2*dr^2 + k3*dr^3 + k4*dr^4``."""
    r = _scalar_in("r", differentiable=True)
    r0, k2, k3, k4 = (
        _scalar_in("r0"),
        _scalar_in("k2"),
        _scalar_in("k3"),
        _scalar_in("k4"),
    )
    dr = add(r, r0, coefficients=(1, -1))
    dr2 = multiply(dr, dr)
    poly = add(
        add(k2, multiply(k3, dr), coefficients=(1, 1)),
        multiply(k4, dr2),
        coefficients=(1, 1),
    )
    e = multiply(dr2, poly)
    return BondedTermSpec(
        name=name,
        kind="bond2",
        param_names=("r0", "k2", "k3", "k4"),
        energy_program=Program({"energy": e}),
    )


def morse_bond_spec(name: str = "morse_bond") -> BondedTermSpec:
    """2-body Morse bond: ``E = D * (1 - exp(-alpha * (r - r0)))^2``."""
    r = _scalar_in("r", differentiable=True)
    d_e, alpha, r0 = _scalar_in("D"), _scalar_in("alpha"), _scalar_in("r0")
    dr = add(r, r0, coefficients=(1, -1))
    arg = multiply(_scalar_const(-1), multiply(alpha, dr))
    term = add(_scalar_const(1), exp(arg), coefficients=(1, -1))
    e = multiply(d_e, multiply(term, term))
    return BondedTermSpec(
        name=name,
        kind="bond2",
        param_names=("D", "alpha", "r0"),
        energy_program=Program({"energy": e}),
    )


def harmonic_angle_spec(name: str = "harmonic_angle") -> BondedTermSpec:
    """3-body harmonic angle: ``E = 0.5 * k * (theta - theta0)^2``."""
    theta = _scalar_in("theta", differentiable=True)
    k, theta0 = _scalar_in("k"), _scalar_in("theta0")
    dtheta = add(theta, theta0, coefficients=(1, -1))
    e = multiply(multiply(_scalar_const(Fraction(1, 2)), k), multiply(dtheta, dtheta))
    return BondedTermSpec(
        name=name,
        kind="angle3",
        param_names=("k", "theta0"),
        energy_program=Program({"energy": e}),
    )


def bond_angle_cross_spec(name: str = "bond_angle_cross") -> BondedTermSpec:
    """3-body Class-II bond-angle cross term: ``E = [k1*(r1-r10) + k2*(r2-r20)]*(theta-theta0)``."""
    r1 = _scalar_in("r1", differentiable=True)
    r2 = _scalar_in("r2", differentiable=True)
    theta = _scalar_in("theta", differentiable=True)
    r10, r20, theta0 = _scalar_in("r10"), _scalar_in("r20"), _scalar_in("theta0")
    k1, k2 = _scalar_in("k1"), _scalar_in("k2")
    s_rad = add(
        multiply(k1, add(r1, r10, coefficients=(1, -1))),
        multiply(k2, add(r2, r20, coefficients=(1, -1))),
        coefficients=(1, 1),
    )
    e = multiply(s_rad, add(theta, theta0, coefficients=(1, -1)))
    return BondedTermSpec(
        name=name,
        kind="angle3",
        param_names=("r10", "r20", "theta0", "k1", "k2"),
        energy_program=Program({"energy": e}),
    )


def periodic_dihedral_spec(name: str = "periodic_dihedral") -> BondedTermSpec:
    """4-body periodic proper/improper dihedral: ``E = k * (1 + cos(mult * phi - phase))``."""
    phi = _scalar_in("phi", differentiable=True)
    k, mult, phase = _scalar_in("k"), _scalar_in("mult"), _scalar_in("phase")
    arg = add(multiply(mult, phi), phase, coefficients=(1, -1))
    e = multiply(k, add(_scalar_const(1), cos(arg), coefficients=(1, 1)))
    return BondedTermSpec(
        name=name,
        kind="torsion4",
        param_names=("k", "mult", "phase"),
        energy_program=Program({"energy": e}),
    )


def harmonic_improper_spec(name: str = "harmonic_improper") -> BondedTermSpec:
    """4-body CHARMM harmonic improper: ``E = 0.5 * k * wrap_pi(phi - phi0)^2``."""
    phi = _scalar_in("phi", differentiable=True)
    k, phi0 = _scalar_in("k"), _scalar_in("phi0")
    diff = add(phi, phi0, coefficients=(1, -1))
    dpsi = atan2(sin(diff), cos(diff))
    e = multiply(multiply(_scalar_const(Fraction(1, 2)), k), multiply(dpsi, dpsi))
    return BondedTermSpec(
        name=name,
        kind="torsion4",
        param_names=("k", "phi0"),
        energy_program=Program({"energy": e}),
    )


def ryckaert_bellemans_spec(name: str = "ryckaert_bellemans") -> BondedTermSpec:
    """4-body Ryckaert-Bellemans torsion: ``E = sum_{m=0}^5 c_m * cos(phi)^m`` (Horner)."""
    phi = _scalar_in("phi", differentiable=True)
    cs = tuple(_scalar_in(f"c{m}") for m in range(6))
    x = cos(phi)
    # Horner evaluation: c0 + x*(c1 + x*(c2 + x*(c3 + x*(c4 + x*c5))))
    acc = cs[5]
    for m in range(4, -1, -1):
        acc = add(cs[m], multiply(x, acc), coefficients=(1, 1))
    return BondedTermSpec(
        name=name,
        kind="torsion4",
        param_names=("c0", "c1", "c2", "c3", "c4", "c5"),
        energy_program=Program({"energy": acc}),
    )


# ---------------------------------------------------------------------------
# Engine-Agnostic CUDA & C++17 Kernel Emission (Pure Bare-Pointer C ABI)
# ---------------------------------------------------------------------------


def _emit_prelude(*, target: BondedTarget) -> str:
    if target == "cuda":
        return """// AUTO-GENERATED BY generative-compiler (mlip.bonded_topology)
// Engine-agnostic bare-pointer C-ABI CUDA kernels lowered from TensorIR + AD.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace gc_bonded_detail {

struct CellMat {
  double lx, ly, lz, xy, xz, yz;
  double inv_lx, inv_ly, inv_lz, hinv_xy, hinv_xz, hinv_yz;
  int32_t pbc_mask;
};

__host__ __device__ __forceinline__ CellMat make_cell(
    const double* h6,
    const double* hinv6,
    int32_t pbc_mask,
    bool has_dev_cell = false) {
  CellMat c{};
  const bool has_host = (h6 != nullptr && hinv6 != nullptr);
  c.pbc_mask = (has_host || has_dev_cell) ? pbc_mask : 0;
  if (has_host && c.pbc_mask != 0) {
    c.lx = h6[0]; c.ly = h6[1]; c.lz = h6[2];
    c.xy = h6[3]; c.xz = h6[4]; c.yz = h6[5];
    c.inv_lx = hinv6[0]; c.inv_ly = hinv6[1]; c.inv_lz = hinv6[2];
    c.hinv_xy = hinv6[3]; c.hinv_xz = hinv6[4]; c.hinv_yz = hinv6[5];
  }
  return c;
}

__host__ __device__ __forceinline__ CellMat make_cell_host(
    const double* h6,
    const double* hinv6,
    int32_t pbc_mask,
    const double* cell_h12 = nullptr) noexcept {
  const double* eff_h6 = (cell_h12 != nullptr) ? cell_h12 : h6;
  const double* eff_hinv6 = (cell_h12 != nullptr) ? (cell_h12 + 6) : hinv6;
  CellMat c{};
  c.pbc_mask = (eff_h6 != nullptr && eff_hinv6 != nullptr) ? pbc_mask : 0;
  if (c.pbc_mask != 0) {
    c.lx = eff_h6[0]; c.ly = eff_h6[1]; c.lz = eff_h6[2];
    c.xy = eff_h6[3]; c.xz = eff_h6[4]; c.yz = eff_h6[5];
    c.inv_lx = eff_hinv6[0]; c.inv_ly = eff_hinv6[1]; c.inv_lz = eff_hinv6[2];
    c.hinv_xy = eff_hinv6[3]; c.hinv_xz = eff_hinv6[4]; c.hinv_yz = eff_hinv6[5];
  }
  return c;
}

__device__ __forceinline__ void apply_dev_cell_h12(
    CellMat& cell, const double* __restrict__ d_cell_h12) {
  if (d_cell_h12 != nullptr && cell.pbc_mask != 0) {
    cell.lx = d_cell_h12[0]; cell.ly = d_cell_h12[1]; cell.lz = d_cell_h12[2];
    cell.xy = d_cell_h12[3]; cell.xz = d_cell_h12[4]; cell.yz = d_cell_h12[5];
    cell.inv_lx = d_cell_h12[6]; cell.inv_ly = d_cell_h12[7]; cell.inv_lz = d_cell_h12[8];
    cell.hinv_xy = d_cell_h12[9]; cell.hinv_xz = d_cell_h12[10]; cell.hinv_yz = d_cell_h12[11];
  }
}

template <typename Real>
__host__ __device__ __forceinline__ void mic_delta(
    double x0, double y0, double z0, double x1, double y1, double z1,
    const CellMat& c, Real& dx, Real& dy, Real& dz) {
  double ddx = x1 - x0, ddy = y1 - y0, ddz = z1 - z0;
  if (c.pbc_mask != 0) {
    double s0 = c.inv_lx * ddx + c.hinv_xy * ddy + c.hinv_xz * ddz;
    double s1 = c.inv_ly * ddy + c.hinv_yz * ddz;
    double s2 = c.inv_lz * ddz;
#ifdef __CUDA_ARCH__
    if (c.pbc_mask & 1) s0 -= rint(s0);
    if (c.pbc_mask & 2) s1 -= rint(s1);
    if (c.pbc_mask & 4) s2 -= rint(s2);
#else
    if (c.pbc_mask & 1) s0 -= std::nearbyint(s0);
    if (c.pbc_mask & 2) s1 -= std::nearbyint(s1);
    if (c.pbc_mask & 4) s2 -= std::nearbyint(s2);
#endif
    ddx = c.lx * s0 + c.xy * s1 + c.xz * s2;
    ddy = c.ly * s1 + c.yz * s2;
    ddz = c.lz * s2;
  }
  dx = static_cast<Real>(ddx);
  dy = static_cast<Real>(ddy);
  dz = static_cast<Real>(ddz);
}

__device__ __forceinline__ void atomic_add_real(float* addr, float val) {
  atomicAdd(addr, val);
}

__device__ __forceinline__ void atomic_add_real(double* addr, double val) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
  atomicAdd(addr, val);
#else
  auto* addr_ull = reinterpret_cast<unsigned long long int*>(addr);
  unsigned long long int old = *addr_ull, assumed;
  do {
    assumed = old;
    old = atomicCAS(
        addr_ull, assumed,
        __double_as_longlong(val + __longlong_as_double(assumed)));
  } while (assumed != old);
#endif
}

__device__ __forceinline__ void accum_energy_warp(double e, double* __restrict__ d_pe) {
  const unsigned mask = 0xffffffffu;
  for (int off = 16; off > 0; off >>= 1) e += __shfl_down_sync(mask, e, off);
  if ((threadIdx.x & 31) == 0 && e != 0.0) atomic_add_real(d_pe, e);
}

__device__ __forceinline__ void accum_virial6_cta(
    double wxx, double wyy, double wzz, double wxy, double wxz, double wyz,
    double* __restrict__ d_vir6) {
  const unsigned mask = 0xffffffffu;
  for (int off = 16; off > 0; off >>= 1) {
    wxx += __shfl_down_sync(mask, wxx, off);
    wyy += __shfl_down_sync(mask, wyy, off);
    wzz += __shfl_down_sync(mask, wzz, off);
    wxy += __shfl_down_sync(mask, wxy, off);
    wxz += __shfl_down_sync(mask, wxz, off);
    wyz += __shfl_down_sync(mask, wyz, off);
  }
  __shared__ double sm[8 * 6];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = (blockDim.x + 31) >> 5;
  if (lane == 0) {
    sm[warp * 6 + 0] = wxx; sm[warp * 6 + 1] = wyy; sm[warp * 6 + 2] = wzz;
    sm[warp * 6 + 3] = wxy; sm[warp * 6 + 4] = wxz; sm[warp * 6 + 5] = wyz;
  }
  __syncthreads();
  if (threadIdx.x < 6) {
    double sum = 0.0;
    for (int w = 0; w < nwarps; ++w) sum += sm[w * 6 + threadIdx.x];
    if (sum != 0.0) atomic_add_real(d_vir6 + threadIdx.x, sum);
  }
}

}  // namespace gc_bonded_detail
"""
    return """// AUTO-GENERATED BY generative-compiler (mlip.bonded_topology)
// Engine-agnostic bare-pointer C-ABI C++17 kernels lowered from TensorIR + AD.
#include <cmath>
#include <cstdint>

namespace gc_bonded_detail {

struct CellMat {
  double lx, ly, lz, xy, xz, yz;
  double inv_lx, inv_ly, inv_lz, hinv_xy, hinv_xz, hinv_yz;
  int32_t pbc_mask;
};

inline CellMat make_cell_host(
    const double* h6,
    const double* hinv6,
    int32_t pbc_mask,
    const double* cell_h12 = nullptr) noexcept {
  const double* eff_h6 = (cell_h12 != nullptr) ? cell_h12 : h6;
  const double* eff_hinv6 = (cell_h12 != nullptr) ? (cell_h12 + 6) : hinv6;
  CellMat c{};
  c.pbc_mask = (eff_h6 != nullptr && eff_hinv6 != nullptr) ? pbc_mask : 0;
  if (c.pbc_mask != 0) {
    c.lx = eff_h6[0]; c.ly = eff_h6[1]; c.lz = eff_h6[2];
    c.xy = eff_h6[3]; c.xz = eff_h6[4]; c.yz = eff_h6[5];
    c.inv_lx = eff_hinv6[0]; c.inv_ly = eff_hinv6[1]; c.inv_lz = eff_hinv6[2];
    c.hinv_xy = eff_hinv6[3]; c.hinv_xz = eff_hinv6[4]; c.hinv_yz = eff_hinv6[5];
  }
  return c;
}

template <typename Real>
inline void mic_delta(
    double x0, double y0, double z0, double x1, double y1, double z1,
    const CellMat& c, Real& dx, Real& dy, Real& dz) noexcept {
  double ddx = x1 - x0, ddy = y1 - y0, ddz = z1 - z0;
  if (c.pbc_mask != 0) {
    double s0 = c.inv_lx * ddx + c.hinv_xy * ddy + c.hinv_xz * ddz;
    double s1 = c.inv_ly * ddy + c.hinv_yz * ddz;
    double s2 = c.inv_lz * ddz;
    if (c.pbc_mask & 1) s0 -= std::nearbyint(s0);
    if (c.pbc_mask & 2) s1 -= std::nearbyint(s1);
    if (c.pbc_mask & 4) s2 -= std::nearbyint(s2);
    ddx = c.lx * s0 + c.xy * s1 + c.xz * s2;
    ddy = c.ly * s1 + c.yz * s2;
    ddz = c.lz * s2;
  }
  dx = static_cast<Real>(ddx);
  dy = static_cast<Real>(ddy);
  dz = static_cast<Real>(ddz);
}

}  // namespace gc_bonded_detail
"""


def _emit_term_kernel(
    diff_ir: DifferentiatedBondedIR,
    *,
    target: BondedTarget,
    precision: BondedPrecision,
    symbol_prefix: str,
    block_threads: int = 128,
    header_mode: bool = False,
) -> tuple[str, int]:
    """Emit scalar IR evaluator + geometric chain-rule kernel + C ABI wrapper."""
    spec = diff_ir.spec
    is_cuda = target == "cuda"
    is_spfp = precision == "spfp"
    scalar_t = "float" if is_spfp else "double"
    force_t = "float" if is_spfp else "double"
    sfx = "f" if is_spfp else ""
    ns = "" if is_cuda else "std::"
    fmax = f"{ns}fmax{sfx}" if is_cuda else "std::fmax"
    fmin = f"{ns}fmin{sfx}" if is_cuda else "std::fmin"
    sqrt_fn = f"{ns}sqrt{sfx}" if is_cuda else "std::sqrt"
    acos_fn = f"{ns}acos{sfx}" if is_cuda else "std::acos"
    atan2_fn = f"{ns}atan2{sfx}" if is_cuda else "std::atan2"
    eps_r2 = "1e-24f" if is_spfp else "1e-30"
    eps_sin = "1e-6f" if is_spfp else "1e-12"

    eval_fn = f"{symbol_prefix}_{spec.name}_{precision}_eval_ir"
    out_order = ("energy", *(f"dE_d{c}" for c in diff_ir.active_grads))
    scalar_src = emit_scalar_cpp(
        diff_ir.joint_program,
        function_name=eval_fn,
        input_order=diff_ir.live_inputs,
        output_order=out_order,
        scalar_type=scalar_t,
        target=target,
        schedule="min_register",
        fused_accumulation=True,
        caller_owned_checks=True,
        direct_scaled_bilinear=True,
        reciprocal_cse=True,
        inline_constants=True,
        prune_dead_locals=True,
        rational_power_lowering=True,
        fuse_sincos=is_cuda,
    )
    sincos_count = scalar_src.count("sincosf(") + scalar_src.count("sincos(")

    def ldg_i(ptr: str, idx: str) -> str:
        return f"__ldg({ptr} + {idx})" if (is_cuda and is_spfp) else f"{ptr}[{idx}]"

    def ldg_x(idx: str) -> str:
        return f"__ldg(pos + {idx})" if (is_cuda and is_spfp) else f"pos[{idx}]"

    def ldg_p(idx: str) -> str:
        raw = f"__ldg(params + {idx})" if (is_cuda and is_spfp) else f"params[{idx}]"
        return f"static_cast<float>({raw})" if is_spfp else raw

    def add_f(atom_var: str, comp: int, val: str) -> str:
        if is_cuda:
            return f"gc_bonded_detail::atomic_add_real(forces + 3 * {atom_var} + {comp}, {val});"
        return f"forces[3 * {atom_var} + {comp}] += {val};"

    # Map live IR input names -> local C++ expressions inside the per-term loop.
    n_params = len(spec.param_names)
    param_idx = {nm: idx for idx, nm in enumerate(spec.param_names)}
    param_loads = [
        f"    const {scalar_t} p_{nm} = {ldg_p(f'{n_params} * tid + {param_idx[nm]}')};"
        for nm in spec.param_names
        if nm in diff_ir.live_inputs
    ]
    call_in_args = [
        nm if nm in _COORD_NAMES[spec.kind] else f"p_{nm}" for nm in diff_ir.live_inputs
    ]
    out_decls = [f"    {scalar_t} e_val = 0.0{sfx};"]
    call_out_args = ["e_val"]
    for cname in diff_ir.active_grads:
        out_decls.append(f"    {scalar_t} dE_d{cname} = 0.0{sfx};")
        call_out_args.append(f"dE_d{cname}")
    ir_call = (
        "\n".join(param_loads + out_decls)
        + f"\n    {eval_fn}({', '.join([*call_in_args, *call_out_args])});\n"
        + "    e = e_val;"
    )

    if spec.kind == "bond2":
        inv_r_expr = (
            f"const float inv_r = rsqrtf({fmax}(dx * dx + dy * dy + dz * dz, {eps_r2}));\n"
            f"    const float r = (dx * dx + dy * dy + dz * dz) * inv_r;"
            if (is_cuda and is_spfp)
            else f"const {scalar_t} r2 = {fmax}(dx * dx + dy * dy + dz * dz, {eps_r2});\n"
            f"    const {scalar_t} r = {sqrt_fn}(r2);\n"
            f"    const {scalar_t} inv_r = 1.0{sfx} / r;"
        )
        grad_force = (
            f"    const {scalar_t} f_over_r = -dE_dr * inv_r;\n"
            if "r" in diff_ir.active_grads
            else f"    const {scalar_t} f_over_r = 0.0{sfx};\n"
        )
        body_core = f"""    const int32_t i = {ldg_i("atoms", "2 * tid + 0")};
    const int32_t j = {ldg_i("atoms", "2 * tid + 1")};
    {scalar_t} dx, dy, dz;
    gc_bonded_detail::mic_delta({ldg_x("3 * i + 0")}, {ldg_x("3 * i + 1")}, {ldg_x("3 * i + 2")},
                                {ldg_x("3 * j + 0")}, {ldg_x("3 * j + 1")}, {ldg_x("3 * j + 2")},
                                cell, dx, dy, dz);
    {inv_r_expr}
{ir_call}
{grad_force}    const {scalar_t} fjx = f_over_r * dx, fjy = f_over_r * dy, fjz = f_over_r * dz;
    {add_f("i", 0, "-fjx")} {add_f("i", 1, "-fjy")} {add_f("i", 2, "-fjz")}
    {add_f("j", 0, "fjx")} {add_f("j", 1, "fjy")} {add_f("j", 2, "fjz")}
    if (vir6 != nullptr) {{
      wxx = dx * fjx; wyy = dy * fjy; wzz = dz * fjz;
      wxy = dx * fjy; wxz = dx * fjz; wyz = dy * fjz;
    }}"""
    elif spec.kind == "angle3":
        r_setup = (
            f"const float r1_sq = {fmax}(ux * ux + uy * uy + uz * uz, {eps_r2});\n"
            f"    const float r2_sq = {fmax}(wx * wx + wy * wy + wz * wz, {eps_r2});\n"
            f"    const float inv_r1 = rsqrtf(r1_sq), inv_r2 = rsqrtf(r2_sq);\n"
            f"    const float r1 = r1_sq * inv_r1, r2 = r2_sq * inv_r2;"
            if (is_cuda and is_spfp)
            else f"const {scalar_t} r1 = {sqrt_fn}({fmax}(ux * ux + uy * uy + uz * uz, {eps_r2}));\n"
            f"    const {scalar_t} r2 = {sqrt_fn}({fmax}(wx * wx + wy * wy + wz * wz, {eps_r2}));\n"
            f"    const {scalar_t} inv_r1 = 1.0{sfx} / r1, inv_r2 = 1.0{sfx} / r2;"
        )
        f_lines = [
            f"    {scalar_t} fix = 0.0{sfx}, fiy = 0.0{sfx}, fiz = 0.0{sfx};",
            f"    {scalar_t} fkx = 0.0{sfx}, fky = 0.0{sfx}, fkz = 0.0{sfx};",
        ]
        if "theta" in diff_ir.active_grads:
            f_lines.extend(
                [
                    f"    const {scalar_t} sin_t = {fmax}({sqrt_fn}({fmax}(0.0{sfx}, 1.0{sfx} - c * c)), {eps_sin});",
                    f"    const {scalar_t} pre = dE_dtheta / sin_t;",
                    f"    const {scalar_t} pre_u = pre * inv_r1, pre_w = pre * inv_r2;",
                    "    fix += pre_u * (what_x - c * uhat_x); fiy += pre_u * (what_y - c * uhat_y); fiz += pre_u * (what_z - c * uhat_z);",
                    "    fkx += pre_w * (uhat_x - c * what_x); fky += pre_w * (uhat_y - c * what_y); fkz += pre_w * (uhat_z - c * what_z);",
                ]
            )
        if "r1" in diff_ir.active_grads:
            f_lines.append(
                "    fix -= dE_dr1 * uhat_x; fiy -= dE_dr1 * uhat_y; fiz -= dE_dr1 * uhat_z;"
            )
        if "r2" in diff_ir.active_grads:
            f_lines.append(
                "    fkx -= dE_dr2 * what_x; fky -= dE_dr2 * what_y; fkz -= dE_dr2 * what_z;"
            )
        body_core = f"""    const int32_t i = {ldg_i("atoms", "3 * tid + 0")};
    const int32_t j = {ldg_i("atoms", "3 * tid + 1")};
    const int32_t k = {ldg_i("atoms", "3 * tid + 2")};
    const double xj = {ldg_x("3 * j + 0")}, yj = {ldg_x("3 * j + 1")}, zj = {ldg_x("3 * j + 2")};
    {scalar_t} ux, uy, uz, wx, wy, wz;
    gc_bonded_detail::mic_delta(xj, yj, zj, {ldg_x("3 * i + 0")}, {ldg_x("3 * i + 1")}, {ldg_x("3 * i + 2")}, cell, ux, uy, uz);
    gc_bonded_detail::mic_delta(xj, yj, zj, {ldg_x("3 * k + 0")}, {ldg_x("3 * k + 1")}, {ldg_x("3 * k + 2")}, cell, wx, wy, wz);
    {r_setup}
    const {scalar_t} uhat_x = ux * inv_r1, uhat_y = uy * inv_r1, uhat_z = uz * inv_r1;
    const {scalar_t} what_x = wx * inv_r2, what_y = wy * inv_r2, what_z = wz * inv_r2;
    const {scalar_t} c = {fmin}(1.0{sfx}, {fmax}(-1.0{sfx}, uhat_x * what_x + uhat_y * what_y + uhat_z * what_z));
    const {scalar_t} theta = {acos_fn}(c);
    (void)r1; (void)r2; (void)theta;
{ir_call}
{chr(10).join(f_lines)}
    {add_f("i", 0, "fix")} {add_f("i", 1, "fiy")} {add_f("i", 2, "fiz")}
    {add_f("k", 0, "fkx")} {add_f("k", 1, "fky")} {add_f("k", 2, "fkz")}
    {add_f("j", 0, "-(fix + fkx)")} {add_f("j", 1, "-(fiy + fky)")} {add_f("j", 2, "-(fiz + fkz)")}
    if (vir6 != nullptr) {{
      wxx = ux * fix + wx * fkx; wyy = uy * fiy + wy * fky; wzz = uz * fiz + wz * fkz;
      wxy = ux * fiy + wx * fky; wxz = ux * fiz + wx * fkz; wyz = uy * fiz + wy * fkz;
    }}"""
    else:  # torsion4 (singularity-free Blondel-Karplus)
        neg_dedphi = "-dE_dphi" if "phi" in diff_ir.active_grads else f"0.0{sfx}"
        body_core = f"""    const int32_t i = {ldg_i("atoms", "4 * tid + 0")};
    const int32_t j = {ldg_i("atoms", "4 * tid + 1")};
    const int32_t k = {ldg_i("atoms", "4 * tid + 2")};
    const int32_t l = {ldg_i("atoms", "4 * tid + 3")};
    const double xi = {ldg_x("3 * i + 0")}, yi = {ldg_x("3 * i + 1")}, zi = {ldg_x("3 * i + 2")};
    const double xj = {ldg_x("3 * j + 0")}, yj = {ldg_x("3 * j + 1")}, zj = {ldg_x("3 * j + 2")};
    const double xk = {ldg_x("3 * k + 0")}, yk = {ldg_x("3 * k + 1")}, zk = {ldg_x("3 * k + 2")};
    const double xl = {ldg_x("3 * l + 0")}, yl = {ldg_x("3 * l + 1")}, zl = {ldg_x("3 * l + 2")};
    {scalar_t} b1x, b1y, b1z, b2x, b2y, b2z, b3x, b3y, b3z;
    gc_bonded_detail::mic_delta(xi, yi, zi, xj, yj, zj, cell, b1x, b1y, b1z);
    gc_bonded_detail::mic_delta(xj, yj, zj, xk, yk, zk, cell, b2x, b2y, b2z);
    gc_bonded_detail::mic_delta(xk, yk, zk, xl, yl, zl, cell, b3x, b3y, b3z);
    const {scalar_t} mx = b1y * b2z - b1z * b2y, my = b1z * b2x - b1x * b2z, mz = b1x * b2y - b1y * b2x;
    const {scalar_t} nx = b2y * b3z - b2z * b3y, ny = b2z * b3x - b2x * b3z, nz = b2x * b3y - b2y * b3x;
    const {scalar_t} b2_sq = {fmax}(b2x * b2x + b2y * b2y + b2z * b2z, {eps_r2});
    const {scalar_t} inv_b2_sq = 1.0{sfx} / b2_sq, b2_norm = {sqrt_fn}(b2_sq);
    const {scalar_t} m_sq = {fmax}(mx * mx + my * my + mz * mz, {eps_r2});
    const {scalar_t} n_sq = {fmax}(nx * nx + ny * ny + nz * nz, {eps_r2});
    const {scalar_t} phi = {atan2_fn}(b2_norm * (b1x * nx + b1y * ny + b1z * nz), mx * nx + my * ny + mz * nz);
{ir_call}
    const {scalar_t} neg_dp = {neg_dedphi};
    const {scalar_t} sm = -b2_norm / m_sq, sn = b2_norm / n_sq;
    const {scalar_t} gix = sm * mx, giy = sm * my, giz = sm * mz;
    const {scalar_t} glx = sn * nx, gly = sn * ny, glz = sn * nz;
    const {scalar_t} c12 = (b1x * b2x + b1y * b2y + b1z * b2z) * inv_b2_sq;
    const {scalar_t} c32 = (b3x * b2x + b3y * b2y + b3z * b2z) * inv_b2_sq;
    const {scalar_t} gjx = -(1.0{sfx} + c12) * gix + c32 * glx;
    const {scalar_t} gjy = -(1.0{sfx} + c12) * giy + c32 * gly;
    const {scalar_t} gjz = -(1.0{sfx} + c12) * giz + c32 * glz;
    const {scalar_t} gkx = -(gix + gjx + glx), gky = -(giy + gjy + gly), gkz = -(giz + gjz + glz);
    const {scalar_t} fix = neg_dp * gix, fiy = neg_dp * giy, fiz = neg_dp * giz;
    const {scalar_t} fjx = neg_dp * gjx, fjy = neg_dp * gjy, fjz = neg_dp * gjz;
    const {scalar_t} fkx = neg_dp * gkx, fky = neg_dp * gky, fkz = neg_dp * gkz;
    const {scalar_t} flx = neg_dp * glx, fly = neg_dp * gly, flz = neg_dp * glz;
    {add_f("i", 0, "fix")} {add_f("i", 1, "fiy")} {add_f("i", 2, "fiz")}
    {add_f("j", 0, "fjx")} {add_f("j", 1, "fjy")} {add_f("j", 2, "fjz")}
    {add_f("k", 0, "fkx")} {add_f("k", 1, "fky")} {add_f("k", 2, "fkz")}
    {add_f("l", 0, "flx")} {add_f("l", 1, "fly")} {add_f("l", 2, "flz")}
    if (vir6 != nullptr) {{
      const {scalar_t} rlx = b2x + b3x, rly = b2y + b3y, rlz = b2z + b3z;
      wxx = (-b1x) * fix + b2x * fkx + rlx * flx;
      wyy = (-b1y) * fiy + b2y * fky + rly * fly;
      wzz = (-b1z) * fiz + b2z * fkz + rlz * flz;
      wxy = (-b1x) * fiy + b2x * fky + rlx * fly;
      wxz = (-b1x) * fiz + b2x * fkz + rlx * flz;
      wyz = (-b1y) * fiz + b2y * fkz + rly * flz;
    }}"""

    c_sym = f"{symbol_prefix}_{spec.name}_{precision}"
    if is_cuda:
        k_sym = f"{c_sym}_kernel"
        cast_d = (lambda x: f"static_cast<double>({x})") if is_spfp else (lambda x: x)
        k_qual = "static __global__" if header_mode else "__global__"
        wrapper = (
            f"""inline cudaError_t launch_{spec.name}_{precision}(
    int32_t n_terms, const double* cell_h6, const double* cell_hinv6, int32_t pbc_mask,
    const double* d_cell_h12,
    const int32_t* atoms, const double* params, const double* pos,
    {force_t}* forces, double* pe_out, double* vir6_out, cudaStream_t stream = nullptr) {{
  if (n_terms <= 0) return cudaSuccess;
  const gc_bonded_detail::CellMat cell = gc_bonded_detail::make_cell(
      cell_h6, cell_hinv6, pbc_mask, d_cell_h12 != nullptr);
  const int32_t grid = (n_terms + {block_threads - 1}) / {block_threads};
  {k_sym}<<<grid, {block_threads}, 0, stream>>>(
      n_terms, cell, d_cell_h12, atoms, params, pos, forces, pe_out, vir6_out);
  return cudaGetLastError();
}}"""
            if header_mode
            else f"""extern "C" int {c_sym}(
    int32_t n_terms, const double* cell_h6, const double* cell_hinv6, int32_t pbc_mask,
    const double* d_cell_h12,
    const int32_t* atoms, const double* params, const double* pos,
    {force_t}* forces, double* pe_out, double* vir6_out, void* stream_ptr) {{
  if (n_terms <= 0) return 0;
  const gc_bonded_detail::CellMat cell = gc_bonded_detail::make_cell(
      cell_h6, cell_hinv6, pbc_mask, d_cell_h12 != nullptr);
  const int32_t grid = (n_terms + {block_threads - 1}) / {block_threads};
  cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
  {k_sym}<<<grid, {block_threads}, 0, stream>>>(
      n_terms, cell, d_cell_h12, atoms, params, pos, forces, pe_out, vir6_out);
  return static_cast<int>(cudaGetLastError());
}}"""
        )
        kernel_src = f"""{k_qual} __launch_bounds__({block_threads}) void {k_sym}(
    int32_t n_terms, gc_bonded_detail::CellMat cell,
    const double* __restrict__ d_cell_h12,
    const int32_t* __restrict__ atoms, const double* __restrict__ params,
    const double* __restrict__ pos, {force_t}* __restrict__ forces,
    double* __restrict__ pe, double* __restrict__ vir6) {{
  gc_bonded_detail::apply_dev_cell_h12(cell, d_cell_h12);
  const int32_t tid = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  {scalar_t} e = 0.0{sfx};
  {scalar_t} wxx = 0.0{sfx}, wyy = 0.0{sfx}, wzz = 0.0{sfx}, wxy = 0.0{sfx}, wxz = 0.0{sfx}, wyz = 0.0{sfx};
  if (tid < n_terms) {{
{body_core}
  }}
  if (pe != nullptr) gc_bonded_detail::accum_energy_warp({cast_d("e")}, pe);
  if (vir6 != nullptr) {{
    gc_bonded_detail::accum_virial6_cta(
        {cast_d("wxx")}, {cast_d("wyy")}, {cast_d("wzz")},
        {cast_d("wxy")}, {cast_d("wxz")}, {cast_d("wyz")}, vir6);
  }}
}}

{wrapper}"""
    else:
        fn_sig = (
            f"""inline int eval_{spec.name}_{precision}(
    int32_t n_terms, const double* cell_h6, const double* cell_hinv6, int32_t pbc_mask,
    const double* cell_h12,
    const int32_t* atoms, const double* params, const double* pos,
    {force_t}* forces, double* pe_out, double* vir6_out) noexcept"""
            if header_mode
            else f"""extern "C" int {c_sym}(
    int32_t n_terms, const double* cell_h6, const double* cell_hinv6, int32_t pbc_mask,
    const double* cell_h12,
    const int32_t* atoms, const double* params, const double* pos,
    {force_t}* forces, double* pe_out, double* vir6_out, void* stream_ptr)"""
        )
        unused_stream = "" if header_mode else "  (void)stream_ptr;\n"
        kernel_src = f"""{fn_sig} {{
{unused_stream}  if (n_terms <= 0) return 0;
  const gc_bonded_detail::CellMat cell = gc_bonded_detail::make_cell_host(
      cell_h6, cell_hinv6, pbc_mask, cell_h12);
  double pe_acc = 0.0;
  double vxx = 0.0, vyy = 0.0, vzz = 0.0, vxy = 0.0, vxz = 0.0, vyz = 0.0;
  for (int32_t tid = 0; tid < n_terms; ++tid) {{
    {scalar_t} e = 0.0{sfx};
    {scalar_t} wxx = 0.0{sfx}, wyy = 0.0{sfx}, wzz = 0.0{sfx}, wxy = 0.0{sfx}, wxz = 0.0{sfx}, wyz = 0.0{sfx};
    double* vir6 = vir6_out;
{body_core}
    pe_acc += static_cast<double>(e);
    if (vir6_out != nullptr) {{
      vxx += static_cast<double>(wxx); vyy += static_cast<double>(wyy); vzz += static_cast<double>(wzz);
      vxy += static_cast<double>(wxy); vxz += static_cast<double>(wxz); vyz += static_cast<double>(wyz);
    }}
  }}
  if (pe_out != nullptr) *pe_out += pe_acc;
  if (vir6_out != nullptr) {{
    vir6_out[0] += vxx; vir6_out[1] += vyy; vir6_out[2] += vzz;
    vir6_out[3] += vxy; vir6_out[4] += vxz; vir6_out[5] += vyz;
  }}
  return 0;
}}"""
    return scalar_src + "\n" + kernel_src + "\n", sincos_count


def emit_bonded_topology_source(
    specs: typing.Sequence[BondedTermSpec],
    *,
    target: BondedTarget = "cuda",
    precisions: typing.Sequence[BondedPrecision] = ("fp64", "spfp"),
    symbol_prefix: str = "gc_bonded",
    block_threads: int = 128,
) -> tuple[str, tuple[DifferentiatedBondedIR, ...], int]:
    """Compile a sequence of :class:`BondedTermSpec` IRs into standalone CUDA or C++17 source.

    Returns ``(source_text, differentiated_irs, total_sincos_fused)``.
    """
    _validate_ident(symbol_prefix, "symbol_prefix")
    if not specs:
        raise ValueError("specs must be non-empty")
    seen_names: set[str] = set()
    for s in specs:
        if s.name in seen_names:
            raise ValueError(f"Duplicate BondedTermSpec name: {s.name!r}")
        seen_names.add(s.name)
    prec_tuple = tuple(dict.fromkeys(precisions))
    if not prec_tuple:
        raise ValueError("precisions must be non-empty")

    diff_irs = tuple(differentiate_bonded_term_ir(s) for s in specs)
    parts = [_emit_prelude(target=target)]
    total_sincos = 0
    for d_ir in diff_irs:
        for prec in prec_tuple:
            code, n_sc = _emit_term_kernel(
                d_ir,
                target=target,
                precision=prec,
                symbol_prefix=symbol_prefix,
                block_threads=block_threads,
            )
            parts.append(code)
            total_sincos += n_sc
    return "\n".join(parts), diff_irs, total_sincos


def emit_bonded_topology_header(
    specs: typing.Sequence[BondedTermSpec],
    *,
    namespace: str = "gc_bonded",
    precisions: typing.Sequence[BondedPrecision] = ("fp64", "spfp"),
    symbol_prefix: str = "gc_bonded",
    block_threads: int = 128,
) -> tuple[str, tuple[DifferentiatedBondedIR, ...], int]:
    """Emit a self-contained engine-agnostic C++17 / CUDA header for bonded specs.

    The generated header compiles both under ``nvcc`` (exposing CUDA ``__global__``
    kernels and ``launch_<name>_<prec>`` launchers guarded by ``#ifdef __CUDACC__``)
    and under a pure C++17 host compiler (exposing ``eval_<name>_<prec>``).

    Returns ``(header_text, differentiated_irs, total_sincos_fused)``.
    """
    _validate_ident(symbol_prefix, "symbol_prefix")
    ns_parts = [p for p in namespace.split("::") if p]
    if not ns_parts or any(not _IDENT_RE.match(p) for p in ns_parts):
        raise ValueError(f"Invalid C++ namespace: {namespace!r}")
    if not specs:
        raise ValueError("specs must be non-empty")
    seen_names: set[str] = set()
    for s in specs:
        if s.name in seen_names:
            raise ValueError(f"Duplicate BondedTermSpec name: {s.name!r}")
        seen_names.add(s.name)
    prec_tuple = tuple(dict.fromkeys(precisions))
    if not prec_tuple:
        raise ValueError("precisions must be non-empty")

    diff_irs = tuple(differentiate_bonded_term_ir(s) for s in specs)
    ns_open = "\n".join(f"namespace {p} {{" for p in ns_parts)
    ns_close = "\n".join(f"}}  // namespace {p}" for p in reversed(ns_parts))

    cuda_blocks: list[str] = []
    cpu_blocks: list[str] = []
    total_sincos = 0
    for d_ir in diff_irs:
        for prec in prec_tuple:
            cu_code, n_sc = _emit_term_kernel(
                d_ir,
                target="cuda",
                precision=prec,
                symbol_prefix=f"{symbol_prefix}_cu",
                block_threads=block_threads,
                header_mode=True,
            )
            cuda_blocks.append(cu_code)
            total_sincos += n_sc
            cpu_code, _ = _emit_term_kernel(
                d_ir,
                target="cpp",
                precision=prec,
                symbol_prefix=f"{symbol_prefix}_cpu",
                block_threads=block_threads,
                header_mode=True,
            )
            cpu_blocks.append(cpu_code)

    header = (
        "// AUTO-GENERATED BY generative-compiler (mlip.bonded_topology)\n"
        "// Engine-agnostic C++17 / CUDA bonded kernels lowered from TensorIR + AD.\n"
        "#pragma once\n\n"
        "#include <cmath>\n"
        "#include <cstdint>\n"
        "#ifdef __CUDACC__\n"
        "#include <cuda_runtime.h>\n"
        "#endif\n\n"
        f"{ns_open}\n\n"
        "#ifdef __CUDACC__\n"
        + _emit_prelude(target="cuda")
        .replace("#include <cuda_runtime.h>\n", "")
        .replace("#include <cmath>\n", "")
        .replace("#include <cstdint>\n", "")
        + "\n"
        + "\n".join(cuda_blocks)
        + "\n#else\n"
        + _emit_prelude(target="cpp")
        .replace("#include <cmath>\n", "")
        .replace("#include <cstdint>\n", "")
        + "\n#endif\n\n"
        + "\n".join(cpu_blocks)
        + "\n\n"
        f"{ns_close}\n"
    )
    return header, diff_irs, total_sincos


def _select_compiler_launcher() -> list[str]:
    """Select verified compiler cache launcher (sccache preferred, ccache fallback)."""
    for tool in ("sccache", "ccache"):
        resolved = shutil.which(tool)
        if resolved is None:
            continue
        probe = subprocess.run(
            [resolved, "--version"], capture_output=True, text=True, check=False
        )
        if probe.returncode == 0:
            return [resolved]
    return []


def compile_bonded_topology_bundle(
    specs: typing.Sequence[BondedTermSpec],
    out_dir: str | Path,
    *,
    target: BondedTarget = "cuda",
    precisions: typing.Sequence[BondedPrecision] = ("fp64", "spfp"),
    symbol_prefix: str = "gc_bonded",
    cuda_archs: typing.Sequence[str] = ("89", "90-virtual"),
    nvcc: str = "nvcc",
    cxx: str = "g++",
    block_threads: int = 128,
) -> BondedTopologyArtifact:
    """AOT-compile bonded topology specs into a standalone C-ABI shared library."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    prec_tuple = tuple(dict.fromkeys(precisions))
    src, diff_irs, n_sc = emit_bonded_topology_source(
        specs,
        target=target,
        precisions=prec_tuple,
        symbol_prefix=symbol_prefix,
        block_threads=block_threads,
    )
    ext = ".cu" if target == "cuda" else ".cpp"
    src_path = target_dir / f"{symbol_prefix}{ext}"
    so_path = target_dir / f"{symbol_prefix}.so"
    src_path.write_text(src, encoding="utf-8")

    launcher = _select_compiler_launcher()
    if target == "cuda":
        nvcc_bin = shutil.which(nvcc) or nvcc
        gencode_flags: list[str] = []
        for raw_arch in cuda_archs:
            if raw_arch.endswith("-virtual"):
                num = raw_arch.removesuffix("-virtual").removeprefix("sm_")
                gencode_flags.extend(
                    ["-gencode", f"arch=compute_{num},code=compute_{num}"]
                )
            else:
                norm = normalize_cuda_compile_architecture(raw_arch)
                num = norm.removesuffix("-real").removesuffix("-virtual")
                gencode_flags.extend(["-gencode", f"arch=compute_{num},code=sm_{num}"])
        cmd = [
            *launcher,
            nvcc_bin,
            "-O3",
            "-std=c++17",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            *gencode_flags,
            "-o",
            str(so_path),
            str(src_path),
        ]
    else:
        cxx_bin = shutil.which(cxx) or cxx
        cmd = [
            *launcher,
            cxx_bin,
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-o",
            str(so_path),
            str(src_path),
            "-lm",
        ]

    env = os.environ.copy()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, env=env)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{target} compilation failed for {src_path} (rc={proc.returncode}):\n"
            f"{proc.stderr or proc.stdout}"
        )
    return BondedTopologyArtifact(
        out_dir=target_dir,
        source_path=src_path,
        so_path=so_path,
        target=target,
        precisions=prec_tuple,
        symbol_prefix=symbol_prefix,
        differentiated=diff_irs,
        sincos_fused_count=n_sc,
    )


__all__ = [
    "BondedPrecision",
    "BondedTarget",
    "BondedTermSpec",
    "BondedTopologyArtifact",
    "DifferentiatedBondedIR",
    "TopologyKind",
    "bond_angle_cross_spec",
    "compile_bonded_topology_bundle",
    "differentiate_bonded_term_ir",
    "emit_bonded_topology_header",
    "emit_bonded_topology_source",
    "harmonic_angle_spec",
    "harmonic_bond_spec",
    "harmonic_improper_spec",
    "morse_bond_spec",
    "periodic_dihedral_spec",
    "quartic_bond_spec",
    "ryckaert_bellemans_spec",
]
