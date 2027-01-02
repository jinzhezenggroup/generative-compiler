"""Domain-agnostic 8x8 cluster nonbonded specifications, planners, and AOT builders.

Provides the hardware-aware 8x8 spatial cluster nonbonded planning and build
infrastructure decoupled from ``generative_compiler.mlip``:

- :class:`SiteSpec`, :class:`ClusterNonbondedSpec`, :class:`ClusterNonbondedPlan`,
  and :class:`ClusterNonbondedArtifact` data contracts;
- Exact Lorentz-Berthelot pair-coefficient and Ewald singularity-cancelled
  residual helpers;
- :func:`plan_cluster_nonbonded` architecture/PBC/surrogate planner; and
- :func:`emit_cluster_nonbonded_cuda` and
  :func:`compile_cluster_nonbonded_cuda_bundle` AOT orchestration.

The CUDA-specific C++ template kernel emitter stays isolated in
:mod:`generative_compiler.mlip.cluster_nonbonded` so this module remains free
of hand-written CUDA kernel source strings.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import typing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from generative_compiler.common.cuda_target import (
    CudaTargetInfo,
    cuda_target_info,
    normalize_cuda_architecture,
    normalize_cuda_compile_architecture,
)

if typing.TYPE_CHECKING:
    from generative_compiler.mlip.singularity_surrogate import (
        CertifiedSingularitySurrogate,
    )

# Coulomb constant e^2 / (4 * pi * eps_0) in eV * Angstrom.
COULOMB_EV_ANG: float = 14.39964547842567


@dataclass(frozen=True)
class SiteSpec:
    """One interaction site inside a 1-site particle or rigid multi-site body."""

    name: str
    charge: float
    sigma: float = 0.0
    epsilon: float = 0.0


@dataclass(frozen=True)
class ClusterNonbondedSpec:
    """Physical specification for an AOT-compiled 8x8 cluster nonbonded kernel."""

    name: str
    sites: tuple[SiteSpec, ...]
    rcut: float
    coul_alpha: float = 0.0
    disp_lrc: bool = False
    max_intra_radius: float = 0.0

    def __post_init__(self) -> None:
        if not self.sites:
            raise ValueError("ClusterNonbondedSpec requires at least one SiteSpec")
        if not (math.isfinite(self.rcut) and self.rcut > 0.0):
            raise ValueError(f"rcut must be finite and positive, got {self.rcut}")
        if not (math.isfinite(self.coul_alpha) and self.coul_alpha >= 0.0):
            raise ValueError(
                f"coul_alpha must be finite and >= 0, got {self.coul_alpha}"
            )
        if not (math.isfinite(self.max_intra_radius) and self.max_intra_radius >= 0.0):
            raise ValueError(
                f"max_intra_radius must be finite and >= 0, got {self.max_intra_radius}"
            )


@dataclass(frozen=True)
class ClusterNonbondedPlan:
    """Hardware-aware AOT lowering plan for 8x8 cluster nonbonded codegen."""

    spec: ClusterNonbondedSpec
    target_arch: str
    tile_i: int
    tile_j: int
    block_threads: int
    k_split: int
    canon_pbc: bool
    live_aabb_prune: bool
    ev_modes: tuple[int, ...]
    coulomb_surrogate: CertifiedSingularitySurrogate | None
    rationale: str


@dataclass(frozen=True)
class ClusterNonbondedArtifact:
    """AOT-compiled standalone cluster nonbonded shared library and source."""

    out_dir: Path
    cu_path: Path
    so_path: Path
    plan: ClusterNonbondedPlan


def _ewald_direct_force_over_r_fn(
    alpha: float,
) -> typing.Callable[[np.ndarray], np.ndarray]:
    two_over_sqrt_pi = 2.0 / math.sqrt(math.pi)

    def _fn(r: np.ndarray) -> np.ndarray:
        r_arr = np.asarray(r, dtype=np.float64)
        u = alpha * r_arr
        erfc_u = np.vectorize(math.erfc)(u)
        return (erfc_u + two_over_sqrt_pi * u * np.exp(-(u * u))) / (r_arr**3)

    return _fn


def _ewald_psi_r2_fn(alpha: float) -> typing.Callable[[np.ndarray], np.ndarray]:
    """Exact singularity-cancelled residual ``Psi(r^2) = -alpha^3 * Phi(alpha^2 * r^2)``."""
    two_over_sqrt_pi = 2.0 / math.sqrt(math.pi)
    a2 = alpha * alpha
    a3 = a2 * alpha

    def _psi(s: np.ndarray) -> np.ndarray:
        s_arr = np.asarray(s, dtype=np.float64)
        x = a2 * s_arr
        out = np.empty_like(x, dtype=np.float64)
        small = x < 1e-2
        if np.any(small):
            xs = x[small]
            phi = np.zeros_like(xs)
            term = np.ones_like(xs)
            for m in range(10):
                phi += term / float(2 * m + 3)
                term *= -xs / float(m + 1)
            out[small] = -a3 * (2.0 * two_over_sqrt_pi) * phi
        if np.any(~small):
            xl = x[~small]
            u = np.sqrt(xl)
            erf_u = np.vectorize(math.erf)(u)
            phi = (erf_u - two_over_sqrt_pi * u * np.exp(-xl)) / (u * xl)
            out[~small] = -a3 * phi
        return out

    return _psi


def plan_cluster_nonbonded(
    spec: ClusterNonbondedSpec,
    *,
    n_clusters: int = 2400,
    box_h_perp: tuple[float, float, float] = (90.0, 90.0, 90.0),
    skin: float = 1.89,
    target: str | CudaTargetInfo = "sm_120",
    live_regs_per_thread: int = 60,
    allow_canon_pbc: bool = True,
) -> ClusterNonbondedPlan:
    """Select GPU architecture parameters and certified surrogate for 8x8 cluster NB."""
    tinfo = (
        target
        if isinstance(target, CudaTargetInfo)
        else cuda_target_info(normalize_cuda_architecture(target))
    )
    block_threads = 128  # 4 warps/CTA -> 8 blocks/SM at 64 regs on sm_90/sm_120
    # Choose k_split so total launched warps saturate the device (~60+ warps/SM across
    # H100/RTX 5090/A100 without starving short-list clusters).
    target_warps = 8192
    if n_clusters <= 0:
        k_split = 1
    elif n_clusters * 4 <= target_warps:
        k_split = 8
    elif n_clusters * 2 <= target_warps:
        k_split = 4
    elif n_clusters <= target_warps:
        k_split = 2
    else:
        k_split = 1

    # Single-GPU canonical 13-direction PBC requires >= 2 cells along every box axis
    # so no cluster pair wraps onto itself across multiple periodic images.
    min_cell_h = spec.rcut + max(skin, 0.0) + 2.0 * spec.max_intra_radius + 4.0
    canon_pbc = bool(
        allow_canon_pbc and all(float(h) >= 2.0 * min_cell_h for h in box_h_perp)
    )

    surrogate: CertifiedSingularitySurrogate | None = None
    if spec.coul_alpha > 0.0 and any(abs(s.charge) > 0.0 for s in spec.sites):
        # Local import keeps ``spatial.cluster_nonbonded`` free of top-level
        # ``mlip`` import cycles when imported before ``mlip``.
        from generative_compiler.mlip.singularity_surrogate import (
            lower_singularity_surrogate,
        )

        surrogate = lower_singularity_surrogate(
            _ewald_direct_force_over_r_fn(spec.coul_alpha),
            psi_r2_fn=_ewald_psi_r2_fn(spec.coul_alpha),
            r_min=0.0,
            r_max=spec.rcut,
            pole_order=3,
            pole_coeff=1.0,
            target=tinfo,
            live_regs_per_thread=live_regs_per_thread,
            existing_smem_bytes=1056,
            threads_per_block=block_threads,
            deg_p=4,
            deg_q=4,
            dtype="float32",
            bank_conflict_aware=True,
        )

    rationale = (
        f"8x8 cluster NB on {tinfo.architecture}: k_split={k_split} (n_clusters={n_clusters}), "
        f"canon_pbc={canon_pbc}, sites={len(spec.sites)}, "
        f"surrogate={surrogate.decision.strategy if surrogate else 'none'}."
    )
    return ClusterNonbondedPlan(
        spec=spec,
        target_arch=tinfo.architecture,
        tile_i=8,
        tile_j=8,
        block_threads=block_threads,
        k_split=k_split,
        canon_pbc=canon_pbc,
        live_aabb_prune=True,
        ev_modes=(0, 1, 2),
        coulomb_surrogate=surrogate,
        rationale=rationale,
    )


def _lj_pair_coeffs(
    si: SiteSpec, sj: SiteSpec, rcut: float, disp_lrc: bool
) -> tuple[float, float, float, float]:
    """Lorentz-Berthelot LJ 12-6 coefficients ``(c6, c12, u_rc, f_rc)``."""
    eps = math.sqrt(max(si.epsilon, 0.0) * max(sj.epsilon, 0.0))
    if eps <= 0.0:
        return (0.0, 0.0, 0.0, 0.0)
    sig = 0.5 * (si.sigma + sj.sigma)
    if sig <= 0.0:
        return (0.0, 0.0, 0.0, 0.0)
    s6 = sig**6
    c6 = 4.0 * eps * s6
    c12 = 4.0 * eps * s6 * s6
    inv_rc = 1.0 / rcut
    inv_rc6 = inv_rc**6
    u_rc = c12 * inv_rc6 * inv_rc6 - c6 * inv_rc6
    f_rc = (
        0.0
        if disp_lrc
        else (12.0 * c12 * inv_rc6 * inv_rc6 - 6.0 * c6 * inv_rc6) * inv_rc
    )
    return (c6, c12, u_rc, f_rc)


def emit_cluster_nonbonded_cuda(
    plan: ClusterNonbondedPlan,
    *,
    symbol_prefix: str = "gqc_cluster_nb",
) -> str:
    """Emit standalone AOT CUDA C++ for an 8x8 cluster nonbonded multi-site kernel.

    Delegates CUDA template emission to the legacy backend helper in
    :mod:`generative_compiler.mlip.cluster_nonbonded` so this domain-agnostic
    module contains zero hand-written CUDA kernel strings.
    """
    from generative_compiler.mlip.cluster_nonbonded import (
        _emit_cluster_nonbonded_cuda_source,
    )

    return _emit_cluster_nonbonded_cuda_source(plan, symbol_prefix=symbol_prefix)


def compile_cluster_nonbonded_cuda_bundle(
    plan: ClusterNonbondedPlan,
    out_dir: str | Path,
    *,
    cuda_archs: typing.Sequence[str] = ("120",),
    nvcc: str = "nvcc",
    symbol_prefix: str = "gqc_cluster_nb",
) -> ClusterNonbondedArtifact:
    """AOT-compile a :class:`ClusterNonbondedPlan` into a standalone CUDA ``.so``."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    cu_path = target_dir / f"{symbol_prefix}.cu"
    so_path = target_dir / f"{symbol_prefix}.so"
    cu_path.write_text(
        emit_cluster_nonbonded_cuda(plan, symbol_prefix=symbol_prefix),
        encoding="utf-8",
    )
    nvcc_bin = shutil.which(nvcc) or nvcc
    compile_archs = tuple(normalize_cuda_compile_architecture(a) for a in cuda_archs)
    gencode_flags: list[str] = []
    for arch in compile_archs:
        sm = arch.removeprefix("sm_")
        gencode_flags.extend(["-gencode", f"arch=compute_{sm},code=sm_{sm}"])
    cmd = [
        nvcc_bin,
        "-O3",
        "--use_fast_math",
        "-std=c++17",
        "--shared",
        "-Xcompiler",
        "-fPIC",
        *gencode_flags,
        "-o",
        str(so_path),
        str(cu_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"nvcc failed compiling {cu_path} (exit {proc.returncode}):\n{proc.stderr}"
        )
    return ClusterNonbondedArtifact(
        out_dir=target_dir,
        cu_path=cu_path,
        so_path=so_path,
        plan=plan,
    )


__all__ = [
    "COULOMB_EV_ANG",
    "ClusterNonbondedArtifact",
    "ClusterNonbondedPlan",
    "ClusterNonbondedSpec",
    "SiteSpec",
    "compile_cluster_nonbonded_cuda_bundle",
    "emit_cluster_nonbonded_cuda",
    "plan_cluster_nonbonded",
]
