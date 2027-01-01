"""Compiled Molecular Dynamics (MD) acceleration primitives and integrators.

Combines native resident loops (:mod:`generative_compiler.tensor.native_loop`),
native O(N log N) FFT / cuFFT (:mod:`generative_compiler.tensor.fft_codegen`),
and TensorIR automatic differentiation to deliver:

1. **Multi-step resident Verlet + device-side skin check**
   (:func:`build_verlet_skin_while_loop`, :func:`compile_resident_verlet_md`) —
   executes up to ``max_steps`` velocity-Verlet steps completely inside C++17
   or a CUDA 12.4 device-side conditional ``WHILE`` graph, exiting immediately
   only when any atom's squared displacement exceeds ``(skin / 2)^2``.
2. **Production PME reciprocal-space electrostatics**
   (:class:`CompiledPmeReciprocal`, :func:`compile_pme_reciprocal`) —
   cardinal B-spline charge spread, native 3D FFT / cuFFT, exact Essmann
   influence function, and analytical B-spline force + virial gather.
3. **Resident SHAKE / RATTLE bond constraint solver**
   (:func:`build_shake_while_loop`, :func:`compile_resident_shake`) —
   converges holonomic bond length constraints natively without host syncs.
4. **Batched multi-replica MD, RESPA multi-timestep, and PIMD normal-mode
   ring-polymer propagation** using native batched FFT / cuFFT.
"""

from __future__ import annotations

import contextlib
import math
import typing
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .control_flow import ScanProgram, WhileLoopProgram
from .fft_codegen import CompiledNativeFFT, compile_native_fft
from .ir import (
    Node,
    add,
    broadcast,
    compare,
    constant,
    divide,
    input_tensor,
    multiply,
    reduce_sum,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    where,
)
from .native_loop import (
    CompiledResidentScan,
    CompiledResidentWhile,
    compile_resident_scan,
    compile_resident_while,
)
from .optimize import optimize
from .program import Program
from .types import Index, IndexSpace, TensorSpec

if typing.TYPE_CHECKING:
    from collections.abc import Callable


# ---------------------------------------------------------------------------
# 1. Multi-Step Resident Velocity-Verlet + Device-Side Skin Displacement Check
# ---------------------------------------------------------------------------


def build_verlet_skin_while_loop(
    force_builder: Callable[[Node], Node],
    *,
    n_atoms: int,
    dt: float | Fraction,
    max_steps: int = 32,
    n_replicas: int | None = None,
    dtype: str = "float64",
) -> WhileLoopProgram:
    """Build a :class:`WhileLoopProgram` for velocity-Verlet MD with skin check.

    Parameters
    ----------
    force_builder
        Callable mapping a TensorIR position node ``r`` of shape ``(N, 3)`` (or
        ``(B, N, 3)`` when ``n_replicas`` is set) to a force node of the same
        shape.
    n_atoms
        Number of atoms ``N``.
    dt
        Integration time step.
    max_steps
        Maximum resident steps before returning to host for neighbor-list check.
    n_replicas
        Optional batch size ``B`` for simultaneous multi-replica MD (REMD /
        Metadynamics walkers / batched trajectories).
    dtype
        ``"float32"`` or ``"float64"``.
    """
    n_idx = Index("n", IndexSpace(f"_array_extent_{n_atoms}", "matrix", n_atoms))
    c_idx = Index("c", IndexSpace("_array_extent_3", "matrix", 3))
    if n_replicas is not None:
        b_idx = Index(
            "b", IndexSpace(f"_array_extent_{n_replicas}", "matrix", n_replicas)
        )
        pos_indices: tuple[Index, ...] = (b_idx, n_idx, c_idx)
        mass_indices: tuple[Index, ...] = (b_idx, n_idx)
        mass_bcast_axes = (0, 1)
        red_axes = (0, 1)
        disp_axes = (2,)
    else:
        pos_indices = (n_idx, c_idx)
        mass_indices = (n_idx,)
        mass_bcast_axes = (0,)
        red_axes = (0,)
        disp_axes = (1,)

    r_in = input_tensor("r", TensorSpec(pos_indices, dtype=dtype, role="input"))
    v_in = input_tensor("v", TensorSpec(pos_indices, dtype=dtype, role="input"))
    f_in = input_tensor("f", TensorSpec(pos_indices, dtype=dtype, role="input"))
    r_ref = input_tensor("r_ref", TensorSpec(pos_indices, dtype=dtype, role="input"))
    inv_m = input_tensor(
        "inv_mass", TensorSpec(mass_indices, dtype=dtype, role="input")
    )
    half_skin_sq = input_tensor(
        "half_skin_sq", TensorSpec((), dtype=dtype, role="input")
    )

    # Condition: keep integrating while no atom exceeds half_skin_sq
    # (equivalently sum_i [dr2_i > half_skin_sq] <= 0.5).
    dr = add(r_in, r_ref, coefficients=(1, -1))
    dr2 = reduce_sum(multiply(dr, dr), disp_axes)  # (N,) or (B, N)
    half_skin_b = broadcast(half_skin_sq, mass_indices, ())
    exceeded = compare("greater", dr2, half_skin_b)
    one_m = broadcast(
        constant(1, TensorSpec(dtype=dtype, role="constant")), mass_indices, ()
    )
    zero_m = broadcast(
        constant(0, TensorSpec(dtype=dtype, role="constant")), mass_indices, ()
    )
    n_exceeded = reduce_sum(where(exceeded, one_m, zero_m), red_axes)
    half_c = constant(Fraction(1, 2), TensorSpec(dtype=dtype, role="constant"))
    cond_node = compare("less", n_exceeded, half_c)

    # Body: exact velocity-Verlet step
    dt_f = dt if isinstance(dt, Fraction) else Fraction(str(dt))
    if dt_f <= 0:
        raise ValueError(f"dt must be positive, got {dt!r}")
    half_dt = dt_f / 2
    inv_m_b = broadcast(inv_m, pos_indices, mass_bcast_axes)
    a0 = multiply(f_in, inv_m_b)
    v_half = add(v_in, a0, coefficients=(1, half_dt))
    r_next = add(r_in, v_half, coefficients=(1, dt_f))
    f_next = force_builder(r_next)
    a1 = multiply(f_next, inv_m_b)
    v_next = add(v_half, a1, coefficients=(1, half_dt))

    body_prog = optimize(
        Program({"r_next": r_next, "v_next": v_next, "f_next": f_next})
    )
    base_params = ("r_ref", "inv_mass", "half_skin_sq")
    carry_set = {"r", "v", "f"}
    extra_params = tuple(
        nd.attrs["name"]
        for nd in body_prog.live_nodes
        if nd.op == "input"
        and nd.attrs["name"] not in carry_set
        and nd.attrs["name"] not in base_params
    )
    return WhileLoopProgram(
        cond=optimize(Program({"cond": cond_node})),
        body=body_prog,
        carry_inputs=("r", "v", "f"),
        carry_outputs=("r_next", "v_next", "f_next"),
        param_inputs=base_params + extra_params,
        max_steps=max_steps,
    )


def compile_resident_verlet_md(
    force_builder: Callable[[Node], Node],
    *,
    n_atoms: int,
    dt: float | Fraction,
    max_steps: int = 32,
    n_replicas: int | None = None,
    dtype: str = "float64",
    backend: typing.Literal["cpu", "cuda"] = "cpu",
    target: str = "sm_120",
    cache_dir: str | None = None,
    use_conditional_graph: bool = True,
) -> CompiledResidentWhile:
    """Compile a multi-step velocity-Verlet + skin-check MD engine natively."""
    loop = build_verlet_skin_while_loop(
        force_builder,
        n_atoms=n_atoms,
        dt=dt,
        max_steps=max_steps,
        n_replicas=n_replicas,
        dtype=dtype,
    )
    return compile_resident_while(
        loop,
        backend=backend,
        target=target,
        cache_dir=cache_dir,
        use_conditional_graph=use_conditional_graph,
    )


# ---------------------------------------------------------------------------
# 2. Production PME Reciprocal-Space Solver (B-Spline + Native 3D FFT / cuFFT)
# ---------------------------------------------------------------------------


def _cardinal_bspline_and_deriv(
    u: np.ndarray, order: int
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Essmann cardinal B-spline weights M_p(u + j) and derivatives dM_p/du for u in [0, 1)."""
    if order < 2:
        raise ValueError("B-spline order must be >= 2")
    n = u.shape[0]
    m_ess = np.zeros((n, order), dtype=np.float64)
    dm_ess = np.zeros((n, order), dtype=np.float64)
    # Evaluate M_p(x) at x_j = u + j for j = 0..p-1 where x_j in [j, j+1) ⊂ [0, p].
    # With grid index k_j = (floor(s) - j) mod K, s - k_j = u + j = x_j, so
    # d(M_p(s - k_j))/ds = +M'_p(x_j).
    m_ess[:, 0] = u
    m_ess[:, 1] = 1.0 - u
    if order == 2:
        dm_ess[:, 0] = 1.0
        dm_ess[:, 1] = -1.0
        return m_ess, dm_ess
    for k in range(3, order + 1):
        if k == order:
            dm_ess[:, 0] = m_ess[:, 0]
            for j in range(1, order - 1):
                dm_ess[:, j] = m_ess[:, j] - m_ess[:, j - 1]
            dm_ess[:, order - 1] = -m_ess[:, order - 2]
        prev = m_ess.copy()
        inv_k1 = 1.0 / float(k - 1)
        m_ess[:, k - 1] = ((k - (u + k - 1)) * prev[:, k - 2]) * inv_k1
        for j in range(k - 2, 0, -1):
            xj = u + j
            m_ess[:, j] = (xj * prev[:, j] + (k - xj) * prev[:, j - 1]) * inv_k1
        m_ess[:, 0] = (u * prev[:, 0]) * inv_k1
    return m_ess, dm_ess


def _bspline_modulus_sq(k_dim: int, order: int) -> np.ndarray:
    """Compute |b(m)|^2 for Essmann cardinal B-spline of given ``order`` on length ``k_dim``."""
    knots = np.zeros(order + 1, dtype=np.float64)
    knots[1] = 1.0  # M_2(1) = 1
    for deg in range(3, order + 1):
        nxt = np.zeros(order + 1, dtype=np.float64)
        for j in range(1, deg):
            nxt[j] = (j * knots[j] + (deg - j) * knots[j - 1]) / float(deg - 1)
        knots = nxt
    m_idx = np.arange(k_dim, dtype=np.float64)
    k_vals = np.arange(order - 1, dtype=np.float64)  # 0..p-2 -> M_p(k+1)
    # b(m) = exp(2*pi*i*(p-1)*m / K) / sum_{k=0}^{p-2} M_p(k+1) * exp(2*pi*i*m*k / K)
    # Odd orders on even mesh sizes have an exact zero at the Nyquist mode m = K/2;
    # zero out singular modes per Essmann PME convention.
    denom = np.sum(
        knots[1:order][None, :]
        * np.exp(2j * np.pi * m_idx[:, None] * k_vals[None, :] / k_dim),
        axis=1,
    )
    abs2 = np.abs(denom) ** 2
    return np.where(abs2 > 1e-24, 1.0 / np.where(abs2 > 1e-24, abs2, 1.0), 0.0)


@dataclass(frozen=True)
class PmeResult:
    """Reciprocal-space PME energy, atomic forces, and 3x3 reciprocal virial."""

    energy: float
    forces: np.ndarray
    virial: np.ndarray


class CompiledPmeReciprocal:
    """Production PME reciprocal-space electrostatics backed by native 3D FFT / cuFFT.

    Computes the Essmann smooth Particle Mesh Ewald reciprocal energy, exact
    analytical forces, and reciprocal virial for an orthorhombic or triclinic
    periodic box using order-``p`` cardinal B-splines and native 3D FFT/IFFT.
    """

    def __init__(
        self,
        *,
        mesh: tuple[int, int, int],
        alpha: float,
        order: int = 4,
        dtype: str = "float64",
        backend: typing.Literal["cpu", "cuda"] = "cpu",
        target: str = "sm_120",
        cache_dir: str | None = None,
    ) -> None:
        self.mesh = tuple(int(m) for m in mesh)
        self.alpha = float(alpha)
        self.order = int(order)
        self.dtype = dtype
        self.backend = backend
        c_dt = "complex128" if dtype == "float64" else "complex64"
        self._fft_fwd: CompiledNativeFFT = compile_native_fft(
            self.mesh,
            axes=(0, 1, 2),
            inverse=False,
            norm="backward",
            dtype=c_dt,
            backend=backend,
            target=target,
            cache_dir=cache_dir,
        )
        self._fft_inv: CompiledNativeFFT = compile_native_fft(
            self.mesh,
            axes=(0, 1, 2),
            inverse=True,
            norm="backward",
            dtype=c_dt,
            backend=backend,
            target=target,
            cache_dir=cache_dir,
        )
        self._b_mod_sq = (
            _bspline_modulus_sq(self.mesh[0], self.order),
            _bspline_modulus_sq(self.mesh[1], self.order),
            _bspline_modulus_sq(self.mesh[2], self.order),
        )
        self._freqs = tuple(np.fft.fftfreq(k) * k for k in self.mesh)

    def _influence_grid(
        self, box: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(G_k, mx, my, mz)`` where ``G_k`` is the Essmann influence function."""
        box_arr = np.asarray(box, dtype=np.float64)
        if box_arr.shape == (3,):
            h = np.diag(box_arr)
        elif box_arr.shape == (3, 3):
            h = box_arr
        else:
            raise ValueError(f"Expected box shape (3,) or (3, 3), got {box_arr.shape}")
        vol = abs(float(np.linalg.det(h)))
        inv_h_t = np.linalg.inv(h).T  # reciprocal lattice rows
        kx, ky, kz = np.meshgrid(*self._freqs, indexing="ij")
        # Reciprocal vector m = [kx, ky, kz] @ inv_h_t (cycles/length, so k = 2*pi*m)
        mx = kx * inv_h_t[0, 0] + ky * inv_h_t[1, 0] + kz * inv_h_t[2, 0]
        my = kx * inv_h_t[0, 1] + ky * inv_h_t[1, 1] + kz * inv_h_t[2, 1]
        mz = kx * inv_h_t[0, 2] + ky * inv_h_t[1, 2] + kz * inv_h_t[2, 2]
        m2 = mx * mx + my * my + mz * mz
        b_prod = (
            self._b_mod_sq[0][:, None, None]
            * self._b_mod_sq[1][None, :, None]
            * self._b_mod_sq[2][None, None, :]
        )
        safe_m2 = np.where(m2 > 0.0, m2, 1.0)
        g_k = (
            b_prod
            * np.exp(-(math.pi * math.pi) * safe_m2 / (self.alpha * self.alpha))
            / (math.pi * vol * safe_m2)
        )
        g_k[0, 0, 0] = 0.0
        return g_k, mx, my, mz

    def evaluate(
        self,
        positions: np.ndarray,
        charges: np.ndarray,
        box: np.ndarray,
        *,
        coulomb_const: float = 1.0,
    ) -> PmeResult:
        """Compute PME reciprocal energy, forces, and virial via B-spline + native 3D FFT."""
        pos = np.asarray(positions, dtype=np.float64)
        q = np.asarray(charges, dtype=np.float64).reshape(-1)
        box_arr = np.asarray(box, dtype=np.float64)
        h = np.diag(box_arr) if box_arr.shape == (3,) else box_arr
        inv_h = np.linalg.inv(h)
        k0, k1, k2 = self.mesh
        k_vec = np.array([k0, k1, k2], dtype=np.float64)

        # Scaled fractional coordinates s in [0, K)
        frac = np.mod(pos @ inv_h, 1.0)
        scaled = frac * k_vec[None, :]
        base = np.floor(scaled).astype(np.int64)
        u = scaled - base

        wx, dwx = _cardinal_bspline_and_deriv(u[:, 0], self.order)
        wy, dwy = _cardinal_bspline_and_deriv(u[:, 1], self.order)
        wz, dwz = _cardinal_bspline_and_deriv(u[:, 2], self.order)

        # 1. Charge spreading Q[g0, g1, g2]
        p = self.order
        offs = np.arange(p, dtype=np.int64)
        ix = (base[:, 0:1] - offs[None, :]) % k0
        iy = (base[:, 1:2] - offs[None, :]) % k1
        iz = (base[:, 2:3] - offs[None, :]) % k2

        q_grid = np.zeros(self.mesh, dtype=np.float64)
        for a in range(p):
            qa = q * wx[:, a]
            for b in range(p):
                qab = qa * wy[:, b]
                for c in range(p):
                    np.add.at(q_grid, (ix[:, a], iy[:, b], iz[:, c]), qab * wz[:, c])

        # 2. Native 3D FFT / cuFFT (backward conv: Q_hat = FFT(Q))
        c_dt = np.complex128 if self.dtype == "float64" else np.complex64
        q_hat = self._fft_fwd.run(q_grid.astype(c_dt))
        g_k, mx, my, mz = self._influence_grid(h)

        # Energy E_rec = (coulomb_const / 2) * sum_m G(m) * |Q_hat(m)|^2
        q_hat64 = np.asarray(q_hat, dtype=np.complex128)
        abs2 = q_hat64.real * q_hat64.real + q_hat64.imag * q_hat64.imag
        e_rec = 0.5 * coulomb_const * float(np.sum(g_k * abs2))

        # Reciprocal virial W_ab = (coulomb_const / 2) * sum_m G(m) |Q_hat(m)|^2
        #   * (delta_ab - 2 * (1 + pi^2 m^2 / alpha^2) * m_a m_b / m^2)
        m2 = mx * mx + my * my + mz * mz
        safe_m2 = np.where(m2 > 0.0, m2, 1.0)
        factor = (
            2.0
            * (1.0 + (math.pi * math.pi) * safe_m2 / (self.alpha * self.alpha))
            / safe_m2
        )
        coeff = 0.5 * coulomb_const * g_k * abs2
        m_comps = (mx, my, mz)
        virial = np.zeros((3, 3), dtype=np.float64)
        for a in range(3):
            for b in range(3):
                delta = 1.0 if a == b else 0.0
                virial[a, b] = float(
                    np.sum(coeff * (delta - factor * m_comps[a] * m_comps[b]))
                )

        # 3. Potential grid phi(r) = M * IFFT(G_k * Q_hat) (note: our norm='backward' divides by M)
        n_mesh = float(k0 * k1 * k2)
        phi_c = self._fft_inv.run((g_k * q_hat64).astype(c_dt))
        phi = np.asarray(phi_c.real, dtype=np.float64) * n_mesh

        # 4. Analytical force gather: F_i = -coulomb_const * q_i * d(phi)/dr_i
        #    Since ds/dr = inv_h * K, dE/ds_a = sum_{a,b,c} q_i * (dW_a/ds_a) * phi[g]
        d_s = np.zeros((pos.shape[0], 3), dtype=np.float64)
        for a in range(p):
            for b in range(p):
                for c in range(p):
                    phi_abc = phi[ix[:, a], iy[:, b], iz[:, c]]
                    d_s[:, 0] += dwx[:, a] * wy[:, b] * wz[:, c] * phi_abc
                    d_s[:, 1] += wx[:, a] * dwy[:, b] * wz[:, c] * phi_abc
                    d_s[:, 2] += wx[:, a] * wy[:, b] * dwz[:, c] * phi_abc
        d_s *= (coulomb_const * q)[:, None] * k_vec[None, :]
        # Chain rule: dE/dr = dE/ds @ inv_h^T -> F = -dE/dr
        forces = -(d_s @ inv_h.T)
        return PmeResult(energy=e_rec, forces=forces, virial=virial)

    def close(self) -> None:
        self._fft_fwd.close()
        self._fft_inv.close()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()


def compile_pme_reciprocal(
    mesh: tuple[int, int, int],
    *,
    alpha: float,
    order: int = 4,
    dtype: str = "float64",
    backend: typing.Literal["cpu", "cuda"] = "cpu",
    target: str = "sm_120",
    cache_dir: str | None = None,
) -> CompiledPmeReciprocal:
    """Create a native 3D FFT / cuFFT PME reciprocal-space evaluator."""
    return CompiledPmeReciprocal(
        mesh=mesh,
        alpha=alpha,
        order=order,
        dtype=dtype,
        backend=backend,
        target=target,
        cache_dir=cache_dir,
    )


# ---------------------------------------------------------------------------
# 3. Resident SHAKE / RATTLE Bond Constraint Solver
# ---------------------------------------------------------------------------


def build_shake_while_loop(
    *,
    n_atoms: int,
    n_bonds: int,
    tol: float = 1e-10,
    max_steps: int = 256,
    damping: float | Fraction = Fraction(3, 5),
    dtype: str = "float64",
) -> WhileLoopProgram:
    """Build a resident :class:`WhileLoopProgram` for iterative SHAKE bond constraints.

    Solves ``||r[j] - r[i]||^2 = d0^2`` for all ``n_bonds`` bond pairs using
    mass-weighted Lagrange multiplier updates (Jacobi-parallelizable across
    bonds inside each GPU/CPU iteration):
        ``dr = r[j] - r[i]``, ``dr_old = r_old[j] - r_old[i]``
        ``err_b = ||dr||^2 - d0^2``
        ``lambda_b = err_b / (2 * (inv_m[i] + inv_m[j]) * (dr · dr_old))``
        ``r[i] += inv_m[i] * lambda_b * dr_old``
        ``r[j] -= inv_m[j] * lambda_b * dr_old``
    """
    n_idx = Index("n", IndexSpace(f"_array_extent_{n_atoms}", "matrix", n_atoms))
    b_idx = Index("b", IndexSpace(f"_array_extent_{n_bonds}", "matrix", n_bonds))
    c_idx = Index("c", IndexSpace("_array_extent_3", "matrix", 3))

    r_in = input_tensor("r", TensorSpec((n_idx, c_idx), dtype=dtype, role="input"))
    r_old = input_tensor("r_old", TensorSpec((n_idx, c_idx), dtype=dtype, role="input"))
    inv_m = input_tensor("inv_mass", TensorSpec((n_idx,), dtype=dtype, role="input"))
    b_i = input_tensor("bond_i", TensorSpec((b_idx,), dtype="int64", role="input"))
    b_j = input_tensor("bond_j", TensorSpec((b_idx,), dtype="int64", role="input"))
    d0_sq = input_tensor("d0_sq", TensorSpec((b_idx,), dtype=dtype, role="input"))

    ri = runtime_indexed_select(r_in, ((0, b_i),), b_idx)
    rj = runtime_indexed_select(r_in, ((0, b_j),), b_idx)
    dr = add(rj, ri, coefficients=(1, -1))
    dist2 = reduce_sum(multiply(dr, dr), (1,))
    diff = add(dist2, d0_sq, coefficients=(1, -1))
    err_sq = multiply(diff, diff)

    tol_sq_f = Fraction(str(tol)) ** 2
    if tol_sq_f <= 0:
        raise ValueError(f"tol must be positive, got {tol!r}")
    tol_sq_c = broadcast(
        constant(
            tol_sq_f,
            TensorSpec((), dtype=dtype, role="constant"),
        ),
        (b_idx,),
        (),
    )
    one_b = broadcast(
        constant(1, TensorSpec(dtype=dtype, role="constant")), (b_idx,), ()
    )
    zero_b = broadcast(
        constant(0, TensorSpec(dtype=dtype, role="constant")), (b_idx,), ()
    )
    n_violated = reduce_sum(
        where(compare("greater", err_sq, tol_sq_c), one_b, zero_b), (0,)
    )
    cond_node = compare(
        "greater",
        n_violated,
        constant(Fraction(1, 2), TensorSpec((), dtype=dtype, role="constant")),
    )

    # Body update (damped by 0.5 for unconditional Jacobi convergence on coupled chains/water)
    ri_old = runtime_indexed_select(r_old, ((0, b_i),), b_idx)
    rj_old = runtime_indexed_select(r_old, ((0, b_j),), b_idx)
    dr_old = add(rj_old, ri_old, coefficients=(1, -1))
    mi = runtime_indexed_select(inv_m, ((0, b_i),), b_idx)
    mj = runtime_indexed_select(inv_m, ((0, b_j),), b_idx)
    dot_d = reduce_sum(multiply(dr, dr_old), (1,))
    eps_c = broadcast(
        constant(Fraction(1, 10**14), TensorSpec(dtype=dtype, role="constant")),
        (b_idx,),
        (),
    )
    denom = multiply(add(mi, mj), add(dot_d, eps_c))
    damp_f = (
        damping
        if isinstance(damping, Fraction)
        else Fraction(str(damping)).limit_denominator(10**6)
    )
    lam = divide(
        add(
            broadcast(
                constant(0, TensorSpec(dtype=dtype, role="constant")), (b_idx,), ()
            ),
            diff,
            coefficients=(0, damp_f / 2),
        ),
        denom,
    )

    step_i = multiply(broadcast(multiply(mi, lam), (b_idx, c_idx), (0,)), dr_old)
    step_j = multiply(broadcast(multiply(mj, lam), (b_idx, c_idx), (0,)), dr_old)
    delta_i = runtime_indexed_scatter_add(step_i, ((0, b_i),), (n_idx, c_idx))
    delta_j = runtime_indexed_scatter_add(step_j, ((0, b_j),), (n_idx, c_idx))
    r_next = add(add(r_in, delta_i), delta_j, coefficients=(1, -1))

    return WhileLoopProgram(
        cond=optimize(Program({"cond": cond_node})),
        body=optimize(Program({"r_next": r_next})),
        carry_inputs=("r",),
        carry_outputs=("r_next",),
        param_inputs=("r_old", "inv_mass", "bond_i", "bond_j", "d0_sq"),
        max_steps=max_steps,
    )


def compile_resident_shake(
    *,
    n_atoms: int,
    n_bonds: int,
    tol: float = 1e-10,
    max_steps: int = 256,
    damping: float | Fraction = Fraction(3, 5),
    dtype: str = "float64",
    backend: typing.Literal["cpu", "cuda"] = "cpu",
    target: str = "sm_120",
    cache_dir: str | None = None,
    use_conditional_graph: bool = True,
) -> CompiledResidentWhile:
    """Compile a zero-host-sync SHAKE constraint solver on CPU or CUDA."""
    loop = build_shake_while_loop(
        n_atoms=n_atoms,
        n_bonds=n_bonds,
        tol=tol,
        max_steps=max_steps,
        damping=damping,
        dtype=dtype,
    )
    return compile_resident_while(
        loop,
        backend=backend,
        target=target,
        cache_dir=cache_dir,
        use_conditional_graph=use_conditional_graph,
    )


def rattle_velocity_projection(
    positions: np.ndarray,
    velocities: np.ndarray,
    inv_mass: np.ndarray,
    bond_i: np.ndarray,
    bond_j: np.ndarray,
    *,
    tol: float = 1e-11,
    max_iter: int = 256,
) -> np.ndarray:
    """Project velocities onto the holonomic bond tangent manifold ``(v_j - v_i) · r_ij = 0``."""
    r = np.asarray(positions, dtype=np.float64)
    v = np.asarray(velocities, dtype=np.float64).copy()
    im = np.asarray(inv_mass, dtype=np.float64)
    bi = np.asarray(bond_i, dtype=np.int64)
    bj = np.asarray(bond_j, dtype=np.int64)
    if bi.size == 0:
        return v
    dr = r[bj] - r[bi]
    dr2 = np.sum(dr * dr, axis=-1)
    m_sum = im[bi] + im[bj]
    for _ in range(max_iter):
        dv = v[bj] - v[bi]
        dot = np.sum(dv * dr, axis=-1)
        if np.max(np.abs(dot)) <= tol:
            break
        k_mul = dot / np.maximum(m_sum * dr2, 1e-30) * 0.65
        np.add.at(v, bi, (im[bi] * k_mul)[:, None] * dr)
        np.add.at(v, bj, -(im[bj] * k_mul)[:, None] * dr)
    return v


# ---------------------------------------------------------------------------
# 4. PIMD Ring-Polymer Normal-Mode Propagator (Native FFT / cuFFT) & RESPA
# ---------------------------------------------------------------------------


def pimd_normal_mode_step(
    q_beads: np.ndarray,
    p_beads: np.ndarray,
    *,
    masses: np.ndarray,
    dt: float,
    beta: float,
    hbar: float = 1.0,
    backend: typing.Literal["cpu", "cuda"] = "cpu",
    target: str = "sm_120",
    cache_dir: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact free ring-polymer normal-mode step for Path-Integral MD using native FFT/cuFFT.

    Transforms ``(P, N, 3)`` bead positions and momenta along the bead axis
    ``axis=0`` via :func:`compile_native_fft`, applies exact harmonic Cayman
    rotations for each Matsubara normal mode ``omega_k = 2 * omega_P * sin(pi*k/P)``,
    and transforms back.
    """
    q = np.asarray(q_beads, dtype=np.float64)
    p = np.asarray(p_beads, dtype=np.float64)
    if q.ndim != 3 or q.shape != p.shape:
        raise ValueError(f"Expected (P, N, 3) bead arrays, got {q.shape} and {p.shape}")
    n_beads = q.shape[0]
    m = np.asarray(masses, dtype=np.float64).reshape(1, -1, 1)

    fft_fwd = compile_native_fft(
        q.shape,
        axes=(0,),
        inverse=False,
        norm="ortho",
        dtype="complex128",
        backend=backend,
        target=target,
        cache_dir=cache_dir,
    )
    fft_inv = compile_native_fft(
        q.shape,
        axes=(0,),
        inverse=True,
        norm="ortho",
        dtype="complex128",
        backend=backend,
        target=target,
        cache_dir=cache_dir,
    )
    try:
        qk = fft_fwd.run(q.astype(np.complex128))
        pk = fft_fwd.run(p.astype(np.complex128))
        omega_p = float(n_beads) / (float(beta) * float(hbar))
        k_idx = np.arange(n_beads, dtype=np.float64)
        omega_k = 2.0 * omega_p * np.sin(math.pi * k_idx / float(n_beads))
        qk_new = np.empty_like(qk)
        pk_new = np.empty_like(pk)
        # Mode 0 (centroid): free drift
        qk_new[0] = qk[0] + (dt / m[0]) * pk[0]
        pk_new[0] = pk[0]
        if n_beads > 1:
            wk = omega_k[1:, None, None]
            cw = np.cos(wk * dt)
            sw = np.sin(wk * dt)
            qk_new[1:] = cw * qk[1:] + (sw / (m * wk)) * pk[1:]
            pk_new[1:] = -(m * wk * sw) * qk[1:] + cw * pk[1:]
        q_out = fft_inv.run(qk_new).real
        p_out = fft_inv.run(pk_new).real
        return q_out, p_out
    finally:
        fft_fwd.close()
        fft_inv.close()


def compile_respa_inner_scan(
    fast_force_builder: Callable[[Node], Node],
    *,
    n_atoms: int,
    dt_inner: float | Fraction,
    dtype: str = "float64",
    backend: typing.Literal["cpu", "cuda"] = "cpu",
    target: str = "sm_120",
    cache_dir: str | None = None,
) -> CompiledResidentScan:
    """Compile the fast inner velocity-Verlet loop of an r-RESPA multi-timestep integrator."""
    n_idx = Index("n", IndexSpace(f"_array_extent_{n_atoms}", "matrix", n_atoms))
    c_idx = Index("c", IndexSpace("_array_extent_3", "matrix", 3))
    r_in = input_tensor("r", TensorSpec((n_idx, c_idx), dtype=dtype, role="input"))
    v_in = input_tensor("v", TensorSpec((n_idx, c_idx), dtype=dtype, role="input"))
    f_in = input_tensor("f_fast", TensorSpec((n_idx, c_idx), dtype=dtype, role="input"))
    inv_m = input_tensor("inv_mass", TensorSpec((n_idx,), dtype=dtype, role="input"))

    dt_f = dt_inner if isinstance(dt_inner, Fraction) else Fraction(str(dt_inner))
    if dt_f <= 0:
        raise ValueError(f"dt_inner must be positive, got {dt_inner!r}")
    half_dt = dt_f / 2
    inv_m_b = broadcast(inv_m, (n_idx, c_idx), (0,))
    v_half = add(v_in, multiply(f_in, inv_m_b), coefficients=(1, half_dt))
    r_next = add(r_in, v_half, coefficients=(1, dt_f))
    f_next = fast_force_builder(r_next)
    v_next = add(v_half, multiply(f_next, inv_m_b), coefficients=(1, half_dt))

    body_prog = optimize(
        Program({"r_next": r_next, "v_next": v_next, "f_next": f_next})
    )
    carry_set = {"r", "v", "f_fast"}
    extra_params = tuple(
        nd.attrs["name"]
        for nd in body_prog.live_nodes
        if nd.op == "input"
        and nd.attrs["name"] not in carry_set
        and nd.attrs["name"] != "inv_mass"
    )
    scan = ScanProgram(
        body=body_prog,
        carry_inputs=("r", "v", "f_fast"),
        carry_outputs=("r_next", "v_next", "f_next"),
        param_inputs=("inv_mass",) + extra_params,
    )
    return compile_resident_scan(
        scan, backend=backend, target=target, cache_dir=cache_dir
    )


__all__ = [
    "CompiledPmeReciprocal",
    "PmeResult",
    "build_shake_while_loop",
    "build_verlet_skin_while_loop",
    "compile_pme_reciprocal",
    "compile_resident_shake",
    "compile_resident_verlet_md",
    "compile_respa_inner_scan",
    "pimd_normal_mode_step",
    "rattle_velocity_projection",
]
