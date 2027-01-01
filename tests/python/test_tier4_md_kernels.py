"""Tests for Tier 4 MD kernels: resident Verlet+skin, PME B-spline+FFT, SHAKE/RATTLE, PIMD, RESPA."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from generative_compiler.tensor import (
    TensorSpec,
    add,
    broadcast,
    compile_pme_reciprocal,
    compile_resident_shake,
    compile_resident_verlet_md,
    compile_respa_inner_scan,
    constant,
    pimd_normal_mode_step,
    rattle_velocity_projection,
)

if TYPE_CHECKING:
    from pathlib import Path

    from generative_compiler.tensor import Node


def _harmonic_force(r: Node) -> Node:
    z = broadcast(
        constant(0, TensorSpec(dtype=r.spec.dtype, role="constant")), r.spec.indices, ()
    )
    return add(z, r, coefficients=(0, -1))


def test_tier4_resident_verlet_skin_and_respa(tmp_path: Path) -> None:
    """Verify multi-replica velocity-Verlet with skin-displacement exit and r-RESPA inner scan."""
    rng = np.random.default_rng(101)
    md = compile_resident_verlet_md(
        _harmonic_force,
        n_atoms=6,
        dt=0.05,
        max_steps=40,
        n_replicas=2,
        backend="cpu",
        cache_dir=str(tmp_path),
    )
    try:
        r0 = rng.normal(size=(2, 6, 3)) * 0.2
        v0 = rng.normal(size=(2, 6, 3)) * 0.5
        inv_m = np.ones((2, 6), dtype=np.float64)
        res = md(
            {"r": r0, "v": v0, "f": -r0},
            {"r_ref": r0, "inv_mass": inv_m, "half_skin_sq": np.array(0.0225)},
        )
        assert res.converged and 1 <= res.steps < 40
        h0 = 0.5 * np.sum(v0**2 + r0**2)
        h1 = 0.5 * np.sum(res.final_carry["v"] ** 2 + res.final_carry["r"] ** 2)
        np.testing.assert_allclose(h1, h0, rtol=1e-3)
    finally:
        md.close()

    respa = compile_respa_inner_scan(
        _harmonic_force,
        n_atoms=4,
        dt_inner=0.01,
        backend="cpu",
        cache_dir=str(tmp_path),
    )
    try:
        r_s = rng.normal(size=(4, 3))
        v_s = rng.normal(size=(4, 3))
        out = respa(
            {"r": r_s, "v": v_s, "f_fast": -r_s},
            params={"inv_mass": np.ones(4)},
            length=10,
        )
        assert out.steps == 10
        np.testing.assert_allclose(
            0.5 * np.sum(out.final_carry["v"] ** 2 + out.final_carry["r"] ** 2),
            0.5 * np.sum(v_s**2 + r_s**2),
            rtol=1e-4,
        )
    finally:
        respa.close()


def test_tier4_pme_bspline_native_fft_forces_and_virial(tmp_path: Path) -> None:
    """Verify PME B-spline + native 3D FFT analytical forces match finite differences."""
    rng = np.random.default_rng(19)
    pme = compile_pme_reciprocal(
        (16, 16, 16),
        alpha=0.35,
        order=4,
        dtype="float64",
        backend="cpu",
        cache_dir=str(tmp_path),
    )
    try:
        pos = rng.uniform(0.0, 10.0, size=(8, 3))
        q = np.array([1.0, -1.0, 0.5, -0.5, 0.8, -0.8, 0.3, -0.3])
        box = np.array([10.0, 10.0, 10.0])
        out = pme.evaluate(pos, q, box)
        eps = 1e-6
        for i in range(3):
            for c in range(3):
                pp = pos.copy()
                pp[i, c] += eps
                pm = pos.copy()
                pm[i, c] -= eps
                fd = -(
                    pme.evaluate(pp, q, box).energy - pme.evaluate(pm, q, box).energy
                ) / (2.0 * eps)
                np.testing.assert_allclose(out.forces[i, c], fd, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(out.virial, out.virial.T, atol=1e-12)
    finally:
        pme.close()


def test_tier4_shake_rattle_and_pimd_normal_modes(tmp_path: Path) -> None:
    """Verify resident SHAKE/RATTLE bond constraints and PIMD ring-polymer energy conservation."""
    rng = np.random.default_rng(77)
    shake = compile_resident_shake(
        n_atoms=3,
        n_bonds=3,
        tol=1e-10,
        max_steps=256,
        backend="cpu",
        cache_dir=str(tmp_path),
    )
    try:
        r_old = np.array(
            [[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.24, 0.927, 0.0]], dtype=np.float64
        )
        bi = np.array([0, 0, 1], dtype=np.int64)
        bj = np.array([1, 2, 2], dtype=np.int64)
        d0_sq = np.sum((r_old[bj] - r_old[bi]) ** 2, axis=-1)
        r_unc = r_old + rng.normal(size=(3, 3)) * 0.03
        inv_m = np.array([1.0 / 16.0, 1.0, 1.0], dtype=np.float64)
        sh_res = shake(
            {"r": r_unc},
            {
                "r_old": r_old,
                "inv_mass": inv_m,
                "bond_i": bi,
                "bond_j": bj,
                "d0_sq": d0_sq,
            },
        )
        assert sh_res.converged
        r_con = sh_res.final_carry["r"]
        np.testing.assert_allclose(
            np.sum((r_con[bj] - r_con[bi]) ** 2, axis=-1), d0_sq, atol=1e-9
        )
        v_con = rattle_velocity_projection(
            r_con, rng.normal(size=(3, 3)), inv_m, bi, bj
        )
        np.testing.assert_allclose(
            np.sum((v_con[bj] - v_con[bi]) * (r_con[bj] - r_con[bi]), axis=-1),
            0.0,
            atol=1e-10,
        )
    finally:
        shake.close()

    n_beads, n_atoms = 8, 4
    q_b = rng.normal(size=(n_beads, n_atoms, 3))
    p_b = rng.normal(size=(n_beads, n_atoms, 3))
    masses = np.array([1.0, 2.0, 1.5, 3.0])

    def _ring_h(q: np.ndarray, p: np.ndarray) -> float:
        return 0.5 * np.sum((p**2) / masses[None, :, None]) + 0.5 * (
            n_beads**2
        ) * np.sum(masses[None, :, None] * (np.roll(q, -1, axis=0) - q) ** 2)

    q_a, p_a = pimd_normal_mode_step(
        q_b,
        p_b,
        masses=masses,
        dt=0.25,
        beta=1.0,
        backend="cpu",
        cache_dir=str(tmp_path),
    )
    np.testing.assert_allclose(_ring_h(q_a, p_a), _ring_h(q_b, p_b), rtol=1e-12)


def test_tier4_pme_order2_nyquist_and_triclinic_virial(tmp_path: Path) -> None:
    """Regression tests for B-spline order=2 derivatives, odd-order Nyquist mode, and triclinic virial."""
    rng = np.random.default_rng(123)
    pos = rng.uniform(0.5, 5.5, size=(6, 3))
    q = np.array([1.0, -1.0, 0.6, -0.6, 0.4, -0.4], dtype=np.float64)
    box = np.array(
        [[6.5, 0.4, 0.0], [0.2, 6.2, 0.3], [0.0, 0.1, 6.8]], dtype=np.float64
    )

    for order in (2, 3, 4):
        pme = compile_pme_reciprocal(
            mesh=(16, 16, 16),
            alpha=0.4,
            order=order,
            backend="cpu",
            cache_dir=str(tmp_path),
        )
        try:
            res = pme.evaluate(pos, q, box)
            assert (
                np.isfinite(res.energy)
                and np.isfinite(res.forces).all()
                and np.isfinite(res.virial).all()
            )
            eps = 1e-6
            # Force vs FD parity (catches order=2 zero derivative and order=3 Nyquist blowup)
            for i in range(2):
                for c in range(3):
                    pp, pm = pos.copy(), pos.copy()
                    pp[i, c] += eps
                    pm[i, c] -= eps
                    fd = -(
                        pme.evaluate(pp, q, box).energy
                        - pme.evaluate(pm, q, box).energy
                    ) / (2.0 * eps)
                    np.testing.assert_allclose(
                        res.forces[i, c], fd, rtol=1e-5, atol=1e-6
                    )
            if order == 4:
                # Full 3x3 triclinic virial vs box-strain FD
                for a in range(3):
                    for b in range(a, 3):
                        strain = np.zeros((3, 3))
                        strain[a, b] += eps
                        strain[b, a] += eps if a != b else 0.0
                        if a != b:
                            strain *= 0.5
                        ep = pme.evaluate(
                            pos @ (np.eye(3) + strain).T,
                            q,
                            box @ (np.eye(3) + strain).T,
                        ).energy
                        em = pme.evaluate(
                            pos @ (np.eye(3) - strain).T,
                            q,
                            box @ (np.eye(3) - strain).T,
                        ).energy
                        np.testing.assert_allclose(
                            res.virial[a, b],
                            -(ep - em) / (2.0 * eps),
                            rtol=1e-5,
                            atol=1e-6,
                        )
        finally:
            pme.close()

    # Empty bond list guard in RATTLE
    v0 = rng.normal(size=(3, 3))
    np.testing.assert_allclose(
        rattle_velocity_projection(
            pos[:3],
            v0,
            np.ones(3),
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
        ),
        v0,
    )
