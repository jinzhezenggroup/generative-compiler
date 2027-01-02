"""Pure-TensorIR Woodbury / low-rank projected direct linear solvers.

Solves batched linear systems of the form

    (diag(D) + U @ M @ V^T) X = B      (general low-rank coupling, r << n)

or the symmetric SPD unit-coupling specialization

    (diag(D) + U @ U^T) X = B          (D > 0, uses Cholesky on r x r capacitance)

in O(n r^2 + r^3 + n r k) work with zero Krylov iterations, using only standard
TensorIR primitives (``divide``, ``einsum``, ``add``, ``cholesky``,
``triangular_solve``, ``solve``).

Because every stage is a pure TensorIR :class:`Program`, it lowers directly to
CPU and CUDA AOT and supports exact forward-mode (JVP) and reverse-mode (VJP)
automatic differentiation through the solve.

The general form uses the singularity-safe capacitance identity

    X = D^{-1} B - D^{-1} U Y,   (I_r + M V^T D^{-1} U) Y = M V^T D^{-1} B,

which never inverts ``M`` and therefore remains exact even when ``M`` is
indefinite, non-symmetric, or singular (e.g. rank-deficient auxiliary coupling).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..ir.ir import (
    Node,
    add,
    broadcast,
    cholesky,
    constant,
    divide,
    einsum,
    input_tensor,
    solve,
    triangular_solve,
)
from ..ir.program import Program
from ..ir.types import Index, IndexSpace, TensorSpec

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np  # noqa: TID251


def _identity_node(r: int, r_idx: Index, r2_idx: Index, dtype: str) -> Node:
    eye = tuple(1 if i == j else 0 for i in range(r) for j in range(r))
    return constant(eye, TensorSpec((r_idx, r2_idx), dtype=dtype, role="constant"))


def _validate_dims(
    n: int, r: int, k: int | None = None, dtype: str = "float64"
) -> None:
    if type(n) is not int or n <= 0:
        raise ValueError(f"state dimension n must be a positive int, got {n!r}")
    if type(r) is not int or r <= 0:
        raise ValueError(f"low-rank dimension r must be a positive int, got {r!r}")
    if k is not None and (type(k) is not int or k <= 0):
        raise ValueError(f"RHS batch dimension k must be a positive int, got {k!r}")
    if dtype not in ("float32", "float64"):
        raise ValueError(f"Woodbury solver requires float32 or float64, got {dtype!r}")


def _inv_diag_scale(d_vec: Node, mat: Node, n_idx: Index, col_idx: Index) -> Node:
    """Compute diag(D)^{-1} @ mat via broadcast division (preserves AD)."""
    d_bcast = broadcast(d_vec, (n_idx, col_idx), (0,))
    return divide(mat, d_bcast)


def build_woodbury_factor_program(
    n: int,
    r: int,
    *,
    symmetric_unit_coupling: bool = False,
    dtype: str = "float64",
) -> Program:
    """Build a pure-TensorIR program that factors the ``r x r`` capacitance matrix.

    - ``symmetric_unit_coupling=True`` (for ``A = diag(D) + U U^T``, ``D > 0``):
      inputs ``{"D": (n,), "U": (n, r)}``,
      outputs ``{"L": (r, r), "d_inv_U": (n, r)}`` where ``L = cholesky(I_r + U^T D^{-1} U)``.
    - ``symmetric_unit_coupling=False`` (for ``A = diag(D) + U M V^T``):
      inputs ``{"D": (n,), "U": (n, r), "V": (n, r), "M": (r, r)}``,
      outputs ``{"W": (r, r), "d_inv_U": (n, r)}`` where ``W = I_r + M (V^T D^{-1} U)``.
    """
    _validate_dims(n, r, dtype=dtype)
    n_space = IndexSpace(f"woodbury_n_{n}", "matrix", n)
    r_space = IndexSpace(f"woodbury_r_{r}", "matrix", r)
    n_idx = Index("n", n_space)
    r_idx = Index("r", r_space)
    r2_idx = Index("s", r_space)

    d_in = input_tensor(
        "D", TensorSpec((n_idx,), dtype=dtype, role="input", differentiable=True)
    )
    u_in = input_tensor(
        "U", TensorSpec((n_idx, r_idx), dtype=dtype, role="input", differentiable=True)
    )
    d_inv_u = _inv_diag_scale(d_in, u_in, n_idx, r_idx)
    eye = _identity_node(r, r_idx, r2_idx, dtype)

    if symmetric_unit_coupling:
        gram = einsum("nr,ns->rs", u_in, d_inv_u)
        cap = add(eye, gram)
        chol = cholesky(cap)
        return Program({"L": chol, "d_inv_U": d_inv_u})

    v_in = input_tensor(
        "V", TensorSpec((n_idx, r_idx), dtype=dtype, role="input", differentiable=True)
    )
    m_in = input_tensor(
        "M", TensorSpec((r_idx, r2_idx), dtype=dtype, role="input", differentiable=True)
    )
    v_d_inv_u = einsum("nr,ns->rs", v_in, d_inv_u)
    mvdu = einsum("ra,as->rs", m_in, v_d_inv_u)
    cap = add(eye, mvdu)
    return Program({"W": cap, "d_inv_U": d_inv_u})


def build_woodbury_apply_program(
    n: int,
    r: int,
    k: int,
    *,
    symmetric_unit_coupling: bool = False,
    dtype: str = "float64",
) -> Program:
    """Build a pure-TensorIR program applying pre-factored Woodbury data to ``B (n, k)``.

    - ``symmetric_unit_coupling=True``:
      inputs ``{"D": (n,), "U": (n, r), "L": (r, r), "d_inv_U": (n, r), "B": (n, k)}``,
      output ``{"X": (n, k)}``.
    - ``symmetric_unit_coupling=False``:
      inputs ``{"D": (n,), "V": (n, r), "M": (r, r), "W": (r, r), "d_inv_U": (n, r), "B": (n, k)}``,
      output ``{"X": (n, k)}``.
    """
    _validate_dims(n, r, k, dtype=dtype)
    n_space = IndexSpace(f"woodbury_n_{n}", "matrix", n)
    r_space = IndexSpace(f"woodbury_r_{r}", "matrix", r)
    k_space = IndexSpace(f"woodbury_k_{k}", "matrix", k)
    n_idx = Index("n", n_space)
    r_idx = Index("r", r_space)
    r2_idx = Index("s", r_space)
    k_idx = Index("k", k_space)

    d_in = input_tensor(
        "D", TensorSpec((n_idx,), dtype=dtype, role="input", differentiable=True)
    )
    d_inv_u = input_tensor(
        "d_inv_U",
        TensorSpec((n_idx, r_idx), dtype=dtype, role="input", differentiable=True),
    )
    b_in = input_tensor(
        "B", TensorSpec((n_idx, k_idx), dtype=dtype, role="input", differentiable=True)
    )
    d_inv_b = _inv_diag_scale(d_in, b_in, n_idx, k_idx)

    if symmetric_unit_coupling:
        u_in = input_tensor(
            "U",
            TensorSpec((n_idx, r_idx), dtype=dtype, role="input", differentiable=True),
        )
        chol = input_tensor(
            "L",
            TensorSpec((r_idx, r2_idx), dtype=dtype, role="input", differentiable=True),
        )
        proj_rhs = einsum("nr,nk->rk", u_in, d_inv_b)
        y_half = triangular_solve(chol, proj_rhs, lower=True, transpose_a=False)
        y_sol = triangular_solve(chol, y_half, lower=True, transpose_a=True)
    else:
        v_in = input_tensor(
            "V",
            TensorSpec((n_idx, r_idx), dtype=dtype, role="input", differentiable=True),
        )
        m_in = input_tensor(
            "M",
            TensorSpec((r_idx, r2_idx), dtype=dtype, role="input", differentiable=True),
        )
        w_in = input_tensor(
            "W",
            TensorSpec((r_idx, r2_idx), dtype=dtype, role="input", differentiable=True),
        )
        v_d_inv_b = einsum("nr,nk->rk", v_in, d_inv_b)
        proj_rhs = einsum("ra,ak->rk", m_in, v_d_inv_b)
        y_sol = solve(w_in, proj_rhs)

    corr = einsum("nr,rk->nk", d_inv_u, y_sol)
    x_out = add(d_inv_b, corr, coefficients=(1, -1))
    return Program({"X": x_out})


def build_woodbury_solve_program(
    n: int,
    r: int,
    k: int,
    *,
    symmetric_unit_coupling: bool = False,
    dtype: str = "float64",
) -> Program:
    """Build a single end-to-end differentiable TensorIR Woodbury solve program.

    Computes ``X = (diag(D) + U M V^T)^{-1} B`` (or ``(diag(D) + U U^T)^{-1} B``
    via Cholesky when ``symmetric_unit_coupling=True``).
    """
    _validate_dims(n, r, k, dtype=dtype)
    n_space = IndexSpace(f"woodbury_n_{n}", "matrix", n)
    r_space = IndexSpace(f"woodbury_r_{r}", "matrix", r)
    k_space = IndexSpace(f"woodbury_k_{k}", "matrix", k)
    n_idx = Index("n", n_space)
    r_idx = Index("r", r_space)
    r2_idx = Index("s", r_space)
    k_idx = Index("k", k_space)

    d_in = input_tensor(
        "D", TensorSpec((n_idx,), dtype=dtype, role="input", differentiable=True)
    )
    u_in = input_tensor(
        "U", TensorSpec((n_idx, r_idx), dtype=dtype, role="input", differentiable=True)
    )
    b_in = input_tensor(
        "B", TensorSpec((n_idx, k_idx), dtype=dtype, role="input", differentiable=True)
    )

    d_inv_u = _inv_diag_scale(d_in, u_in, n_idx, r_idx)
    d_inv_b = _inv_diag_scale(d_in, b_in, n_idx, k_idx)
    eye = _identity_node(r, r_idx, r2_idx, dtype)

    if symmetric_unit_coupling:
        cap = add(eye, einsum("nr,ns->rs", u_in, d_inv_u))
        chol = cholesky(cap)
        proj_rhs = einsum("nr,nk->rk", u_in, d_inv_b)
        y_half = triangular_solve(chol, proj_rhs, lower=True, transpose_a=False)
        y_sol = triangular_solve(chol, y_half, lower=True, transpose_a=True)
    else:
        v_in = input_tensor(
            "V",
            TensorSpec((n_idx, r_idx), dtype=dtype, role="input", differentiable=True),
        )
        m_in = input_tensor(
            "M",
            TensorSpec((r_idx, r2_idx), dtype=dtype, role="input", differentiable=True),
        )
        v_d_inv_u = einsum("nr,ns->rs", v_in, d_inv_u)
        cap = add(eye, einsum("ra,as->rs", m_in, v_d_inv_u))
        v_d_inv_b = einsum("nr,nk->rk", v_in, d_inv_b)
        proj_rhs = einsum("ra,ak->rk", m_in, v_d_inv_b)
        y_sol = solve(cap, proj_rhs)

    corr = einsum("nr,rk->nk", d_inv_u, y_sol)
    x_out = add(d_inv_b, corr, coefficients=(1, -1))
    return Program({"X": x_out})


@dataclass(frozen=True)
class WoodburyProjectedSolver:
    """Pre-factored Woodbury direct solver for ``(diag(D) + U M V^T) x = b``.

    Factors the ``r x r`` capacitance matrix once via pure TensorIR and solves
    arbitrary single or batched right-hand sides in ``O(n r)`` work with zero
    Krylov iterations. Callable directly as an ``implicit_ad`` solver callback
    ``solver(matvec, rhs) -> sol`` (supports transpose solve via ``transpose=True``).
    """

    d_vec: np.ndarray
    u_mat: np.ndarray
    v_mat: np.ndarray
    m_mat: np.ndarray | None
    symmetric_unit_coupling: bool
    factor: np.ndarray
    d_inv_u: np.ndarray

    @property
    def state_dim(self) -> int:
        return int(self.d_vec.shape[0])

    @property
    def rank(self) -> int:
        return int(self.u_mat.shape[1])

    def solve_batch(self, rhs: np.ndarray) -> np.ndarray:
        """Solve ``A X = B`` for 1D ``(n,)`` or 2D ``(n, k)`` RHS."""
        # Lazy runtime imports keep pure-IR Woodbury program builders usable in
        # dependency-free codegen environments (e.g. ``python -S``).
        import numpy as np  # noqa: TID251

        from ..ir.interpreter import execute

        b = np.asarray(rhs, dtype=np.float64)
        squeeze = b.ndim == 1
        b2 = b[:, None] if squeeze else b
        if b2.ndim != 2 or b2.shape[0] != self.state_dim:
            raise ValueError(
                f"expected RHS of shape ({self.state_dim},) or ({self.state_dim}, k), got {b.shape}"
            )
        apply_prog = build_woodbury_apply_program(
            self.state_dim,
            self.rank,
            b2.shape[1],
            symmetric_unit_coupling=self.symmetric_unit_coupling,
            dtype="float64",
        )
        if self.symmetric_unit_coupling:
            feed = {
                "D": self.d_vec,
                "U": self.u_mat,
                "L": self.factor,
                "d_inv_U": self.d_inv_u,
                "B": b2,
            }
        else:
            assert self.m_mat is not None
            feed = {
                "D": self.d_vec,
                "V": self.v_mat,
                "M": self.m_mat,
                "W": self.factor,
                "d_inv_U": self.d_inv_u,
                "B": b2,
            }
        sol = np.asarray(execute(apply_prog, feed).outputs["X"], dtype=np.float64)
        return sol[:, 0] if squeeze else sol

    def as_implicit_solver(
        self, *, verify_tol: float | None = None
    ) -> Callable[[Callable[[np.ndarray], np.ndarray], np.ndarray], np.ndarray]:
        """Return a solver callback compatible with :mod:`implicit_ad`."""

        def _solve(
            matvec: Callable[[np.ndarray], np.ndarray], rhs: np.ndarray
        ) -> np.ndarray:
            import numpy as np  # noqa: TID251

            sol = self.solve_batch(rhs)
            if verify_tol is not None:
                res = np.linalg.norm(matvec(sol) - rhs)
                scale = max(1.0, float(np.linalg.norm(rhs)))
                if res > verify_tol * scale:
                    raise RuntimeError(
                        f"Woodbury projected solve residual {res:.3e} exceeds "
                        f"tolerance {verify_tol * scale:.3e}"
                    )
            return sol

        return _solve


def factor_woodbury_operator(
    d_vec: np.ndarray,
    u_mat: np.ndarray,
    v_mat: np.ndarray | None = None,
    m_mat: np.ndarray | None = None,
    *,
    transpose: bool = False,
) -> WoodburyProjectedSolver:
    """Factor ``A = diag(D) + U M V^T`` (or ``A^T = diag(D) + V M^T U^T``) once.

    When ``v_mat is None`` and ``m_mat is None``, assumes symmetric unit
    coupling ``A = diag(D) + U U^T`` and uses Cholesky factorization.
    """
    import numpy as np  # noqa: TID251

    from ..ir.interpreter import execute

    d = np.asarray(d_vec, dtype=np.float64)
    u = np.asarray(u_mat, dtype=np.float64)
    if d.ndim != 1 or u.ndim != 2 or d.shape[0] != u.shape[0]:
        raise ValueError(
            f"incompatible shapes for D {d.shape} and U {u.shape}; expected (n,) and (n, r)"
        )
    if not np.all(np.isfinite(d)) or np.any(d == 0.0):
        raise ValueError("diagonal D must be finite and strictly non-zero")
    n, r = u.shape
    symmetric_unit = v_mat is None and m_mat is None
    if symmetric_unit:
        if np.any(d <= 0.0):
            raise ValueError(
                "symmetric unit-coupling Cholesky Woodbury requires strictly positive D"
            )
        prog = build_woodbury_factor_program(
            n, r, symmetric_unit_coupling=True, dtype="float64"
        )
        out = execute(prog, {"D": d, "U": u}).outputs
        return WoodburyProjectedSolver(
            d_vec=d,
            u_mat=u,
            v_mat=u,
            m_mat=None,
            symmetric_unit_coupling=True,
            factor=np.asarray(out["L"], dtype=np.float64),
            d_inv_u=np.asarray(out["d_inv_U"], dtype=np.float64),
        )

    v = u if v_mat is None else np.asarray(v_mat, dtype=np.float64)
    m = (
        np.eye(r, dtype=np.float64)
        if m_mat is None
        else np.asarray(m_mat, dtype=np.float64)
    )
    if v.shape != (n, r):
        raise ValueError(f"V must have shape {(n, r)}, got {v.shape}")
    if m.shape != (r, r):
        raise ValueError(f"M must have shape {(r, r)}, got {m.shape}")
    if transpose:
        u, v, m = v, u, m.T.copy()
    prog = build_woodbury_factor_program(
        n, r, symmetric_unit_coupling=False, dtype="float64"
    )
    out = execute(prog, {"D": d, "U": u, "V": v, "M": m}).outputs
    return WoodburyProjectedSolver(
        d_vec=d,
        u_mat=u,
        v_mat=v,
        m_mat=m,
        symmetric_unit_coupling=False,
        factor=np.asarray(out["W"], dtype=np.float64),
        d_inv_u=np.asarray(out["d_inv_U"], dtype=np.float64),
    )
