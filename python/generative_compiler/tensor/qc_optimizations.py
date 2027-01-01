"""Quantum Chemistry (QC) & Tight-Binding compiler optimizations.

Provides four high-impact QC compiler pipelines built purely on TensorIR,
native resident loops, and higher-order automatic differentiation:

1. **Niklasson SP2 / TC2 linear-scaling density matrix purification**
   (:func:`build_sp2_purification_while_loop`, :func:`compile_sp2_purify`) and
   **SCF Loop-Invariant Code Motion (LICM)** (:func:`build_scf_licm_programs`) —
   replaces O(N^3) diagonalization with pure GEMM iterations (100% Tensor Core)
   executing inside a zero-host-sync C++17 or CUDA 12.4 conditional ``WHILE``
   graph, and hoists geometry-fixed overlap factorizations ``L = cholesky(S)``
   out of the SCF loop.
2. **Schwarz shell-pair screening & block-sparse DF-Coulomb contraction**
   (:func:`screen_schwarz_shell_pairs`, :func:`build_screened_df_coulomb_program`) —
   compresses ``(N_aux, N_ao, N_ao)`` 3-center integrals onto a dynamic
   ``N_sig_pairs`` axis using Schwarz upper bounds.
3. **Fused DFT grid XC functional evaluator & automatic higher-order kernels**
   (:func:`build_fused_xc_grid_program`, :func:`derive_xc_kernels`) —
   compiles symbolic LDA (Slater + Chachiyo) and GGA (PBE exchange + Chachiyo)
   into a single fused pointwise kernel over grid batches and automatically
   derives exact ``v_xc`` (1st order) and ``f_xc`` (2nd order, for TDDFT/CPKS)
   via TensorIR AD.
4. **Implicit AD SCF / TB nuclear gradient & response solver**
   (:func:`solve_implicit_scf_response`) — computes exact total derivatives
   ``dE/dtheta`` at any converged SCF/TB fixed point ``R(P*, theta) = 0`` via a
   single matrix-free adjoint linear solve, without storing SCF history.
"""

from __future__ import annotations

import math
import typing
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .ad_program import linearize, transpose_program
from .control_flow import WhileLoopProgram
from .interpreter import execute
from .ir import (
    Node,
    add,
    broadcast,
    cholesky,
    compare,
    constant,
    divide,
    eigh_vectors,
    einsum,
    input_tensor,
    log,
    multiply,
    power,
    reduce_sum,
    runtime_indexed_scatter_add,
    runtime_indexed_select,
    transpose,
    triangular_solve,
    where,
)
from .native_loop import CompiledResidentWhile, compile_resident_while
from .optimize import optimize
from .program import Program
from .types import Index, IndexSpace, TensorSpec

if typing.TYPE_CHECKING:
    from collections.abc import Mapping


# ---------------------------------------------------------------------------
# 1. Niklasson SP2 Linear-Scaling Density Matrix Purification + SCF LICM
# ---------------------------------------------------------------------------


def build_sp2_purification_while_loop(
    *,
    n_ao: int,
    n_occ: int,
    tol: float = 1e-10,
    max_steps: int = 64,
    dtype: str = "float64",
) -> WhileLoopProgram:
    """Build a pure-GEMM Niklasson SP2 density matrix purification :class:`WhileLoopProgram`.

    Starting from the linearly rescaled Fock matrix
    ``X_0 = (eps_max * I - F) / (eps_max - eps_min)`` (whose eigenvalues lie in
    ``[0, 1]`` with occupied states near 1 and virtual states near 0), iterates:
        ``X2 = X @ X``
        ``if Tr(X) >= n_occ: X_next = X2``
        ``else:              X_next = 2 * X - X2``
    until idempotency error ``||X - X^2||_F^2 <= tol^2``.

    Every iteration consists exclusively of one ``N x N`` GEMM and elementwise
    select/trace operations — saturating Tensor Cores and executing inside a
    single CUDA 12.4 conditional ``WHILE`` graph when compiled with
    :func:`compile_sp2_purify`.
    """
    if not (0 < n_occ < n_ao):
        raise ValueError(f"Require 0 < n_occ < n_ao, got n_occ={n_occ}, n_ao={n_ao}")
    i_ax = Index("i", IndexSpace(f"_array_extent_{n_ao}", "matrix", n_ao))
    j_ax = Index("j", IndexSpace(f"_array_extent_{n_ao}", "matrix", n_ao))
    mat_spec = TensorSpec((i_ax, j_ax), dtype=dtype, role="input")
    err_spec = TensorSpec((), dtype=dtype, role="input")

    # Condition checks the scalar idempotency residual carried from the prior body
    # iteration (zero GEMMs in cond; exactly ONE N x N GEMM per iteration in body).
    idem_in = input_tensor("idem_err2", err_spec)
    tol_sq_f = Fraction(str(tol)) ** 2
    if tol_sq_f <= 0:
        raise ValueError(f"tol must be positive, got {tol!r}")
    tol_sq_c = constant(tol_sq_f, TensorSpec((), dtype=dtype, role="constant"))
    cond_node = compare("greater", idem_in, tol_sq_c)

    x_in = input_tensor("X", mat_spec)
    x2 = einsum("ik,kj->ij", x_in, x_in)
    diff = add(x_in, x2, coefficients=(1, -1))
    idem_err2_next = reduce_sum(multiply(diff, diff), (0, 1))

    # O(N) diagonal trace without materializing an N x N identity constant.
    tr_x = einsum("ii->", x_in)
    n_occ_c = constant(n_occ, TensorSpec((), dtype=dtype, role="constant"))
    use_sq = broadcast(compare("greater_equal", tr_x, n_occ_c), (i_ax, j_ax), ())
    two_x_minus_x2 = add(x_in, x2, coefficients=(2, -1))
    x_next = where(use_sq, x2, two_x_minus_x2)

    return WhileLoopProgram(
        cond=optimize(Program({"cond": cond_node})),
        body=optimize(Program({"X_next": x_next, "idem_err2_next": idem_err2_next})),
        carry_inputs=("X", "idem_err2"),
        carry_outputs=("X_next", "idem_err2_next"),
        param_inputs=(),
        max_steps=max_steps,
    )


class _CompiledSp2While(CompiledResidentWhile):
    """Thin wrapper defaulting scalar ``idem_err2`` carry when callers pass only ``{"X": X0}``."""

    def __call__(
        self,
        init_carry: Mapping[str, typing.Any],
        params: Mapping[str, typing.Any] | None = None,
        *,
        max_steps: int | None = None,
    ) -> typing.Any:
        if "idem_err2" not in init_carry:
            x0 = np.asarray(init_carry["X"])
            init_carry = {**init_carry, "idem_err2": np.array(1.0, dtype=x0.dtype)}
        return super().__call__(init_carry, params, max_steps=max_steps)


def gershgorin_initial_sp2_guess(fock: np.ndarray) -> np.ndarray:
    """Compute Gershgorin-bounded initial guess ``X_0 = (emax*I - F) / (emax - emin)``."""
    f = 0.5 * (
        np.asarray(fock, dtype=np.float64) + np.asarray(fock, dtype=np.float64).T
    )
    diag = np.diag(f)
    rad = np.sum(np.abs(f), axis=1) - np.abs(diag)
    emin = float(np.min(diag - rad))
    emax = float(np.max(diag + rad))
    span = max(emax - emin, 1e-12)
    n = f.shape[0]
    return (emax * np.eye(n, dtype=f.dtype) - f) / span


def compile_sp2_purify(
    *,
    n_ao: int,
    n_occ: int,
    tol: float = 1e-10,
    max_steps: int = 64,
    dtype: str = "float64",
    backend: typing.Literal["cpu", "cuda"] = "cpu",
    target: str = "sm_120",
    cache_dir: str | None = None,
    use_conditional_graph: bool = True,
) -> CompiledResidentWhile:
    """Compile a zero-host-sync Niklasson SP2 density purification loop."""
    loop = build_sp2_purification_while_loop(
        n_ao=n_ao, n_occ=n_occ, tol=tol, max_steps=max_steps, dtype=dtype
    )
    compiled = compile_resident_while(
        loop,
        backend=backend,
        target=target,
        cache_dir=cache_dir,
        use_conditional_graph=use_conditional_graph,
    )
    compiled.__class__ = _CompiledSp2While
    return compiled


def build_scf_licm_programs(
    *,
    n_ao: int,
    n_occ: int,
    dtype: str = "float64",
) -> tuple[Program, Program]:
    """Split generalized Roothaan-Hall SCF into geometry-invariant LICM prologue + per-step solver.

    - **Prologue** (hoisted once per geometry): computes ``L = cholesky(S)``
      so ``S = L L^T`` is never refactored across SCF cycles.
    - **Per-step orthogonalized Roothaan step**: transforms ``F_orth = L^{-1} F L^{-T}``
      using ``triangular_solve``, diagonalizes ``F_orth`` via ``eigh_vectors``
      (automatically routed to cuSOLVER/LAPACK for large ``n_ao``), back-transforms
      ``C = L^{-T} C_orth``, and forms the idempotent density matrix ``P = C_occ C_occ^T``.
    """
    i_ax = Index("i", IndexSpace("ao", "matrix", n_ao))
    j_ax = Index("j", IndexSpace("ao", "matrix", n_ao))
    s_in = input_tensor("S", TensorSpec((i_ax, j_ax), dtype=dtype, role="input"))
    l_factor = cholesky(s_in)
    prologue = optimize(Program({"L": l_factor}))

    f_in = input_tensor("F", TensorSpec((i_ax, j_ax), dtype=dtype, role="input"))
    l_in = input_tensor("L", TensorSpec((i_ax, j_ax), dtype=dtype, role="input"))
    # Y = L^{-1} F  ->  F_orth = (L^{-1} Y^T)^T = L^{-1} F L^{-T}
    y = triangular_solve(l_in, f_in, lower=True, transpose_a=False, unit_diagonal=False)
    y_t = transpose(y, (1, 0))
    f_orth_t = triangular_solve(
        l_in, y_t, lower=True, transpose_a=False, unit_diagonal=False
    )
    f_orth = transpose(f_orth_t, (1, 0))
    c_orth = eigh_vectors(f_orth)
    c_ao = triangular_solve(
        l_in, c_orth, lower=True, transpose_a=True, unit_diagonal=False
    )

    # Occupied projection mask (first n_occ columns have weight 1, virtuals 0)
    occ_vals = tuple(1 if col < n_occ else 0 for col in range(n_ao))
    occ_mask = constant(occ_vals, TensorSpec((j_ax,), dtype=dtype, role="constant"))
    c_occ = multiply(c_ao, broadcast(occ_mask, (i_ax, j_ax), (1,)))
    density = einsum("ik,jk->ij", c_occ, c_occ)
    step_prog = optimize(Program({"P": density, "C": c_ao, "F_orth": f_orth}))
    return prologue, step_prog


# ---------------------------------------------------------------------------
# 2. Schwarz Shell-Pair Screening & Block-Sparse DF-Coulomb Contraction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScreenedShellPairs:
    """Compressed Schwarz-screened 3-center DF integrals and pair index maps."""

    b_screened: np.ndarray  # (N_aux, N_sig)
    pair_mu: np.ndarray  # (N_sig,) int64
    pair_nu: np.ndarray  # (N_sig,) int64
    n_ao: int
    n_aux: int
    compression_ratio: float


def screen_schwarz_shell_pairs(
    b_3c: np.ndarray,
    *,
    threshold: float = 1e-10,
) -> ScreenedShellPairs:
    """Compress 3-center DF tensor ``B[P, mu, nu]`` via Schwarz upper bounds ``||B[:, mu, nu]||_2 > threshold``."""
    b = np.asarray(b_3c, dtype=np.float64)
    if b.ndim != 3 or b.shape[1] != b.shape[2]:
        raise ValueError(f"Expected B of shape (N_aux, N_ao, N_ao), got {b.shape}")
    n_aux, n_ao, _ = b.shape
    # Schwarz bound: Q_{mu,nu} = sqrt((mu nu | mu nu)) = ||B[:, mu, nu]||_2
    q_bound = np.sqrt(np.sum(b * b, axis=0))
    mu_idx, nu_idx = np.where(q_bound > float(threshold))
    b_scr = np.ascontiguousarray(b[:, mu_idx, nu_idx])
    ratio = float(mu_idx.size) / float(max(1, n_ao * n_ao))
    return ScreenedShellPairs(
        b_screened=b_scr,
        pair_mu=mu_idx.astype(np.int64),
        pair_nu=nu_idx.astype(np.int64),
        n_ao=n_ao,
        n_aux=n_aux,
        compression_ratio=ratio,
    )


def build_screened_df_coulomb_program(
    *,
    n_aux: int,
    n_ao: int,
    n_sig: int,
    dtype: str = "float64",
) -> Program:
    """Build a dynamic-``N_sig`` Schwarz-screened DF-Coulomb TensorIR Program.

    Computes ``v_P = sum_{s=0}^{N_sig-1} B_sig[P, s] * D[mu[s], nu[s]]`` and
    scatters ``J[mu[s], nu[s]] = sum_P B_sig[P, s] * v_P`` without ever touching
    screened-out zero shell pairs. Compiles cleanly with dynamic symbol ``N_sig``.
    """
    p_ax = Index("p", IndexSpace("aux", "auxiliary", n_aux))
    s_ax = Index("s", IndexSpace("sig_pairs", "pair", n_sig))
    mu_ax = Index("mu", IndexSpace("ao", "matrix", n_ao))
    nu_ax = Index("nu", IndexSpace("ao", "matrix", n_ao))

    b_sig = input_tensor("B_sig", TensorSpec((p_ax, s_ax), dtype=dtype, role="input"))
    d_mat = input_tensor("D", TensorSpec((mu_ax, nu_ax), dtype=dtype, role="input"))
    pair_mu = input_tensor("pair_mu", TensorSpec((s_ax,), dtype="int64", role="input"))
    pair_nu = input_tensor("pair_nu", TensorSpec((s_ax,), dtype="int64", role="input"))

    d_sig = runtime_indexed_select(d_mat, ((0, pair_mu), (1, pair_nu)), s_ax)
    v_aux = einsum("ps,s->p", b_sig, d_sig)
    j_sig = einsum("ps,p->s", b_sig, v_aux)
    j_mat = runtime_indexed_scatter_add(
        j_sig, ((0, pair_mu), (1, pair_nu)), (mu_ax, nu_ax)
    )
    e_j = einsum("s,s->", j_sig, d_sig, coefficient=Fraction(1, 2))
    return optimize(Program({"J": j_mat, "E_J": e_j}))


# ---------------------------------------------------------------------------
# 3. Fused DFT Grid XC Functional Evaluator & Automatic v_xc / f_xc Kernels
# ---------------------------------------------------------------------------


def build_fused_xc_grid_program(
    *,
    n_grid: int,
    functional: typing.Literal["lda", "gga_pbe"] = "gga_pbe",
    dtype: str = "float64",
) -> Program:
    """Build a single-kernel fused DFT XC grid evaluator over ``n_grid`` quadrature points.

    - ``"lda"``: Dirac-Slater exchange + Chachiyo (2016) closed-form spin-unpolarized
      correlation (smooth, analytical, accurate to ~0.1 mHa vs VWN5).
    - ``"gga_pbe"``: PBE GGA exchange enhancement ``F_x(s) = 1 + kappa - kappa / (1 + mu*s^2/kappa)``
      plus Chachiyo correlation, taking ``rho`` (electron density) and ``sigma = |grad rho|^2``.

    All intermediates fuse into a single elementwise pass with zero intermediate
    grid arrays materialized, and are 100% differentiable for automatic
    :func:`derive_xc_kernels` generation of ``v_xc`` and ``f_xc``.
    """
    g_ax = Index("g", IndexSpace(f"_array_extent_{n_grid}", "matrix", n_grid))
    rho = input_tensor(
        "rho", TensorSpec((g_ax,), dtype=dtype, role="parameter", differentiable=True)
    )
    weights = input_tensor("weights", TensorSpec((g_ax,), dtype=dtype, role="input"))

    def _c(val: float | Fraction) -> Node:
        f = (
            val
            if isinstance(val, Fraction)
            else Fraction(val).limit_denominator(10**12)
        )
        return broadcast(
            constant(f, TensorSpec((), dtype=dtype, role="constant")), (g_ax,), ()
        )

    # Smooth dtype-safe density floor to keep derivatives finite and prevent
    # rho^(8/3) subnormal underflow to zero in float32 at vacuum grid points.
    rho_floor = Fraction(1, 10**12) if dtype == "float32" else Fraction(1, 10**18)
    rho_s = add(rho, _c(rho_floor))

    # Slater LDA exchange energy density: e_x = -C_x * rho^(4/3), C_x = (3/4)*(3/pi)^(1/3)
    c_x = 0.75 * ((3.0 / math.pi) ** (1.0 / 3.0))
    rho_13 = power(rho_s, Fraction(1, 3))
    rho_43 = multiply(rho_s, rho_13)
    e_x_lda = multiply(_c(-c_x), rho_43)

    if functional == "gga_pbe":
        sigma = input_tensor(
            "sigma",
            TensorSpec((g_ax,), dtype=dtype, role="parameter", differentiable=True),
        )
        # Reduced gradient squared: s^2 = sigma / (4 * (3*pi^2)^(2/3) * rho^(8/3))
        c_s2 = 4.0 * ((3.0 * math.pi * math.pi) ** (2.0 / 3.0))
        rho_83 = multiply(rho_43, rho_43)
        s2_floor = Fraction(1, 10**30) if dtype == "float32" else Fraction(1, 10**60)
        s2 = divide(sigma, add(multiply(_c(c_s2), rho_83), _c(s2_floor)))
        kappa = 0.804
        mu_pbe = 0.2195149727645171
        # F_x = 1 + kappa - kappa / (1 + (mu/kappa) * s^2)
        denom_fx = add(_c(1), multiply(_c(mu_pbe / kappa), s2))
        f_x = add(_c(1.0 + kappa), divide(_c(-kappa), denom_fx))
        e_x = multiply(e_x_lda, f_x)
    elif functional == "lda":
        e_x = e_x_lda
    else:
        raise ValueError(f"Unsupported XC functional {functional!r}")

    # Chachiyo (2016) LDA correlation: eps_c(r_s) = a * ln(1 + b/r_s + b/r_s^2)
    # where r_s = (3 / (4*pi*rho))^(1/3) => 1/r_s = (4*pi/3)^(1/3) * rho^(1/3)
    a_c = (math.log(2.0) - 1.0) / (2.0 * math.pi * math.pi)  # -0.01554535
    b_c = 20.4562557
    inv_rs_fac = (4.0 * math.pi / 3.0) ** (1.0 / 3.0)
    inv_rs = multiply(_c(inv_rs_fac), rho_13)
    inv_rs2 = multiply(inv_rs, inv_rs)
    arg = add(_c(1), multiply(_c(b_c), add(inv_rs, inv_rs2)))
    eps_c = multiply(_c(a_c), log(arg))
    e_c = multiply(rho_s, eps_c)

    e_xc_density = add(e_x, e_c)
    e_xc_total = reduce_sum(multiply(weights, e_xc_density), (0,))
    return optimize(Program({"e_xc_density": e_xc_density, "E_xc": e_xc_total}))


@dataclass(frozen=True)
class XcKernelPrograms:
    """Automatically differentiated 1st-order (v_xc) and 2nd-order (f_xc) XC programs."""

    vxc_program: Program
    fxc_jvp_program: Program
    vxc_output_map: dict[str, str]
    cotangent_input: str


def derive_xc_kernels(xc_program: Program) -> XcKernelPrograms:
    """Automatically derive exact ``v_xc`` (1st order) and ``f_xc`` (2nd order HVP) programs via AD."""
    from . import ad_program as _adp

    diff_inputs = tuple(
        nd.attrs["name"]
        for nd in xc_program.live_nodes
        if nd.op == "input" and nd.spec.differentiable
    )
    vjp = transpose_program(xc_program, ("E_xc",), inputs=diff_inputs)
    cot_in = next(iter(vjp.input_map))
    # Rebuild v_xc program with inputs differentiable for 2nd-order f_xc linearization!
    repl: dict[Node, Node] = {}
    for nd in vjp.program.live_nodes:
        if nd.op == "input" and nd.attrs["name"] in diff_inputs:
            repl[nd] = input_tensor(
                nd.attrs["name"],
                TensorSpec(
                    nd.spec.indices,
                    dtype=nd.spec.dtype,
                    role="parameter",
                    differentiable=True,
                ),
            )
    vxc_diff = _adp._rebuild(vjp.program, repl)
    fxc_lin = linearize(vxc_diff, diff_inputs, outputs=tuple(vjp.output_map.keys()))
    return XcKernelPrograms(
        vxc_program=optimize(vjp.program),
        fxc_jvp_program=optimize(fxc_lin.program),
        vxc_output_map=dict(vjp.output_map),
        cotangent_input=cot_in,
    )


# ---------------------------------------------------------------------------
# 4. Implicit AD SCF / TB Analytical Nuclear Gradient & Response Solver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ImplicitScfResponseResult:
    """Exact total gradient ``dE/dtheta`` via Implicit Function Theorem adjoint solve."""

    total_grad: dict[str, np.ndarray]
    adjoint_z: np.ndarray
    residual_norm: float
    gmres_iters: int


def solve_implicit_scf_response(
    *,
    energy_program: Program,
    residual_program: Program,
    state_name: str,
    param_names: tuple[str, ...],
    converged_state: np.ndarray,
    params: Mapping[str, np.ndarray],
    energy_output: str = "E",
    residual_output: str = "R",
    rtol: float = 1e-10,
    max_gmres_iter: int = 100,
) -> ImplicitScfResponseResult:
    """Compute exact ``dE/dtheta`` at a converged SCF/TB fixed point ``R(P*, theta) = 0``.

    Uses the Implicit Function Theorem via TensorIR AD (zero SCF history stored):
      1. ``g_P = dE/dP*``, ``g_theta = dE/dtheta`` via ``transpose_program(energy_program)``;
      2. Solves ``(dR/dP*)^T z = g_P`` using matrix-free GMRES where each matvec
         evaluates ``transpose_program(residual_program)``;
      3. Returns ``dE/dtheta = g_theta - (dR/dtheta)^T z``.
    """
    from . import ad_program as _adp

    def _mark_diff(prog: Program, names: set[str]) -> Program:
        repl: dict[Node, Node] = {}
        for nd in prog.live_nodes:
            if nd.op == "input" and nd.attrs["name"] in names:
                repl[nd] = input_tensor(
                    nd.attrs["name"],
                    TensorSpec(
                        nd.spec.indices,
                        dtype=nd.spec.dtype,
                        role="parameter",
                        differentiable=True,
                    ),
                )
        return _adp._rebuild(prog, repl)

    all_diff = (state_name, *param_names)
    if max_gmres_iter < 1:
        raise ValueError(f"max_gmres_iter must be >= 1, got {max_gmres_iter}")

    e_input_nodes = {
        nd.attrs["name"]: nd for nd in energy_program.live_nodes if nd.op == "input"
    }
    r_input_nodes = {
        nd.attrs["name"]: nd for nd in residual_program.live_nodes if nd.op == "input"
    }
    e_live_names = set(e_input_nodes)
    r_live_names = set(r_input_nodes)
    e_diff = tuple(nm for nm in all_diff if nm in e_live_names)
    r_diff = tuple(nm for nm in all_diff if nm in r_live_names)
    if state_name not in r_diff:
        raise ValueError(f"Residual program does not depend on state {state_name!r}")

    e_vjp = transpose_program(
        _mark_diff(energy_program, set(e_diff)), (energy_output,), inputs=e_diff
    )
    r_vjp = transpose_program(
        _mark_diff(residual_program, set(r_diff)), (residual_output,), inputs=r_diff
    )

    all_input_nodes = {**e_input_nodes, **r_input_nodes}
    raw_feeds: dict[str, np.ndarray] = {state_name: np.asarray(converged_state)}
    for k, val in params.items():
        if k in all_input_nodes or k in param_names:
            raw_feeds[k] = np.asarray(val)

    e_feeds = {
        k: np.asarray(raw_feeds[k], dtype=np.dtype(e_input_nodes[k].spec.dtype))
        for k in e_live_names
        if k in raw_feeds
    }
    e_cot = next(iter(e_vjp.input_map))
    e_cot_node = next(
        nd
        for nd in e_vjp.program.live_nodes
        if nd.op == "input" and nd.attrs["name"] == e_cot
    )
    e_grads = execute(
        e_vjp.program,
        {**e_feeds, e_cot: np.array(1.0, dtype=np.dtype(e_cot_node.spec.dtype))},
    ).outputs
    e_by_orig = {
        orig: np.asarray(e_grads[g_nm], dtype=np.float64)
        for g_nm, orig in e_vjp.output_map.items()
    }
    g_p = e_by_orig.get(
        state_name, np.zeros_like(np.asarray(converged_state, dtype=np.float64))
    )

    r_cot = next(iter(r_vjp.input_map))
    r_cot_node = next(
        nd
        for nd in r_vjp.program.live_nodes
        if nd.op == "input" and nd.attrs["name"] == r_cot
    )
    r_cot_dtype = np.dtype(r_cot_node.spec.dtype)
    r_state_out = next(
        g_nm for g_nm, orig in r_vjp.output_map.items() if orig == state_name
    )
    r_feeds = {
        k: np.asarray(raw_feeds[k], dtype=np.dtype(r_input_nodes[k].spec.dtype))
        for k in r_live_names
        if k in raw_feeds
    }
    state_shape = g_p.shape

    def matvec_jt(v_flat: np.ndarray) -> np.ndarray:
        v_mat = v_flat.reshape(state_shape).astype(r_cot_dtype, copy=False)
        out = execute(r_vjp.program, {**r_feeds, r_cot: v_mat}).outputs[r_state_out]
        return np.asarray(out, dtype=np.float64).ravel()

    # Self-contained Arnoldi GMRES for (dR/dP*)^T z = g_P
    b_vec = g_p.ravel()
    n_dof = b_vec.size
    b_norm = float(np.linalg.norm(b_vec))
    if b_norm == 0.0:
        z_flat = np.zeros(n_dof, dtype=np.float64)
        iters = 0
        res_norm = 0.0
    else:
        m_max = min(max_gmres_iter, n_dof)
        V = np.zeros((m_max + 1, n_dof), dtype=np.float64)
        H = np.zeros((m_max + 1, m_max), dtype=np.float64)
        V[0] = b_vec / b_norm
        e1 = np.zeros(m_max + 1, dtype=np.float64)
        e1[0] = b_norm
        iters = 0
        y_sol = np.zeros(1, dtype=np.float64)
        res_norm = b_norm
        for k in range(m_max):
            w = matvec_jt(V[k])
            for j in range(k + 1):
                H[j, k] = float(np.dot(w, V[j]))
                w = w - H[j, k] * V[j]
            h_next = float(np.linalg.norm(w))
            H[k + 1, k] = h_next
            iters = k + 1
            if h_next > 1e-15:
                V[k + 1] = w / h_next
            y_sol, *_ = np.linalg.lstsq(H[: k + 2, : k + 1], e1[: k + 2], rcond=None)
            res_norm = float(np.linalg.norm(H[: k + 2, : k + 1] @ y_sol - e1[: k + 2]))
            if res_norm <= rtol * b_norm or h_next <= 1e-15:
                break
        z_flat = V[:iters].T @ y_sol

    z_mat = z_flat.reshape(state_shape)
    r_grads = execute(
        r_vjp.program, {**r_feeds, r_cot: z_mat.astype(r_cot_dtype, copy=False)}
    ).outputs
    r_by_orig = {
        orig: np.asarray(r_grads[g_nm], dtype=np.float64)
        for g_nm, orig in r_vjp.output_map.items()
    }
    total_grad = {
        pn: e_by_orig.get(pn, np.zeros_like(np.asarray(params[pn], dtype=np.float64)))
        - r_by_orig.get(pn, np.zeros_like(np.asarray(params[pn], dtype=np.float64)))
        for pn in param_names
    }
    return ImplicitScfResponseResult(
        total_grad=total_grad,
        adjoint_z=z_mat,
        residual_norm=res_norm,
        gmres_iters=iters,
    )


__all__ = [
    "ImplicitScfResponseResult",
    "ScreenedShellPairs",
    "XcKernelPrograms",
    "build_fused_xc_grid_program",
    "build_scf_licm_programs",
    "build_screened_df_coulomb_program",
    "build_sp2_purification_while_loop",
    "compile_sp2_purify",
    "derive_xc_kernels",
    "gershgorin_initial_sp2_guess",
    "screen_schwarz_shell_pairs",
    "solve_implicit_scf_response",
]
