"""Self-hosted zero-NumPy 1D Hermite (DP-compress) tabulation and rational fitting.

Implements smooth 1D function and radial-MLP tabulation entirely in pure Python
stdlib + the compiler's own self-hosted C++17 native runtime
(:mod:`generative_compiler.backends.cpu.selfhosted_runtime`):

- Exact C^1 cubic Hermite spline tables ``(M, W, 4)`` and C^2 quintic
  (5th-order, DP-compress style) Hermite spline tables ``(M, W, 6)`` using
  closed-form polynomial basis formulas.
- Subgrid error certification covering both value extrema (``dt = 0.5``) and
  derivative extrema (``dt = 0.5 +/- 1 / (2 * sqrt(3))``).
- Self-hosted radial MLP tabulation (:func:`tabulate_radial_mlp_program_selfhosted`)
  that differentiates the input :class:`~generative_compiler.ir.Program` via
  zero-NumPy :func:`~generative_compiler.ad.linearize`, compiles both primal
  and JVP programs natively to C++17 via :func:`compile_selfhosted_cpu`, and
  emits a certified ``cubic_spline_1d`` :class:`~generative_compiler.ir.Program`
  without importing NumPy.
- Pole-free minimax rational approximation (:func:`fit_certified_rational_1d_selfhosted`)
  using pure-stdlib Sanathanan-Koerner + Lawson reweighted least squares solved
  by partial-pivoting Gaussian elimination.

Strictly stdlib-only and CUDA-free (zero ``numpy`` or ``backends.cuda`` imports).
"""

from __future__ import annotations

import math
import struct
import typing
from dataclasses import dataclass
from fractions import Fraction

from ...ad import ad_program as _adp
from ...ad import linearize
from ...ir import (
    Index,
    IndexSpace,
    Program,
    TensorSpec,
    cubic_spline_1d,
    input_tensor,
)
from .selfhosted_runtime import HostTensor, compile_selfhosted_cpu

if typing.TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence


def _real_float(val: bool | complex) -> float:
    """Convert a real scalar value to ``float``, rejecting complex values."""
    if isinstance(val, complex):
        raise TypeError(f"Expected real scalar for 1D tabulation, got complex {val!r}")
    return float(val)


def _cast_scalar_precision(value: float, dtype: str) -> float:
    """Round ``value`` to the exact IEEE-754 storage precision of ``dtype``."""
    if dtype == "float32":
        return float(struct.unpack("<f", struct.pack("<f", float(value)))[0])
    if dtype == "float64":
        return float(value)
    raise ValueError(
        f"Unsupported tabulation dtype: {dtype!r} (expected 'float32' or 'float64')"
    )


def _to_2d_float_rows(
    data: HostTensor | Sequence[typing.Any],
) -> tuple[list[list[float]], bool]:
    """Coerce 1D ``(K,)`` or 2D ``(K, W)`` samples into ``(rows, was_1d)``."""
    if isinstance(data, HostTensor):
        if len(data.shape) == 1:
            return [[_real_float(v)] for v in data.flat()], True
        if len(data.shape) == 2:
            k_len, width = data.shape
            flat = [_real_float(v) for v in data.flat()]
            return [flat[i * width : (i + 1) * width] for i in range(k_len)], False
        raise ValueError(f"Expected 1D or 2D samples, got shape {data.shape}")
    seq = list(data)
    if not seq:
        return [], True
    first = seq[0]
    if isinstance(first, (list, tuple)):
        rows = [[float(v) for v in row] for row in seq]
        width = len(rows[0])
        if any(len(r) != width for r in rows):
            raise ValueError("Ragged 2D sample rows")
        return rows, False
    return [[float(v)] for v in seq], True


@dataclass(frozen=True)
class SelfHostedHermiteTable:
    """Certified 1D Hermite spline coefficient table stored in a zero-NumPy ``HostTensor``."""

    coeffs: HostTensor
    x_min: float
    x_max: float
    inv_step: float
    max_abs_value_error: float
    max_abs_deriv_error: float


@dataclass(frozen=True)
class SelfHostedTabulatedRadialResult:
    """Result of compiling a 1D radial MLP into a certified ``cubic_spline_1d`` ``Program``."""

    program: Program
    coeffs: HostTensor
    x_min: float
    x_max: float
    inv_step: float
    max_abs_value_error: float
    max_abs_deriv_error: float
    coeffs_input_name: str = "tabulated_radial_coeffs"


@dataclass(frozen=True)
class SelfHostedRationalApprox:
    """Zero-NumPy pole-free rational ``P(x) / (1 + sum q_j x^j)`` approximation."""

    p_coeffs: tuple[float, ...]
    q_coeffs: tuple[float, ...]
    x_min: float
    x_max: float
    max_abs_error: float
    pole_free_nonnegative: bool


def fit_hermite_cubic_table_selfhosted(
    values: HostTensor | Sequence[typing.Any],
    derivs: HostTensor | Sequence[typing.Any],
    step: float,
    *,
    dtype: str = "float64",
) -> HostTensor:
    """Build exact C^1 cubic Hermite interval coefficients ``(M, W, 4)`` without NumPy.

    Stores ``(a0, a1, a2, a3)`` per interval/channel such that
    ``P_m(dt) = a0 + dt * (a1 + dt * (a2 + dt * a3))`` for ``dt in [0, 1]``
    matches both function value and first derivative at interval endpoints.
    """
    vals, _ = _to_2d_float_rows(values)
    ders, _ = _to_2d_float_rows(derivs)
    if len(vals) != len(ders) or len(vals) < 2:
        raise ValueError(
            f"values and derivs must have identical length >= 2, got {len(vals)} and {len(ders)}"
        )
    n_intervals = len(vals) - 1
    width = len(vals[0])
    if any(len(r) != width for r in ders):
        raise ValueError("values and derivs channel width mismatch")
    h = float(step)
    flat: list[float] = []
    for m in range(n_intervals):
        row0, row1 = vals[m], vals[m + 1]
        drow0, drow1 = ders[m], ders[m + 1]
        for w in range(width):
            y0 = row0[w]
            y1 = row1[w]
            m0 = drow0[w] * h
            m1 = drow1[w] * h
            a0 = y0
            a1 = m0
            a2 = 3.0 * (y1 - y0) - 2.0 * m0 - m1
            a3 = 2.0 * (y0 - y1) + m0 + m1
            flat.extend((a0, a1, a2, a3))
    return HostTensor.from_flat(flat, (n_intervals, width, 4), dtype=dtype)


def fit_hermite_quintic_table_selfhosted(
    values: HostTensor | Sequence[typing.Any],
    derivs: HostTensor | Sequence[typing.Any],
    second_derivs: HostTensor | Sequence[typing.Any],
    step: float,
    *,
    dtype: str = "float64",
) -> HostTensor:
    """Build exact C^2 5th-order (DP-compress) quintic Hermite coefficients ``(M, W, 6)``.

    Stores ``(a0, a1, a2, a3, a4, a5)`` such that
    ``P_m(dt) = a0 + dt*(a1 + dt*(a2 + dt*(a3 + dt*(a4 + dt*a5))))`` for
    ``dt in [0, 1]`` matches value, first derivative, and second derivative at
    both endpoints of every uniform interval.
    """
    vals, _ = _to_2d_float_rows(values)
    ders, _ = _to_2d_float_rows(derivs)
    dders, _ = _to_2d_float_rows(second_derivs)
    if not (len(vals) == len(ders) == len(dders)) or len(vals) < 2:
        raise ValueError("values, derivs, and second_derivs must share length >= 2")
    n_intervals = len(vals) - 1
    width = len(vals[0])
    h = float(step)
    h2 = h * h
    flat: list[float] = []
    for m in range(n_intervals):
        y0r, y1r = vals[m], vals[m + 1]
        d0r, d1r = ders[m], ders[m + 1]
        s0r, s1r = dders[m], dders[m + 1]
        for w in range(width):
            y0, y1 = y0r[w], y1r[w]
            m0, m1 = d0r[w] * h, d1r[w] * h
            k0, k1 = s0r[w] * h2, s1r[w] * h2
            a0 = y0
            a1 = m0
            a2 = 0.5 * k0
            dy = y1 - y0
            a3 = 10.0 * dy - 6.0 * m0 - 4.0 * m1 - 1.5 * k0 + 0.5 * k1
            a4 = -15.0 * dy + 8.0 * m0 + 7.0 * m1 + 1.5 * k0 - k1
            a5 = 6.0 * dy - 3.0 * m0 - 3.0 * m1 - 0.5 * k0 + 0.5 * k1
            flat.extend((a0, a1, a2, a3, a4, a5))
    return HostTensor.from_flat(flat, (n_intervals, width, 6), dtype=dtype)


def fit_certified_hermite_1d_table_selfhosted(
    fn: Callable[[list[float]], HostTensor | Sequence[typing.Any]],
    deriv_fn: Callable[[list[float]], HostTensor | Sequence[typing.Any]],
    *,
    x_min: float,
    x_max: float,
    n_intervals: int = 128,
    dtype: str = "float32",
    max_value_tol: float | None = None,
    max_deriv_tol: float | None = None,
) -> SelfHostedHermiteTable:
    """Build and subgrid-certify a C^1 cubic Hermite table in pure Python stdlib."""
    if n_intervals < 1:
        raise ValueError("n_intervals must be >= 1")
    if not (math.isfinite(x_min) and math.isfinite(x_max) and x_max > x_min):
        raise ValueError(f"Require finite x_max > x_min, got [{x_min}, {x_max}]")
    if dtype not in ("float32", "float64"):
        raise ValueError(f"Unsupported dtype: {dtype!r}")

    step = (float(x_max) - float(x_min)) / float(n_intervals)
    knots = [
        float(x_min) + (float(x_max) - float(x_min)) * (i / float(n_intervals))
        for i in range(n_intervals + 1)
    ]
    y_rows, squeezed = _to_2d_float_rows(fn(knots))
    d_rows, _ = _to_2d_float_rows(deriv_fn(knots))
    if any(not math.isfinite(v) for row in y_rows for v in row) or any(
        not math.isfinite(v) for row in d_rows for v in row
    ):
        raise ValueError("fn and deriv_fn must return finite values on all knots")

    coeffs_t = fit_hermite_cubic_table_selfhosted(y_rows, d_rows, step, dtype=dtype)
    coeffs_flat = [_real_float(v) for v in coeffs_t.flat()]
    if any(not math.isfinite(v) for v in coeffs_flat):
        raise ValueError(f"Hermite table coefficients overflowed {dtype}")

    width = coeffs_t.shape[1]
    sub_dts = (
        0.15,
        0.5 - 0.5 / math.sqrt(3.0),
        0.5,
        0.5 + 0.5 / math.sqrt(3.0),
        0.85,
    )
    inv_step_dt = _cast_scalar_precision(1.0 / step, dtype)
    c2_dt = _cast_scalar_precision(2.0, dtype)
    c3_dt = _cast_scalar_precision(3.0, dtype)

    max_val_err = 0.0
    max_der_err = 0.0
    for dt_f64 in sub_dts:
        pts = [float(x_min) + (m + dt_f64) * step for m in range(n_intervals)]
        y_p, _ = _to_2d_float_rows(fn(pts))
        d_p, _ = _to_2d_float_rows(deriv_fn(pts))
        dt_t = _cast_scalar_precision(dt_f64, dtype)
        for m in range(n_intervals):
            for w in range(width):
                base = (m * width + w) * 4
                a0 = coeffs_flat[base]
                a1 = coeffs_flat[base + 1]
                a2 = coeffs_flat[base + 2]
                a3 = coeffs_flat[base + 3]
                t1 = _cast_scalar_precision(
                    a2 + _cast_scalar_precision(dt_t * a3, dtype), dtype
                )
                t2 = _cast_scalar_precision(
                    a1 + _cast_scalar_precision(dt_t * t1, dtype), dtype
                )
                pred_v = _cast_scalar_precision(
                    a0 + _cast_scalar_precision(dt_t * t2, dtype), dtype
                )

                d1 = _cast_scalar_precision(
                    _cast_scalar_precision(c2_dt * a2, dtype)
                    + _cast_scalar_precision(
                        _cast_scalar_precision(c3_dt * dt_t, dtype) * a3, dtype
                    ),
                    dtype,
                )
                pred_d = _cast_scalar_precision(
                    _cast_scalar_precision(
                        a1 + _cast_scalar_precision(dt_t * d1, dtype), dtype
                    )
                    * inv_step_dt,
                    dtype,
                )
                v_err = abs(pred_v - y_p[m][w])
                d_err = abs(pred_d - d_p[m][w])
                if not (math.isfinite(v_err) and math.isfinite(d_err)):
                    raise ValueError(
                        "Non-finite error encountered during Hermite certification"
                    )
                max_val_err = max(max_val_err, v_err)
                max_der_err = max(max_der_err, d_err)

    if max_value_tol is not None and max_val_err > max_value_tol:
        raise ValueError(
            f"Hermite table value error {max_val_err:.3e} > tol {max_value_tol:.3e}"
        )
    if max_deriv_tol is not None and max_der_err > max_deriv_tol:
        raise ValueError(
            f"Hermite table deriv error {max_der_err:.3e} > tol {max_deriv_tol:.3e}"
        )

    out_coeffs = (
        HostTensor.from_flat(coeffs_flat, (n_intervals, 4), dtype=dtype)
        if squeezed
        else coeffs_t
    )
    return SelfHostedHermiteTable(
        coeffs=out_coeffs,
        x_min=float(x_min),
        x_max=float(x_max),
        inv_step=float(n_intervals) / (float(x_max) - float(x_min)),
        max_abs_value_error=max_val_err,
        max_abs_deriv_error=max_der_err,
    )


def tabulate_radial_mlp_program_selfhosted(
    program: Program,
    *,
    radial_input: str,
    target_output: str,
    x_min: float,
    x_max: float,
    n_intervals: int,
    weight_feeds: Mapping[str, typing.Any] | None = None,
    coeffs_input_name: str = "tabulated_radial_coeffs",
    max_value_tol: float | None = None,
    max_deriv_tol: float | None = None,
    cache_dir: str | None = None,
) -> SelfHostedTabulatedRadialResult:
    """Compile a 1D radial MLP ``Program`` into a certified ``cubic_spline_1d`` program without NumPy.

    Uses zero-NumPy :func:`~generative_compiler.ad.linearize` to construct the
    exact analytical derivative graph and compiles both primal and JVP graphs
    via :func:`compile_selfhosted_cpu` (native C++17) for fast, NumPy-free
    knot/midpoint evaluation and certification.
    """
    if n_intervals < 1:
        raise ValueError("n_intervals must be >= 1")
    if not (x_max > x_min):
        raise ValueError(f"Require x_max > x_min, got [{x_min}, {x_max}]")

    in_node = next(
        (
            nd
            for nd in program.live_nodes
            if nd.op == "input" and nd.attrs["name"] == radial_input
        ),
        None,
    )
    if in_node is None:
        raise KeyError(f"Radial input {radial_input!r} not found in program")
    out_node = program.outputs[target_output]
    if len(out_node.spec.shape) != len(in_node.spec.shape) + 1:
        raise ValueError(
            "tabulate_radial_mlp_program_selfhosted expects target_output shape (*lead, W) "
            f"for radial_input shape {in_node.spec.shape}, got {out_node.spec.shape}"
        )

    dtype = out_node.spec.dtype
    in_dtype = in_node.spec.dtype
    width = int(out_node.spec.shape[-1])
    batch_len = int(math.prod(in_node.spec.shape)) if in_node.spec.shape else 1

    diff_in = input_tensor(
        radial_input,
        TensorSpec(
            in_node.spec.indices,
            dtype=in_dtype,
            role="parameter",
            differentiable=True,
        ),
    )
    diff_prog = _adp._rebuild(program, {in_node: diff_in})
    jvp = linearize(
        diff_prog,
        (radial_input,),
        outputs=(target_output,),
        allow_external_mask_where=True,
        allow_comparison_where=True,
    )
    d_in_name = f"d_{radial_input}"
    d_out_name = f"d_{target_output}"

    step = (float(x_max) - float(x_min)) / float(n_intervals)
    inv_step_frac = Fraction(n_intervals, 1) / Fraction(str(x_max - x_min))
    lower_frac = Fraction(str(x_min))

    knots = [
        float(x_min) + (float(x_max) - float(x_min)) * (i / float(n_intervals))
        for i in range(n_intervals + 1)
    ]
    mids = [float(x_min) + (m + 0.5) * step for m in range(n_intervals)]

    weights = dict(weight_feeds or {})
    ones_t = HostTensor.ones(in_node.spec.shape, dtype=in_dtype)

    with (
        compile_selfhosted_cpu(
            program,
            weight_feeds=weights,
            cache_dir=cache_dir,
        ) as primal_mod,
        compile_selfhosted_cpu(
            jvp.program,
            weight_feeds=weights,
            cache_dir=cache_dir,
        ) as jvp_mod,
    ):

        def _eval_batch_1d(
            pts: list[float],
        ) -> tuple[list[list[float]], list[list[float]]]:
            n_pts = len(pts)
            vals_out: list[list[float]] = []
            slopes_out: list[list[float]] = []
            for start in range(0, n_pts, batch_len):
                end = min(start + batch_len, n_pts)
                count = end - start
                chunk = pts[start:end]
                if count < batch_len:
                    chunk = chunk + [pts[end - 1]] * (batch_len - count)
                x_ht = HostTensor.from_flat(chunk, in_node.spec.shape, dtype=in_dtype)
                p_flat = [
                    _real_float(v)
                    for v in primal_mod.run({radial_input: x_ht})[target_output].flat()
                ]
                j_flat = [
                    _real_float(v)
                    for v in jvp_mod.run({radial_input: x_ht, d_in_name: ones_t})[
                        d_out_name
                    ].flat()
                ]
                for row_i in range(count):
                    vals_out.append(p_flat[row_i * width : (row_i + 1) * width])
                    slopes_out.append(j_flat[row_i * width : (row_i + 1) * width])
            return vals_out, slopes_out

        knot_vals, knot_slopes = _eval_batch_1d(knots)
        mid_vals, mid_slopes = _eval_batch_1d(mids)

    coeffs = fit_hermite_cubic_table_selfhosted(
        knot_vals, knot_slopes, step, dtype=dtype
    )
    coeffs_flat = [_real_float(v) for v in coeffs.flat()]
    dt = 0.5
    max_val_err = 0.0
    max_der_err = 0.0
    for m in range(n_intervals):
        for w in range(width):
            base = (m * width + w) * 4
            a0, a1, a2, a3 = (
                coeffs_flat[base],
                coeffs_flat[base + 1],
                coeffs_flat[base + 2],
                coeffs_flat[base + 3],
            )
            sv = a0 + dt * (a1 + dt * (a2 + dt * a3))
            sd = (a1 + dt * (2.0 * a2 + 3.0 * dt * a3)) / step
            max_val_err = max(max_val_err, abs(sv - mid_vals[m][w]))
            max_der_err = max(max_der_err, abs(sd - mid_slopes[m][w]))

    if max_value_tol is not None and max_val_err > max_value_tol:
        raise ValueError(
            f"Tabulated value error {max_val_err:.3e} exceeds tolerance {max_value_tol:.3e}; "
            "increase n_intervals"
        )
    if max_deriv_tol is not None and max_der_err > max_deriv_tol:
        raise ValueError(
            f"Tabulated derivative error {max_der_err:.3e} exceeds tolerance {max_deriv_tol:.3e}; "
            "increase n_intervals"
        )

    m_idx = Index("m", IndexSpace("spline_intervals", "matrix", n_intervals))
    w_idx = Index("w", IndexSpace("spline_width", "matrix", width))
    c_idx = Index("c", IndexSpace("spline_poly", "matrix", 4))
    x_new = input_tensor(radial_input, in_node.spec)
    coeffs_in = input_tensor(
        coeffs_input_name,
        TensorSpec((m_idx, w_idx, c_idx), dtype=dtype, role="input"),
    )
    y_tab = cubic_spline_1d(x_new, coeffs_in, lower_frac, inv_step_frac, deriv=0)
    tab_prog = Program({target_output: y_tab})
    return SelfHostedTabulatedRadialResult(
        program=tab_prog,
        coeffs=coeffs,
        x_min=float(x_min),
        x_max=float(x_max),
        inv_step=float(inv_step_frac),
        max_abs_value_error=max_val_err,
        max_abs_deriv_error=max_der_err,
        coeffs_input_name=coeffs_input_name,
    )


def _solve_linear_system(a_mat: list[list[float]], b_vec: list[float]) -> list[float]:
    """Solve ``A x = b`` via Gaussian elimination with partial pivoting (pure stdlib)."""
    n = len(b_vec)
    aug = [list(a_mat[i]) + [b_vec[i]] for i in range(n)]
    for col in range(n):
        piv = col
        max_v = abs(aug[col][col])
        for row in range(col + 1, n):
            v = abs(aug[row][col])
            if v > max_v:
                max_v = v
                piv = row
        if max_v == 0.0 or not math.isfinite(max_v):
            raise ValueError("Singular normal equations during rational fit")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        for row in range(col + 1, n):
            fac = aug[row][col] / diag
            if fac == 0.0:
                continue
            for j in range(col + 1, n + 1):
                aug[row][j] -= fac * aug[col][j]
    sol = [0.0] * n
    for i in range(n - 1, -1, -1):
        acc = aug[i][n]
        for j in range(i + 1, n):
            acc -= aug[i][j] * sol[j]
        sol[i] = acc / aug[i][i]
    return sol


def _horner_eval(coeffs: Sequence[float], x: float) -> float:
    acc = 0.0
    for c in reversed(coeffs):
        acc = acc * x + c
    return acc


def _eval_denom(q_coeffs: Sequence[float], x: float) -> float:
    acc = 0.0
    for c in reversed(q_coeffs):
        acc = acc * x + c
    return 1.0 + x * acc


def _has_real_pole_on_interval(
    q_coeffs: Sequence[float], x_min: float, x_max: float, n_probe: int = 2048
) -> bool:
    """Check whether ``Q(x) = 1 + sum q_j x^j`` touches or crosses zero on ``[x_min, x_max]``."""
    span = x_max - x_min
    prev_val = _eval_denom(q_coeffs, x_min)
    if abs(prev_val) <= 1e-12 or not math.isfinite(prev_val):
        return True
    for i in range(1, n_probe + 1):
        xi = x_min + span * (i / float(n_probe))
        val = _eval_denom(q_coeffs, xi)
        if (
            abs(val) <= 1e-12
            or not math.isfinite(val)
            or (prev_val < 0.0) != (val < 0.0)
        ):
            return True
        prev_val = val
    return False


def fit_certified_rational_1d_selfhosted(
    fn: Callable[[list[float]], HostTensor | Sequence[float]],
    *,
    x_min: float,
    x_max: float,
    deg_p: int = 5,
    deg_q: int = 5,
    n_samples: int = 256,
    weight_fn: Callable[[list[float]], Sequence[float]] | None = None,
    dtype: str = "float32",
    max_error_tol: float | None = None,
    n_iters: int = 25,
) -> SelfHostedRationalApprox:
    """Fit a pole-free minimax rational ``P(x) / (1 + sum q_j x^j)`` without NumPy."""
    if not (math.isfinite(x_min) and math.isfinite(x_max) and x_max > x_min):
        raise ValueError(f"Require finite x_max > x_min, got [{x_min}, {x_max}]")
    if deg_p < 0 or deg_q < 1:
        raise ValueError(f"Require deg_p >= 0 and deg_q >= 1, got ({deg_p}, {deg_q})")
    n_unknowns = deg_p + 1 + deg_q
    if n_samples < n_unknowns + 1:
        raise ValueError(f"n_samples ({n_samples}) must be >= {n_unknowns + 1}")
    if n_iters < 1:
        raise ValueError("n_iters must be >= 1")
    if dtype not in ("float32", "float64"):
        raise ValueError(f"Unsupported dtype: {dtype!r}")

    span = float(x_max) - float(x_min)
    xs = [float(x_min) + span * (i / float(n_samples - 1)) for i in range(n_samples)]
    y_raw = fn(xs)
    ys = (
        [_real_float(v) for v in y_raw.flat()]
        if isinstance(y_raw, HostTensor)
        else [_real_float(v) for v in y_raw]
    )
    if any(not math.isfinite(v) for v in ys):
        raise ValueError("fn must return finite values on [x_min, x_max]")

    if weight_fn is None:
        base_w = [1.0] * n_samples
    else:
        raw_w = [float(v) for v in weight_fn(xs)]
        if any(not math.isfinite(v) or v < 0.0 for v in raw_w):
            raise ValueError("weight_fn must return finite non-negative values")
        base_w = [max(v, 1e-6) for v in raw_w]

    # Precompute monomial powers x^k up to max(deg_p, deg_q).
    max_deg = max(deg_p, deg_q)
    powers: list[list[float]] = []
    for x in xs:
        row = [1.0] * (max_deg + 1)
        for k in range(1, max_deg + 1):
            row[k] = row[k - 1] * x
        powers.append(row)

    q_cur = [0.0] * deg_q
    lawson_w = [1.0] * n_samples
    best_err = math.inf
    best_p: tuple[float, ...] = ()
    best_q: tuple[float, ...] = ()

    for it in range(n_iters):
        # Assemble weighted normal equations (A^T W A) theta = A^T W y.
        ata = [[0.0] * n_unknowns for _ in range(n_unknowns)]
        atb = [0.0] * n_unknowns
        for s in range(n_samples):
            q_val = _eval_denom(q_cur, xs[s])
            denom_scale = max(1e-06, abs(q_val))
            wt = (base_w[s] * lawson_w[s]) / denom_scale
            w2 = wt * wt
            pows = powers[s]
            ys_val = ys[s]
            row_a = [0.0] * n_unknowns
            for j in range(deg_p + 1):
                row_a[j] = pows[j]
            for j in range(1, deg_q + 1):
                row_a[deg_p + j] = -ys_val * pows[j]
            for r in range(n_unknowns):
                wr = w2 * row_a[r]
                atb[r] += wr * ys_val
                for c in range(r, n_unknowns):
                    ata[r][c] += wr * row_a[c]
        for r in range(n_unknowns):
            ata[r][r] += 1e-14
            for c in range(r):
                ata[r][c] = ata[c][r]
        try:
            theta = _solve_linear_system(ata, atb)
        except ValueError:
            break
        p_cand = tuple(_cast_scalar_precision(v, dtype) for v in theta[: deg_p + 1])
        q_cand = tuple(_cast_scalar_precision(v, dtype) for v in theta[deg_p + 1 :])
        if any(not math.isfinite(v) for v in (*p_cand, *q_cand)):
            break
        if _has_real_pole_on_interval(q_cand, float(x_min), float(x_max)):
            continue
        errs = [
            base_w[s]
            * abs(_horner_eval(p_cand, xs[s]) / _eval_denom(q_cand, xs[s]) - ys[s])
            for s in range(n_samples)
        ]
        cur_max = max(errs)
        if cur_max < best_err:
            best_err = cur_max
            best_p = p_cand
            best_q = q_cand
        q_cur = list(theta[deg_p + 1 :])
        if it >= 2:
            # Lawson minimax weight update.
            mean_w = 0.0
            for s in range(n_samples):
                lawson_w[s] = max(1e-6, lawson_w[s] * max(errs[s], 1e-12) ** 0.5)
                mean_w += lawson_w[s]
            mean_w /= float(n_samples)
            if mean_w > 0.0:
                lawson_w = [w / mean_w for w in lawson_w]

    if not best_p:
        raise ValueError(
            "Failed to find a pole-free rational approximation on [x_min, x_max]"
        )

    # Off-grid certification on shifted uniform + Chebyshev nodes.
    n_cert = max(512, n_samples)
    cert_xs = [
        float(x_min) + span * ((i + 0.5) / float(n_cert)) for i in range(n_cert)
    ] + [
        float(x_min)
        + 0.5 * span * (1.0 - math.cos(math.pi * (i + 0.5) / float(n_cert)))
        for i in range(n_cert)
    ]
    cert_y_raw = fn(cert_xs)
    cert_ys = (
        [_real_float(v) for v in cert_y_raw.flat()]
        if isinstance(cert_y_raw, HostTensor)
        else [_real_float(v) for v in cert_y_raw]
    )
    cert_ws = (
        [1.0] * len(cert_xs)
        if weight_fn is None
        else [max(float(v), 1e-6) for v in weight_fn(cert_xs)]
    )
    cert_max_err = max(
        cert_ws[i]
        * abs(
            _horner_eval(best_p, cert_xs[i]) / _eval_denom(best_q, cert_xs[i])
            - cert_ys[i]
        )
        for i in range(len(cert_xs))
    )
    if max_error_tol is not None and cert_max_err > max_error_tol:
        raise ValueError(
            f"Rational approximation error {cert_max_err:.3e} exceeds tolerance {max_error_tol:.3e}"
        )

    pole_free_nonneg = all(q >= 0.0 for q in best_q) and not _has_real_pole_on_interval(
        best_q, float(x_min), float(x_max)
    )
    return SelfHostedRationalApprox(
        p_coeffs=best_p,
        q_coeffs=best_q,
        x_min=float(x_min),
        x_max=float(x_max),
        max_abs_error=cert_max_err,
        pole_free_nonnegative=pole_free_nonneg,
    )


__all__ = [
    "SelfHostedHermiteTable",
    "SelfHostedRationalApprox",
    "SelfHostedTabulatedRadialResult",
    "fit_certified_hermite_1d_table_selfhosted",
    "fit_certified_rational_1d_selfhosted",
    "fit_hermite_cubic_table_selfhosted",
    "fit_hermite_quintic_table_selfhosted",
    "tabulate_radial_mlp_program_selfhosted",
]
