"""Domain-agnostic 1D [4/4] minimax rational surrogate compiler (Sanathanan-Koerner).

Approximates any smooth 1D function ``y(r^2)`` on ``t = r^2 / r2_max in [0, 1]``
by a strictly pole-free ``[4/4]`` rational function::

    R_{4,4}(t) = (a0 + a1*t + a2*t^2 + a3*t^3 + a4*t^4)
               / (1  + b1*t + b2*t^2 + b3*t^3 + b4*t^4)

evaluated purely in FP32 registers via Estrin/Horner ``fmaf`` + ``__fdividef``
(zero shared-memory tables, zero bank conflicts, zero ``__syncthreads()``).

Provides:
- :func:`fit_rat44_minimax`: Python Sanathanan-Koerner weighted Chebyshev-Lobatto
  least-squares fitter (lazy ``numpy`` import).
- :func:`emit_rat44_cpp_prelude`: self-contained C++17 / CUDA ``Rat44Coeffs``
  struct, ``eval_rat44_fp32`` inline evaluator, and header-only host
  ``fit_rat44_host`` routine so C++ runtimes can refit in <50 us when runtime
  parameters change.
"""

from __future__ import annotations

import typing
from dataclasses import dataclass

if typing.TYPE_CHECKING:
    from collections.abc import Callable


@dataclass(frozen=True)
class Rat44Coeffs:
    """Strictly pole-free ``[4/4]`` rational coefficients on ``t = r^2 / r2_max``."""

    inv_r2_max: float
    a0: float
    a1: float
    a2: float
    a3: float
    a4: float
    b1: float
    b2: float
    b3: float
    b4: float
    max_abs_err: float = 0.0
    max_rel_err: float = 0.0

    def evaluate(self, r2: float) -> float:
        """Evaluate ``R_{4,4}(r2 * inv_r2_max)`` in Python float arithmetic."""
        t = r2 * self.inv_r2_max
        t2 = t * t
        num = (self.a4 * t2 + (self.a3 * t + self.a2)) * t2 + (self.a1 * t + self.a0)
        den = (self.b4 * t2 + (self.b3 * t + self.b2)) * t2 + (self.b1 * t + 1.0)
        return num / den


def fit_rat44_minimax(
    fn_r2: Callable[[float], float],
    r2_max: float,
    *,
    n_nodes: int = 129,
    n_iters: int = 14,
) -> Rat44Coeffs:
    """Fit ``[4/4]`` rational approximation of ``fn_r2(r2)`` on ``r2 in [0, r2_max]``.

    Uses Sanathanan-Koerner iteratively reweighted least squares on
    Chebyshev-Lobatto nodes ``t_k = 0.5 * (1 - cos(pi * k / (n_nodes - 1)))``,
    converging to near-minimax accuracy with denominator strictly bounded away
    from zero on ``[0, 1]``.
    """
    if r2_max <= 0.0:
        raise ValueError(f"r2_max must be positive, got {r2_max}")
    if n_nodes < 16:
        raise ValueError(f"n_nodes must be >= 16, got {n_nodes}")

    import numpy as np  # noqa: TID251

    k = np.arange(n_nodes, dtype=np.float64)
    t = 0.5 * (1.0 - np.cos(np.pi * k / float(n_nodes - 1)))
    y = np.array([float(fn_r2(float(tk * r2_max))) for tk in t], dtype=np.float64)

    t2 = t * t
    t3 = t2 * t
    t4 = t2 * t2
    # Design columns: [1, t, t^2, t^3, t^4, -y*t, -y*t^2, -y*t^3, -y*t^4]
    cols = np.column_stack(
        [np.ones_like(t), t, t2, t3, t4, -y * t, -y * t2, -y * t3, -y * t4]
    )

    y_scale = np.maximum(np.abs(y), 1e-6)
    q_prev = np.ones_like(t)
    c = np.zeros(9, dtype=np.float64)
    for _ in range(n_iters):
        w = 1.0 / (np.maximum(np.abs(q_prev), 1e-6) * y_scale)
        a_mat = cols * w[:, None]
        rhs = y * w
        sol, *_ = np.linalg.lstsq(a_mat, rhs, rcond=None)
        c = sol
        q_prev = 1.0 + c[5] * t + c[6] * t2 + c[7] * t3 + c[8] * t4

    # Verify pole-freedom on a dense grid.
    t_chk = np.linspace(0.0, 1.0, 1025, dtype=np.float64)
    y_chk = np.array(
        [float(fn_r2(float(tk * r2_max))) for tk in t_chk], dtype=np.float64
    )
    tc2 = t_chk * t_chk
    num_chk = c[0] + c[1] * t_chk + c[2] * tc2 + c[3] * tc2 * t_chk + c[4] * tc2 * tc2
    den_chk = 1.0 + c[5] * t_chk + c[6] * tc2 + c[7] * tc2 * t_chk + c[8] * tc2 * tc2
    if float(np.min(den_chk)) <= 0.1:
        raise RuntimeError(
            f"[4/4] rational surrogate denominator approached zero (min={float(np.min(den_chk)):.4g})"
        )
    approx = num_chk / den_chk
    abs_err = np.abs(approx - y_chk)
    rel_err = abs_err / np.maximum(np.abs(y_chk), 1e-12)
    return Rat44Coeffs(
        inv_r2_max=1.0 / float(r2_max),
        a0=float(c[0]),
        a1=float(c[1]),
        a2=float(c[2]),
        a3=float(c[3]),
        a4=float(c[4]),
        b1=float(c[5]),
        b2=float(c[6]),
        b3=float(c[7]),
        b4=float(c[8]),
        max_abs_err=float(np.max(abs_err)),
        max_rel_err=float(np.max(rel_err)),
    )


def emit_rat44_cpp_prelude(*, detail_namespace: str = "gc_rat44_detail") -> str:
    """Emit dual C++17 / CUDA ``Rat44Coeffs``, FP32 evaluator, and host SK fitter."""
    return f"""namespace {detail_namespace} {{

struct Rat44Coeffs {{
  float inv_r2_max;
  float a0, a1, a2, a3, a4;
  float b1, b2, b3, b4;
}};

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __forceinline__ float eval_rat44_fp32(const Rat44Coeffs& c, float r2) {{
  const float t = r2 * c.inv_r2_max;
  const float t2 = t * t;
  const float num = fmaf(t2, fmaf(c.a4, t2, fmaf(c.a3, t, c.a2)), fmaf(c.a1, t, c.a0));
  const float den = fmaf(t2, fmaf(c.b4, t2, fmaf(c.b3, t, c.b2)), fmaf(c.b1, t, 1.0f));
#if defined(__HIP_DEVICE_COMPILE__)
  return num / den;
#else
  return __fdividef(num, den);
#endif
}}
#endif

inline float eval_rat44_host_fp32(const Rat44Coeffs& c, float r2) noexcept {{
  const float t = r2 * c.inv_r2_max;
  const float t2 = t * t;
  const float num = (c.a4 * t2 + (c.a3 * t + c.a2)) * t2 + (c.a1 * t + c.a0);
  const float den = (c.b4 * t2 + (c.b3 * t + c.b2)) * t2 + (c.b1 * t + 1.0f);
  return num / den;
}}

// Header-only host Sanathanan-Koerner [4/4] Chebyshev-Lobatto rational fitter (9x9 pivoted solve).
template <typename Fn>
inline Rat44Coeffs fit_rat44_host(Fn&& fn_r2, double r2_max, int n_nodes = 129, int n_iters = 14) noexcept {{
  constexpr int kM = 9;
  constexpr double kPi = 3.1415926535897932384626433832795;
  double c[kM] = {{0.0}};
  double q_prev[257];
  double t_arr[257];
  double y_arr[257];
  const int nn = (n_nodes < 16) ? 16 : ((n_nodes > 257) ? 257 : n_nodes);
  for (int k = 0; k < nn; ++k) {{
    const double tk = 0.5 * (1.0 - std::cos(kPi * static_cast<double>(k) / static_cast<double>(nn - 1)));
    t_arr[k] = tk;
    y_arr[k] = static_cast<double>(fn_r2(tk * r2_max));
    q_prev[k] = 1.0;
  }}
  for (int it = 0; it < n_iters; ++it) {{
    double ata[kM][kM + 1] = {{}};
    for (int k = 0; k < nn; ++k) {{
      const double t = t_arr[k];
      const double t2 = t * t, t3 = t2 * t, t4 = t2 * t2;
      const double y = y_arr[k];
      const double w = 1.0 / (std::fmax(std::fabs(q_prev[k]), 1e-6) * std::fmax(std::fabs(y), 1e-6));
      const double row[kM] = {{1.0, t, t2, t3, t4, -y * t, -y * t2, -y * t3, -y * t4}};
      const double w2 = w * w;
      for (int r = 0; r < kM; ++r) {{
        const double wr = w2 * row[r];
        for (int j = r; j < kM; ++j) ata[r][j] += wr * row[j];
        ata[r][kM] += wr * y;
      }}
    }}
    for (int r = 0; r < kM; ++r) {{
      for (int j = 0; j < r; ++j) ata[r][j] = ata[j][r];
      ata[r][r] += 1e-18;
    }}
    for (int p = 0; p < kM; ++p) {{
      int piv = p;
      double best = std::fabs(ata[p][p]);
      for (int r = p + 1; r < kM; ++r) {{
        if (std::fabs(ata[r][p]) > best) {{ best = std::fabs(ata[r][p]); piv = r; }}
      }}
      if (piv != p) {{
        for (int j = p; j <= kM; ++j) {{
          const double tmp = ata[p][j]; ata[p][j] = ata[piv][j]; ata[piv][j] = tmp;
        }}
      }}
      const double inv_d = (std::fabs(ata[p][p]) > 1e-30) ? (1.0 / ata[p][p]) : 0.0;
      for (int r = p + 1; r < kM; ++r) {{
        const double fac = ata[r][p] * inv_d;
        for (int j = p; j <= kM; ++j) ata[r][j] -= fac * ata[p][j];
      }}
    }}
    for (int r = kM - 1; r >= 0; --r) {{
      double s = ata[r][kM];
      for (int j = r + 1; j < kM; ++j) s -= ata[r][j] * c[j];
      c[r] = (std::fabs(ata[r][r]) > 1e-30) ? (s / ata[r][r]) : 0.0;
    }}
    for (int k = 0; k < nn; ++k) {{
      const double t = t_arr[k];
      const double t2 = t * t;
      q_prev[k] = 1.0 + c[5] * t + c[6] * t2 + c[7] * t2 * t + c[8] * t2 * t2;
    }}
  }}
  Rat44Coeffs out{{}};
  out.inv_r2_max = static_cast<float>(1.0 / r2_max);
  out.a0 = static_cast<float>(c[0]);
  out.a1 = static_cast<float>(c[1]);
  out.a2 = static_cast<float>(c[2]);
  out.a3 = static_cast<float>(c[3]);
  out.a4 = static_cast<float>(c[4]);
  out.b1 = static_cast<float>(c[5]);
  out.b2 = static_cast<float>(c[6]);
  out.b3 = static_cast<float>(c[7]);
  out.b4 = static_cast<float>(c[8]);
  return out;
}}

}}  // namespace {detail_namespace}
"""


__all__ = [
    "Rat44Coeffs",
    "emit_rat44_cpp_prelude",
    "fit_rat44_minimax",
]
