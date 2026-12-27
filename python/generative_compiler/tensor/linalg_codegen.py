"""Self-contained C++17 (CPU/WASM) and CUDA batched dense linear algebra kernels.

Provides header-inline batched implementations of:
- ``cholesky`` (symmetrized lower-triangular Cholesky decomposition)
- ``triangular_solve`` (forward/backward substitution, lower/upper, transpose, unit diag)
- ``solve`` (partial-pivoting LU linear solve)
- ``eigh_values`` / ``eigh_vectors`` (symmetrized cyclic Jacobi eigensolver with
  ascending eigenvalue order and deterministic column sign convention)

All kernels execute in FP64 internal accumulation with zero external LAPACK or
cuSOLVER link dependencies, enabling standalone CPU/WASM and CUDA AOT bundles
across arbitrary dynamic batch dimensions.
"""

from __future__ import annotations

CPU_LINALG_HELPERS = r"""
template <typename T>
inline void gc_dyn_batched_cholesky(const T* a_in, T* l_out, std::int64_t batch,
                                    std::int64_t n, int* err, int step_id) {
    const std::int64_t nn = n * n;
    for (std::int64_t b = 0; b < batch; ++b) {
        const T* a = a_in + b * nn;
        T* l = l_out + b * nn;
        for (std::int64_t idx = 0; idx < nn; ++idx) l[idx] = static_cast<T>(0);
        for (std::int64_t i = 0; i < n; ++i) {
            for (std::int64_t j = 0; j <= i; ++j) {
                double sum = 0.5 * (static_cast<double>(a[i * n + j]) +
                                    static_cast<double>(a[j * n + i]));
                for (std::int64_t k = 0; k < j; ++k) {
                    sum -= static_cast<double>(l[i * n + k]) *
                           static_cast<double>(l[j * n + k]);
                }
                if (i == j) {
                    if (!(sum > 0.0) || !std::isfinite(sum)) {
                        if (err && *err == 0) *err = step_id + 1;
                        return;
                    }
                    const T diag_t = static_cast<T>(std::sqrt(sum));
                    if (!(diag_t > static_cast<T>(0)) || !std::isfinite(diag_t)) {
                        if (err && *err == 0) *err = step_id + 1;
                        return;
                    }
                    l[i * n + j] = diag_t;
                } else {
                    const double diag = static_cast<double>(l[j * n + j]);
                    const T off_t = static_cast<T>(sum / diag);
                    if (!std::isfinite(off_t)) {
                        if (err && *err == 0) *err = step_id + 1;
                        return;
                    }
                    l[i * n + j] = off_t;
                }
            }
        }
    }
}

template <typename T>
inline void gc_dyn_batched_triangular_solve(const T* a_in, const T* b_in, T* x_out,
                                            std::int64_t batch, std::int64_t n,
                                            std::int64_t nrhs, bool lower,
                                            bool transpose_a, bool unit_diag,
                                            int* err, int step_id) {
    const std::int64_t nn = n * n;
    const std::int64_t nk = n * nrhs;
    const bool forward = (lower && !transpose_a) || (!lower && transpose_a);
    for (std::int64_t b = 0; b < batch; ++b) {
        const T* a = a_in + b * nn;
        const T* rhs = b_in + b * nk;
        T* x = x_out + b * nk;
        for (std::int64_t c = 0; c < nrhs; ++c) {
            if (forward) {
                for (std::int64_t i = 0; i < n; ++i) {
                    double acc = static_cast<double>(rhs[i * nrhs + c]);
                    for (std::int64_t k = 0; k < i; ++k) {
                        const double a_ik = transpose_a
                            ? static_cast<double>(a[k * n + i])
                            : static_cast<double>(a[i * n + k]);
                        acc -= a_ik * static_cast<double>(x[k * nrhs + c]);
                    }
                    if (!unit_diag) {
                        const double diag = static_cast<double>(a[i * n + i]);
                        if (diag == 0.0 || !std::isfinite(diag)) {
                            if (err && *err == 0) *err = step_id + 1;
                            return;
                        }
                        acc /= diag;
                    }
                    const T out_v = static_cast<T>(acc);
                    if (!std::isfinite(acc) || !std::isfinite(out_v)) {
                        if (err && *err == 0) *err = step_id + 1;
                        return;
                    }
                    x[i * nrhs + c] = out_v;
                }
            } else {
                for (std::int64_t i = n - 1; i >= 0; --i) {
                    double acc = static_cast<double>(rhs[i * nrhs + c]);
                    for (std::int64_t k = i + 1; k < n; ++k) {
                        const double a_ik = transpose_a
                            ? static_cast<double>(a[k * n + i])
                            : static_cast<double>(a[i * n + k]);
                        acc -= a_ik * static_cast<double>(x[k * nrhs + c]);
                    }
                    if (!unit_diag) {
                        const double diag = static_cast<double>(a[i * n + i]);
                        if (diag == 0.0 || !std::isfinite(diag)) {
                            if (err && *err == 0) *err = step_id + 1;
                            return;
                        }
                        acc /= diag;
                    }
                    const T out_v = static_cast<T>(acc);
                    if (!std::isfinite(acc) || !std::isfinite(out_v)) {
                        if (err && *err == 0) *err = step_id + 1;
                        return;
                    }
                    x[i * nrhs + c] = out_v;
                }
            }
        }
    }
}

template <typename T>
inline void gc_dyn_batched_lu_solve(const T* a_in, const T* b_in, T* x_out,
                                    std::int64_t batch, std::int64_t n,
                                    std::int64_t nrhs, int* err, int step_id) {
    const std::int64_t nn = n * n;
    const std::int64_t nk = n * nrhs;
    std::vector<double> lu;
    std::vector<double> rhs_buf;
#if defined(__cpp_exceptions)
    try {
        lu.resize(static_cast<std::size_t>(nn));
        rhs_buf.resize(static_cast<std::size_t>(nk));
    } catch (const std::bad_alloc&) {
        if (err && *err == 0) *err = -4;
        return;
    }
#else
    lu.resize(static_cast<std::size_t>(nn));
    rhs_buf.resize(static_cast<std::size_t>(nk));
#endif
    for (std::int64_t b = 0; b < batch; ++b) {
        const T* a = a_in + b * nn;
        const T* rhs = b_in + b * nk;
        T* x = x_out + b * nk;
        for (std::int64_t idx = 0; idx < nn; ++idx) lu[static_cast<std::size_t>(idx)] = static_cast<double>(a[idx]);
        for (std::int64_t idx = 0; idx < nk; ++idx) rhs_buf[static_cast<std::size_t>(idx)] = static_cast<double>(rhs[idx]);
        for (std::int64_t k = 0; k < n; ++k) {
            std::int64_t piv = k;
            double max_v = std::fabs(lu[static_cast<std::size_t>(k * n + k)]);
            for (std::int64_t i = k + 1; i < n; ++i) {
                const double v = std::fabs(lu[static_cast<std::size_t>(i * n + k)]);
                if (v > max_v) { max_v = v; piv = i; }
            }
            if (max_v == 0.0 || !std::isfinite(max_v)) {
                if (err && *err == 0) *err = step_id + 1;
                return;
            }
            if (piv != k) {
                for (std::int64_t j = k; j < n; ++j) {
                    std::swap(lu[static_cast<std::size_t>(k * n + j)],
                              lu[static_cast<std::size_t>(piv * n + j)]);
                }
                for (std::int64_t c = 0; c < nrhs; ++c) {
                    std::swap(rhs_buf[static_cast<std::size_t>(k * nrhs + c)],
                              rhs_buf[static_cast<std::size_t>(piv * nrhs + c)]);
                }
            }
            const double diag = lu[static_cast<std::size_t>(k * n + k)];
            for (std::int64_t i = k + 1; i < n; ++i) {
                const double fac = lu[static_cast<std::size_t>(i * n + k)] / diag;
                lu[static_cast<std::size_t>(i * n + k)] = 0.0;
                for (std::int64_t j = k + 1; j < n; ++j) {
                    lu[static_cast<std::size_t>(i * n + j)] -= fac * lu[static_cast<std::size_t>(k * n + j)];
                }
                for (std::int64_t c = 0; c < nrhs; ++c) {
                    rhs_buf[static_cast<std::size_t>(i * nrhs + c)] -= fac * rhs_buf[static_cast<std::size_t>(k * nrhs + c)];
                }
            }
        }
        for (std::int64_t c = 0; c < nrhs; ++c) {
            for (std::int64_t i = n - 1; i >= 0; --i) {
                double acc = rhs_buf[static_cast<std::size_t>(i * nrhs + c)];
                for (std::int64_t j = i + 1; j < n; ++j) {
                    acc -= lu[static_cast<std::size_t>(i * n + j)] *
                           rhs_buf[static_cast<std::size_t>(j * nrhs + c)];
                }
                acc /= lu[static_cast<std::size_t>(i * n + i)];
                const T out_v = static_cast<T>(acc);
                if (!std::isfinite(acc) || !std::isfinite(out_v)) {
                    if (err && *err == 0) *err = step_id + 1;
                    return;
                }
                rhs_buf[static_cast<std::size_t>(i * nrhs + c)] = acc;
                x[i * nrhs + c] = out_v;
            }
        }
    }
}

template <typename T>
inline void gc_dyn_batched_eigh(const T* a_in, T* out, std::int64_t batch,
                                std::int64_t n, bool want_vectors,
                                int* err, int step_id) {
    const std::int64_t nn = n * n;
    std::vector<double> d_mat;
    std::vector<double> v_mat;
    std::vector<std::int64_t> order;
#if defined(__cpp_exceptions)
    try {
        d_mat.resize(static_cast<std::size_t>(nn));
        v_mat.resize(static_cast<std::size_t>(nn));
        order.resize(static_cast<std::size_t>(n));
    } catch (const std::bad_alloc&) {
        if (err && *err == 0) *err = -4;
        return;
    }
#else
    d_mat.resize(static_cast<std::size_t>(nn));
    v_mat.resize(static_cast<std::size_t>(nn));
    order.resize(static_cast<std::size_t>(n));
#endif
    for (std::int64_t b = 0; b < batch; ++b) {
        const T* a = a_in + b * nn;
        for (std::int64_t i = 0; i < n; ++i) {
            for (std::int64_t j = 0; j < n; ++j) {
                const double sym = 0.5 * (static_cast<double>(a[i * n + j]) +
                                          static_cast<double>(a[j * n + i]));
                if (!std::isfinite(sym)) {
                    if (err && *err == 0) *err = step_id + 1;
                    return;
                }
                d_mat[static_cast<std::size_t>(i * n + j)] = sym;
                v_mat[static_cast<std::size_t>(i * n + j)] = (i == j) ? 1.0 : 0.0;
            }
        }
        // Cyclic Jacobi sweeps until no off-diagonal pair requires rotation (scale-invariant).
        for (int sweep = 0; sweep < 100; ++sweep) {
            bool rotated = false;
            for (std::int64_t p = 0; p < n; ++p) {
                for (std::int64_t q = p + 1; q < n; ++q) {
                    const double apq = d_mat[static_cast<std::size_t>(p * n + q)];
                    const double abs_apq = std::fabs(apq);
                    if (abs_apq <= 1e-15 * (std::fabs(d_mat[static_cast<std::size_t>(p * n + p)]) +
                                            std::fabs(d_mat[static_cast<std::size_t>(q * n + q)]) + 1e-300)) {
                        continue;
                    }
                    rotated = true;
                    const double app = d_mat[static_cast<std::size_t>(p * n + p)];
                    const double aqq = d_mat[static_cast<std::size_t>(q * n + q)];
                    const double tau = (aqq - app) / (2.0 * apq);
                    const double t = (tau >= 0.0)
                        ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                    const double c = 1.0 / std::sqrt(1.0 + t * t);
                    const double s = t * c;
                    d_mat[static_cast<std::size_t>(p * n + p)] = app - t * apq;
                    d_mat[static_cast<std::size_t>(q * n + q)] = aqq + t * apq;
                    d_mat[static_cast<std::size_t>(p * n + q)] = 0.0;
                    d_mat[static_cast<std::size_t>(q * n + p)] = 0.0;
                    for (std::int64_t r = 0; r < n; ++r) {
                        if (r == p || r == q) continue;
                        const double arp = d_mat[static_cast<std::size_t>(r * n + p)];
                        const double arq = d_mat[static_cast<std::size_t>(r * n + q)];
                        const double nrp = c * arp - s * arq;
                        const double nrq = s * arp + c * arq;
                        d_mat[static_cast<std::size_t>(r * n + p)] = nrp;
                        d_mat[static_cast<std::size_t>(p * n + r)] = nrp;
                        d_mat[static_cast<std::size_t>(r * n + q)] = nrq;
                        d_mat[static_cast<std::size_t>(q * n + r)] = nrq;
                    }
                    if (want_vectors) {
                        for (std::int64_t r = 0; r < n; ++r) {
                            const double vrp = v_mat[static_cast<std::size_t>(r * n + p)];
                            const double vrq = v_mat[static_cast<std::size_t>(r * n + q)];
                            v_mat[static_cast<std::size_t>(r * n + p)] = c * vrp - s * vrq;
                            v_mat[static_cast<std::size_t>(r * n + q)] = s * vrp + c * vrq;
                        }
                    }
                }
            }
            if (!rotated) break;
        }
        for (std::int64_t i = 0; i < n; ++i) order[static_cast<std::size_t>(i)] = i;
        std::sort(order.begin(), order.end(), [&](std::int64_t lhs, std::int64_t rhs) {
            return d_mat[static_cast<std::size_t>(lhs * n + lhs)] <
                   d_mat[static_cast<std::size_t>(rhs * n + rhs)];
        });
        if (!want_vectors) {
            T* w = out + b * n;
            for (std::int64_t j = 0; j < n; ++j) {
                const std::int64_t src_j = order[static_cast<std::size_t>(j)];
                w[j] = static_cast<T>(d_mat[static_cast<std::size_t>(src_j * n + src_j)]);
            }
        } else {
            T* vo = out + b * nn;
            for (std::int64_t j = 0; j < n; ++j) {
                const std::int64_t src_j = order[static_cast<std::size_t>(j)];
                // Canonical column sign: largest-magnitude entry is non-negative.
                std::int64_t max_r = 0;
                double max_abs = -1.0;
                for (std::int64_t r = 0; r < n; ++r) {
                    const double av = std::fabs(v_mat[static_cast<std::size_t>(r * n + src_j)]);
                    if (av > max_abs) { max_abs = av; max_r = r; }
                }
                const double sgn = (v_mat[static_cast<std::size_t>(max_r * n + src_j)] < 0.0) ? -1.0 : 1.0;
                for (std::int64_t r = 0; r < n; ++r) {
                    vo[r * n + j] = static_cast<T>(sgn * v_mat[static_cast<std::size_t>(r * n + src_j)]);
                }
            }
        }
    }
}
"""


CUDA_LINALG_HELPERS = r"""
template <typename T>
__global__ void gc_cuda_batched_cholesky_kernel(const T* __restrict__ a_in,
                                                T* __restrict__ l_out,
                                                int64_t batch, int n,
                                                int* __restrict__ d_err) {
  const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= batch) return;
  const int64_t nn = static_cast<int64_t>(n) * n;
  const T* a = a_in + b * nn;
  T* l = l_out + b * nn;
  for (int64_t idx = 0; idx < nn; ++idx) l[idx] = static_cast<T>(0);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j <= i; ++j) {
      double sum = 0.5 * (static_cast<double>(a[i * n + j]) + static_cast<double>(a[j * n + i]));
      for (int k = 0; k < j; ++k) {
        sum -= static_cast<double>(l[i * n + k]) * static_cast<double>(l[j * n + k]);
      }
      if (i == j) {
        if (!(sum > 0.0) || !isfinite(sum)) {
          if (d_err) atomicCAS(d_err, 0, 1);
          return;
        }
        const T diag_t = static_cast<T>(sqrt(sum));
        if (!(diag_t > static_cast<T>(0)) || !isfinite(static_cast<double>(diag_t))) {
          if (d_err) atomicCAS(d_err, 0, 1);
          return;
        }
        l[i * n + j] = diag_t;
      } else {
        const T off_t = static_cast<T>(sum / static_cast<double>(l[j * n + j]));
        if (!isfinite(static_cast<double>(off_t))) {
          if (d_err) atomicCAS(d_err, 0, 1);
          return;
        }
        l[i * n + j] = off_t;
      }
    }
  }
}

template <typename T>
__global__ void gc_cuda_batched_trsm_kernel(const T* __restrict__ a_in,
                                            const T* __restrict__ b_in,
                                            T* __restrict__ x_out,
                                            int64_t batch, int n, int nrhs,
                                            int lower, int transpose_a, int unit_diag,
                                            int* __restrict__ d_err) {
  const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= batch) return;
  const int64_t nn = static_cast<int64_t>(n) * n;
  const int64_t nk = static_cast<int64_t>(n) * nrhs;
  const T* a = a_in + b * nn;
  const T* rhs = b_in + b * nk;
  T* x = x_out + b * nk;
  const bool forward = (lower && !transpose_a) || (!lower && transpose_a);
  for (int c = 0; c < nrhs; ++c) {
    if (forward) {
      for (int i = 0; i < n; ++i) {
        double acc = static_cast<double>(rhs[i * nrhs + c]);
        for (int k = 0; k < i; ++k) {
          const double a_ik = transpose_a ? static_cast<double>(a[k * n + i])
                                          : static_cast<double>(a[i * n + k]);
          acc -= a_ik * static_cast<double>(x[k * nrhs + c]);
        }
        if (!unit_diag) {
          const double diag = static_cast<double>(a[i * n + i]);
          if (diag == 0.0 || !isfinite(diag)) {
            if (d_err) atomicCAS(d_err, 0, 2);
            return;
          }
          acc /= diag;
        }
        const T out_v = static_cast<T>(acc);
        if (!isfinite(acc) || !isfinite(static_cast<double>(out_v))) {
          if (d_err) atomicCAS(d_err, 0, 2);
          return;
        }
        x[i * nrhs + c] = out_v;
      }
    } else {
      for (int i = n - 1; i >= 0; --i) {
        double acc = static_cast<double>(rhs[i * nrhs + c]);
        for (int k = i + 1; k < n; ++k) {
          const double a_ik = transpose_a ? static_cast<double>(a[k * n + i])
                                          : static_cast<double>(a[i * n + k]);
          acc -= a_ik * static_cast<double>(x[k * nrhs + c]);
        }
        if (!unit_diag) {
          const double diag = static_cast<double>(a[i * n + i]);
          if (diag == 0.0 || !isfinite(diag)) {
            if (d_err) atomicCAS(d_err, 0, 2);
            return;
          }
          acc /= diag;
        }
        const T out_v = static_cast<T>(acc);
        if (!isfinite(acc) || !isfinite(static_cast<double>(out_v))) {
          if (d_err) atomicCAS(d_err, 0, 2);
          return;
        }
        x[i * nrhs + c] = out_v;
      }
    }
  }
}

template <typename T, int N, int NRHS>
__global__ void gc_cuda_batched_lu_solve_kernel(const T* __restrict__ a_in,
                                                const T* __restrict__ b_in,
                                                T* __restrict__ x_out,
                                                int64_t batch,
                                                int* __restrict__ d_err) {
  const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= batch) return;
  double lu[N * N];
  double rb[N * NRHS];
  const int64_t nn = static_cast<int64_t>(N) * N;
  const int64_t nk = static_cast<int64_t>(N) * NRHS;
  const T* a = a_in + b * nn;
  const T* rhs = b_in + b * nk;
  T* x = x_out + b * nk;
  for (int idx = 0; idx < N * N; ++idx) lu[idx] = static_cast<double>(a[idx]);
  for (int idx = 0; idx < N * NRHS; ++idx) rb[idx] = static_cast<double>(rhs[idx]);
  for (int k = 0; k < N; ++k) {
    int piv = k;
    double max_v = fabs(lu[k * N + k]);
    for (int i = k + 1; i < N; ++i) {
      double v = fabs(lu[i * N + k]);
      if (v > max_v) { max_v = v; piv = i; }
    }
    if (max_v == 0.0 || !isfinite(max_v)) {
      if (d_err) atomicCAS(d_err, 0, 3);
      return;
    }
    if (piv != k) {
      for (int j = k; j < N; ++j) {
        double tmp = lu[k * N + j]; lu[k * N + j] = lu[piv * N + j]; lu[piv * N + j] = tmp;
      }
      for (int c = 0; c < NRHS; ++c) {
        double tmp = rb[k * NRHS + c]; rb[k * NRHS + c] = rb[piv * NRHS + c]; rb[piv * NRHS + c] = tmp;
      }
    }
    const double diag = lu[k * N + k];
    for (int i = k + 1; i < N; ++i) {
      const double fac = lu[i * N + k] / diag;
      lu[i * N + k] = 0.0;
      for (int j = k + 1; j < N; ++j) lu[i * N + j] -= fac * lu[k * N + j];
      for (int c = 0; c < NRHS; ++c) rb[i * NRHS + c] -= fac * rb[k * NRHS + c];
    }
  }
  for (int c = 0; c < NRHS; ++c) {
    for (int i = N - 1; i >= 0; --i) {
      double acc = rb[i * NRHS + c];
      for (int j = i + 1; j < N; ++j) acc -= lu[i * N + j] * rb[j * NRHS + c];
      acc /= lu[i * N + i];
      const T out_v = static_cast<T>(acc);
      if (!isfinite(acc) || !isfinite(static_cast<double>(out_v))) {
        if (d_err) atomicCAS(d_err, 0, 3);
        return;
      }
      rb[i * NRHS + c] = acc;
      x[i * NRHS + c] = out_v;
    }
  }
}

template <typename T, int N, bool WANT_VECS>
__global__ void gc_cuda_batched_eigh_kernel(const T* __restrict__ a_in,
                                            T* __restrict__ out,
                                            int64_t batch,
                                            int* __restrict__ d_err) {
  const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= batch) return;
  double dm[N * N];
  [[maybe_unused]] double vm[WANT_VECS ? (N * N) : 1];
  const int64_t nn = static_cast<int64_t>(N) * N;
  const T* a = a_in + b * nn;
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) {
      const double sym = 0.5 * (static_cast<double>(a[i * N + j]) + static_cast<double>(a[j * N + i]));
      if (!isfinite(sym)) {
        if (d_err) atomicCAS(d_err, 0, 4);
        return;
      }
      dm[i * N + j] = sym;
      if constexpr (WANT_VECS) vm[i * N + j] = (i == j) ? 1.0 : 0.0;
    }
  }
  for (int sweep = 0; sweep < 100; ++sweep) {
    bool rotated = false;
    for (int p = 0; p < N; ++p) {
      for (int q = p + 1; q < N; ++q) {
        const double apq = dm[p * N + q];
        const double abs_apq = fabs(apq);
        if (abs_apq <= 1e-15 * (fabs(dm[p * N + p]) + fabs(dm[q * N + q]) + 1e-300)) continue;
        rotated = true;
        const double app = dm[p * N + p];
        const double aqq = dm[q * N + q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                      : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
        const double c = 1.0 / sqrt(1.0 + t * t);
        const double s = t * c;
        dm[p * N + p] = app - t * apq;
        dm[q * N + q] = aqq + t * apq;
        dm[p * N + q] = 0.0;
        dm[q * N + p] = 0.0;
        for (int r = 0; r < N; ++r) {
          if (r == p || r == q) continue;
          const double arp = dm[r * N + p];
          const double arq = dm[r * N + q];
          const double nrp = c * arp - s * arq;
          const double nrq = s * arp + c * arq;
          dm[r * N + p] = nrp; dm[p * N + r] = nrp;
          dm[r * N + q] = nrq; dm[q * N + r] = nrq;
        }
        if constexpr (WANT_VECS) {
          for (int r = 0; r < N; ++r) {
            const double vrp = vm[r * N + p];
            const double vrq = vm[r * N + q];
            vm[r * N + p] = c * vrp - s * vrq;
            vm[r * N + q] = s * vrp + c * vrq;
          }
        }
      }
    }
    if (!rotated) break;
  }
  int order[N];
  for (int i = 0; i < N; ++i) order[i] = i;
  for (int i = 0; i < N; ++i) {
    for (int j = i + 1; j < N; ++j) {
      if (dm[order[j] * N + order[j]] < dm[order[i] * N + order[i]]) {
        int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
      }
    }
  }
  if constexpr (!WANT_VECS) {
    T* w = out + b * static_cast<int64_t>(N);
    for (int j = 0; j < N; ++j) w[j] = static_cast<T>(dm[order[j] * N + order[j]]);
  } else {
    T* vo = out + b * nn;
    for (int j = 0; j < N; ++j) {
      const int sj = order[j];
      int max_r = 0;
      double max_abs = -1.0;
      for (int r = 0; r < N; ++r) {
        const double av = fabs(vm[r * N + sj]);
        if (av > max_abs) { max_abs = av; max_r = r; }
      }
      const double sgn = (vm[max_r * N + sj] < 0.0) ? -1.0 : 1.0;
      for (int r = 0; r < N; ++r) vo[r * N + j] = static_cast<T>(sgn * vm[r * N + sj]);
    }
  }
}
"""
