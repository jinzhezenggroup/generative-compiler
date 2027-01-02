// Native C++17 / WebAssembly resident runtime helpers for TensorIR CPU AOT artifacts.
//
// Owns aligned arena allocation, finite/domain/quotient scalar diagnostics,
// row-major GEMM dispatch (Eigen SIMD when GENERATIVEQC_CPU_RESIDENT_USE_EIGEN
// is defined, with a portable C++17 scalar fallback), and external weight-blob
// loading. Generated code owns the exact tensor offsets, shapes, and schedule.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>
#include <vector>

#ifdef GENERATIVEQC_CPU_RESIDENT_THREADS
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#endif

#ifdef _OPENMP
#include <omp.h>

#include <atomic>
#endif

#ifdef GENERATIVEQC_CPU_RESIDENT_USE_EIGEN
#include <Eigen/Core>
#endif

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

extern "C" {
typedef int (*gqc_ext_cpu_fn)(int n_in, const void* const* in_ptrs, const size_t* in_nbytes,
                              int n_out, void* const* out_ptrs, const size_t* out_nbytes,
                              int n_syms, const int64_t* sym_extents, const uint8_t* opaque,
                              size_t opaque_len);
}

namespace generativeqc_tensor_cpu_resident {

#ifdef GENERATIVEQC_CPU_RESIDENT_THREADS
// Persistent lightweight thread pool for WASM-MT / native multi-threaded MLIP
// execution. Amortizes worker startup across evaluations and keeps dispatch
// overhead to tens of microseconds while preventing nested oversubscription.
class ResidentThreadPool {
 public:
  static ResidentThreadPool& instance() {
    static ResidentThreadPool pool;
    return pool;
  }

  unsigned thread_count() const noexcept { return static_cast<unsigned>(workers_.size() + 1u); }

  template <class Fn>
  void parallel_for(std::int64_t total, std::int64_t grain, Fn&& fn) noexcept {
    const unsigned nthreads = thread_count();
    if (total <= grain || nthreads <= 1u || in_worker_) {
      fn(0, total);
      return;
    }
    const std::int64_t max_chunks = std::max<std::int64_t>(1, (total + grain - 1) / grain);
    const unsigned active = static_cast<unsigned>(std::min<std::int64_t>(nthreads, max_chunks));
    if (active <= 1u) {
      fn(0, total);
      return;
    }
    // Serialize external host callers non-blockingly (mirroring PersistentPool::is_busy):
    // if another host thread currently owns the singleton worker team, run inline
    // instead of clobbering task_/remaining_/generation_ or oversubscribing threads.
    std::unique_lock<std::mutex> dispatch_lock(dispatch_mu_, std::try_to_lock);
    if (!dispatch_lock.owns_lock()) {
      fn(0, total);
      return;
    }
    std::function<void(std::int64_t, std::int64_t)> task = [&fn](std::int64_t a, std::int64_t b) {
      fn(a, b);
    };
    {
      std::unique_lock<std::mutex> lock(mu_);
      task_ = &task;
      total_ = total;
      active_ = active;
      remaining_.store(active - 1u, std::memory_order_release);
      ++generation_;
    }
    cv_start_.notify_all();
    // Calling thread executes chunk 0 while worker threads execute chunks 1..active-1.
    const std::int64_t c0 = 0;
    const std::int64_t c1 = total / active;
    if (c1 > c0) fn(c0, c1);
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_done_.wait(lock, [&] { return remaining_.load(std::memory_order_acquire) == 0u; });
      task_ = nullptr;
    }
  }

 private:
#ifndef GENERATIVEQC_CPU_RESIDENT_MAX_THREADS
#define GENERATIVEQC_CPU_RESIDENT_MAX_THREADS 8u
#endif

  ResidentThreadPool() {
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 4u;
    const unsigned cap =
        std::max<unsigned>(1u, static_cast<unsigned>(GENERATIVEQC_CPU_RESIDENT_MAX_THREADS));
    const unsigned target = std::min<unsigned>(cap, hw);
    workers_.reserve(target > 1u ? target - 1u : 0u);
    for (unsigned wid = 1u; wid < target; ++wid) {
      workers_.emplace_back([this, wid] { worker_loop(wid); });
    }
  }

  ~ResidentThreadPool() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
      ++generation_;
    }
    cv_start_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  void worker_loop(unsigned wid) noexcept {
    in_worker_ = true;
    std::uint64_t seen = 0;
    for (;;) {
      std::function<void(std::int64_t, std::int64_t)>* task = nullptr;
      std::int64_t total = 0;
      unsigned active = 0;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_start_.wait(lock, [&] { return generation_ != seen || stop_; });
        if (stop_) return;
        seen = generation_;
        task = task_;
        total = total_;
        active = active_;
      }
      if (task && wid < active) {
        const std::int64_t begin = (total * wid) / active;
        const std::int64_t end = (total * (wid + 1u)) / active;
        if (end > begin) (*task)(begin, end);
        if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
          std::lock_guard<std::mutex> lock(mu_);
          cv_done_.notify_one();
        }
      }
    }
  }

  static inline thread_local bool in_worker_ = false;
  std::mutex dispatch_mu_;
  std::mutex mu_;
  std::condition_variable cv_start_;
  std::condition_variable cv_done_;
  std::vector<std::thread> workers_;
  std::function<void(std::int64_t, std::int64_t)>* task_ = nullptr;
  std::int64_t total_ = 0;
  unsigned active_ = 0;
  std::atomic<unsigned> remaining_{0};
  std::uint64_t generation_ = 0;
  bool stop_ = false;
};

inline unsigned resident_thread_count() noexcept {
  return ResidentThreadPool::instance().thread_count();
}

inline void record_parallel_error(int* error, int local_err) noexcept {
  if (!local_err || !error) return;
  static std::mutex err_mu;
  std::lock_guard<std::mutex> lock(err_mu);
  if (*error == 0) *error = local_err;
}

template <class Fn>
inline void run_indexed_loop(std::int64_t total, int* error, Fn&& body) noexcept {
  // Amortize Emscripten pthread futex wakeup (~50-150 us) by staying serial on
  // small elementwise tensors (e.g. <= 10-atom molecules).
  ResidentThreadPool::instance().parallel_for(total, 16384, [&](std::int64_t z0, std::int64_t z1) {
    int local_err = 0;
    for (std::int64_t z = z0; z < z1; ++z) {
      body(z, &local_err);
    }
    if (local_err) record_parallel_error(error, local_err);
  });
}
#elif defined(_OPENMP)
inline unsigned resident_thread_count() noexcept {
  const int n = omp_get_max_threads();
  return static_cast<unsigned>(n > 1 ? n : 1);
}

template <class Fn>
inline void run_indexed_loop(std::int64_t total, int* error, Fn&& body) noexcept {
  if (total < 512 || omp_in_parallel() || omp_get_max_threads() <= 1) {
    for (std::int64_t z = 0; z < total; ++z) {
      body(z, error);
    }
    return;
  }
  std::atomic<int> first_err{0};
#pragma omp parallel
  {
    int local_err = 0;
#pragma omp for schedule(static)
    for (std::int64_t z = 0; z < total; ++z) {
      body(z, &local_err);
    }
    if (local_err != 0) {
      int expected = 0;
      first_err.compare_exchange_strong(expected, local_err, std::memory_order_relaxed);
    }
  }
  const int err_val = first_err.load(std::memory_order_relaxed);
  if (err_val != 0 && error && *error == 0) *error = err_val;
}
#else
inline unsigned resident_thread_count() noexcept { return 1u; }

template <class Fn>
inline void run_indexed_loop(std::int64_t total, int* error, Fn&& body) noexcept {
  for (std::int64_t z = 0; z < total; ++z) {
    body(z, error);
  }
}
#endif

struct BlobCopy {
  std::size_t arena_offset;
  std::size_t blob_offset;
  std::size_t nbytes;
};

struct BlobCopyEx {
  std::size_t arena_offset;
  std::size_t blob_offset;
  std::size_t blob_nbytes;
  // When true, blob_nbytes holds IEEE-754 binary16 values expanded into
  // float32 in the arena (arena_nbytes = 2 * blob_nbytes).
  bool fp16_to_fp32;
};

// Exact IEEE-754 binary16 -> binary32 conversion (normal, subnormal, zero, Inf/NaN).
inline float fp16_to_fp32(std::uint16_t h) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  const std::uint32_t exp = static_cast<std::uint32_t>((h >> 10) & 0x1fu);
  const std::uint32_t frac = static_cast<std::uint32_t>(h & 0x03ffu);
  std::uint32_t bits = 0u;
  if (exp == 0u) {
    if (frac == 0u) {
      bits = sign;
    } else {
      // Subnormal binary16 -> normalized binary32.
      std::uint32_t m = frac;
      int e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03ffu;
      bits = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7f800000u | (frac << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (frac << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

// Byte-safe typed element loads/stores preserve object-lifetime and aliasing
// rules on raw arena byte storage, matching src/tensor/cpu_runtime.hpp.
template <class T>
inline T load_elem(const unsigned char* arena, std::size_t byte_offset,
                   std::size_t index = 0) noexcept {
  T value{};
  std::memcpy(&value, arena + byte_offset + index * sizeof(T), sizeof(T));
  return value;
}

template <class T>
inline void store_elem(unsigned char* arena, std::size_t byte_offset, std::size_t index,
                       T value) noexcept {
  std::memcpy(arena + byte_offset + index * sizeof(T), &value, sizeof(T));
}

// Single contiguous 16-byte-aligned byte storage for SIMD128 (wasm32) and
// native vector alignment across mixed float32/float64/int64 arena slots.
struct ResidentContext {
  unsigned char* arena_ptr = nullptr;
  std::size_t arena_alloc_bytes = 0;
  bool weights_loaded = false;
  int last_error = 0;

  explicit ResidentContext(std::size_t arena_bytes) {
    if (arena_bytes > 0) {
      const std::size_t rem = arena_bytes % 16u;
      const std::size_t pad = rem == 0u ? 0u : (16u - rem);
      arena_alloc_bytes = (arena_bytes <= std::numeric_limits<std::size_t>::max() - pad)
                              ? (arena_bytes + pad)
                              : arena_bytes;
      arena_ptr =
          static_cast<unsigned char*>(::operator new(arena_alloc_bytes, std::align_val_t{64}));
      std::memset(arena_ptr, 0, arena_alloc_bytes);
    }
  }

  ~ResidentContext() {
    if (arena_ptr) {
      ::operator delete(arena_ptr, std::align_val_t{64});
    }
  }

  ResidentContext(const ResidentContext&) = delete;
  ResidentContext& operator=(const ResidentContext&) = delete;

  unsigned char* arena() noexcept { return arena_ptr; }

  const unsigned char* arena() const noexcept { return arena_ptr; }
};

// Bitwise IEEE-754 exponent checks avoid libc calls and float->double promotion
// inside hot inner loops while catching every NaN and +/-Inf identically.
inline float check_finite(float x, int* error, int step) noexcept {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  if ((bits & 0x7f800000u) == 0x7f800000u) {
    if (*error == 0) *error = step + 1;
    return 0.0f;
  }
  return x;
}

inline double check_finite(double x, int* error, int step) noexcept {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  if ((bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) {
    if (*error == 0) *error = step + 1;
    return 0.0;
  }
  return x;
}

template <class T>
inline T safe_quotient(T num, T den, int* error, int step) noexcept {
  if (den == static_cast<T>(0)) {
    if (*error == 0) *error = -(step + 1);
    return static_cast<T>(0);
  }
  return check_finite(num / den, error, step);
}

// Range-safe evaluation of (a * b - c * d) / (e * f) using frexp/ldexp/fma,
// matching TensorIR's scaled_bilinear arithmetic contract.
template <class T>
inline T scaled_bilinear(T a, T b, T c, T d, T e, T f, int* error, int step) noexcept {
  if (e == static_cast<T>(0) || f == static_cast<T>(0)) {
    if (*error == 0) *error = -(step + 1);
    return static_cast<T>(0);
  }
  int ea = 0, eb = 0, ec = 0, ed = 0, ee = 0, ef = 0;
  const T ma = std::frexp(a, &ea), mb = std::frexp(b, &eb);
  const T mc = std::frexp(c, &ec), md = std::frexp(d, &ed);
  const T me = std::frexp(e, &ee), mf = std::frexp(f, &ef);
  T p = ma * mb, pe = std::fma(ma, mb, -p);
  T q = mc * md, qe = std::fma(mc, md, -q);
  const int ep = ea + eb, eq = ec + ed;
  const int ex = (p == static_cast<T>(0)) ? eq : ((q == static_cast<T>(0)) ? ep : std::max(ep, eq));
  constexpr int limit = sizeof(T) == 4 ? 52 : 110;
  const int dp = ep - ex, dq = eq - ex;
  if (dp < -limit) {
    p = static_cast<T>(0);
    pe = static_cast<T>(0);
  } else {
    p = std::ldexp(p, dp);
    pe = std::ldexp(pe, dp);
  }
  if (dq < -limit) {
    q = static_cast<T>(0);
    qe = static_cast<T>(0);
  } else {
    q = std::ldexp(q, dq);
    qe = std::ldexp(qe, dq);
  }
  const T diff = p - q;
  const T tail = diff - p;
  const T err = (p - (diff - tail)) - (q + tail);
  const T num = diff + ((pe - qe) + err);
  return check_finite(std::ldexp(num / (me * mf), ex - ee - ef), error, step);
}

inline bool is_nonfinite_bits(float x) noexcept {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x7f800000u) == 0x7f800000u;
}

inline bool is_nonfinite_bits(double x) noexcept {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  return (bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL;
}

template <class T>
inline void validate_real_span(const unsigned char* arena, std::size_t offset, std::size_t count,
                               int* error, int step) noexcept {
  int bad = 0;
  const unsigned char* base = arena + offset;
  std::size_t z = 0;
#if defined(__AVX512F__)
  if constexpr (std::is_same_v<T, double>) {
    const __m512i exp_mask = _mm512_set1_epi64(static_cast<long long>(0x7ff0000000000000ULL));
    const std::size_t bulk32 = count & ~std::size_t{31};
    unsigned int bad_mask = 0u;
    for (; z < bulk32; z += 32) {
      const unsigned char* p = base + z * sizeof(double);
      __m512i v0, v1, v2, v3;
      std::memcpy(&v0, p + 0, 64);
      std::memcpy(&v1, p + 64, 64);
      std::memcpy(&v2, p + 128, 64);
      std::memcpy(&v3, p + 192, 64);
      bad_mask |= static_cast<unsigned int>(
          _mm512_cmpeq_epi64_mask(_mm512_and_si512(v0, exp_mask), exp_mask));
      bad_mask |= static_cast<unsigned int>(
          _mm512_cmpeq_epi64_mask(_mm512_and_si512(v1, exp_mask), exp_mask));
      bad_mask |= static_cast<unsigned int>(
          _mm512_cmpeq_epi64_mask(_mm512_and_si512(v2, exp_mask), exp_mask));
      bad_mask |= static_cast<unsigned int>(
          _mm512_cmpeq_epi64_mask(_mm512_and_si512(v3, exp_mask), exp_mask));
    }
    if (bad_mask != 0u) bad = 1;
  } else if constexpr (std::is_same_v<T, float>) {
    const __m512i exp_mask = _mm512_set1_epi32(static_cast<int>(0x7f800000u));
    const std::size_t bulk64 = count & ~std::size_t{63};
    unsigned int bad_mask = 0u;
    for (; z < bulk64; z += 64) {
      const unsigned char* p = base + z * sizeof(float);
      __m512i v0, v1, v2, v3;
      std::memcpy(&v0, p + 0, 64);
      std::memcpy(&v1, p + 64, 64);
      std::memcpy(&v2, p + 128, 64);
      std::memcpy(&v3, p + 192, 64);
      bad_mask |= static_cast<unsigned int>(
          _mm512_cmpeq_epi32_mask(_mm512_and_si512(v0, exp_mask), exp_mask));
      bad_mask |= static_cast<unsigned int>(
          _mm512_cmpeq_epi32_mask(_mm512_and_si512(v1, exp_mask), exp_mask));
      bad_mask |= static_cast<unsigned int>(
          _mm512_cmpeq_epi32_mask(_mm512_and_si512(v2, exp_mask), exp_mask));
      bad_mask |= static_cast<unsigned int>(
          _mm512_cmpeq_epi32_mask(_mm512_and_si512(v3, exp_mask), exp_mask));
    }
    if (bad_mask != 0u) bad = 1;
  }
#elif defined(__AVX2__)
  if constexpr (std::is_same_v<T, double>) {
    const __m256i exp_mask = _mm256_set1_epi64x(static_cast<long long>(0x7ff0000000000000ULL));
    __m256i acc_bad = _mm256_setzero_si256();
    const std::size_t bulk16 = count & ~std::size_t{15};
    for (; z < bulk16; z += 16) {
      const unsigned char* p = base + z * sizeof(double);
      __m256i v0, v1, v2, v3;
      std::memcpy(&v0, p + 0, 32);
      std::memcpy(&v1, p + 32, 32);
      std::memcpy(&v2, p + 64, 32);
      std::memcpy(&v3, p + 96, 32);
      acc_bad =
          _mm256_or_si256(acc_bad, _mm256_cmpeq_epi64(_mm256_and_si256(v0, exp_mask), exp_mask));
      acc_bad =
          _mm256_or_si256(acc_bad, _mm256_cmpeq_epi64(_mm256_and_si256(v1, exp_mask), exp_mask));
      acc_bad =
          _mm256_or_si256(acc_bad, _mm256_cmpeq_epi64(_mm256_and_si256(v2, exp_mask), exp_mask));
      acc_bad =
          _mm256_or_si256(acc_bad, _mm256_cmpeq_epi64(_mm256_and_si256(v3, exp_mask), exp_mask));
    }
    if (!_mm256_testz_si256(acc_bad, acc_bad)) bad = 1;
  } else if constexpr (std::is_same_v<T, float>) {
    const __m256i exp_mask = _mm256_set1_epi32(static_cast<int>(0x7f800000u));
    __m256i acc_bad = _mm256_setzero_si256();
    const std::size_t bulk32 = count & ~std::size_t{31};
    for (; z < bulk32; z += 32) {
      const unsigned char* p = base + z * sizeof(float);
      __m256i v0, v1, v2, v3;
      std::memcpy(&v0, p + 0, 32);
      std::memcpy(&v1, p + 32, 32);
      std::memcpy(&v2, p + 64, 32);
      std::memcpy(&v3, p + 96, 32);
      acc_bad =
          _mm256_or_si256(acc_bad, _mm256_cmpeq_epi32(_mm256_and_si256(v0, exp_mask), exp_mask));
      acc_bad =
          _mm256_or_si256(acc_bad, _mm256_cmpeq_epi32(_mm256_and_si256(v1, exp_mask), exp_mask));
      acc_bad =
          _mm256_or_si256(acc_bad, _mm256_cmpeq_epi32(_mm256_and_si256(v2, exp_mask), exp_mask));
      acc_bad =
          _mm256_or_si256(acc_bad, _mm256_cmpeq_epi32(_mm256_and_si256(v3, exp_mask), exp_mask));
    }
    if (!_mm256_testz_si256(acc_bad, acc_bad)) bad = 1;
  }
#elif defined(__wasm_simd128__)
  if constexpr (std::is_same_v<T, double>) {
    const v128_t exp_mask = wasm_i64x2_splat(static_cast<std::int64_t>(0x7ff0000000000000ULL));
    v128_t acc_bad = wasm_i64x2_splat(0);
    const std::size_t bulk8 = count & ~std::size_t{7};
    for (; z < bulk8; z += 8) {
      const unsigned char* p = base + z * sizeof(double);
      const v128_t v0 = wasm_v128_load(p + 0);
      const v128_t v1 = wasm_v128_load(p + 16);
      const v128_t v2 = wasm_v128_load(p + 32);
      const v128_t v3 = wasm_v128_load(p + 48);
      acc_bad = wasm_v128_or(acc_bad, wasm_i64x2_eq(wasm_v128_and(v0, exp_mask), exp_mask));
      acc_bad = wasm_v128_or(acc_bad, wasm_i64x2_eq(wasm_v128_and(v1, exp_mask), exp_mask));
      acc_bad = wasm_v128_or(acc_bad, wasm_i64x2_eq(wasm_v128_and(v2, exp_mask), exp_mask));
      acc_bad = wasm_v128_or(acc_bad, wasm_i64x2_eq(wasm_v128_and(v3, exp_mask), exp_mask));
    }
    if (wasm_v128_any_true(acc_bad)) bad = 1;
  } else if constexpr (std::is_same_v<T, float>) {
    const v128_t exp_mask = wasm_i32x4_splat(static_cast<std::int32_t>(0x7f800000u));
    v128_t acc_bad = wasm_i32x4_splat(0);
    const std::size_t bulk16 = count & ~std::size_t{15};
    for (; z < bulk16; z += 16) {
      const unsigned char* p = base + z * sizeof(float);
      const v128_t v0 = wasm_v128_load(p + 0);
      const v128_t v1 = wasm_v128_load(p + 16);
      const v128_t v2 = wasm_v128_load(p + 32);
      const v128_t v3 = wasm_v128_load(p + 48);
      acc_bad = wasm_v128_or(acc_bad, wasm_i32x4_eq(wasm_v128_and(v0, exp_mask), exp_mask));
      acc_bad = wasm_v128_or(acc_bad, wasm_i32x4_eq(wasm_v128_and(v1, exp_mask), exp_mask));
      acc_bad = wasm_v128_or(acc_bad, wasm_i32x4_eq(wasm_v128_and(v2, exp_mask), exp_mask));
      acc_bad = wasm_v128_or(acc_bad, wasm_i32x4_eq(wasm_v128_and(v3, exp_mask), exp_mask));
    }
    if (wasm_v128_any_true(acc_bad)) bad = 1;
  }
#else
  // Give the vectorizer a full group even for runtime-sized spans. Using a
  // masked upper bound guarantees z += 16 cannot wrap and avoids GCC
  // -Waggressive-loop-optimizations warnings on the scalar tail loop.
  const std::size_t bulk = count & ~std::size_t{15};
  for (; z < bulk; z += 16) {
    for (std::size_t j = 0; j < 16; ++j) {
      bad |= static_cast<int>(is_nonfinite_bits(load_elem<T>(base, 0, z + j)));
    }
  }
#endif
  for (; z < count; ++z) {
    bad |= static_cast<int>(is_nonfinite_bits(load_elem<T>(base, 0, z)));
  }
  if (bad && *error == 0) *error = step + 1;
}

inline void validate_bool_span(const unsigned char* arena, std::size_t offset, std::size_t count,
                               int* error, int step) noexcept {
  const unsigned char* values = arena + offset;
  for (std::size_t z = 0; z < count; ++z) {
    if (values[z] > 1) {
      if (*error == 0) *error = step + 1;
    }
  }
}

#ifdef GENERATIVEQC_CPU_RESIDENT_USE_EIGEN
// Implicitly start lifetime of a T[count] array in aligned raw byte storage
// (C++17 + DR P0593) while preserving exact element bit patterns.
template <class T>
inline T* start_typed_array(unsigned char* arena, std::size_t offset, std::size_t count) noexcept {
  void* dst = static_cast<void*>(arena + offset);
  if (count > 0) {
    std::memmove(dst, dst, count * sizeof(T));
  }
  return std::launder(static_cast<T*>(dst));
}
#endif

#if defined(__AVX2__)
// Strict-aliasing-safe unaligned vector loads from raw arena byte storage.
// Copying directly into the vector value lets GCC/Clang emit a single vmovupd/vmovups.
inline __m256d load_u256d(const unsigned char* ptr) noexcept {
  __m256d v;
  std::memcpy(&v, ptr, sizeof(v));
  return v;
}

inline __m256 load_u256f(const unsigned char* ptr) noexcept {
  __m256 v;
  std::memcpy(&v, ptr, sizeof(v));
  return v;
}

inline __m128 load_u128f(const unsigned char* ptr) noexcept {
  __m128 v;
  std::memcpy(&v, ptr, sizeof(v));
  return v;
}
#endif

#if defined(__AVX512F__)
inline __m512d load_u512d(const unsigned char* ptr) noexcept {
  __m512d v;
  std::memcpy(&v, ptr, sizeof(v));
  return v;
}

inline __m512 load_u512f(const unsigned char* ptr) noexcept {
  __m512 v;
  std::memcpy(&v, ptr, sizeof(v));
  return v;
}
#endif

#if defined(__wasm_simd128__)
// Separate multiply-then-add by default for -ffp-contract=off bit-exactness;
// opt-in Relaxed SIMD hardware FMA when GENERATIVEQC_WASM_RELAXED_FMA is set.
inline v128_t wasm_madd_f32x4(v128_t a, v128_t b, v128_t c) noexcept {
#if defined(__wasm_relaxed_simd__) && defined(GENERATIVEQC_WASM_RELAXED_FMA)
  return wasm_f32x4_relaxed_madd(a, b, c);
#else
  return wasm_f32x4_add(c, wasm_f32x4_mul(a, b));
#endif
}

inline v128_t wasm_madd_f64x2(v128_t a, v128_t b, v128_t c) noexcept {
#if defined(__wasm_relaxed_simd__) && defined(GENERATIVEQC_WASM_RELAXED_FMA)
  return wasm_f64x2_relaxed_madd(a, b, c);
#else
  return wasm_f64x2_add(c, wasm_f64x2_mul(a, b));
#endif
}
#endif

// A single output column or row needs no panel packing. Compute independent
// outputs together so each dot product still visits k in exact ascending order
// with separate multiply-then-add semantics matching -ffp-contract=off.
template <class T, bool Transposed>
inline void gemv_rows(const unsigned char* matrix, const unsigned char* vector,
                      unsigned char* output, std::int64_t rows, std::int64_t k, std::int64_t begin,
                      std::int64_t end, T alpha, int* error, int step) noexcept {
  if (begin >= end) return;
  const auto store = [&](std::int64_t row, T sum) {
    store_elem<T>(output, 0, static_cast<std::size_t>(row), check_finite(alpha * sum, error, step));
  };
  if constexpr (Transposed) {
    // Stored matrix is K x rows (unit stride along output columns). Stream
    // contiguous L1-resident strips with 4-way p unrolling so the hardware
    // prefetcher runs at peak bandwidth with zero cache-set thrashing.
    constexpr std::int64_t JB = sizeof(T) == 8 ? 512 : 1024;
    alignas(64) T sums[JB];
    const std::int64_t k4 = k & ~std::int64_t{3};
    for (std::int64_t i0 = begin; i0 < end; i0 += JB) {
      const std::int64_t jb = std::min<std::int64_t>(JB, end - i0);
      std::fill_n(sums, static_cast<std::size_t>(jb), T{});
      for (std::int64_t p = 0; p < k4; p += 4) {
        const T x0 = load_elem<T>(vector, 0, static_cast<std::size_t>(p + 0));
        const T x1 = load_elem<T>(vector, 0, static_cast<std::size_t>(p + 1));
        const T x2 = load_elem<T>(vector, 0, static_cast<std::size_t>(p + 2));
        const T x3 = load_elem<T>(vector, 0, static_cast<std::size_t>(p + 3));
        const unsigned char* m0 =
            matrix + static_cast<std::size_t>((p + 0) * rows + i0) * sizeof(T);
        const unsigned char* m1 =
            matrix + static_cast<std::size_t>((p + 1) * rows + i0) * sizeof(T);
        const unsigned char* m2 =
            matrix + static_cast<std::size_t>((p + 2) * rows + i0) * sizeof(T);
        const unsigned char* m3 =
            matrix + static_cast<std::size_t>((p + 3) * rows + i0) * sizeof(T);
        std::int64_t j = 0;
#if defined(__AVX512F__)
        if constexpr (std::is_same_v<T, double>) {
          const __m512d vx0 = _mm512_set1_pd(x0);
          const __m512d vx1 = _mm512_set1_pd(x1);
          const __m512d vx2 = _mm512_set1_pd(x2);
          const __m512d vx3 = _mm512_set1_pd(x3);
          const std::int64_t j_bulk = jb & ~std::int64_t{31};
          for (; j < j_bulk; j += 32) {
            const std::size_t boff = static_cast<std::size_t>(j) * sizeof(double);
            __m512d y0 = _mm512_load_pd(sums + j + 0);
            __m512d y1 = _mm512_load_pd(sums + j + 8);
            __m512d y2 = _mm512_load_pd(sums + j + 16);
            __m512d y3 = _mm512_load_pd(sums + j + 24);
            y0 = _mm512_add_pd(y0, _mm512_mul_pd(load_u512d(m0 + boff + 0), vx0));
            y1 = _mm512_add_pd(y1, _mm512_mul_pd(load_u512d(m0 + boff + 64), vx0));
            y2 = _mm512_add_pd(y2, _mm512_mul_pd(load_u512d(m0 + boff + 128), vx0));
            y3 = _mm512_add_pd(y3, _mm512_mul_pd(load_u512d(m0 + boff + 192), vx0));
            y0 = _mm512_add_pd(y0, _mm512_mul_pd(load_u512d(m1 + boff + 0), vx1));
            y1 = _mm512_add_pd(y1, _mm512_mul_pd(load_u512d(m1 + boff + 64), vx1));
            y2 = _mm512_add_pd(y2, _mm512_mul_pd(load_u512d(m1 + boff + 128), vx1));
            y3 = _mm512_add_pd(y3, _mm512_mul_pd(load_u512d(m1 + boff + 192), vx1));
            y0 = _mm512_add_pd(y0, _mm512_mul_pd(load_u512d(m2 + boff + 0), vx2));
            y1 = _mm512_add_pd(y1, _mm512_mul_pd(load_u512d(m2 + boff + 64), vx2));
            y2 = _mm512_add_pd(y2, _mm512_mul_pd(load_u512d(m2 + boff + 128), vx2));
            y3 = _mm512_add_pd(y3, _mm512_mul_pd(load_u512d(m2 + boff + 192), vx2));
            y0 = _mm512_add_pd(y0, _mm512_mul_pd(load_u512d(m3 + boff + 0), vx3));
            y1 = _mm512_add_pd(y1, _mm512_mul_pd(load_u512d(m3 + boff + 64), vx3));
            y2 = _mm512_add_pd(y2, _mm512_mul_pd(load_u512d(m3 + boff + 128), vx3));
            y3 = _mm512_add_pd(y3, _mm512_mul_pd(load_u512d(m3 + boff + 192), vx3));
            _mm512_store_pd(sums + j + 0, y0);
            _mm512_store_pd(sums + j + 8, y1);
            _mm512_store_pd(sums + j + 16, y2);
            _mm512_store_pd(sums + j + 24, y3);
          }
        } else if constexpr (std::is_same_v<T, float>) {
          const __m512 vx0 = _mm512_set1_ps(x0);
          const __m512 vx1 = _mm512_set1_ps(x1);
          const __m512 vx2 = _mm512_set1_ps(x2);
          const __m512 vx3 = _mm512_set1_ps(x3);
          const std::int64_t j_bulk = jb & ~std::int64_t{63};
          for (; j < j_bulk; j += 64) {
            const std::size_t boff = static_cast<std::size_t>(j) * sizeof(float);
            __m512 y0 = _mm512_load_ps(sums + j + 0);
            __m512 y1 = _mm512_load_ps(sums + j + 16);
            __m512 y2 = _mm512_load_ps(sums + j + 32);
            __m512 y3 = _mm512_load_ps(sums + j + 48);
            y0 = _mm512_add_ps(y0, _mm512_mul_ps(load_u512f(m0 + boff + 0), vx0));
            y1 = _mm512_add_ps(y1, _mm512_mul_ps(load_u512f(m0 + boff + 64), vx0));
            y2 = _mm512_add_ps(y2, _mm512_mul_ps(load_u512f(m0 + boff + 128), vx0));
            y3 = _mm512_add_ps(y3, _mm512_mul_ps(load_u512f(m0 + boff + 192), vx0));
            y0 = _mm512_add_ps(y0, _mm512_mul_ps(load_u512f(m1 + boff + 0), vx1));
            y1 = _mm512_add_ps(y1, _mm512_mul_ps(load_u512f(m1 + boff + 64), vx1));
            y2 = _mm512_add_ps(y2, _mm512_mul_ps(load_u512f(m1 + boff + 128), vx1));
            y3 = _mm512_add_ps(y3, _mm512_mul_ps(load_u512f(m1 + boff + 192), vx1));
            y0 = _mm512_add_ps(y0, _mm512_mul_ps(load_u512f(m2 + boff + 0), vx2));
            y1 = _mm512_add_ps(y1, _mm512_mul_ps(load_u512f(m2 + boff + 64), vx2));
            y2 = _mm512_add_ps(y2, _mm512_mul_ps(load_u512f(m2 + boff + 128), vx2));
            y3 = _mm512_add_ps(y3, _mm512_mul_ps(load_u512f(m2 + boff + 192), vx2));
            y0 = _mm512_add_ps(y0, _mm512_mul_ps(load_u512f(m3 + boff + 0), vx3));
            y1 = _mm512_add_ps(y1, _mm512_mul_ps(load_u512f(m3 + boff + 64), vx3));
            y2 = _mm512_add_ps(y2, _mm512_mul_ps(load_u512f(m3 + boff + 128), vx3));
            y3 = _mm512_add_ps(y3, _mm512_mul_ps(load_u512f(m3 + boff + 192), vx3));
            _mm512_store_ps(sums + j + 0, y0);
            _mm512_store_ps(sums + j + 16, y1);
            _mm512_store_ps(sums + j + 32, y2);
            _mm512_store_ps(sums + j + 48, y3);
          }
        }
#elif defined(__AVX2__)
        if constexpr (std::is_same_v<T, double>) {
          const __m256d vx0 = _mm256_set1_pd(x0);
          const __m256d vx1 = _mm256_set1_pd(x1);
          const __m256d vx2 = _mm256_set1_pd(x2);
          const __m256d vx3 = _mm256_set1_pd(x3);
          const std::int64_t j_bulk = jb & ~std::int64_t{15};
          for (; j < j_bulk; j += 16) {
            const std::size_t boff = static_cast<std::size_t>(j) * sizeof(double);
            __m256d y0 = _mm256_load_pd(sums + j + 0);
            __m256d y1 = _mm256_load_pd(sums + j + 4);
            __m256d y2 = _mm256_load_pd(sums + j + 8);
            __m256d y3 = _mm256_load_pd(sums + j + 12);
            y0 = _mm256_add_pd(y0, _mm256_mul_pd(load_u256d(m0 + boff + 0), vx0));
            y1 = _mm256_add_pd(y1, _mm256_mul_pd(load_u256d(m0 + boff + 32), vx0));
            y2 = _mm256_add_pd(y2, _mm256_mul_pd(load_u256d(m0 + boff + 64), vx0));
            y3 = _mm256_add_pd(y3, _mm256_mul_pd(load_u256d(m0 + boff + 96), vx0));
            y0 = _mm256_add_pd(y0, _mm256_mul_pd(load_u256d(m1 + boff + 0), vx1));
            y1 = _mm256_add_pd(y1, _mm256_mul_pd(load_u256d(m1 + boff + 32), vx1));
            y2 = _mm256_add_pd(y2, _mm256_mul_pd(load_u256d(m1 + boff + 64), vx1));
            y3 = _mm256_add_pd(y3, _mm256_mul_pd(load_u256d(m1 + boff + 96), vx1));
            y0 = _mm256_add_pd(y0, _mm256_mul_pd(load_u256d(m2 + boff + 0), vx2));
            y1 = _mm256_add_pd(y1, _mm256_mul_pd(load_u256d(m2 + boff + 32), vx2));
            y2 = _mm256_add_pd(y2, _mm256_mul_pd(load_u256d(m2 + boff + 64), vx2));
            y3 = _mm256_add_pd(y3, _mm256_mul_pd(load_u256d(m2 + boff + 96), vx2));
            y0 = _mm256_add_pd(y0, _mm256_mul_pd(load_u256d(m3 + boff + 0), vx3));
            y1 = _mm256_add_pd(y1, _mm256_mul_pd(load_u256d(m3 + boff + 32), vx3));
            y2 = _mm256_add_pd(y2, _mm256_mul_pd(load_u256d(m3 + boff + 64), vx3));
            y3 = _mm256_add_pd(y3, _mm256_mul_pd(load_u256d(m3 + boff + 96), vx3));
            _mm256_store_pd(sums + j + 0, y0);
            _mm256_store_pd(sums + j + 4, y1);
            _mm256_store_pd(sums + j + 8, y2);
            _mm256_store_pd(sums + j + 12, y3);
          }
        } else if constexpr (std::is_same_v<T, float>) {
          const __m256 vx0 = _mm256_set1_ps(x0);
          const __m256 vx1 = _mm256_set1_ps(x1);
          const __m256 vx2 = _mm256_set1_ps(x2);
          const __m256 vx3 = _mm256_set1_ps(x3);
          const std::int64_t j_bulk = jb & ~std::int64_t{31};
          for (; j < j_bulk; j += 32) {
            const std::size_t boff = static_cast<std::size_t>(j) * sizeof(float);
            __m256 y0 = _mm256_load_ps(sums + j + 0);
            __m256 y1 = _mm256_load_ps(sums + j + 8);
            __m256 y2 = _mm256_load_ps(sums + j + 16);
            __m256 y3 = _mm256_load_ps(sums + j + 24);
            y0 = _mm256_add_ps(y0, _mm256_mul_ps(load_u256f(m0 + boff + 0), vx0));
            y1 = _mm256_add_ps(y1, _mm256_mul_ps(load_u256f(m0 + boff + 32), vx0));
            y2 = _mm256_add_ps(y2, _mm256_mul_ps(load_u256f(m0 + boff + 64), vx0));
            y3 = _mm256_add_ps(y3, _mm256_mul_ps(load_u256f(m0 + boff + 96), vx0));
            y0 = _mm256_add_ps(y0, _mm256_mul_ps(load_u256f(m1 + boff + 0), vx1));
            y1 = _mm256_add_ps(y1, _mm256_mul_ps(load_u256f(m1 + boff + 32), vx1));
            y2 = _mm256_add_ps(y2, _mm256_mul_ps(load_u256f(m1 + boff + 64), vx1));
            y3 = _mm256_add_ps(y3, _mm256_mul_ps(load_u256f(m1 + boff + 96), vx1));
            y0 = _mm256_add_ps(y0, _mm256_mul_ps(load_u256f(m2 + boff + 0), vx2));
            y1 = _mm256_add_ps(y1, _mm256_mul_ps(load_u256f(m2 + boff + 32), vx2));
            y2 = _mm256_add_ps(y2, _mm256_mul_ps(load_u256f(m2 + boff + 64), vx2));
            y3 = _mm256_add_ps(y3, _mm256_mul_ps(load_u256f(m2 + boff + 96), vx2));
            y0 = _mm256_add_ps(y0, _mm256_mul_ps(load_u256f(m3 + boff + 0), vx3));
            y1 = _mm256_add_ps(y1, _mm256_mul_ps(load_u256f(m3 + boff + 32), vx3));
            y2 = _mm256_add_ps(y2, _mm256_mul_ps(load_u256f(m3 + boff + 64), vx3));
            y3 = _mm256_add_ps(y3, _mm256_mul_ps(load_u256f(m3 + boff + 96), vx3));
            _mm256_store_ps(sums + j + 0, y0);
            _mm256_store_ps(sums + j + 8, y1);
            _mm256_store_ps(sums + j + 16, y2);
            _mm256_store_ps(sums + j + 24, y3);
          }
        }
#elif defined(__wasm_simd128__)
        if constexpr (std::is_same_v<T, double>) {
          const v128_t vx0 = wasm_f64x2_splat(x0);
          const v128_t vx1 = wasm_f64x2_splat(x1);
          const v128_t vx2 = wasm_f64x2_splat(x2);
          const v128_t vx3 = wasm_f64x2_splat(x3);
          const std::int64_t j_bulk = jb & ~std::int64_t{7};
          for (; j < j_bulk; j += 8) {
            const std::size_t boff = static_cast<std::size_t>(j) * sizeof(double);
            v128_t y0 = wasm_v128_load(sums + j + 0);
            v128_t y1 = wasm_v128_load(sums + j + 2);
            v128_t y2 = wasm_v128_load(sums + j + 4);
            v128_t y3 = wasm_v128_load(sums + j + 6);
            y0 = wasm_madd_f64x2(wasm_v128_load(m0 + boff + 0), vx0, y0);
            y1 = wasm_madd_f64x2(wasm_v128_load(m0 + boff + 16), vx0, y1);
            y2 = wasm_madd_f64x2(wasm_v128_load(m0 + boff + 32), vx0, y2);
            y3 = wasm_madd_f64x2(wasm_v128_load(m0 + boff + 48), vx0, y3);
            y0 = wasm_madd_f64x2(wasm_v128_load(m1 + boff + 0), vx1, y0);
            y1 = wasm_madd_f64x2(wasm_v128_load(m1 + boff + 16), vx1, y1);
            y2 = wasm_madd_f64x2(wasm_v128_load(m1 + boff + 32), vx1, y2);
            y3 = wasm_madd_f64x2(wasm_v128_load(m1 + boff + 48), vx1, y3);
            y0 = wasm_madd_f64x2(wasm_v128_load(m2 + boff + 0), vx2, y0);
            y1 = wasm_madd_f64x2(wasm_v128_load(m2 + boff + 16), vx2, y1);
            y2 = wasm_madd_f64x2(wasm_v128_load(m2 + boff + 32), vx2, y2);
            y3 = wasm_madd_f64x2(wasm_v128_load(m2 + boff + 48), vx2, y3);
            y0 = wasm_madd_f64x2(wasm_v128_load(m3 + boff + 0), vx3, y0);
            y1 = wasm_madd_f64x2(wasm_v128_load(m3 + boff + 16), vx3, y1);
            y2 = wasm_madd_f64x2(wasm_v128_load(m3 + boff + 32), vx3, y2);
            y3 = wasm_madd_f64x2(wasm_v128_load(m3 + boff + 48), vx3, y3);
            wasm_v128_store(sums + j + 0, y0);
            wasm_v128_store(sums + j + 2, y1);
            wasm_v128_store(sums + j + 4, y2);
            wasm_v128_store(sums + j + 6, y3);
          }
        } else if constexpr (std::is_same_v<T, float>) {
          const v128_t vx0 = wasm_f32x4_splat(x0);
          const v128_t vx1 = wasm_f32x4_splat(x1);
          const v128_t vx2 = wasm_f32x4_splat(x2);
          const v128_t vx3 = wasm_f32x4_splat(x3);
          const std::int64_t j_bulk = jb & ~std::int64_t{15};
          for (; j < j_bulk; j += 16) {
            const std::size_t boff = static_cast<std::size_t>(j) * sizeof(float);
            v128_t y0 = wasm_v128_load(sums + j + 0);
            v128_t y1 = wasm_v128_load(sums + j + 4);
            v128_t y2 = wasm_v128_load(sums + j + 8);
            v128_t y3 = wasm_v128_load(sums + j + 12);
            y0 = wasm_madd_f32x4(wasm_v128_load(m0 + boff + 0), vx0, y0);
            y1 = wasm_madd_f32x4(wasm_v128_load(m0 + boff + 16), vx0, y1);
            y2 = wasm_madd_f32x4(wasm_v128_load(m0 + boff + 32), vx0, y2);
            y3 = wasm_madd_f32x4(wasm_v128_load(m0 + boff + 48), vx0, y3);
            y0 = wasm_madd_f32x4(wasm_v128_load(m1 + boff + 0), vx1, y0);
            y1 = wasm_madd_f32x4(wasm_v128_load(m1 + boff + 16), vx1, y1);
            y2 = wasm_madd_f32x4(wasm_v128_load(m1 + boff + 32), vx1, y2);
            y3 = wasm_madd_f32x4(wasm_v128_load(m1 + boff + 48), vx1, y3);
            y0 = wasm_madd_f32x4(wasm_v128_load(m2 + boff + 0), vx2, y0);
            y1 = wasm_madd_f32x4(wasm_v128_load(m2 + boff + 16), vx2, y1);
            y2 = wasm_madd_f32x4(wasm_v128_load(m2 + boff + 32), vx2, y2);
            y3 = wasm_madd_f32x4(wasm_v128_load(m2 + boff + 48), vx2, y3);
            y0 = wasm_madd_f32x4(wasm_v128_load(m3 + boff + 0), vx3, y0);
            y1 = wasm_madd_f32x4(wasm_v128_load(m3 + boff + 16), vx3, y1);
            y2 = wasm_madd_f32x4(wasm_v128_load(m3 + boff + 32), vx3, y2);
            y3 = wasm_madd_f32x4(wasm_v128_load(m3 + boff + 48), vx3, y3);
            wasm_v128_store(sums + j + 0, y0);
            wasm_v128_store(sums + j + 4, y1);
            wasm_v128_store(sums + j + 8, y2);
            wasm_v128_store(sums + j + 12, y3);
          }
        }
#endif
        for (; j < jb; ++j) {
          const std::size_t uj = static_cast<std::size_t>(j);
          T acc = sums[uj];
          acc += load_elem<T>(m0, 0, uj) * x0;
          acc += load_elem<T>(m1, 0, uj) * x1;
          acc += load_elem<T>(m2, 0, uj) * x2;
          acc += load_elem<T>(m3, 0, uj) * x3;
          sums[uj] = acc;
        }
      }
      for (std::int64_t p = k4; p < k; ++p) {
        const T xp = load_elem<T>(vector, 0, static_cast<std::size_t>(p));
        const unsigned char* mp = matrix + static_cast<std::size_t>(p * rows + i0) * sizeof(T);
        for (std::int64_t j = 0; j < jb; ++j) {
          sums[j] += load_elem<T>(mp, 0, static_cast<std::size_t>(j)) * xp;
        }
      }
      for (std::int64_t j = 0; j < jb; ++j) store(i0 + j, sums[j]);
    }
    return;
  }

  // Non-transposed GEMV (rows x K). On AVX2+, process 8 rows at a time (two
  // independent 4-wide vector accumulators) to hide FP add latency while
  // preserving exact ascending k summation order bit-for-bit.
  std::int64_t i = begin;
#if defined(__AVX2__)
  const std::int64_t k4 = k & ~std::int64_t{3};
  if constexpr (std::is_same_v<T, double>) {
    const std::int64_t rows8 = begin + ((end - begin) & ~std::int64_t{7});
    for (; i < rows8; i += 8) {
      __m256d s0 = _mm256_setzero_pd();
      __m256d s1 = _mm256_setzero_pd();
      const unsigned char* r0 = matrix + static_cast<std::size_t>((i + 0) * k) * sizeof(double);
      const unsigned char* r1 = matrix + static_cast<std::size_t>((i + 1) * k) * sizeof(double);
      const unsigned char* r2 = matrix + static_cast<std::size_t>((i + 2) * k) * sizeof(double);
      const unsigned char* r3 = matrix + static_cast<std::size_t>((i + 3) * k) * sizeof(double);
      const unsigned char* r4 = matrix + static_cast<std::size_t>((i + 4) * k) * sizeof(double);
      const unsigned char* r5 = matrix + static_cast<std::size_t>((i + 5) * k) * sizeof(double);
      const unsigned char* r6 = matrix + static_cast<std::size_t>((i + 6) * k) * sizeof(double);
      const unsigned char* r7 = matrix + static_cast<std::size_t>((i + 7) * k) * sizeof(double);
      for (std::int64_t p = 0; p < k4; p += 4) {
        const std::size_t boff = static_cast<std::size_t>(p) * sizeof(double);
        const __m256d x0 =
            _mm256_set1_pd(load_elem<double>(vector, 0, static_cast<std::size_t>(p + 0)));
        const __m256d x1 =
            _mm256_set1_pd(load_elem<double>(vector, 0, static_cast<std::size_t>(p + 1)));
        const __m256d x2 =
            _mm256_set1_pd(load_elem<double>(vector, 0, static_cast<std::size_t>(p + 2)));
        const __m256d x3 =
            _mm256_set1_pd(load_elem<double>(vector, 0, static_cast<std::size_t>(p + 3)));
        {
          const __m256d a0 = load_u256d(r0 + boff);
          const __m256d a1 = load_u256d(r1 + boff);
          const __m256d a2 = load_u256d(r2 + boff);
          const __m256d a3 = load_u256d(r3 + boff);
          const __m256d t0 = _mm256_unpacklo_pd(a0, a1);
          const __m256d t1 = _mm256_unpackhi_pd(a0, a1);
          const __m256d t2 = _mm256_unpacklo_pd(a2, a3);
          const __m256d t3 = _mm256_unpackhi_pd(a2, a3);
          const __m256d c0 = _mm256_permute2f128_pd(t0, t2, 0x20);
          const __m256d c1 = _mm256_permute2f128_pd(t1, t3, 0x20);
          const __m256d c2 = _mm256_permute2f128_pd(t0, t2, 0x31);
          const __m256d c3 = _mm256_permute2f128_pd(t1, t3, 0x31);
          s0 = _mm256_add_pd(s0, _mm256_mul_pd(c0, x0));
          s0 = _mm256_add_pd(s0, _mm256_mul_pd(c1, x1));
          s0 = _mm256_add_pd(s0, _mm256_mul_pd(c2, x2));
          s0 = _mm256_add_pd(s0, _mm256_mul_pd(c3, x3));
        }
        {
          const __m256d b0 = load_u256d(r4 + boff);
          const __m256d b1 = load_u256d(r5 + boff);
          const __m256d b2 = load_u256d(r6 + boff);
          const __m256d b3 = load_u256d(r7 + boff);
          const __m256d u0 = _mm256_unpacklo_pd(b0, b1);
          const __m256d u1 = _mm256_unpackhi_pd(b0, b1);
          const __m256d u2 = _mm256_unpacklo_pd(b2, b3);
          const __m256d u3 = _mm256_unpackhi_pd(b2, b3);
          const __m256d d0 = _mm256_permute2f128_pd(u0, u2, 0x20);
          const __m256d d1 = _mm256_permute2f128_pd(u1, u3, 0x20);
          const __m256d d2 = _mm256_permute2f128_pd(u0, u2, 0x31);
          const __m256d d3 = _mm256_permute2f128_pd(u1, u3, 0x31);
          s1 = _mm256_add_pd(s1, _mm256_mul_pd(d0, x0));
          s1 = _mm256_add_pd(s1, _mm256_mul_pd(d1, x1));
          s1 = _mm256_add_pd(s1, _mm256_mul_pd(d2, x2));
          s1 = _mm256_add_pd(s1, _mm256_mul_pd(d3, x3));
        }
      }
      alignas(32) double acc[8];
      _mm256_store_pd(acc + 0, s0);
      _mm256_store_pd(acc + 4, s1);
      for (std::int64_t p = k4; p < k; ++p) {
        const std::size_t up = static_cast<std::size_t>(p);
        const double xp = load_elem<double>(vector, 0, up);
        acc[0] += load_elem<double>(r0, 0, up) * xp;
        acc[1] += load_elem<double>(r1, 0, up) * xp;
        acc[2] += load_elem<double>(r2, 0, up) * xp;
        acc[3] += load_elem<double>(r3, 0, up) * xp;
        acc[4] += load_elem<double>(r4, 0, up) * xp;
        acc[5] += load_elem<double>(r5, 0, up) * xp;
        acc[6] += load_elem<double>(r6, 0, up) * xp;
        acc[7] += load_elem<double>(r7, 0, up) * xp;
      }
      for (std::int64_t r = 0; r < 8; ++r) store(i + r, acc[r]);
    }
  } else if constexpr (std::is_same_v<T, float>) {
    const std::int64_t rows8 = begin + ((end - begin) & ~std::int64_t{7});
    for (; i < rows8; i += 8) {
      __m128 s0 = _mm_setzero_ps();
      __m128 s1 = _mm_setzero_ps();
      const unsigned char* r0 = matrix + static_cast<std::size_t>((i + 0) * k) * sizeof(float);
      const unsigned char* r1 = matrix + static_cast<std::size_t>((i + 1) * k) * sizeof(float);
      const unsigned char* r2 = matrix + static_cast<std::size_t>((i + 2) * k) * sizeof(float);
      const unsigned char* r3 = matrix + static_cast<std::size_t>((i + 3) * k) * sizeof(float);
      const unsigned char* r4 = matrix + static_cast<std::size_t>((i + 4) * k) * sizeof(float);
      const unsigned char* r5 = matrix + static_cast<std::size_t>((i + 5) * k) * sizeof(float);
      const unsigned char* r6 = matrix + static_cast<std::size_t>((i + 6) * k) * sizeof(float);
      const unsigned char* r7 = matrix + static_cast<std::size_t>((i + 7) * k) * sizeof(float);
      for (std::int64_t p = 0; p < k4; p += 4) {
        const std::size_t boff = static_cast<std::size_t>(p) * sizeof(float);
        const __m128 x0 = _mm_set1_ps(load_elem<float>(vector, 0, static_cast<std::size_t>(p + 0)));
        const __m128 x1 = _mm_set1_ps(load_elem<float>(vector, 0, static_cast<std::size_t>(p + 1)));
        const __m128 x2 = _mm_set1_ps(load_elem<float>(vector, 0, static_cast<std::size_t>(p + 2)));
        const __m128 x3 = _mm_set1_ps(load_elem<float>(vector, 0, static_cast<std::size_t>(p + 3)));
        {
          __m128 c0 = load_u128f(r0 + boff);
          __m128 c1 = load_u128f(r1 + boff);
          __m128 c2 = load_u128f(r2 + boff);
          __m128 c3 = load_u128f(r3 + boff);
          _MM_TRANSPOSE4_PS(c0, c1, c2, c3);
          s0 = _mm_add_ps(s0, _mm_mul_ps(c0, x0));
          s0 = _mm_add_ps(s0, _mm_mul_ps(c1, x1));
          s0 = _mm_add_ps(s0, _mm_mul_ps(c2, x2));
          s0 = _mm_add_ps(s0, _mm_mul_ps(c3, x3));
        }
        {
          __m128 d0 = load_u128f(r4 + boff);
          __m128 d1 = load_u128f(r5 + boff);
          __m128 d2 = load_u128f(r6 + boff);
          __m128 d3 = load_u128f(r7 + boff);
          _MM_TRANSPOSE4_PS(d0, d1, d2, d3);
          s1 = _mm_add_ps(s1, _mm_mul_ps(d0, x0));
          s1 = _mm_add_ps(s1, _mm_mul_ps(d1, x1));
          s1 = _mm_add_ps(s1, _mm_mul_ps(d2, x2));
          s1 = _mm_add_ps(s1, _mm_mul_ps(d3, x3));
        }
      }
      alignas(16) float acc[8];
      _mm_store_ps(acc + 0, s0);
      _mm_store_ps(acc + 4, s1);
      for (std::int64_t p = k4; p < k; ++p) {
        const std::size_t up = static_cast<std::size_t>(p);
        const float xp = load_elem<float>(vector, 0, up);
        acc[0] += load_elem<float>(r0, 0, up) * xp;
        acc[1] += load_elem<float>(r1, 0, up) * xp;
        acc[2] += load_elem<float>(r2, 0, up) * xp;
        acc[3] += load_elem<float>(r3, 0, up) * xp;
        acc[4] += load_elem<float>(r4, 0, up) * xp;
        acc[5] += load_elem<float>(r5, 0, up) * xp;
        acc[6] += load_elem<float>(r6, 0, up) * xp;
        acc[7] += load_elem<float>(r7, 0, up) * xp;
      }
      for (std::int64_t r = 0; r < 8; ++r) store(i + r, acc[r]);
    }
  }
#endif
  const std::int64_t rows4 = begin + ((end - begin) & ~std::int64_t{3});
  for (; i < rows4; i += 4) {
#if defined(__AVX2__)
    if constexpr (std::is_same_v<T, double>) {
      __m256d s = _mm256_setzero_pd();
      const unsigned char* r0 = matrix + static_cast<std::size_t>((i + 0) * k) * sizeof(double);
      const unsigned char* r1 = matrix + static_cast<std::size_t>((i + 1) * k) * sizeof(double);
      const unsigned char* r2 = matrix + static_cast<std::size_t>((i + 2) * k) * sizeof(double);
      const unsigned char* r3 = matrix + static_cast<std::size_t>((i + 3) * k) * sizeof(double);
      for (std::int64_t p = 0; p < k4; p += 4) {
        const std::size_t boff = static_cast<std::size_t>(p) * sizeof(double);
        const __m256d x0 =
            _mm256_set1_pd(load_elem<double>(vector, 0, static_cast<std::size_t>(p + 0)));
        const __m256d x1 =
            _mm256_set1_pd(load_elem<double>(vector, 0, static_cast<std::size_t>(p + 1)));
        const __m256d x2 =
            _mm256_set1_pd(load_elem<double>(vector, 0, static_cast<std::size_t>(p + 2)));
        const __m256d x3 =
            _mm256_set1_pd(load_elem<double>(vector, 0, static_cast<std::size_t>(p + 3)));
        const __m256d a0 = load_u256d(r0 + boff);
        const __m256d a1 = load_u256d(r1 + boff);
        const __m256d a2 = load_u256d(r2 + boff);
        const __m256d a3 = load_u256d(r3 + boff);
        const __m256d t0 = _mm256_unpacklo_pd(a0, a1);
        const __m256d t1 = _mm256_unpackhi_pd(a0, a1);
        const __m256d t2 = _mm256_unpacklo_pd(a2, a3);
        const __m256d t3 = _mm256_unpackhi_pd(a2, a3);
        const __m256d c0 = _mm256_permute2f128_pd(t0, t2, 0x20);
        const __m256d c1 = _mm256_permute2f128_pd(t1, t3, 0x20);
        const __m256d c2 = _mm256_permute2f128_pd(t0, t2, 0x31);
        const __m256d c3 = _mm256_permute2f128_pd(t1, t3, 0x31);
        s = _mm256_add_pd(s, _mm256_mul_pd(c0, x0));
        s = _mm256_add_pd(s, _mm256_mul_pd(c1, x1));
        s = _mm256_add_pd(s, _mm256_mul_pd(c2, x2));
        s = _mm256_add_pd(s, _mm256_mul_pd(c3, x3));
      }
      alignas(32) double acc[4];
      _mm256_store_pd(acc, s);
      for (std::int64_t p = k4; p < k; ++p) {
        const std::size_t up = static_cast<std::size_t>(p);
        const double xp = load_elem<double>(vector, 0, up);
        acc[0] += load_elem<double>(r0, 0, up) * xp;
        acc[1] += load_elem<double>(r1, 0, up) * xp;
        acc[2] += load_elem<double>(r2, 0, up) * xp;
        acc[3] += load_elem<double>(r3, 0, up) * xp;
      }
      store(i + 0, acc[0]);
      store(i + 1, acc[1]);
      store(i + 2, acc[2]);
      store(i + 3, acc[3]);
      continue;
    } else if constexpr (std::is_same_v<T, float>) {
      __m128 s = _mm_setzero_ps();
      const unsigned char* r0 = matrix + static_cast<std::size_t>((i + 0) * k) * sizeof(float);
      const unsigned char* r1 = matrix + static_cast<std::size_t>((i + 1) * k) * sizeof(float);
      const unsigned char* r2 = matrix + static_cast<std::size_t>((i + 2) * k) * sizeof(float);
      const unsigned char* r3 = matrix + static_cast<std::size_t>((i + 3) * k) * sizeof(float);
      for (std::int64_t p = 0; p < k4; p += 4) {
        const std::size_t boff = static_cast<std::size_t>(p) * sizeof(float);
        const __m128 x0 = _mm_set1_ps(load_elem<float>(vector, 0, static_cast<std::size_t>(p + 0)));
        const __m128 x1 = _mm_set1_ps(load_elem<float>(vector, 0, static_cast<std::size_t>(p + 1)));
        const __m128 x2 = _mm_set1_ps(load_elem<float>(vector, 0, static_cast<std::size_t>(p + 2)));
        const __m128 x3 = _mm_set1_ps(load_elem<float>(vector, 0, static_cast<std::size_t>(p + 3)));
        __m128 c0 = load_u128f(r0 + boff);
        __m128 c1 = load_u128f(r1 + boff);
        __m128 c2 = load_u128f(r2 + boff);
        __m128 c3 = load_u128f(r3 + boff);
        _MM_TRANSPOSE4_PS(c0, c1, c2, c3);
        s = _mm_add_ps(s, _mm_mul_ps(c0, x0));
        s = _mm_add_ps(s, _mm_mul_ps(c1, x1));
        s = _mm_add_ps(s, _mm_mul_ps(c2, x2));
        s = _mm_add_ps(s, _mm_mul_ps(c3, x3));
      }
      alignas(16) float acc[4];
      _mm_store_ps(acc, s);
      for (std::int64_t p = k4; p < k; ++p) {
        const std::size_t up = static_cast<std::size_t>(p);
        const float xp = load_elem<float>(vector, 0, up);
        acc[0] += load_elem<float>(r0, 0, up) * xp;
        acc[1] += load_elem<float>(r1, 0, up) * xp;
        acc[2] += load_elem<float>(r2, 0, up) * xp;
        acc[3] += load_elem<float>(r3, 0, up) * xp;
      }
      store(i + 0, acc[0]);
      store(i + 1, acc[1]);
      store(i + 2, acc[2]);
      store(i + 3, acc[3]);
      continue;
    }
#elif defined(__wasm_simd128__)
    if constexpr (std::is_same_v<T, double>) {
      v128_t s0 = wasm_f64x2_splat(0.0);
      v128_t s1 = wasm_f64x2_splat(0.0);
      const unsigned char* r0 = matrix + static_cast<std::size_t>((i + 0) * k) * sizeof(double);
      const unsigned char* r1 = matrix + static_cast<std::size_t>((i + 1) * k) * sizeof(double);
      const unsigned char* r2 = matrix + static_cast<std::size_t>((i + 2) * k) * sizeof(double);
      const unsigned char* r3 = matrix + static_cast<std::size_t>((i + 3) * k) * sizeof(double);
      const std::int64_t k2 = k & ~std::int64_t{1};
      for (std::int64_t p = 0; p < k2; p += 2) {
        const std::size_t boff = static_cast<std::size_t>(p) * sizeof(double);
        const v128_t x0 = wasm_v128_load64_splat(vector + boff);
        const v128_t x1 = wasm_v128_load64_splat(vector + boff + sizeof(double));
        const v128_t a0 = wasm_v128_load(r0 + boff);
        const v128_t a1 = wasm_v128_load(r1 + boff);
        const v128_t c0 = wasm_i64x2_shuffle(a0, a1, 0, 2);
        const v128_t c1 = wasm_i64x2_shuffle(a0, a1, 1, 3);
        s0 = wasm_madd_f64x2(c0, x0, s0);
        s0 = wasm_madd_f64x2(c1, x1, s0);
        const v128_t a2 = wasm_v128_load(r2 + boff);
        const v128_t a3 = wasm_v128_load(r3 + boff);
        const v128_t d0 = wasm_i64x2_shuffle(a2, a3, 0, 2);
        const v128_t d1 = wasm_i64x2_shuffle(a2, a3, 1, 3);
        s1 = wasm_madd_f64x2(d0, x0, s1);
        s1 = wasm_madd_f64x2(d1, x1, s1);
      }
      alignas(16) double acc[4];
      wasm_v128_store(acc + 0, s0);
      wasm_v128_store(acc + 2, s1);
      for (std::int64_t p = k2; p < k; ++p) {
        const std::size_t up = static_cast<std::size_t>(p);
        const double xp = load_elem<double>(vector, 0, up);
        acc[0] += load_elem<double>(r0, 0, up) * xp;
        acc[1] += load_elem<double>(r1, 0, up) * xp;
        acc[2] += load_elem<double>(r2, 0, up) * xp;
        acc[3] += load_elem<double>(r3, 0, up) * xp;
      }
      store(i + 0, acc[0]);
      store(i + 1, acc[1]);
      store(i + 2, acc[2]);
      store(i + 3, acc[3]);
      continue;
    } else if constexpr (std::is_same_v<T, float>) {
      v128_t s = wasm_f32x4_splat(0.0f);
      const unsigned char* r0 = matrix + static_cast<std::size_t>((i + 0) * k) * sizeof(float);
      const unsigned char* r1 = matrix + static_cast<std::size_t>((i + 1) * k) * sizeof(float);
      const unsigned char* r2 = matrix + static_cast<std::size_t>((i + 2) * k) * sizeof(float);
      const unsigned char* r3 = matrix + static_cast<std::size_t>((i + 3) * k) * sizeof(float);
      const std::int64_t kw4 = k & ~std::int64_t{3};
      for (std::int64_t p = 0; p < kw4; p += 4) {
        const std::size_t boff = static_cast<std::size_t>(p) * sizeof(float);
        const v128_t x0 = wasm_v128_load32_splat(vector + boff + 0);
        const v128_t x1 = wasm_v128_load32_splat(vector + boff + 4);
        const v128_t x2 = wasm_v128_load32_splat(vector + boff + 8);
        const v128_t x3 = wasm_v128_load32_splat(vector + boff + 12);
        const v128_t a0 = wasm_v128_load(r0 + boff);
        const v128_t a1 = wasm_v128_load(r1 + boff);
        const v128_t a2 = wasm_v128_load(r2 + boff);
        const v128_t a3 = wasm_v128_load(r3 + boff);
        const v128_t t0 = wasm_i32x4_shuffle(a0, a1, 0, 4, 1, 5);
        const v128_t t1 = wasm_i32x4_shuffle(a0, a1, 2, 6, 3, 7);
        const v128_t t2 = wasm_i32x4_shuffle(a2, a3, 0, 4, 1, 5);
        const v128_t t3 = wasm_i32x4_shuffle(a2, a3, 2, 6, 3, 7);
        const v128_t c0 = wasm_i32x4_shuffle(t0, t2, 0, 1, 4, 5);
        const v128_t c1 = wasm_i32x4_shuffle(t0, t2, 2, 3, 6, 7);
        const v128_t c2 = wasm_i32x4_shuffle(t1, t3, 0, 1, 4, 5);
        const v128_t c3 = wasm_i32x4_shuffle(t1, t3, 2, 3, 6, 7);
        s = wasm_madd_f32x4(c0, x0, s);
        s = wasm_madd_f32x4(c1, x1, s);
        s = wasm_madd_f32x4(c2, x2, s);
        s = wasm_madd_f32x4(c3, x3, s);
      }
      alignas(16) float acc[4];
      wasm_v128_store(acc, s);
      for (std::int64_t p = kw4; p < k; ++p) {
        const std::size_t up = static_cast<std::size_t>(p);
        const float xp = load_elem<float>(vector, 0, up);
        acc[0] += load_elem<float>(r0, 0, up) * xp;
        acc[1] += load_elem<float>(r1, 0, up) * xp;
        acc[2] += load_elem<float>(r2, 0, up) * xp;
        acc[3] += load_elem<float>(r3, 0, up) * xp;
      }
      store(i + 0, acc[0]);
      store(i + 1, acc[1]);
      store(i + 2, acc[2]);
      store(i + 3, acc[3]);
      continue;
    }
#endif
    T s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (std::int64_t p = 0; p < k; ++p) {
      const T x = load_elem<T>(vector, 0, static_cast<std::size_t>(p));
      s0 += load_elem<T>(matrix, 0, static_cast<std::size_t>((i + 0) * k + p)) * x;
      s1 += load_elem<T>(matrix, 0, static_cast<std::size_t>((i + 1) * k + p)) * x;
      s2 += load_elem<T>(matrix, 0, static_cast<std::size_t>((i + 2) * k + p)) * x;
      s3 += load_elem<T>(matrix, 0, static_cast<std::size_t>((i + 3) * k + p)) * x;
    }
    store(i + 0, s0);
    store(i + 1, s1);
    store(i + 2, s2);
    store(i + 3, s3);
  }
  for (; i < end; ++i) {
    T sum = 0;
    for (std::int64_t p = 0; p < k; ++p) {
      sum += load_elem<T>(matrix, 0, static_cast<std::size_t>(i * k + p)) *
             load_elem<T>(vector, 0, static_cast<std::size_t>(p));
    }
    store(i, sum);
  }
}

#ifndef GENERATIVEQC_CPU_RESIDENT_USE_EIGEN
// Register-blocked BLIS microkernels preserving exact ascending k order and
// separate multiply-then-add semantics (-ffp-contract=off).
template <class T>
struct GemmKernelTraits {
#if defined(__AVX512F__)
  static constexpr std::int64_t MR = 6;
  static constexpr std::int64_t NR = (sizeof(T) == 8) ? 16 : 32;
#elif defined(__AVX2__)
  static constexpr std::int64_t MR = 6;
  static constexpr std::int64_t NR = (sizeof(T) == 8) ? 8 : 16;
#elif defined(__wasm_simd128__)
  static constexpr std::int64_t MR = 4;
  static constexpr std::int64_t NR = (sizeof(T) == 8) ? 4 : 8;
#else
  static constexpr std::int64_t MR = 4;
  static constexpr std::int64_t NR = 8;
#endif
#if defined(__EMSCRIPTEN__)
  static constexpr std::int64_t MC = ((32 + MR - 1) / MR) * MR;
  static constexpr std::int64_t KC = 64;
  static constexpr std::int64_t NC = ((64 + NR - 1) / NR) * NR;
#else
  static constexpr std::int64_t MC = 48;
  static constexpr std::int64_t KC = 128;
  static constexpr std::int64_t NC = (sizeof(T) == 8) ? 96 : 128;
#endif
  static_assert(MC % MR == 0, "MC must be a multiple of MR to keep packed ap[] in bounds");
  static_assert(NC % NR == 0, "NC must be a multiple of NR to keep packed bp[] in bounds");
};

template <class T>
inline void gemm_microkernel(std::int64_t kb, const T* __restrict ap, const T* __restrict bp,
                             T* __restrict c_buf, bool init_zero) noexcept {
  constexpr std::int64_t MR = GemmKernelTraits<T>::MR;
  constexpr std::int64_t NR = GemmKernelTraits<T>::NR;
#if defined(__AVX512F__)
  if constexpr (std::is_same_v<T, double>) {
    __m512d c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
    if (init_zero) {
      c00 = c01 = c10 = c11 = c20 = c21 = _mm512_setzero_pd();
      c30 = c31 = c40 = c41 = c50 = c51 = _mm512_setzero_pd();
    } else {
      c00 = _mm512_load_pd(c_buf + 0 * 16 + 0);
      c01 = _mm512_load_pd(c_buf + 0 * 16 + 8);
      c10 = _mm512_load_pd(c_buf + 1 * 16 + 0);
      c11 = _mm512_load_pd(c_buf + 1 * 16 + 8);
      c20 = _mm512_load_pd(c_buf + 2 * 16 + 0);
      c21 = _mm512_load_pd(c_buf + 2 * 16 + 8);
      c30 = _mm512_load_pd(c_buf + 3 * 16 + 0);
      c31 = _mm512_load_pd(c_buf + 3 * 16 + 8);
      c40 = _mm512_load_pd(c_buf + 4 * 16 + 0);
      c41 = _mm512_load_pd(c_buf + 4 * 16 + 8);
      c50 = _mm512_load_pd(c_buf + 5 * 16 + 0);
      c51 = _mm512_load_pd(c_buf + 5 * 16 + 8);
    }
    for (std::int64_t p = 0; p < kb; ++p) {
      const __m512d b0 = _mm512_load_pd(bp + 0);
      const __m512d b1 = _mm512_load_pd(bp + 8);
      __m512d av = _mm512_set1_pd(ap[0]);
      c00 = _mm512_add_pd(c00, _mm512_mul_pd(av, b0));
      c01 = _mm512_add_pd(c01, _mm512_mul_pd(av, b1));
      av = _mm512_set1_pd(ap[1]);
      c10 = _mm512_add_pd(c10, _mm512_mul_pd(av, b0));
      c11 = _mm512_add_pd(c11, _mm512_mul_pd(av, b1));
      av = _mm512_set1_pd(ap[2]);
      c20 = _mm512_add_pd(c20, _mm512_mul_pd(av, b0));
      c21 = _mm512_add_pd(c21, _mm512_mul_pd(av, b1));
      av = _mm512_set1_pd(ap[3]);
      c30 = _mm512_add_pd(c30, _mm512_mul_pd(av, b0));
      c31 = _mm512_add_pd(c31, _mm512_mul_pd(av, b1));
      av = _mm512_set1_pd(ap[4]);
      c40 = _mm512_add_pd(c40, _mm512_mul_pd(av, b0));
      c41 = _mm512_add_pd(c41, _mm512_mul_pd(av, b1));
      av = _mm512_set1_pd(ap[5]);
      c50 = _mm512_add_pd(c50, _mm512_mul_pd(av, b0));
      c51 = _mm512_add_pd(c51, _mm512_mul_pd(av, b1));
      ap += 6;
      bp += 16;
    }
    _mm512_store_pd(c_buf + 0 * 16 + 0, c00);
    _mm512_store_pd(c_buf + 0 * 16 + 8, c01);
    _mm512_store_pd(c_buf + 1 * 16 + 0, c10);
    _mm512_store_pd(c_buf + 1 * 16 + 8, c11);
    _mm512_store_pd(c_buf + 2 * 16 + 0, c20);
    _mm512_store_pd(c_buf + 2 * 16 + 8, c21);
    _mm512_store_pd(c_buf + 3 * 16 + 0, c30);
    _mm512_store_pd(c_buf + 3 * 16 + 8, c31);
    _mm512_store_pd(c_buf + 4 * 16 + 0, c40);
    _mm512_store_pd(c_buf + 4 * 16 + 8, c41);
    _mm512_store_pd(c_buf + 5 * 16 + 0, c50);
    _mm512_store_pd(c_buf + 5 * 16 + 8, c51);
    return;
  } else if constexpr (std::is_same_v<T, float>) {
    __m512 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
    if (init_zero) {
      c00 = c01 = c10 = c11 = c20 = c21 = _mm512_setzero_ps();
      c30 = c31 = c40 = c41 = c50 = c51 = _mm512_setzero_ps();
    } else {
      c00 = _mm512_load_ps(c_buf + 0 * 32 + 0);
      c01 = _mm512_load_ps(c_buf + 0 * 32 + 16);
      c10 = _mm512_load_ps(c_buf + 1 * 32 + 0);
      c11 = _mm512_load_ps(c_buf + 1 * 32 + 16);
      c20 = _mm512_load_ps(c_buf + 2 * 32 + 0);
      c21 = _mm512_load_ps(c_buf + 2 * 32 + 16);
      c30 = _mm512_load_ps(c_buf + 3 * 32 + 0);
      c31 = _mm512_load_ps(c_buf + 3 * 32 + 16);
      c40 = _mm512_load_ps(c_buf + 4 * 32 + 0);
      c41 = _mm512_load_ps(c_buf + 4 * 32 + 16);
      c50 = _mm512_load_ps(c_buf + 5 * 32 + 0);
      c51 = _mm512_load_ps(c_buf + 5 * 32 + 16);
    }
    for (std::int64_t p = 0; p < kb; ++p) {
      const __m512 b0 = _mm512_load_ps(bp + 0);
      const __m512 b1 = _mm512_load_ps(bp + 16);
      __m512 av = _mm512_set1_ps(ap[0]);
      c00 = _mm512_add_ps(c00, _mm512_mul_ps(av, b0));
      c01 = _mm512_add_ps(c01, _mm512_mul_ps(av, b1));
      av = _mm512_set1_ps(ap[1]);
      c10 = _mm512_add_ps(c10, _mm512_mul_ps(av, b0));
      c11 = _mm512_add_ps(c11, _mm512_mul_ps(av, b1));
      av = _mm512_set1_ps(ap[2]);
      c20 = _mm512_add_ps(c20, _mm512_mul_ps(av, b0));
      c21 = _mm512_add_ps(c21, _mm512_mul_ps(av, b1));
      av = _mm512_set1_ps(ap[3]);
      c30 = _mm512_add_ps(c30, _mm512_mul_ps(av, b0));
      c31 = _mm512_add_ps(c31, _mm512_mul_ps(av, b1));
      av = _mm512_set1_ps(ap[4]);
      c40 = _mm512_add_ps(c40, _mm512_mul_ps(av, b0));
      c41 = _mm512_add_ps(c41, _mm512_mul_ps(av, b1));
      av = _mm512_set1_ps(ap[5]);
      c50 = _mm512_add_ps(c50, _mm512_mul_ps(av, b0));
      c51 = _mm512_add_ps(c51, _mm512_mul_ps(av, b1));
      ap += 6;
      bp += 32;
    }
    _mm512_store_ps(c_buf + 0 * 32 + 0, c00);
    _mm512_store_ps(c_buf + 0 * 32 + 16, c01);
    _mm512_store_ps(c_buf + 1 * 32 + 0, c10);
    _mm512_store_ps(c_buf + 1 * 32 + 16, c11);
    _mm512_store_ps(c_buf + 2 * 32 + 0, c20);
    _mm512_store_ps(c_buf + 2 * 32 + 16, c21);
    _mm512_store_ps(c_buf + 3 * 32 + 0, c30);
    _mm512_store_ps(c_buf + 3 * 32 + 16, c31);
    _mm512_store_ps(c_buf + 4 * 32 + 0, c40);
    _mm512_store_ps(c_buf + 4 * 32 + 16, c41);
    _mm512_store_ps(c_buf + 5 * 32 + 0, c50);
    _mm512_store_ps(c_buf + 5 * 32 + 16, c51);
    return;
  }
#elif defined(__AVX2__)
  if constexpr (std::is_same_v<T, double>) {
    __m256d c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
    if (init_zero) {
      c00 = c01 = c10 = c11 = c20 = c21 = _mm256_setzero_pd();
      c30 = c31 = c40 = c41 = c50 = c51 = _mm256_setzero_pd();
    } else {
      c00 = _mm256_load_pd(c_buf + 0 * 8 + 0);
      c01 = _mm256_load_pd(c_buf + 0 * 8 + 4);
      c10 = _mm256_load_pd(c_buf + 1 * 8 + 0);
      c11 = _mm256_load_pd(c_buf + 1 * 8 + 4);
      c20 = _mm256_load_pd(c_buf + 2 * 8 + 0);
      c21 = _mm256_load_pd(c_buf + 2 * 8 + 4);
      c30 = _mm256_load_pd(c_buf + 3 * 8 + 0);
      c31 = _mm256_load_pd(c_buf + 3 * 8 + 4);
      c40 = _mm256_load_pd(c_buf + 4 * 8 + 0);
      c41 = _mm256_load_pd(c_buf + 4 * 8 + 4);
      c50 = _mm256_load_pd(c_buf + 5 * 8 + 0);
      c51 = _mm256_load_pd(c_buf + 5 * 8 + 4);
    }
    for (std::int64_t p = 0; p < kb; ++p) {
      const __m256d b0 = _mm256_load_pd(bp + 0);
      const __m256d b1 = _mm256_load_pd(bp + 4);
      __m256d av0 = _mm256_broadcast_sd(ap + 0);
      c00 = _mm256_add_pd(c00, _mm256_mul_pd(av0, b0));
      c01 = _mm256_add_pd(c01, _mm256_mul_pd(av0, b1));
      __m256d av1 = _mm256_broadcast_sd(ap + 1);
      c10 = _mm256_add_pd(c10, _mm256_mul_pd(av1, b0));
      c11 = _mm256_add_pd(c11, _mm256_mul_pd(av1, b1));
      av0 = _mm256_broadcast_sd(ap + 2);
      c20 = _mm256_add_pd(c20, _mm256_mul_pd(av0, b0));
      c21 = _mm256_add_pd(c21, _mm256_mul_pd(av0, b1));
      av1 = _mm256_broadcast_sd(ap + 3);
      c30 = _mm256_add_pd(c30, _mm256_mul_pd(av1, b0));
      c31 = _mm256_add_pd(c31, _mm256_mul_pd(av1, b1));
      av0 = _mm256_broadcast_sd(ap + 4);
      c40 = _mm256_add_pd(c40, _mm256_mul_pd(av0, b0));
      c41 = _mm256_add_pd(c41, _mm256_mul_pd(av0, b1));
      av1 = _mm256_broadcast_sd(ap + 5);
      c50 = _mm256_add_pd(c50, _mm256_mul_pd(av1, b0));
      c51 = _mm256_add_pd(c51, _mm256_mul_pd(av1, b1));
      ap += 6;
      bp += 8;
    }
    _mm256_store_pd(c_buf + 0 * 8 + 0, c00);
    _mm256_store_pd(c_buf + 0 * 8 + 4, c01);
    _mm256_store_pd(c_buf + 1 * 8 + 0, c10);
    _mm256_store_pd(c_buf + 1 * 8 + 4, c11);
    _mm256_store_pd(c_buf + 2 * 8 + 0, c20);
    _mm256_store_pd(c_buf + 2 * 8 + 4, c21);
    _mm256_store_pd(c_buf + 3 * 8 + 0, c30);
    _mm256_store_pd(c_buf + 3 * 8 + 4, c31);
    _mm256_store_pd(c_buf + 4 * 8 + 0, c40);
    _mm256_store_pd(c_buf + 4 * 8 + 4, c41);
    _mm256_store_pd(c_buf + 5 * 8 + 0, c50);
    _mm256_store_pd(c_buf + 5 * 8 + 4, c51);
    return;
  } else if constexpr (std::is_same_v<T, float>) {
    __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
    if (init_zero) {
      c00 = c01 = c10 = c11 = c20 = c21 = _mm256_setzero_ps();
      c30 = c31 = c40 = c41 = c50 = c51 = _mm256_setzero_ps();
    } else {
      c00 = _mm256_load_ps(c_buf + 0 * 16 + 0);
      c01 = _mm256_load_ps(c_buf + 0 * 16 + 8);
      c10 = _mm256_load_ps(c_buf + 1 * 16 + 0);
      c11 = _mm256_load_ps(c_buf + 1 * 16 + 8);
      c20 = _mm256_load_ps(c_buf + 2 * 16 + 0);
      c21 = _mm256_load_ps(c_buf + 2 * 16 + 8);
      c30 = _mm256_load_ps(c_buf + 3 * 16 + 0);
      c31 = _mm256_load_ps(c_buf + 3 * 16 + 8);
      c40 = _mm256_load_ps(c_buf + 4 * 16 + 0);
      c41 = _mm256_load_ps(c_buf + 4 * 16 + 8);
      c50 = _mm256_load_ps(c_buf + 5 * 16 + 0);
      c51 = _mm256_load_ps(c_buf + 5 * 16 + 8);
    }
    for (std::int64_t p = 0; p < kb; ++p) {
      const __m256 b0 = _mm256_load_ps(bp + 0);
      const __m256 b1 = _mm256_load_ps(bp + 8);
      __m256 av0 = _mm256_broadcast_ss(ap + 0);
      c00 = _mm256_add_ps(c00, _mm256_mul_ps(av0, b0));
      c01 = _mm256_add_ps(c01, _mm256_mul_ps(av0, b1));
      __m256 av1 = _mm256_broadcast_ss(ap + 1);
      c10 = _mm256_add_ps(c10, _mm256_mul_ps(av1, b0));
      c11 = _mm256_add_ps(c11, _mm256_mul_ps(av1, b1));
      av0 = _mm256_broadcast_ss(ap + 2);
      c20 = _mm256_add_ps(c20, _mm256_mul_ps(av0, b0));
      c21 = _mm256_add_ps(c21, _mm256_mul_ps(av0, b1));
      av1 = _mm256_broadcast_ss(ap + 3);
      c30 = _mm256_add_ps(c30, _mm256_mul_ps(av1, b0));
      c31 = _mm256_add_ps(c31, _mm256_mul_ps(av1, b1));
      av0 = _mm256_broadcast_ss(ap + 4);
      c40 = _mm256_add_ps(c40, _mm256_mul_ps(av0, b0));
      c41 = _mm256_add_ps(c41, _mm256_mul_ps(av0, b1));
      av1 = _mm256_broadcast_ss(ap + 5);
      c50 = _mm256_add_ps(c50, _mm256_mul_ps(av1, b0));
      c51 = _mm256_add_ps(c51, _mm256_mul_ps(av1, b1));
      ap += 6;
      bp += 16;
    }
    _mm256_store_ps(c_buf + 0 * 16 + 0, c00);
    _mm256_store_ps(c_buf + 0 * 16 + 8, c01);
    _mm256_store_ps(c_buf + 1 * 16 + 0, c10);
    _mm256_store_ps(c_buf + 1 * 16 + 8, c11);
    _mm256_store_ps(c_buf + 2 * 16 + 0, c20);
    _mm256_store_ps(c_buf + 2 * 16 + 8, c21);
    _mm256_store_ps(c_buf + 3 * 16 + 0, c30);
    _mm256_store_ps(c_buf + 3 * 16 + 8, c31);
    _mm256_store_ps(c_buf + 4 * 16 + 0, c40);
    _mm256_store_ps(c_buf + 4 * 16 + 8, c41);
    _mm256_store_ps(c_buf + 5 * 16 + 0, c50);
    _mm256_store_ps(c_buf + 5 * 16 + 8, c51);
    return;
  }
#elif defined(__wasm_simd128__)
  if constexpr (std::is_same_v<T, float>) {
    v128_t c00, c01, c10, c11, c20, c21, c30, c31;
    if (init_zero) {
      c00 = c01 = c10 = c11 = wasm_f32x4_splat(0.0f);
      c20 = c21 = c30 = c31 = wasm_f32x4_splat(0.0f);
    } else {
      c00 = wasm_v128_load(c_buf + 0 * 8 + 0);
      c01 = wasm_v128_load(c_buf + 0 * 8 + 4);
      c10 = wasm_v128_load(c_buf + 1 * 8 + 0);
      c11 = wasm_v128_load(c_buf + 1 * 8 + 4);
      c20 = wasm_v128_load(c_buf + 2 * 8 + 0);
      c21 = wasm_v128_load(c_buf + 2 * 8 + 4);
      c30 = wasm_v128_load(c_buf + 3 * 8 + 0);
      c31 = wasm_v128_load(c_buf + 3 * 8 + 4);
    }
    const std::int64_t kb2 = kb & ~std::int64_t{1};
    std::int64_t p = 0;
    for (; p < kb2; p += 2) {
      const v128_t b0_0 = wasm_v128_load(bp + 0);
      const v128_t b1_0 = wasm_v128_load(bp + 4);
      const v128_t a0_0 = wasm_v128_load32_splat(ap + 0);
      const v128_t a1_0 = wasm_v128_load32_splat(ap + 1);
      const v128_t a2_0 = wasm_v128_load32_splat(ap + 2);
      const v128_t a3_0 = wasm_v128_load32_splat(ap + 3);
      c00 = wasm_madd_f32x4(a0_0, b0_0, c00);
      c01 = wasm_madd_f32x4(a0_0, b1_0, c01);
      c10 = wasm_madd_f32x4(a1_0, b0_0, c10);
      c11 = wasm_madd_f32x4(a1_0, b1_0, c11);
      c20 = wasm_madd_f32x4(a2_0, b0_0, c20);
      c21 = wasm_madd_f32x4(a2_0, b1_0, c21);
      c30 = wasm_madd_f32x4(a3_0, b0_0, c30);
      c31 = wasm_madd_f32x4(a3_0, b1_0, c31);

      const v128_t b0_1 = wasm_v128_load(bp + 8);
      const v128_t b1_1 = wasm_v128_load(bp + 12);
      const v128_t a0_1 = wasm_v128_load32_splat(ap + 4);
      const v128_t a1_1 = wasm_v128_load32_splat(ap + 5);
      const v128_t a2_1 = wasm_v128_load32_splat(ap + 6);
      const v128_t a3_1 = wasm_v128_load32_splat(ap + 7);
      c00 = wasm_madd_f32x4(a0_1, b0_1, c00);
      c01 = wasm_madd_f32x4(a0_1, b1_1, c01);
      c10 = wasm_madd_f32x4(a1_1, b0_1, c10);
      c11 = wasm_madd_f32x4(a1_1, b1_1, c11);
      c20 = wasm_madd_f32x4(a2_1, b0_1, c20);
      c21 = wasm_madd_f32x4(a2_1, b1_1, c21);
      c30 = wasm_madd_f32x4(a3_1, b0_1, c30);
      c31 = wasm_madd_f32x4(a3_1, b1_1, c31);
      ap += 8;
      bp += 16;
    }
    for (; p < kb; ++p) {
      const v128_t b0 = wasm_v128_load(bp + 0);
      const v128_t b1 = wasm_v128_load(bp + 4);
      const v128_t a0 = wasm_v128_load32_splat(ap + 0);
      const v128_t a1 = wasm_v128_load32_splat(ap + 1);
      const v128_t a2 = wasm_v128_load32_splat(ap + 2);
      const v128_t a3 = wasm_v128_load32_splat(ap + 3);
      c00 = wasm_madd_f32x4(a0, b0, c00);
      c01 = wasm_madd_f32x4(a0, b1, c01);
      c10 = wasm_madd_f32x4(a1, b0, c10);
      c11 = wasm_madd_f32x4(a1, b1, c11);
      c20 = wasm_madd_f32x4(a2, b0, c20);
      c21 = wasm_madd_f32x4(a2, b1, c21);
      c30 = wasm_madd_f32x4(a3, b0, c30);
      c31 = wasm_madd_f32x4(a3, b1, c31);
      ap += 4;
      bp += 8;
    }
    wasm_v128_store(c_buf + 0 * 8 + 0, c00);
    wasm_v128_store(c_buf + 0 * 8 + 4, c01);
    wasm_v128_store(c_buf + 1 * 8 + 0, c10);
    wasm_v128_store(c_buf + 1 * 8 + 4, c11);
    wasm_v128_store(c_buf + 2 * 8 + 0, c20);
    wasm_v128_store(c_buf + 2 * 8 + 4, c21);
    wasm_v128_store(c_buf + 3 * 8 + 0, c30);
    wasm_v128_store(c_buf + 3 * 8 + 4, c31);
    return;
  } else if constexpr (std::is_same_v<T, double>) {
    v128_t c00, c01, c10, c11, c20, c21, c30, c31;
    if (init_zero) {
      c00 = c01 = c10 = c11 = wasm_f64x2_splat(0.0);
      c20 = c21 = c30 = c31 = wasm_f64x2_splat(0.0);
    } else {
      c00 = wasm_v128_load(c_buf + 0 * 4 + 0);
      c01 = wasm_v128_load(c_buf + 0 * 4 + 2);
      c10 = wasm_v128_load(c_buf + 1 * 4 + 0);
      c11 = wasm_v128_load(c_buf + 1 * 4 + 2);
      c20 = wasm_v128_load(c_buf + 2 * 4 + 0);
      c21 = wasm_v128_load(c_buf + 2 * 4 + 2);
      c30 = wasm_v128_load(c_buf + 3 * 4 + 0);
      c31 = wasm_v128_load(c_buf + 3 * 4 + 2);
    }
    const std::int64_t kb2 = kb & ~std::int64_t{1};
    std::int64_t p = 0;
    for (; p < kb2; p += 2) {
      const v128_t b0_0 = wasm_v128_load(bp + 0);
      const v128_t b1_0 = wasm_v128_load(bp + 2);
      const v128_t a0_0 = wasm_v128_load64_splat(ap + 0);
      const v128_t a1_0 = wasm_v128_load64_splat(ap + 1);
      const v128_t a2_0 = wasm_v128_load64_splat(ap + 2);
      const v128_t a3_0 = wasm_v128_load64_splat(ap + 3);
      c00 = wasm_madd_f64x2(a0_0, b0_0, c00);
      c01 = wasm_madd_f64x2(a0_0, b1_0, c01);
      c10 = wasm_madd_f64x2(a1_0, b0_0, c10);
      c11 = wasm_madd_f64x2(a1_0, b1_0, c11);
      c20 = wasm_madd_f64x2(a2_0, b0_0, c20);
      c21 = wasm_madd_f64x2(a2_0, b1_0, c21);
      c30 = wasm_madd_f64x2(a3_0, b0_0, c30);
      c31 = wasm_madd_f64x2(a3_0, b1_0, c31);

      const v128_t b0_1 = wasm_v128_load(bp + 4);
      const v128_t b1_1 = wasm_v128_load(bp + 6);
      const v128_t a0_1 = wasm_v128_load64_splat(ap + 4);
      const v128_t a1_1 = wasm_v128_load64_splat(ap + 5);
      const v128_t a2_1 = wasm_v128_load64_splat(ap + 6);
      const v128_t a3_1 = wasm_v128_load64_splat(ap + 7);
      c00 = wasm_madd_f64x2(a0_1, b0_1, c00);
      c01 = wasm_madd_f64x2(a0_1, b1_1, c01);
      c10 = wasm_madd_f64x2(a1_1, b0_1, c10);
      c11 = wasm_madd_f64x2(a1_1, b1_1, c11);
      c20 = wasm_madd_f64x2(a2_1, b0_1, c20);
      c21 = wasm_madd_f64x2(a2_1, b1_1, c21);
      c30 = wasm_madd_f64x2(a3_1, b0_1, c30);
      c31 = wasm_madd_f64x2(a3_1, b1_1, c31);
      ap += 8;
      bp += 8;
    }
    for (; p < kb; ++p) {
      const v128_t b0 = wasm_v128_load(bp + 0);
      const v128_t b1 = wasm_v128_load(bp + 2);
      const v128_t a0 = wasm_v128_load64_splat(ap + 0);
      const v128_t a1 = wasm_v128_load64_splat(ap + 1);
      const v128_t a2 = wasm_v128_load64_splat(ap + 2);
      const v128_t a3 = wasm_v128_load64_splat(ap + 3);
      c00 = wasm_madd_f64x2(a0, b0, c00);
      c01 = wasm_madd_f64x2(a0, b1, c01);
      c10 = wasm_madd_f64x2(a1, b0, c10);
      c11 = wasm_madd_f64x2(a1, b1, c11);
      c20 = wasm_madd_f64x2(a2, b0, c20);
      c21 = wasm_madd_f64x2(a2, b1, c21);
      c30 = wasm_madd_f64x2(a3, b0, c30);
      c31 = wasm_madd_f64x2(a3, b1, c31);
      ap += 4;
      bp += 4;
    }
    wasm_v128_store(c_buf + 0 * 4 + 0, c00);
    wasm_v128_store(c_buf + 0 * 4 + 2, c01);
    wasm_v128_store(c_buf + 1 * 4 + 0, c10);
    wasm_v128_store(c_buf + 1 * 4 + 2, c11);
    wasm_v128_store(c_buf + 2 * 4 + 0, c20);
    wasm_v128_store(c_buf + 2 * 4 + 2, c21);
    wasm_v128_store(c_buf + 3 * 4 + 0, c30);
    wasm_v128_store(c_buf + 3 * 4 + 2, c31);
    return;
  }
#endif
  if (init_zero) {
    std::fill_n(c_buf, static_cast<std::size_t>(MR * NR), static_cast<T>(0));
  }
  for (std::int64_t p = 0; p < kb; ++p) {
    const T* __restrict b_row = bp + p * NR;
    const T* __restrict a_col = ap + p * MR;
    for (std::int64_t r = 0; r < MR; ++r) {
      const T av = a_col[r];
      T* __restrict c_row = c_buf + r * NR;
      for (std::int64_t c = 0; c < NR; ++c) {
        c_row[c] += av * b_row[c];
      }
    }
  }
}
#endif

template <class T, bool TransA, bool TransB>
inline void gemm_rowmajor_ptrs(unsigned char* arena_a, std::size_t off_a, unsigned char* arena_b,
                               std::size_t off_b, unsigned char* arena_c, std::size_t off_c,
                               std::int64_t batch, std::int64_t m, std::int64_t n, std::int64_t k,
                               T alpha, int* error, int step) noexcept {
  const std::int64_t stride_a = m * k;
  const std::int64_t stride_b = k * n;
  const std::int64_t stride_c = m * n;
  const std::int64_t total = batch * stride_c;
  if (total == 0) return;
#ifdef GENERATIVEQC_CPU_RESIDENT_USE_EIGEN
  using MatRM = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  using ConstMap = Eigen::Map<const MatRM>;
  using MutMap = Eigen::Map<MatRM>;
  const T* A = start_typed_array<T>(arena_a, off_a, static_cast<std::size_t>(batch * stride_a));
  const T* B = start_typed_array<T>(arena_b, off_b, static_cast<std::size_t>(batch * stride_b));
  T* C = ::new (static_cast<void*>(arena_c + off_c)) T[static_cast<std::size_t>(total)];
  const auto run_batch_item = [&](std::int64_t b, std::int64_t m0, std::int64_t m1, std::int64_t n0,
                                  std::int64_t n1) {
    const std::int64_t m_len = m1 - m0;
    const std::int64_t n_len = n1 - n0;
    if (m_len <= 0 || n_len <= 0) return;
    MutMap cm_full(C + b * stride_c + m0 * n, static_cast<Eigen::Index>(m_len),
                   static_cast<Eigen::Index>(n));
    auto cm = cm_full.middleCols(static_cast<Eigen::Index>(n0), static_cast<Eigen::Index>(n_len));
    if (k == 0) {
      cm.setZero();
      return;
    }
    if constexpr (!TransA && !TransB) {
      ConstMap am(A + b * stride_a + m0 * k, static_cast<Eigen::Index>(m_len),
                  static_cast<Eigen::Index>(k));
      ConstMap bm(B + b * stride_b, static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(n));
      cm.noalias() = alpha * (am * bm.middleCols(static_cast<Eigen::Index>(n0),
                                                 static_cast<Eigen::Index>(n_len)));
    } else if constexpr (!TransA && TransB) {
      ConstMap am(A + b * stride_a + m0 * k, static_cast<Eigen::Index>(m_len),
                  static_cast<Eigen::Index>(k));
      ConstMap bm(B + b * stride_b + n0 * k, static_cast<Eigen::Index>(n_len),
                  static_cast<Eigen::Index>(k));
      cm.noalias() = alpha * (am * bm.transpose());
    } else if constexpr (TransA && !TransB) {
      ConstMap am(A + b * stride_a, static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(m));
      ConstMap bm(B + b * stride_b, static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(n));
      cm.noalias() =
          alpha * (am.middleCols(static_cast<Eigen::Index>(m0), static_cast<Eigen::Index>(m_len))
                       .transpose() *
                   bm.middleCols(static_cast<Eigen::Index>(n0), static_cast<Eigen::Index>(n_len)));
    } else {
      ConstMap am(A + b * stride_a, static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(m));
      ConstMap bm(B + b * stride_b + n0 * k, static_cast<Eigen::Index>(n_len),
                  static_cast<Eigen::Index>(k));
      cm.noalias() =
          alpha * (am.middleCols(static_cast<Eigen::Index>(m0), static_cast<Eigen::Index>(m_len))
                       .transpose() *
                   bm.transpose());
    }
  };
#ifdef GENERATIVEQC_CPU_RESIDENT_THREADS
  // Threshold on multiply-accumulate count (m*n*k) so small-molecule GEMMs stay
  // single-threaded without paying Emscripten pthread futex wakeup latency.
  const std::int64_t macs = batch * m * n * k;
  if (batch > 1 && macs >= 131072) {
    ResidentThreadPool::instance().parallel_for(batch, 1, [&](std::int64_t b0, std::int64_t b1) {
      for (std::int64_t b = b0; b < b1; ++b) run_batch_item(b, 0, m, 0, n);
    });
  } else if (batch == 1 && m == 1 && n >= 64 && macs >= 131072) {
    ResidentThreadPool::instance().parallel_for(
        n, 64, [&](std::int64_t n0, std::int64_t n1) { run_batch_item(0, 0, 1, n0, n1); });
  } else if (batch == 1 && m >= 16 && macs >= 524288) {
    ResidentThreadPool::instance().parallel_for(
        m, 8, [&](std::int64_t m0, std::int64_t m1) { run_batch_item(0, m0, m1, 0, n); });
  } else if (batch == 1 && m > 1 && n >= 64 && macs >= 524288) {
    ResidentThreadPool::instance().parallel_for(
        n, 32, [&](std::int64_t n0, std::int64_t n1) { run_batch_item(0, 0, m, n0, n1); });
  } else {
    for (std::int64_t b = 0; b < batch; ++b) run_batch_item(b, 0, m, 0, n);
  }
#elif defined(_OPENMP)
  const std::int64_t macs = batch * m * n * k;
  if (!omp_in_parallel() && omp_get_max_threads() > 1 && batch > 1 && macs >= 32768) {
#pragma omp parallel for schedule(static)
    for (std::int64_t b = 0; b < batch; ++b) run_batch_item(b, 0, m, 0, n);
  } else if (!omp_in_parallel() && omp_get_max_threads() > 1 && batch == 1 && m == 1 && n >= 64 &&
             macs >= 131072) {
    const std::int64_t tiles = (n + 63) / 64;
#pragma omp parallel for schedule(static)
    for (std::int64_t t = 0; t < tiles; ++t) {
      const std::int64_t n0 = t * 64;
      const std::int64_t n1 = std::min<std::int64_t>(n, n0 + 64);
      run_batch_item(0, 0, 1, n0, n1);
    }
  } else if (!omp_in_parallel() && omp_get_max_threads() > 1 && batch == 1 && m >= 32 &&
             macs >= 131072) {
    const std::int64_t tiles = (m + 15) / 16;
#pragma omp parallel for schedule(static)
    for (std::int64_t t = 0; t < tiles; ++t) {
      const std::int64_t m0 = t * 16;
      const std::int64_t m1 = std::min<std::int64_t>(m, m0 + 16);
      run_batch_item(0, m0, m1, 0, n);
    }
  } else if (!omp_in_parallel() && omp_get_max_threads() > 1 && batch == 1 && m > 1 && n >= 64 &&
             macs >= 131072) {
    const std::int64_t tiles = (n + 31) / 32;
#pragma omp parallel for schedule(static)
    for (std::int64_t t = 0; t < tiles; ++t) {
      const std::int64_t n0 = t * 32;
      const std::int64_t n1 = std::min<std::int64_t>(n, n0 + 32);
      run_batch_item(0, 0, m, n0, n1);
    }
  } else {
    for (std::int64_t b = 0; b < batch; ++b) run_batch_item(b, 0, m, 0, n);
  }
#else
  for (std::int64_t b = 0; b < batch; ++b) run_batch_item(b, 0, m, 0, n);
#endif
  // Vectorized NaN/Inf scan (WASM SIMD128 / AVX2 / AVX-512) instead of a scalar
  // element-by-element loop after every Eigen GEMM.
  int fin_err = 0;
  validate_real_span<T>(arena_c, off_c, static_cast<std::size_t>(total), &fin_err, step);
  if (fin_err != 0) {
    if (error && *error == 0) *error = fin_err;
    for (std::int64_t idx = 0; idx < total; ++idx) {
      if (is_nonfinite_bits(C[idx])) C[idx] = static_cast<T>(0);
    }
  }
#else
  const auto run_tile_batch = [&](std::int64_t b, std::int64_t m0, std::int64_t m1, std::int64_t n0,
                                  std::int64_t n1, int* local_err) noexcept {
    const std::size_t ab_base = static_cast<std::size_t>(b * stride_a);
    const std::size_t bb_base = static_cast<std::size_t>(b * stride_b);
    const std::size_t cb_base = static_cast<std::size_t>(b * stride_c);
    if (k == 0) {
      const T zval = alpha * static_cast<T>(0);
      const int zbad = static_cast<int>(is_nonfinite_bits(zval));
      const T stored = zbad ? static_cast<T>(0) : zval;
      for (std::int64_t i = m0; i < m1; ++i) {
        for (std::int64_t j = n0; j < n1; ++j) {
          store_elem<T>(arena_c, off_c, cb_base + static_cast<std::size_t>(i * n + j), stored);
        }
      }
      if (zbad && *local_err == 0) *local_err = step + 1;
      return;
    }
    if (n == 1 || m == 1) {
      const auto* lhs = arena_a + off_a + ab_base * sizeof(T);
      const auto* rhs = arena_b + off_b + bb_base * sizeof(T);
      auto* c = arena_c + off_c + cb_base * sizeof(T);
      if (n == 1) {
        gemv_rows<T, TransA>(lhs, rhs, c, m, k, m0, m1, alpha, local_err, step);
      } else {
        // x^T B = (B^T x)^T, allowing column-split parallel execution over [n0, n1).
        gemv_rows<T, !TransB>(rhs, lhs, c, n, k, n0, n1, alpha, local_err, step);
      }
      return;
    }
    constexpr std::int64_t MR = GemmKernelTraits<T>::MR;
    constexpr std::int64_t NR = GemmKernelTraits<T>::NR;
    constexpr std::int64_t MC = GemmKernelTraits<T>::MC;
    constexpr std::int64_t KC = GemmKernelTraits<T>::KC;
    constexpr std::int64_t NC = GemmKernelTraits<T>::NC;
    alignas(64) T ap[MC * KC];
    alignas(64) T bp[KC * NC];
    alignas(64) T c_buf[MR * NR];
    int bad = 0;
    // BLIS-style JC -> PC (ascending k) -> IC -> JR -> IR loop nest:
    // packs B once per (j0, k0) across all m rows and preserves exact ascending
    // k summation order bit-for-bit with scalar -ffp-contract=off.
    for (std::int64_t j0 = n0; j0 < n1; j0 += NC) {
      const std::int64_t jb = std::min<std::int64_t>(NC, n1 - j0);
      for (std::int64_t k0 = 0; k0 < k; k0 += KC) {
        const std::int64_t kb = std::min<std::int64_t>(KC, k - k0);
        const bool first_k = (k0 == 0);
        const bool last_k = (k0 + kb == k);
        // Pack B[k0..k0+kb, j0..j0+jb] into contiguous NR-wide micro-panels.
        // Specialize full-width tiles so memcpy uses compile-time constant byte
        // sizes (inlined to vector loads/stores rather than PLT calls), and keep
        // source reads unit-stride sequential for both !TransB and TransB.
        for (std::int64_t jr = 0; jr < jb; jr += NR) {
          const std::int64_t jw = std::min<std::int64_t>(NR, jb - jr);
          T* b_dst = bp + jr * kb;
          if constexpr (!TransB) {
            if (jw == NR) {
              for (std::int64_t p = 0; p < kb; ++p) {
                const std::size_t b_off =
                    off_b +
                    (bb_base + static_cast<std::size_t>((k0 + p) * n + j0 + jr)) * sizeof(T);
                std::memcpy(b_dst + p * NR, arena_b + b_off,
                            static_cast<std::size_t>(NR) * sizeof(T));
              }
            } else {
              for (std::int64_t p = 0; p < kb; ++p) {
                const std::size_t b_off =
                    off_b +
                    (bb_base + static_cast<std::size_t>((k0 + p) * n + j0 + jr)) * sizeof(T);
                std::memcpy(b_dst + p * NR, arena_b + b_off,
                            static_cast<std::size_t>(jw) * sizeof(T));
                std::fill_n(b_dst + p * NR + jw, static_cast<std::size_t>(NR - jw),
                            static_cast<T>(0));
              }
            }
          } else {
            for (std::int64_t c = 0; c < jw; ++c) {
              const std::size_t row_base =
                  bb_base + static_cast<std::size_t>((j0 + jr + c) * k + k0);
              for (std::int64_t p = 0; p < kb; ++p) {
                b_dst[p * NR + c] =
                    load_elem<T>(arena_b, off_b, row_base + static_cast<std::size_t>(p));
              }
            }
            if (jw < NR) {
              for (std::int64_t p = 0; p < kb; ++p) {
                std::fill_n(b_dst + p * NR + jw, static_cast<std::size_t>(NR - jw),
                            static_cast<T>(0));
              }
            }
          }
        }
        for (std::int64_t i0 = m0; i0 < m1; i0 += MC) {
          const std::int64_t ib = std::min<std::int64_t>(MC, m1 - i0);
          // Pack A[i0..i0+ib, k0..k0+kb] into contiguous MR-tall micro-panels
          // with unit-stride source reads for both !TransA and TransA.
          for (std::int64_t ir = 0; ir < ib; ir += MR) {
            const std::int64_t iw = std::min<std::int64_t>(MR, ib - ir);
            T* a_dst = ap + ir * kb;
            if constexpr (!TransA) {
              for (std::int64_t r = 0; r < iw; ++r) {
                const std::size_t row_base =
                    ab_base + static_cast<std::size_t>((i0 + ir + r) * k + k0);
                for (std::int64_t p = 0; p < kb; ++p) {
                  a_dst[p * MR + r] =
                      load_elem<T>(arena_a, off_a, row_base + static_cast<std::size_t>(p));
                }
              }
              if (iw < MR) {
                for (std::int64_t p = 0; p < kb; ++p) {
                  std::fill_n(a_dst + p * MR + iw, static_cast<std::size_t>(MR - iw),
                              static_cast<T>(0));
                }
              }
            } else {
              if (iw == MR) {
                for (std::int64_t p = 0; p < kb; ++p) {
                  const std::size_t a_off =
                      off_a +
                      (ab_base + static_cast<std::size_t>((k0 + p) * m + i0 + ir)) * sizeof(T);
                  std::memcpy(a_dst + p * MR, arena_a + a_off,
                              static_cast<std::size_t>(MR) * sizeof(T));
                }
              } else {
                for (std::int64_t p = 0; p < kb; ++p) {
                  const std::size_t a_off =
                      off_a +
                      (ab_base + static_cast<std::size_t>((k0 + p) * m + i0 + ir)) * sizeof(T);
                  std::memcpy(a_dst + p * MR, arena_a + a_off,
                              static_cast<std::size_t>(iw) * sizeof(T));
                  std::fill_n(a_dst + p * MR + iw, static_cast<std::size_t>(MR - iw),
                              static_cast<T>(0));
                }
              }
            }
          }
          for (std::int64_t jr = 0; jr < jb; jr += NR) {
            const std::int64_t jw = std::min<std::int64_t>(NR, jb - jr);
            const T* b_panel = bp + jr * kb;
            for (std::int64_t ir = 0; ir < ib; ir += MR) {
              const std::int64_t iw = std::min<std::int64_t>(MR, ib - ir);
              const T* a_panel = ap + ir * kb;
              if (iw == MR && jw == NR) {
                if (!first_k) {
                  for (std::int64_t r = 0; r < MR; ++r) {
                    const std::size_t c_off =
                        off_c + (cb_base + static_cast<std::size_t>((i0 + ir + r) * n + j0 + jr)) *
                                    sizeof(T);
                    std::memcpy(c_buf + r * NR, arena_c + c_off,
                                static_cast<std::size_t>(NR) * sizeof(T));
                  }
                }
                gemm_microkernel<T>(kb, a_panel, b_panel, c_buf, first_k);
                if (last_k) {
                  for (std::int64_t r = 0; r < MR; ++r) {
                    T* c_row = c_buf + r * NR;
                    for (std::int64_t c = 0; c < NR; ++c) {
                      const T out_val = alpha * c_row[c];
                      if (is_nonfinite_bits(out_val)) {
                        bad = 1;
                        c_row[c] = static_cast<T>(0);
                      } else {
                        c_row[c] = out_val;
                      }
                    }
                    const std::size_t c_off =
                        off_c + (cb_base + static_cast<std::size_t>((i0 + ir + r) * n + j0 + jr)) *
                                    sizeof(T);
                    std::memcpy(arena_c + c_off, c_row, static_cast<std::size_t>(NR) * sizeof(T));
                  }
                } else {
                  for (std::int64_t r = 0; r < MR; ++r) {
                    const std::size_t c_off =
                        off_c + (cb_base + static_cast<std::size_t>((i0 + ir + r) * n + j0 + jr)) *
                                    sizeof(T);
                    std::memcpy(arena_c + c_off, c_buf + r * NR,
                                static_cast<std::size_t>(NR) * sizeof(T));
                  }
                }
              } else {
                if (!first_k) {
                  for (std::int64_t r = 0; r < iw; ++r) {
                    const std::size_t c_off =
                        off_c + (cb_base + static_cast<std::size_t>((i0 + ir + r) * n + j0 + jr)) *
                                    sizeof(T);
                    std::memcpy(c_buf + r * NR, arena_c + c_off,
                                static_cast<std::size_t>(jw) * sizeof(T));
                  }
                }
                gemm_microkernel<T>(kb, a_panel, b_panel, c_buf, first_k);
                if (last_k) {
                  for (std::int64_t r = 0; r < iw; ++r) {
                    T* c_row = c_buf + r * NR;
                    for (std::int64_t c = 0; c < jw; ++c) {
                      const T out_val = alpha * c_row[c];
                      if (is_nonfinite_bits(out_val)) {
                        bad = 1;
                        c_row[c] = static_cast<T>(0);
                      } else {
                        c_row[c] = out_val;
                      }
                    }
                    const std::size_t c_off =
                        off_c + (cb_base + static_cast<std::size_t>((i0 + ir + r) * n + j0 + jr)) *
                                    sizeof(T);
                    std::memcpy(arena_c + c_off, c_row, static_cast<std::size_t>(jw) * sizeof(T));
                  }
                } else {
                  for (std::int64_t r = 0; r < iw; ++r) {
                    const std::size_t c_off =
                        off_c + (cb_base + static_cast<std::size_t>((i0 + ir + r) * n + j0 + jr)) *
                                    sizeof(T);
                    std::memcpy(arena_c + c_off, c_buf + r * NR,
                                static_cast<std::size_t>(jw) * sizeof(T));
                  }
                }
              }
            }
          }
        }
      }
    }
    if (bad && *local_err == 0) *local_err = step + 1;
  };
#ifdef GENERATIVEQC_CPU_RESIDENT_THREADS
  const std::int64_t macs = batch * m * n * k;
  if (batch > 1 && macs >= 131072) {
    ResidentThreadPool::instance().parallel_for(batch, 1, [&](std::int64_t b0, std::int64_t b1) {
      int local_err = 0;
      for (std::int64_t b = b0; b < b1; ++b) run_tile_batch(b, 0, m, 0, n, &local_err);
      if (local_err) record_parallel_error(error, local_err);
    });
  } else if (batch == 1 && m == 1 && n >= 64 && macs >= 131072) {
    ResidentThreadPool::instance().parallel_for(n, 64, [&](std::int64_t n0, std::int64_t n1) {
      int local_err = 0;
      run_tile_batch(0, 0, 1, n0, n1, &local_err);
      if (local_err) record_parallel_error(error, local_err);
    });
  } else if (batch == 1 && m >= 32 && macs >= 262144) {
    ResidentThreadPool::instance().parallel_for(m, 24, [&](std::int64_t m0, std::int64_t m1) {
      int local_err = 0;
      run_tile_batch(0, m0, m1, 0, n, &local_err);
      if (local_err) record_parallel_error(error, local_err);
    });
  } else if (batch == 1 && m > 1 && n >= 64 && macs >= 262144) {
    ResidentThreadPool::instance().parallel_for(n, 32, [&](std::int64_t n0, std::int64_t n1) {
      int local_err = 0;
      run_tile_batch(0, 0, m, n0, n1, &local_err);
      if (local_err) record_parallel_error(error, local_err);
    });
  } else {
    for (std::int64_t b = 0; b < batch; ++b) run_tile_batch(b, 0, m, 0, n, error);
  }
#elif defined(_OPENMP)
  const std::int64_t macs = batch * m * n * k;
  if (!omp_in_parallel() && omp_get_max_threads() > 1 && batch > 1 && macs >= 32768) {
    std::atomic<int> first_err{0};
#pragma omp parallel
    {
      int local_err = 0;
#pragma omp for schedule(static)
      for (std::int64_t b = 0; b < batch; ++b) run_tile_batch(b, 0, m, 0, n, &local_err);
      if (local_err != 0) {
        int expected = 0;
        first_err.compare_exchange_strong(expected, local_err, std::memory_order_relaxed);
      }
    }
    const int err_val = first_err.load(std::memory_order_relaxed);
    if (err_val != 0 && error && *error == 0) *error = err_val;
  } else if (!omp_in_parallel() && omp_get_max_threads() > 1 && batch == 1 && m == 1 && n >= 64 &&
             macs >= 131072) {
    const std::int64_t tiles = (n + 63) / 64;
    std::atomic<int> first_err{0};
#pragma omp parallel
    {
      int local_err = 0;
#pragma omp for schedule(static)
      for (std::int64_t t = 0; t < tiles; ++t) {
        const std::int64_t n0 = t * 64;
        const std::int64_t n1 = std::min<std::int64_t>(n, n0 + 64);
        run_tile_batch(0, 0, 1, n0, n1, &local_err);
      }
      if (local_err != 0) {
        int expected = 0;
        first_err.compare_exchange_strong(expected, local_err, std::memory_order_relaxed);
      }
    }
    const int err_val = first_err.load(std::memory_order_relaxed);
    if (err_val != 0 && error && *error == 0) *error = err_val;
  } else if (!omp_in_parallel() && omp_get_max_threads() > 1 && batch == 1 && m >= 32 &&
             macs >= 131072) {
    const std::int64_t tiles = (m + 23) / 24;
    std::atomic<int> first_err{0};
#pragma omp parallel
    {
      int local_err = 0;
#pragma omp for schedule(static)
      for (std::int64_t t = 0; t < tiles; ++t) {
        const std::int64_t m0 = t * 24;
        const std::int64_t m1 = std::min<std::int64_t>(m, m0 + 24);
        run_tile_batch(0, m0, m1, 0, n, &local_err);
      }
      if (local_err != 0) {
        int expected = 0;
        first_err.compare_exchange_strong(expected, local_err, std::memory_order_relaxed);
      }
    }
    const int err_val = first_err.load(std::memory_order_relaxed);
    if (err_val != 0 && error && *error == 0) *error = err_val;
  } else if (!omp_in_parallel() && omp_get_max_threads() > 1 && batch == 1 && m > 1 && n >= 64 &&
             macs >= 131072) {
    const std::int64_t tiles = (n + 31) / 32;
    std::atomic<int> first_err{0};
#pragma omp parallel
    {
      int local_err = 0;
#pragma omp for schedule(static)
      for (std::int64_t t = 0; t < tiles; ++t) {
        const std::int64_t n0 = t * 32;
        const std::int64_t n1 = std::min<std::int64_t>(n, n0 + 32);
        run_tile_batch(0, 0, m, n0, n1, &local_err);
      }
      if (local_err != 0) {
        int expected = 0;
        first_err.compare_exchange_strong(expected, local_err, std::memory_order_relaxed);
      }
    }
    const int err_val = first_err.load(std::memory_order_relaxed);
    if (err_val != 0 && error && *error == 0) *error = err_val;
  } else {
    for (std::int64_t b = 0; b < batch; ++b) run_tile_batch(b, 0, m, 0, n, error);
  }
#else
  for (std::int64_t b = 0; b < batch; ++b) run_tile_batch(b, 0, m, 0, n, error);
#endif
#endif
}

struct ResidentAxisGroup {
  int rank;
  std::int64_t dims[8];
  std::int64_t s0[8];
  std::int64_t s1[8];
};

struct ResidentBatchGroup {
  int rank;
  std::int64_t dims[8];
  std::int64_t sa[8];
  std::int64_t sb[8];
  std::int64_t sc[8];
};

inline void resident_fill_offsets(const ResidentAxisGroup& g, std::int64_t base, std::int64_t count,
                                  std::int64_t* off0, std::int64_t* off1) noexcept {
  if (g.rank == 0) {
    for (std::int64_t t = 0; t < count; ++t) {
      off0[t] = 0;
      off1[t] = 0;
    }
    return;
  }
  if (g.rank == 1) {
    const std::int64_t st0 = g.s0[0];
    const std::int64_t st1 = g.s1[0];
    for (std::int64_t t = 0; t < count; ++t) {
      const std::int64_t idx = base + t;
      off0[t] = idx * st0;
      off1[t] = idx * st1;
    }
    return;
  }
  for (std::int64_t t = 0; t < count; ++t) {
    std::int64_t rem = base + t;
    std::int64_t o0 = 0;
    std::int64_t o1 = 0;
    for (int d = g.rank - 1; d > 0; --d) {
      const std::int64_t dim = g.dims[d];
      const std::int64_t q = rem / dim;
      const std::int64_t c = rem - q * dim;
      o0 += c * g.s0[d];
      o1 += c * g.s1[d];
      rem = q;
    }
    o0 += rem * g.s0[0];
    o1 += rem * g.s1[0];
    off0[t] = o0;
    off1[t] = o1;
  }
}

// Zero-heap 32x32x32 stack-tiled binary contraction for permuted or
// mixed-accumulation resident einsums. Preserves strict ascending k order.
template <class T, class AccT>
inline void tiled_perm_contraction(unsigned char* arena, std::size_t off_a, std::size_t off_b,
                                   std::size_t off_c, std::int64_t batch_tot,
                                   const ResidentBatchGroup& bg, std::int64_t m_tot,
                                   const ResidentAxisGroup& mg, std::int64_t n_tot,
                                   const ResidentAxisGroup& ng, std::int64_t k_tot,
                                   const ResidentAxisGroup& kg, T alpha, int* error,
                                   int step) noexcept {
  if (batch_tot <= 0 || m_tot <= 0 || n_tot <= 0) return;
  constexpr std::int64_t TB = 32;
  const auto run_perm_range = [&](std::int64_t b_beg, std::int64_t b_end, std::int64_t m_beg,
                                  std::int64_t m_end, int* local_err) noexcept {
    std::int64_t ma_off[TB], mc_off[TB], nb_off[TB], nc_off[TB], ka_off[TB], kb_off[TB];
    alignas(64) T a_tile[TB][TB];
    alignas(64) T b_tile[TB][TB];
    alignas(64) AccT c_tile[TB][TB];
    int bad = 0;
    for (std::int64_t bi = b_beg; bi < b_end; ++bi) {
      std::int64_t ba = 0, bb_o = 0, bc = 0;
      if (bg.rank > 0) {
        std::int64_t rem = bi;
        for (int d = bg.rank - 1; d > 0; --d) {
          const std::int64_t dim = bg.dims[d];
          const std::int64_t q = rem / dim;
          const std::int64_t coord = rem - q * dim;
          ba += coord * bg.sa[d];
          bb_o += coord * bg.sb[d];
          bc += coord * bg.sc[d];
          rem = q;
        }
        ba += rem * bg.sa[0];
        bb_o += rem * bg.sb[0];
        bc += rem * bg.sc[0];
      }
      for (std::int64_t i0 = m_beg; i0 < m_end; i0 += TB) {
        const std::int64_t ib = std::min<std::int64_t>(TB, m_end - i0);
        resident_fill_offsets(mg, i0, ib, ma_off, mc_off);
        for (std::int64_t j0 = 0; j0 < n_tot; j0 += TB) {
          const std::int64_t jb = std::min<std::int64_t>(TB, n_tot - j0);
          resident_fill_offsets(ng, j0, jb, nb_off, nc_off);
          for (std::int64_t ii = 0; ii < ib; ++ii) {
            std::fill_n(c_tile[ii], static_cast<std::size_t>(jb), static_cast<AccT>(0));
          }
          for (std::int64_t k0 = 0; k0 < k_tot; k0 += TB) {
            const std::int64_t kb = std::min<std::int64_t>(TB, k_tot - k0);
            resident_fill_offsets(kg, k0, kb, ka_off, kb_off);
            for (std::int64_t ii = 0; ii < ib; ++ii) {
              const std::int64_t ma = ba + ma_off[ii];
              for (std::int64_t kk = 0; kk < kb; ++kk) {
                a_tile[ii][kk] =
                    load_elem<T>(arena, off_a, static_cast<std::size_t>(ma + ka_off[kk]));
              }
            }
            for (std::int64_t kk = 0; kk < kb; ++kk) {
              const std::int64_t kbo = bb_o + kb_off[kk];
              for (std::int64_t jj = 0; jj < jb; ++jj) {
                b_tile[kk][jj] =
                    load_elem<T>(arena, off_b, static_cast<std::size_t>(kbo + nb_off[jj]));
              }
            }
            std::int64_t ii = 0;
            for (; ii + 3 < ib; ii += 4) {
              AccT* __restrict c0 = c_tile[ii + 0];
              AccT* __restrict c1 = c_tile[ii + 1];
              AccT* __restrict c2 = c_tile[ii + 2];
              AccT* __restrict c3 = c_tile[ii + 3];
              for (std::int64_t kk = 0; kk < kb; ++kk) {
                const T a0 = a_tile[ii + 0][kk];
                const T a1 = a_tile[ii + 1][kk];
                const T a2 = a_tile[ii + 2][kk];
                const T a3 = a_tile[ii + 3][kk];
                const T* __restrict bp = b_tile[kk];
                for (std::int64_t jj = 0; jj < jb; ++jj) {
                  const T bv = bp[jj];
                  c0[jj] += static_cast<AccT>(a0 * bv);
                  c1[jj] += static_cast<AccT>(a1 * bv);
                  c2[jj] += static_cast<AccT>(a2 * bv);
                  c3[jj] += static_cast<AccT>(a3 * bv);
                }
              }
            }
            for (; ii < ib; ++ii) {
              AccT* __restrict ci = c_tile[ii];
              for (std::int64_t kk = 0; kk < kb; ++kk) {
                const T av = a_tile[ii][kk];
                const T* __restrict bp = b_tile[kk];
                for (std::int64_t jj = 0; jj < jb; ++jj) {
                  ci[jj] += static_cast<AccT>(av * bp[jj]);
                }
              }
            }
          }
          for (std::int64_t ii = 0; ii < ib; ++ii) {
            const std::int64_t mc = bc + mc_off[ii];
            for (std::int64_t jj = 0; jj < jb; ++jj) {
              const AccT acc = c_tile[ii][jj];
              T out_val = static_cast<T>(0);
              if (is_nonfinite_bits(acc)) {
                bad = 1;
              } else {
                const T narrowed = static_cast<T>(acc);
                const T scaled = narrowed * alpha;
                if (is_nonfinite_bits(scaled)) {
                  bad = 1;
                } else {
                  out_val = scaled;
                }
              }
              store_elem<T>(arena, off_c, static_cast<std::size_t>(mc + nc_off[jj]), out_val);
            }
          }
        }
      }
    }
    if (bad && *local_err == 0) *local_err = step + 1;
  };
#ifdef GENERATIVEQC_CPU_RESIDENT_THREADS
  const std::int64_t perm_macs = batch_tot * m_tot * n_tot * k_tot;
  if (batch_tot > 1 && perm_macs >= 131072) {
    ResidentThreadPool::instance().parallel_for(batch_tot, 1,
                                                [&](std::int64_t b0, std::int64_t b1) {
                                                  int local_err = 0;
                                                  run_perm_range(b0, b1, 0, m_tot, &local_err);
                                                  if (local_err)
                                                    record_parallel_error(error, local_err);
                                                });
  } else if (batch_tot == 1 && m_tot >= 32 && perm_macs >= 262144) {
    ResidentThreadPool::instance().parallel_for(m_tot, 32, [&](std::int64_t m0, std::int64_t m1) {
      int local_err = 0;
      run_perm_range(0, 1, m0, m1, &local_err);
      if (local_err) record_parallel_error(error, local_err);
    });
  } else {
    run_perm_range(0, batch_tot, 0, m_tot, error);
  }
#elif defined(_OPENMP)
  const std::int64_t perm_macs = batch_tot * m_tot * n_tot * k_tot;
  if (!omp_in_parallel() && omp_get_max_threads() > 1 && batch_tot > 1 && perm_macs >= 32768) {
    std::atomic<int> first_err{0};
#pragma omp parallel
    {
      int local_err = 0;
#pragma omp for schedule(static)
      for (std::int64_t bi = 0; bi < batch_tot; ++bi) {
        run_perm_range(bi, bi + 1, 0, m_tot, &local_err);
      }
      if (local_err != 0) {
        int expected = 0;
        first_err.compare_exchange_strong(expected, local_err, std::memory_order_relaxed);
      }
    }
    const int err_val = first_err.load(std::memory_order_relaxed);
    if (err_val != 0 && error && *error == 0) *error = err_val;
  } else if (!omp_in_parallel() && omp_get_max_threads() > 1 && batch_tot == 1 && m_tot >= 32 &&
             perm_macs >= 131072) {
    const std::int64_t tiles = (m_tot + 31) / 32;
    std::atomic<int> first_err{0};
#pragma omp parallel
    {
      int local_err = 0;
#pragma omp for schedule(static)
      for (std::int64_t t = 0; t < tiles; ++t) {
        const std::int64_t m0 = t * 32;
        const std::int64_t m1 = std::min<std::int64_t>(m_tot, m0 + 32);
        run_perm_range(0, 1, m0, m1, &local_err);
      }
      if (local_err != 0) {
        int expected = 0;
        first_err.compare_exchange_strong(expected, local_err, std::memory_order_relaxed);
      }
    }
    const int err_val = first_err.load(std::memory_order_relaxed);
    if (err_val != 0 && error && *error == 0) *error = err_val;
  } else {
    run_perm_range(0, batch_tot, 0, m_tot, error);
  }
#else
  run_perm_range(0, batch_tot, 0, m_tot, error);
#endif
}

// Zero-heap 32x32 cache-blocked 2D / batched-2D transpose on raw byte storage.
// Input has shape (batch, n, m) and output has shape (batch, m, n).
template <class T>
inline void tiled_transpose_2d(unsigned char* arena, std::size_t off_src, std::size_t off_dst,
                               std::int64_t batch, std::int64_t m, std::int64_t n) noexcept {
  constexpr std::int64_t TB = 32;
  alignas(64) T tile[TB][TB];
  alignas(64) T out_row[TB];
  const std::int64_t mat_elems = m * n;
  for (std::int64_t bi = 0; bi < batch; ++bi) {
    const std::size_t b_off = static_cast<std::size_t>(bi * mat_elems);
    for (std::int64_t i0 = 0; i0 < m; i0 += TB) {
      const std::int64_t ib = std::min<std::int64_t>(TB, m - i0);
      for (std::int64_t j0 = 0; j0 < n; j0 += TB) {
        const std::int64_t jb = std::min<std::int64_t>(TB, n - j0);
        if (ib == TB && jb == TB) {
          for (std::int64_t jj = 0; jj < TB; ++jj) {
            const std::size_t s_off =
                off_src + (b_off + static_cast<std::size_t>((j0 + jj) * m + i0)) * sizeof(T);
            std::memcpy(tile[jj], arena + s_off, static_cast<std::size_t>(TB) * sizeof(T));
          }
          for (std::int64_t ii = 0; ii < TB; ++ii) {
            for (std::int64_t jj = 0; jj < TB; ++jj) out_row[jj] = tile[jj][ii];
            const std::size_t d_off =
                off_dst + (b_off + static_cast<std::size_t>((i0 + ii) * n + j0)) * sizeof(T);
            std::memcpy(arena + d_off, out_row, static_cast<std::size_t>(TB) * sizeof(T));
          }
        } else {
          for (std::int64_t jj = 0; jj < jb; ++jj) {
            const std::size_t s_off =
                off_src + (b_off + static_cast<std::size_t>((j0 + jj) * m + i0)) * sizeof(T);
            std::memcpy(tile[jj], arena + s_off, static_cast<std::size_t>(ib) * sizeof(T));
          }
          for (std::int64_t ii = 0; ii < ib; ++ii) {
            for (std::int64_t jj = 0; jj < jb; ++jj) out_row[jj] = tile[jj][ii];
            const std::size_t d_off =
                off_dst + (b_off + static_cast<std::size_t>((i0 + ii) * n + j0)) * sizeof(T);
            std::memcpy(arena + d_off, out_row, static_cast<std::size_t>(jb) * sizeof(T));
          }
        }
      }
    }
  }
}

template <class T, bool TransA, bool TransB>
inline void gemm_rowmajor(unsigned char* arena, std::size_t off_a, std::size_t off_b,
                          std::size_t off_c, std::int64_t batch, std::int64_t m, std::int64_t n,
                          std::int64_t k, T alpha, int* error, int step) noexcept {
  gemm_rowmajor_ptrs<T, TransA, TransB>(arena, off_a, arena, off_b, arena, off_c, batch, m, n, k,
                                        alpha, error, step);
}

inline int copy_blob_into_arena(unsigned char* arena, const unsigned char* blob, std::size_t nbytes,
                                std::size_t expected_bytes, const BlobCopyEx* copies,
                                std::size_t copy_count) noexcept {
  if (nbytes != expected_bytes || (nbytes > 0 && !blob)) return -1;
  for (std::size_t i = 0; i < copy_count; ++i) {
    const auto& c = copies[i];
    if (c.blob_nbytes == 0) continue;
    if (c.fp16_to_fp32) {
      if ((c.blob_nbytes & 1u) != 0u) return -1;
      const std::size_t count = c.blob_nbytes >> 1;
      for (std::size_t k = 0; k < count; ++k) {
        std::uint16_t h = 0;
        std::memcpy(&h, blob + c.blob_offset + (k << 1), sizeof(h));
        const float f = fp16_to_fp32(h);
        std::memcpy(arena + c.arena_offset + (k << 2), &f, sizeof(f));
      }
    } else {
      std::memcpy(arena + c.arena_offset, blob + c.blob_offset, c.blob_nbytes);
    }
  }
  return 0;
}

inline int load_blob(ResidentContext* ctx, const unsigned char* blob, std::size_t nbytes,
                     std::size_t expected_bytes, const BlobCopy* copies,
                     std::size_t copy_count) noexcept {
  if (!ctx || nbytes != expected_bytes || (nbytes > 0 && !blob)) return -1;
  for (std::size_t i = 0; i < copy_count; ++i) {
    const auto& c = copies[i];
    if (c.nbytes > 0) {
      std::memcpy(ctx->arena() + c.arena_offset, blob + c.blob_offset, c.nbytes);
    }
  }
  ctx->weights_loaded = true;
  return 0;
}

inline int load_blob_ex(ResidentContext* ctx, const unsigned char* blob, std::size_t nbytes,
                        std::size_t expected_bytes, const BlobCopyEx* copies,
                        std::size_t copy_count) noexcept {
  if (!ctx) return -1;
  const int rc =
      copy_blob_into_arena(ctx->arena(), blob, nbytes, expected_bytes, copies, copy_count);
  if (rc == 0) ctx->weights_loaded = true;
  return rc;
}

// Compile-time descriptor of one dynamically sized tensor slot.
// Its runtime byte length is ``bytes_per_unit * sym_extents[sym_id]`` (16-byte aligned in arena).
struct DynSlotSpec {
  std::int32_t sym_id;
  std::size_t bytes_per_unit;
  std::int32_t first_step;
  std::int32_t last_step;
};

// Overflow-safe byte-range overlap check for zero-copy external buffer binding.
inline bool ptr_ranges_overlap(const void* a, std::size_t na, const void* b,
                               std::size_t nb) noexcept {
  if (na == 0u || nb == 0u || !a || !b) return false;
  const std::uintptr_t ua = reinterpret_cast<std::uintptr_t>(a);
  const std::uintptr_t ub = reinterpret_cast<std::uintptr_t>(b);
  return ua >= ub ? ((ua - ub) < nb) : ((ub - ua) < na);
}

// Two-slab resident context for symbolic-extent TensorIR AOT plans:
// - static_arena holds weights, constants, and static-shape intermediates (allocated once);
// - dynamic_arena holds runtime-sized tensors (lazily grown, never shrinks, zero malloc on reuse);
// - ext_ptrs holds transient zero-copy external I/O bindings during model_run_bound().
struct DynamicResidentContext {
  unsigned char* static_arena = nullptr;
  std::size_t static_alloc_bytes = 0;
  unsigned char* dynamic_arena = nullptr;
  std::size_t dynamic_cap_bytes = 0;
  std::size_t dynamic_used_bytes = 0;
  std::vector<std::size_t> dyn_offsets;
  std::vector<std::size_t> dyn_nbytes;
  std::vector<std::int32_t> sym_extents;
  std::vector<unsigned char*> ext_ptrs;
  std::vector<void*> ext_fn_ptrs;
  bool weights_loaded = false;
  bool prepared = false;
  int last_error = 0;

  DynamicResidentContext(std::size_t static_bytes, std::size_t num_dyn_slots, std::size_t num_syms,
                         std::size_t num_pub_slots = 0, std::size_t num_ext_fns = 0)
      : dyn_offsets(num_dyn_slots, 0),
        dyn_nbytes(num_dyn_slots, 0),
        sym_extents(num_syms, 0),
        ext_ptrs(num_pub_slots, nullptr),
        ext_fn_ptrs(num_ext_fns, nullptr) {
    if (static_bytes > 0) {
      const std::size_t rem = static_bytes % 16u;
      const std::size_t pad = rem == 0u ? 0u : (16u - rem);
      static_alloc_bytes = static_bytes + pad;
      static_arena =
          static_cast<unsigned char*>(::operator new(static_alloc_bytes, std::align_val_t{64}));
      std::memset(static_arena, 0, static_alloc_bytes);
    }
  }

  inline unsigned char* slot_base(std::size_t pub_id, unsigned char* fallback) const noexcept {
    unsigned char* p = ext_ptrs[pub_id];
    return p ? p : fallback;
  }

  inline std::size_t slot_off(std::size_t pub_id, std::size_t fallback) const noexcept {
    return ext_ptrs[pub_id] ? 0u : fallback;
  }

  ~DynamicResidentContext() {
    if (static_arena) {
      ::operator delete(static_arena, std::align_val_t{64});
    }
    if (dynamic_arena) {
      ::operator delete(dynamic_arena, std::align_val_t{64});
    }
  }

  DynamicResidentContext(const DynamicResidentContext&) = delete;
  DynamicResidentContext& operator=(const DynamicResidentContext&) = delete;
};

inline int load_dynamic_blob_ex(DynamicResidentContext* ctx, const unsigned char* blob,
                                std::size_t nbytes, std::size_t expected_bytes,
                                const BlobCopyEx* copies, std::size_t copy_count) noexcept {
  if (!ctx) return -1;
  const int rc =
      copy_blob_into_arena(ctx->static_arena, blob, nbytes, expected_bytes, copies, copy_count);
  if (rc == 0) ctx->weights_loaded = true;
  return rc;
}

// Compute 16-byte-aligned lifetime-reused offsets for every dynamic tensor slot
// given concrete runtime symbol extents, growing ``dynamic_arena`` only if needed.
// Stage all metadata updates locally so validation/overflow failures preserve the
// previous valid layout, and arena-reallocation OOM cleanly invalidates the context.
inline int prepare_dynamic_arena(DynamicResidentContext* ctx, const std::int32_t* extents,
                                 std::size_t n_syms, const DynSlotSpec* specs,
                                 std::size_t n_slots) noexcept {
  if (!ctx || n_syms != ctx->sym_extents.size() || n_slots != ctx->dyn_offsets.size()) return -1;
  if (n_syms > 0 && !extents) return -1;
  for (std::size_t s = 0; s < n_syms; ++s) {
    if (extents[s] < 0) return -2;
  }

  // Deterministic first-fit interval packing matching cuda_plan's lifetime model.
  struct Interval {
    std::size_t begin;
    std::size_t end;
    std::int32_t last_step;
  };
  std::vector<std::int32_t> next_extents;
  std::vector<std::size_t> next_offsets;
  std::vector<std::size_t> next_nbytes;
  std::vector<Interval> live;
  std::vector<std::size_t> slot_order;
#if defined(__cpp_exceptions)
  try {
    next_extents.assign(extents, extents + n_syms);
    next_offsets.assign(n_slots, 0);
    next_nbytes.assign(n_slots, 0);
    live.reserve(n_slots);
    slot_order.resize(n_slots);
  } catch (const std::bad_alloc&) {
    return -4;
  }
#else
  next_extents.assign(extents, extents + n_syms);
  next_offsets.assign(n_slots, 0);
  next_nbytes.assign(n_slots, 0);
  live.reserve(n_slots);
  slot_order.resize(n_slots);
#endif
  for (std::size_t i = 0; i < n_slots; ++i) slot_order[i] = i;
  std::stable_sort(slot_order.begin(), slot_order.end(), [&](std::size_t a, std::size_t b) {
    return specs[a].first_step < specs[b].first_step;
  });
  std::size_t peak = 0;

  for (std::size_t ord = 0; ord < n_slots; ++ord) {
    const std::size_t i = slot_order[ord];
    const auto& sp = specs[i];
    const std::size_t ext = static_cast<std::size_t>(next_extents[sp.sym_id]);
    if (ext > 0 && sp.bytes_per_unit > (std::numeric_limits<std::size_t>::max() - 16u) / ext) {
      return -3;
    }
    const std::size_t raw_bytes = ext * sp.bytes_per_unit;
    next_nbytes[i] = raw_bytes;
    if (raw_bytes == 0) {
      next_offsets[i] = 0;
      continue;
    }
    const std::size_t aligned = (raw_bytes + 15u) & ~static_cast<std::size_t>(15u);

    // Retire intervals whose last_step < sp.first_step.
    std::size_t write = 0;
    for (std::size_t k = 0; k < live.size(); ++k) {
      if (live[k].last_step >= sp.first_step) {
        live[write++] = live[k];
      }
    }
    live.resize(write);

    // Sort live intervals by start offset and pick first gap >= aligned.
    std::sort(live.begin(), live.end(),
              [](const Interval& a, const Interval& b) { return a.begin < b.begin; });
    std::size_t cursor = 0;
    for (const auto& iv : live) {
      if (iv.begin >= cursor && (iv.begin - cursor) >= aligned) break;
      if (iv.end > cursor) cursor = iv.end;
    }
    if (cursor > std::numeric_limits<std::size_t>::max() - aligned) return -3;
    next_offsets[i] = cursor;
    const std::size_t end = cursor + aligned;
    if (end > peak) peak = end;
    live.push_back(Interval{cursor, end, sp.last_step});
  }

  if (peak > ctx->dynamic_cap_bytes) {
    // Free the previous dynamic arena BEFORE allocating the larger one.
    // Every dynamic slot is overwritten/initialized on each evaluation, so
    // holding the old arena across reallocation only doubles peak heap usage
    // and triggers avoidable OOM (-4) on 32-bit WASM heaps when flexible
    // chains fold and neighbor edge counts grow mid-optimization.
    if (ctx->dynamic_arena) {
      ::operator delete(ctx->dynamic_arena, std::align_val_t{64});
      ctx->dynamic_arena = nullptr;
      ctx->dynamic_cap_bytes = 0;
    }
    // Request 25% growth headroom (16-byte aligned) to avoid step-by-step
    // heap fragmentation as neighbor counts climb, falling back to exact
    // `peak` if the padded request exceeds available memory.
    std::size_t target = peak;
    if (peak <= (std::numeric_limits<std::size_t>::max() / 5u) * 4u) {
      const std::size_t padded = ((peak + (peak / 4u)) + 15u) & ~static_cast<std::size_t>(15u);
      if (padded >= peak) target = padded;
    }
    unsigned char* next = nullptr;
    if (target > peak) {
      next =
          static_cast<unsigned char*>(::operator new(target, std::align_val_t{64}, std::nothrow));
    }
    if (!next) {
      target = peak;
      next =
          static_cast<unsigned char*>(::operator new(target, std::align_val_t{64}, std::nothrow));
    }
    if (!next) {
      // Old arena was freed; invalidate all prepared layout metadata cleanly.
      std::fill(ctx->dyn_offsets.begin(), ctx->dyn_offsets.end(), 0);
      std::fill(ctx->dyn_nbytes.begin(), ctx->dyn_nbytes.end(), 0);
      ctx->dynamic_used_bytes = 0;
      ctx->prepared = false;
      return -4;
    }
    std::memset(next, 0, target);
    ctx->dynamic_arena = next;
    ctx->dynamic_cap_bytes = target;
  }
  ctx->sym_extents = std::move(next_extents);
  ctx->dyn_offsets = std::move(next_offsets);
  ctx->dyn_nbytes = std::move(next_nbytes);
  ctx->dynamic_used_bytes = peak;
  ctx->prepared = true;
  return 0;
}

}  // namespace generativeqc_tensor_cpu_resident
