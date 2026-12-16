// Speed of laplace::math::matrix_power and matrix_power_dk
// (include/laplace/math/matrix_power.hpp) compared against
// laplace::bijector::matrix_log_bijector::forward and forward_dk: ns per call
// on one host thread (Serial) and on the default execution space (OpenMP or
// CUDA). Each call has its own row of a scratch View in the space's memory.
#include "measure.hpp"

#include <laplace/bijector/matrix_log.hpp>
#include <laplace/math/matrix_power.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

namespace lm = laplace::math;
namespace lb = laplace::bijector;

constexpr int max_p = 4;
constexpr int max_n = max_p * (max_p + 1) / 2;
constexpr int calls = 2000;

void make_base_matrix(int p, double* a0) {
  const double lam[4] = {1.0, 2.5, 6.25, 15.625};
  double Q[max_p * max_p] = {};
  for (int i = 0; i < p; ++i) Q[i * p + i] = 1.0;
  int rot = 0;
  for (int i = 0; i < p; ++i)
    for (int j = i + 1; j < p; ++j) {
      const double ang = 0.3 + 0.4 * rot++;
      const double c = std::cos(ang), s = std::sin(ang);
      for (int k = 0; k < p; ++k) {
        const double qki = Q[k * p + i], qkj = Q[k * p + j];
        Q[k * p + i] = c * qki - s * qkj;
        Q[k * p + j] = s * qki + c * qkj;
      }
    }
  for (int k = 0; k < max_n; ++k) a0[k] = 0.0;
  for (int i = 0; i < p; ++i)
    for (int j = 0; j <= i; ++j) {
      double s = 0.0;
      for (int k = 0; k < p; ++k) s += Q[i * p + k] * lam[k] * Q[j * p + k];
      a0[lm::detail_matrix_taylor::packed(i, j)] = s;
    }
}

template <int K>
struct BenchPower {
  int p;
  double d;
  double a0[max_n];
  int idx[K > 0 ? K : 1];

  KOKKOS_INLINE_FUNCTION double operator()(double x, double* w) const {
    const int n = p * (p + 1) / 2;
    double in[max_n], out[max_n];
    for (int k = 0; k < n; ++k) in[k] = a0[k], out[k] = 0.0;
    for (int i = 0; i < p; ++i) in[i * (i + 3) / 2] += 1e-3 * x;
    if constexpr (K == 0) {
      lm::matrix_power(p, d, in, out, w);
    } else {
      lm::matrix_power_dk<K>(p, d, in, idx, out, w);
    }
    double s = 0.0;
    for (int k = 0; k < n; ++k) s += out[k];
    return s;
  }
};

template <int K>
struct BenchLog {
  lb::matrix_log_bijector b;
  double a0[max_n];
  int idx[K > 0 ? K : 1];

  KOKKOS_INLINE_FUNCTION double operator()(double x, double* w) const {
    const int n = b.value_size();
    double in[max_n], out[max_n];
    for (int k = 0; k < n; ++k) in[k] = a0[k], out[k] = 0.0;
    for (int i = 0; i < b.dim; ++i) in[i * (i + 3) / 2] += 1e-3 * x;
    if constexpr (K == 0) {
      b.forward(in, out, w);
    } else {
      b.template forward_dk<K>(in, idx, out, w);
    }
    double s = 0.0;
    for (int k = 0; k < n; ++k) s += out[k];
    return s;
  }
};

// best of reps, ns per call
template <class Space, class F>
double time_calls(const F& f, const std::vector<double>& xs, int scratch, int reps) {
  using Mem = typename Space::memory_space;
  Kokkos::View<double*, Mem> x("x", xs.size());
  Kokkos::View<double**, Kokkos::LayoutRight, Mem> w("w", xs.size(), scratch);
  auto hx = Kokkos::create_mirror_view(x);
  for (std::size_t i = 0; i < xs.size(); ++i) hx(i) = xs[i];
  Kokkos::deep_copy(x, hx);
  double best = 1e300;
  for (int r = 0; r < reps; ++r) {
    double sum = 0.0;
    Kokkos::fence();
    const auto t0 = std::chrono::steady_clock::now();
    Kokkos::parallel_reduce(
        "time", Kokkos::RangePolicy<Space>(0, xs.size()),
        KOKKOS_LAMBDA(const std::size_t i, double& acc) { acc += f(x(i), &w(i, 0)); }, sum);
    Kokkos::fence();
    best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    if (sum == 12345.678) std::printf(" ");  // keep the sum alive
  }
  return best * 1e9 / double(xs.size());
}

template <class Space, int K>
void bench_row(int p, double d, const double* a0, bool mixed, const std::vector<double>& xs, int reps) {
  const int n = p * (p + 1) / 2;
  BenchPower<K> fp{p, d, {}, {}};
  BenchLog<K> fl{lb::matrix_log_bijector(p), {}, {}};
  for (int k = 0; k < max_n; ++k) fp.a0[k] = fl.a0[k] = a0[k];
  if constexpr (K > 0) {
    for (int k = 0; k < K; ++k) {
      const int c = mixed ? (k < n ? k : n - 1) : 0;
      fp.idx[k] = fl.idx[k] = c;
    }
  }
  const double tp = time_calls<Space>(fp, xs, lm::matrix_power_scratch(p), reps);
  const double tl = time_calls<Space>(fl, xs, lb::matrix_log_bijector(p).scratch_size(), reps);
  const char* label = K == 0 ? "-" : (mixed ? "mixed" : "pure");
  std::printf("%d  %d  %-5s  %15.2f  %21.2f  %5.2f\n", p, K, label, tp, tl, tp / tl);
}

template <class Space>
void run_space(const char* name, const std::vector<double>& xs, int reps) {
  std::printf("# %s\n", name);
  std::printf("p  K  tuple  matrix_power_ns  matrix_log_forward_ns  ratio\n");
  constexpr double d = 0.37;
  for (int p : {2, 3, 4}) {
    double a0[max_n];
    make_base_matrix(p, a0);
    bench_row<Space, 0>(p, d, a0, false, xs, reps);
    bench_row<Space, 1>(p, d, a0, false, xs, reps);
    bench_row<Space, 2>(p, d, a0, false, xs, reps);
    bench_row<Space, 2>(p, d, a0, true, xs, reps);
    bench_row<Space, 3>(p, d, a0, false, xs, reps);
    bench_row<Space, 3>(p, d, a0, true, xs, reps);
    bench_row<Space, 4>(p, d, a0, false, xs, reps);
    bench_row<Space, 4>(p, d, a0, true, xs, reps);
    bench_row<Space, 6>(p, d, a0, false, xs, reps);
  }
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  {
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> u(-3.0, 3.0);
    std::vector<double> xs(calls);
    for (double& x : xs) x = u(rng);
    run_space<bench::HostOne>("Serial (1 thread)", xs, 3);
    run_space<bench::Exec>(bench::Exec::name(), xs, 5);
  }
  Kokkos::finalize();
}
