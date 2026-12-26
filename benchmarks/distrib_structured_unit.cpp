// Speed of the unit kernels of the multivariate Gaussian, Student t and power exponential over D R D (D diagonal, R a
// correlation) and of the Student t and power exponential over other matrix structures, in ns per unit on one thread
// of the host (best of 5 repetitions of at least 0.05 s):
//   kernel  the kernel of the structure;
//   map     pdmat::log_cholesky_map::fill() alone, on the structure the kernel maps;
//   lc      the kernel of the same law over log-Cholesky coordinates;
//   block   the general block kernel, at order 4 up to d = 4 (every d with --all).
// Order 2 is value, gradient and Hessian; order 3 the contraction with M; order 4 the
// contractions with M and two directions.
//
//   distrib_structured_unit [--all] [--kokkos-num-threads=1]
#include <laplace/bijector/matrix_log.hpp>
#include <laplace/distrib/multivariate_unit.hpp>
#include <laplace/distrib/mvpowerexp1.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/pdmat/diagonal.hpp>
#include <laplace/pdmat/factor_analytic.hpp>
#include <laplace/pdmat/log_cholesky_map.hpp>
#include <laplace/pdmat/unit_diagonal_scaled.hpp>
#include <laplace/pdmat/unstructured.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
using log_chol = lp::unstructured_pdmat<laplace::bijector::log_cholesky_bijector>;
using matrix_log = lp::unstructured_pdmat<laplace::bijector::matrix_log_bijector>;
using corr = lp::unstructured_corr_pdmat;
template <class R>
using scaled = lp::unit_diagonal_scaled_pdmat<R>;

double sink = 0.0;

std::vector<double> zeros(long long n) { return std::vector<double>(static_cast<std::size_t>(n), 0.0); }

template <class F>
double best_ns(int n, F&& unit) {
  double best = 1e300;
  for (int rep = 0; rep < 5; ++rep) {
    long long count = 0;
    double elapsed = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    do {
      for (int i = 0; i < n; ++i) unit(i);
      count += n;
      elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    } while (elapsed < 0.05);
    best = std::min(best, elapsed * 1e9 / static_cast<double>(count));
  }
  return best;
}

template <class Kernel>
double time_kernel(const Kernel& kern, int d, bool has_shape, int order, double shape_scale = 1.0) {
  constexpr int n = 16;
  const int A = order == 4 ? 2 : 0;
  const int P = kern.param_size();
  std::mt19937_64 rng(7);
  std::normal_distribution<double> nd(0.0, 1.0);
  auto y = zeros(n * d), par = zeros(n * P), M = zeros(P * P), xi = zeros(2 * P);
  for (double& v : y) v = nd(rng);
  for (int i = 0; i < n; ++i) {
    for (int k = 0; k < P; ++k) par[i * P + k] = (k < d ? 1.0 : 0.2) * nd(rng);
    if (has_shape) par[i * P + P - 1] = 6.0 * shape_scale;
  }
  for (int p = 0; p < P; ++p) {
    for (int q = p; q < P; ++q) M[p * P + q] = M[q * P + p] = nd(rng);
  }
  for (double& v : xi) v = nd(rng);
  auto w = zeros(kern.scratch_size(order, A)), g = zeros(P), H = zeros(P * P), C = zeros(2 * P * P), nab = zeros(3);
  return best_ns(n, [&](int i) {
    auto u = kern.prepare(y.data() + i * d, par.data() + i * P, order, A, w.data());
    if (order == 2) {
      sink += kern.value(u);
      kern.d1(u, g.data());
      kern.d2(u, H.data());
      sink += g[0] + H[0];
    } else {
      kern.set_directions(u, A > 0 ? xi.data() : nullptr);
      kern.d3_contracted(u, M.data(), g.data(), A > 0 ? C.data() : nullptr);
      sink += g[0];
      if (A > 0) {
        kern.d4_contracted(u, M.data(), nab.data());
        sink += nab[0];
      }
    }
  });
}

template <class S>
double time_map(const S& s, int order) {
  const lp::log_cholesky_map<S> map(s);
  auto eta = zeros(map.cols()), table = zeros(map.table_size(order)), w = zeros(map.scratch_size(order));
  for (std::size_t k = 0; k < eta.size(); ++k) eta[k] = 0.25 * std::sin(static_cast<double>(k + 1));
  return best_ns(4, [&](int) {
    map.fill(eta.data(), order, table.data(), w.data());
    sink += table[0] + table.back();
  });
}

// mapped is the structure whose map the kernel fills: S itself, or R for D R D.
template <template <class> class Law, class S, class T>
void run(const char* law, const char* name, const S& s, const T& mapped, bool has_shape, bool all,
         double shape_scale = 1.0) {
  const int d = s.dim;
  const Law<S> l(s);
  const Law<log_chol> lc{log_chol(d)};
  const ld::mv_unit_kernel<Law<S>> kern(l);
  const ld::mv_unit_kernel<Law<log_chol>> lc_kern(lc);
  const ld::mv_unit_block_kernel<Law<S>> block{l};
  for (int order : {2, 3, 4}) {
    const double t = time_kernel(kern, d, has_shape, order, shape_scale);
    const double m = time_map(mapped, order);
    const double c = time_kernel(lc_kern, d, has_shape, order, shape_scale);
    std::printf("%-9s %-11s %2d %3d | %12.0f %12.0f %5.1f%% %11.0f ", law, name, d, order, t, m, 100.0 * m / t, c);
    if (order < 4 || d <= 4 || all) {
      const double b = time_kernel(block, d, has_shape, order, shape_scale);
      std::printf("%13.0f %7.2f\n", b, b / t);
    } else {
      std::printf("%13s %7s\n", "-", "-");
    }
    std::fflush(stdout);
  }
}

int main(int argc, char** argv) {
  Kokkos::initialize(argc, argv);
  {
    bool all = false;
    for (int i = 1; i < argc; ++i) all = all || std::strcmp(argv[i], "--all") == 0;
    std::printf("%-9s %-11s %2s %3s | %12s %12s %6s %11s %13s %7s\n", "law", "structure", "d", "ord", "kernel", "map",
                "map%", "lc", "block", "ratio");
    for (int d : {2, 4, 6, 8}) {
      const lp::ar1_pdmat ar(d);
      const corr r(d);
      const lp::diagonal_pdmat diag(d);
      const lp::factor_analytic_pdmat fa(d, 1);
      run<ld::mvgaussian1_distrib>("gaussian", "scaled_ar1", scaled<lp::ar1_pdmat>(ar), ar, false, all);
      run<ld::mvgaussian1_distrib>("gaussian", "scaled_corr", scaled<corr>(r), r, false, all);
      run<ld::mvgaussian2_distrib>("precision", "scaled_corr", scaled<corr>(r), r, false, all);
      run<ld::mvstudent_t1_distrib>("student_t", "scaled_corr", scaled<corr>(r), r, true, all);
      run<ld::mvpowerexp1_distrib>("powerexp", "scaled_corr", scaled<corr>(r), r, true, all, 0.25);
      run<ld::mvstudent_t1_distrib>("student_t", "diagonal", diag, diag, true, all);
      run<ld::mvpowerexp1_distrib>("powerexp", "diagonal", diag, diag, true, all, 0.25);
      run<ld::mvstudent_t1_distrib>("student_t", "factor1", fa, fa, true, all);
      run<ld::mvpowerexp1_distrib>("powerexp", "factor1", fa, fa, true, all, 0.25);
      if (d <= 4) run<ld::mvstudent_t1_distrib>("student_t", "matrix_log", matrix_log(d), matrix_log(d), true, all);
      if (d <= 4) run<ld::mvpowerexp1_distrib>("powerexp", "matrix_log", matrix_log(d), matrix_log(d), true, all, 0.25);
    }
    if (sink == 12345.6789) std::printf("%g\n", sink);
  }
  Kokkos::finalize();
  return 0;
}
