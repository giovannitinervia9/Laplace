// Time of the passes over units of a censored multivariate Gaussian (distrib/mv_censored.hpp), d = 4, and of one
// evaluation of the marginal criterion with its gradient and Hessian on a model with a random effect per group.
//
// Every unit has k censored components, k = 0 to 3. "bulk": right-censored or in an interval near the mean; "tail":
// right-censored 4 standard deviations above it (log Pr near -10 per component); "far": 8 (near -35), where the
// derivatives come from the cumulants of the truncated law at every k from 1 to 3. The passes are
// microseconds per unit, best of 3 after a warm-up: value, gradient, information, outer passes of order 3 and 4, moment
// pass of order 5 (the cubic correction). The criterion is evaluated at a fixed log standard deviation of the effect,
// inner fit included, from the coefficients of the evaluation before it; "mixed" has one unit in 20 in the tail.
//
//   engine_vector_censored [--kokkos-num-threads=n]

#include <laplace/bijector/log_cholesky.hpp>
#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/mv_censored.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/distrib/mvgaussian2.hpp>
#include <laplace/distrib/univariate_as_multivariate.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/engine/row_model.hpp>
#include <laplace/pdmat/unstructured.hpp>
#include <laplace/penalty/distrib_penalty.hpp>
#include <laplace/penalty/independent_product_penalty.hpp>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace ld = laplace::distrib;
namespace lb = laplace::bijector;
namespace lo = laplace::optimizers;
using log_chol = laplace::pdmat::unstructured_pdmat<lb::log_cholesky_bijector>;
using cov_law = ld::mv_censored_distrib<ld::mvgaussian1_distrib<log_chol>>;
using prec_law = ld::mv_censored_distrib<ld::mvgaussian2_distrib<log_chol>>;
using mem = le::row_model_view::mem;

constexpr int d = 4, P = 14, groups = 20;

// An intercept per parameter, and an effect per group on the mean of the first component. tail_every: one unit in that
// many has its censored components tail_at standard deviations above the mean (0: none).
template <class D>
le::row_model make_model(int n, int k, int tail_every, double tail_at, const D& law) {
  std::mt19937_64 rng(20261223);
  std::normal_distribution<double> z;
  le::row_model_spec s;
  s.n_predictors = P;
  s.n_global = P;
  s.response_dimension = d;
  s.y.resize(static_cast<std::size_t>(n) * d);
  s.n_groups = groups;
  s.group_width = 1;
  s.group.resize(n);
  s.data_column.assign(d, std::vector<double>(n));
  std::vector<double> effect(groups);
  for (double& e : effect) e = 0.5 * z(rng);
  for (int i = 0; i < n; ++i) {
    s.group[i] = i % groups;
    const double common = z(rng);
    const bool tail = tail_every > 0 && i % tail_every == 0;
    for (int j = 0; j < d; ++j) {
      double lower = 0.5 * common + std::sqrt(0.75) * z(rng) + (j == 0 ? effect[i % groups] : 0.0), upper = lower;
      const int q = (j + i) % d;
      if (q < k) {
        if (tail) lower = tail_at + 0.1 * std::fabs(z(rng)), upper = std::numeric_limits<double>::infinity();
        else if (q == 1) lower -= 0.4, upper += 0.5;
        else lower -= 0.5, upper = std::numeric_limits<double>::infinity();
      }
      s.y[static_cast<std::size_t>(i) * d + j] = lower;
      s.data_column[j][i] = upper;
    }
  }
  const std::vector<double> one(n, 1.0);
  for (int r = 0; r < P; ++r) {
    s.design.push_back(le::design_column(r, one, r));
    s.param_value.push_back(r);
  }
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  for (int j = 0; j < d; ++j) s.distrib_data.push_back(j);
  s.distrib_instance = le::make_row_distrib_instance(law);
  return le::build_row_model(s, P);
}

template <class F>
double best_us_per_unit(int n, F&& f) {
  f();
  double best = 1e300;
  for (int rep = 0; rep < 3; ++rep) {
    Kokkos::fence();
    const auto t0 = std::chrono::steady_clock::now();
    f();
    Kokkos::fence();
    best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  return 1e6 * best / n;
}

template <class D>
void passes(const char* name, const D& law, int n, int k, int tail) {
  const le::row_model m = make_model(n, k, tail ? 1 : 0, 4.0 * tail, law);
  const int N = m.n_coordinates(), I = m.view.information_size;
  Kokkos::View<double*, mem> x("x", N), Hi("Hi", I), kappa("kappa", 27);
  Kokkos::View<double**, Kokkos::LayoutLeft, mem> V("V", N, 1), W("W", N, 6);
  Kokkos::deep_copy(Hi, 0.01);
  Kokkos::deep_copy(V, 0.3);
  Kokkos::deep_copy(W, 0.2);
  Kokkos::deep_copy(kappa, 0.1);
  const le::outer_pass_layout l3{N, 0, I}, l4{N, 1, I}, l5{N, 2, I};
  le::row_model_view::dview a0("a0", 1), a1("a1", 1 + N), a2("a2", 1 + N + I), a3("a3", l3.size(3)), a4("a4", l4.size(4)),
      a5("a5", l5.size(5) + N);
  using Q = le::row_quantity;
  std::printf("%-12s %d %-4s", name, k, tail == 0 ? "bulk" : tail == 1 ? "tail" : "far");
  std::printf(" %9.2f", best_us_per_unit(n, [&] { le::assemble_vector_rows<D, Q::value>(m.view, law, x, a0); }));
  std::printf(" %9.2f", best_us_per_unit(n, [&] { le::assemble_vector_rows<D, Q::gradient>(m.view, law, x, a1); }));
  std::printf(" %9.2f",
              best_us_per_unit(n, [&] { le::assemble_vector_rows<D, Q::observed_information>(m.view, law, x, a2); }));
  std::printf(" %9.2f", best_us_per_unit(n, [&] { le::assemble_vector_outer_rows<D, 3>(m.view, law, x, Hi, V, 0, a3); }));
  std::printf(" %9.2f", best_us_per_unit(n, [&] { le::assemble_vector_outer_rows<D, 4>(m.view, law, x, Hi, V, 1, a4); }));
  std::printf(" %9.2f\n", best_us_per_unit(n, [&] {
                le::assemble_vector_cumulant_rows<D, 5>(m.view, law, x, Hi, W, 2, 3, kappa, a5);
              }));
  std::fflush(stdout);
}

template <class D>
void criterion(const char* name, const D& law, int n, int k, bool mixed) {
  const le::row_model m = make_model(n, k, mixed ? 20 : 0, 4.0, law);
  std::vector<std::vector<int>> reps;
  for (int g = 0; g < groups; ++g) reps.push_back({P + g});
  using effect_law = ld::univariate_as_multivariate<ld::gaussian1_distrib>;
  const laplace::penalty::distrib_penalty<effect_law> p{effect_law(ld::gaussian1_distrib{})};
  const std::vector<le::penalty_term> pen = {le::make_penalty_term(p, reps, {0}, {1.0})};
  le::laplace_marginal_criterion<le::distrib_list<D>> c(
      m, pen, {le::penalty_hyperparameter{lb::scalar_bijector{lb::scalar_bijector_map::log}}}, {}, {},
      std::vector<double>(m.n_coordinates(), 0.0));
  lo::optimizer_vector u("u", 1), g("g", 1);
  lo::dense_curvature_matrix H("H", 1, 1);
  u(0) = -0.7;
  c.value(u);
  double best = 1e300;
  for (int rep = 0; rep < 3; ++rep) {
    u(0) += 0.05;
    const auto t0 = std::chrono::steady_clock::now();
    c.value_gradient_curvature(u, g, H);
    best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  std::printf("%-12s %d %-5s %10.2f ms  %9.2f us per unit\n", name, k, mixed ? "mixed" : "bulk", 1e3 * best,
              1e6 * best / n);
  std::fflush(stdout);
}

template <class D>
void run(const char* name, const D& law, bool outer) {
  for (int k = 0; k <= 3; ++k)
    for (int tail = 0; tail <= (k == 0 ? 0 : outer ? 1 : 2); ++tail) {
      if (outer) criterion(name, law, 1000, k, tail == 1);
      else passes(name, law, k == 3 ? 64 : 512, k, tail);
    }
}

}  // namespace

int main(int argc, char** argv) {
  Kokkos::ScopeGuard kokkos(argc, argv);
  std::printf("%s, concurrency %d\n", Kokkos::DefaultExecutionSpace::name(), Kokkos::DefaultExecutionSpace().concurrency());
  const cov_law cov{ld::mvgaussian1_distrib<log_chol>{log_chol(d)}};
  const prec_law prec{ld::mvgaussian2_distrib<log_chol>{log_chol(d)}};
  std::printf("us per unit\n%-12s k      %9s %9s %9s %9s %9s %9s\n", "law", "value", "gradient", "inform.", "outer3",
              "outer4", "moment5");
  run("mvgaussian1", cov, false);
  run("mvgaussian2", prec, false);
  std::printf("criterion with gradient and Hessian, n = 1000, %d groups\n", groups);
  run("mvgaussian1", cov, true);
  run("mvgaussian2", prec, true);
  return 0;
}
