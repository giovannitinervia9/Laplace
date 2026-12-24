// Models whose multinomial units have different numbers of trials (multinomial_distrib with size = 0): the same data
// under the law with one size, independent binomials, the expected information, and the marginal criterion.
#include "censored_fit.hpp"
#include "vector_fit_common.hpp"

#include <laplace/distrib/binomial.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <vector>

namespace {

using namespace vector_fit_test;

// Largest errors on gcc with 1, 2, 4, 6 and 12 threads: 0, 1.6e-16 and 1.6e-17; relative to 1 + the largest entry,
// 1.1e-11 for the gradient and 7.0e-13 for the Hessian.
constexpr double bound_same = 1e-14;
constexpr double bound_binomial = 1e-14;
constexpr double bound_information = 1e-14;
constexpr double bound_grad = 1e-10;
constexpr double bound_hess = 5e-12;

using mult_distribs = le::distrib_list<mult_t>;
using binomial_distribs = le::distrib_list<ld::binomial_distrib>;

// n units over K categories, unit i with size(i) trials: every log-ratio reads an intercept and x, and with G > 0
// groups an effect of its own.
le::row_model_spec units(int K, int n, int G, double law_size, const std::function<int(int)>& size, std::uint64_t seed) {
  engine_test::rng r(seed);
  const int P = K - 1;
  std::vector<double> one(n, 1.0), x(n), effect(static_cast<std::size_t>(std::max(G, 1)) * P, 0.0);
  if (G > 0)
    for (double& v : effect) v = 0.4 * r.norm();
  le::row_model_spec s;
  s.n_predictors = P;
  s.distrib = 0;
  s.response_dimension = K;
  s.y.assign(static_cast<std::size_t>(n) * K, 0.0);
  s.n_global = 2 * P;
  if (G > 0) s.n_groups = G, s.group_width = P, s.group.resize(n);
  std::vector<double> cumulated(K);
  for (int i = 0; i < n; ++i) {
    x[i] = r.unif() - 0.5;
    if (G > 0) s.group[i] = i % G;
    double sum = 1.0;
    for (int a = 0; a < P; ++a) {
      const double e = 0.2 - 0.5 * a + (0.6 - 1.1 * a) * x[i] + (G > 0 ? effect[(i % G) * P + a] : 0.0);
      cumulated[a] = std::exp(e);
      sum += cumulated[a];
    }
    for (int t = 0; t < size(i); ++t) {
      double u = r.unif() * sum;
      int a = 0;
      while (a < P && u >= cumulated[a]) u -= cumulated[a++];
      s.y[static_cast<std::size_t>(i) * K + a] += 1.0;
    }
  }
  for (int a = 0; a < P; ++a) {
    s.design.push_back(le::design_column(a, one, 2 * a));
    s.design.push_back(le::design_column(a, x, 2 * a + 1));
    s.param_value.push_back(a);
  }
  if (G > 0)
    for (int a = 0; a < P; ++a) s.design.push_back(le::design_group_effect(s, a, one, a));
  s.distrib_instance = le::make_row_distrib_instance(mult_t(K, law_size));
  return s;
}

double largest_difference(const std::vector<double>& a, const std::vector<double>& b) {
  REQUIRE(a.size() == b.size());
  double worst = 0.0, scale = 1.0;
  for (std::size_t j = 0; j < a.size(); ++j) {
    worst = std::max(worst, std::abs(a[j] - b[j]));
    scale = std::max(scale, std::abs(b[j]));
  }
  return worst / scale;
}

int mixed_size(int i) { return i == 17 ? 0 : 1 + (i * i) % 31; }

}  // namespace

TEST_CASE("engine vector: multinomial, the trials of each unit against one size") {
  const auto twenty = [](int) { return 20; };
  const le::row_model given = le::build_row_model(units(3, 200, 0, 20.0, twenty, 2026122401ULL), 2, 8);
  const le::row_model own = le::build_row_model(units(3, 200, 0, 0.0, twenty, 2026122401ULL), 2, 8);
  double va = 0.0, vb = 0.0;
  const std::vector<double> a = fit_from_data<mult_distribs>(given, va), b = fit_from_data<mult_distribs>(own, vb);
  const double err = std::max(largest_difference(b, a), std::abs(vb - va) / std::abs(va));
  MESSAGE("one size: largest relative difference ", err);
  CHECK(err <= bound_same);
}

TEST_CASE("engine vector: multinomial with 2 categories and different trials against the binomial") {
  constexpr int n = 200;
  const le::row_model_spec s = units(2, n, 0, 0.0, [](int i) { return 1 + (i * i) % 31; }, 2026122402ULL);
  le::row_model_spec b;
  b.n_predictors = 1;
  b.distrib = 0;
  b.n_global = 2;
  b.design = s.design;
  b.y.resize(n);
  std::vector<double> size(n);
  for (int i = 0; i < n; ++i) {
    b.y[i] = s.y[2 * i];
    size[i] = s.y[2 * i] + s.y[2 * i + 1];
  }
  b.data_column = {size};
  b.distrib_data = {0};
  b.nodes = {make_link_node(0, lb::scalar_bijector_map::logit)};
  b.param_value = {1};
  double vm = 0.0, vb = 0.0;
  const std::vector<double> em = fit_from_data<mult_distribs>(le::build_row_model(s, 1, 8), vm);
  const std::vector<double> eb = fit_from_data<binomial_distribs>(le::build_row_model(b, 1, 8), vb);
  const double err = std::max(largest_difference(em, eb), std::abs(vm - vb) / std::abs(vb));
  MESSAGE("against the binomial: largest relative difference ", err);
  CHECK(err <= bound_binomial);
}

TEST_CASE("engine vector: multinomial with different trials, the expected information is the observed one") {
  const le::row_model m = le::build_row_model(units(3, 40, 0, 0.0, mixed_size, 2026122403ULL), 2, 8);
  Kokkos::View<double*, le::row_model_view::mem> x("x", m.n_coordinates());
  Kokkos::deep_copy(x, 0.3);
  le::row_assembly observed, expected;
  le::assemble_row_model<mult_distribs>(m, x, le::row_quantity::observed_information, observed);
  le::assemble_row_model<mult_distribs>(m, x, le::row_quantity::expected_information, expected);
  double largest = 0.0;
  for (double v : observed.information) largest = std::max(largest, std::abs(v));
  CHECK(largest > 1.0);
  const double err = largest_difference(expected.information, observed.information);
  MESSAGE("expected against observed information: ", err, " of ", largest);
  CHECK(err <= bound_information);
}

TEST_CASE("engine vector: multinomial with different trials, marginal criterion gradient and Hessian") {
  constexpr int G = 8;
  const le::row_model_spec s = units(3, 40, G, 0.0, mixed_size, 2026122404ULL);
  const le::row_model m = le::build_row_model(s, 2, 8);
  log_chol prior;
  prior.dim = 2;
  prior.b = lb::log_cholesky_bijector{2};
  std::vector<std::vector<int>> effects;
  for (int g = 0; g < G; ++g) effects.push_back({s.n_global + 2 * g, s.n_global + 2 * g + 1});
  const std::vector<le::penalty_term> pen = {
      le::make_penalty_term(lpen::distrib_penalty<mvg1_t>{mvg1_t(prior)}, effects, {0, 1, 2})};
  const std::vector<le::penalty_hyperparameter> hyper = {{}, {}, {}};
  const std::vector<double> x0(static_cast<std::size_t>(m.n_coordinates()), 0.0);
  const auto c = censored_fit_test::check_criterion<mult_distribs>(m, pen, hyper, x0, {-0.7, 0.1, -1.0}, 1e-3);
  MESSAGE("criterion: gradient error ", c.grad_err, " of ", c.grad_scale, ", Hessian error ", c.hess_err, " of ",
          c.hess_scale);
  CHECK(c.grad_err <= bound_grad * (1.0 + c.grad_scale));
  CHECK(c.hess_err <= bound_hess * (1.0 + c.hess_scale));
}
