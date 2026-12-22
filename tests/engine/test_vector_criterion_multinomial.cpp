// Marginal criterion gradient and Hessian against Richardson central differences
// for a 3-category multinomial model with correlated group effects.
#include "censored_fit.hpp"
#include "vector_fit_common.hpp"

#include <laplace/penalty/distrib_penalty.hpp>

#include <cmath>
#include <vector>

namespace {

using namespace vector_fit_test;

constexpr double bound_grad = 2e-9;
constexpr double bound_hess = 3e-11;

using mult_distribs = le::distrib_list<mult_t>;

}  // namespace

TEST_CASE("engine vector: multinomial marginal criterion gradient and Hessian with correlated group effects") {
  constexpr int K = 3;
  constexpr int trials = 20;
  constexpr int n = 240;
  constexpr int G = 8;
  engine_test::rng r(2026122251ULL);

  std::vector<double> one(n, 1.0), x(n), y(static_cast<std::size_t>(n) * K, 0.0), u0g(G), u1g(G);
  std::vector<int> group(n);
  for (int g = 0; g < G; ++g) {
    const double a = r.norm(), b = r.norm();
    u0g[static_cast<std::size_t>(g)] = 0.4 * a;
    u1g[static_cast<std::size_t>(g)] = 0.15 * a + 0.35 * b;
  }
  for (int i = 0; i < n; ++i) {
    const int g = i % G;
    group[static_cast<std::size_t>(i)] = g;
    x[static_cast<std::size_t>(i)] = r.unif() - 0.5;
    const double e0 = 0.2 + 0.6 * x[static_cast<std::size_t>(i)] + u0g[static_cast<std::size_t>(g)];
    const double e1 = -0.3 - 0.5 * x[static_cast<std::size_t>(i)] + u1g[static_cast<std::size_t>(g)];
    const double w0 = std::exp(e0), w1 = std::exp(e1), w2 = 1.0;
    const double sum = w0 + w1 + w2;
    const double p0 = w0 / sum, p1 = w1 / sum;
    for (int t = 0; t < trials; ++t) {
      const double u = r.unif();
      const int cat = u < p0 ? 0 : (u < p0 + p1 ? 1 : 2);
      y[static_cast<std::size_t>(i) * K + cat] += 1.0;
    }
  }

  le::row_model_spec s;
  s.n_predictors = 2;
  s.distrib = 0;
  s.response_dimension = K;
  s.y = y;
  s.n_global = 4;
  s.n_groups = G;
  s.group_width = 2;
  s.group = group;
  s.design = {
      le::design_column(0, one, 0), le::design_column(0, x, 1),
      le::design_column(1, one, 2), le::design_column(1, x, 3),
      le::design_group_effect(s, 0, one, 0),
      le::design_group_effect(s, 1, one, 1),
  };
  s.param_value = {0, 1};
  s.distrib_instance = le::make_row_distrib_instance(mult_t(K, static_cast<double>(trials)));
  const le::row_model m = le::build_row_model(s, 2, 8);

  log_chol S_prior;
  S_prior.dim = 2;
  S_prior.b = lb::log_cholesky_bijector{2};
  std::vector<std::vector<int>> reps;
  for (int g = 0; g < G; ++g) reps.push_back({s.n_global + 2 * g, s.n_global + 2 * g + 1});
  const std::vector<le::penalty_term> pen = {
      le::make_penalty_term(lpen::distrib_penalty<mvg1_t>{mvg1_t(S_prior)}, reps, {0, 1, 2})};
  const std::vector<le::penalty_hyperparameter> hyper = {{}, {}, {}};

  const std::vector<double> x0(static_cast<std::size_t>(m.n_coordinates()), 0.0);
  const std::vector<double> u0 = {-0.7, 0.1, -1.0};

  const auto c = censored_fit_test::check_criterion<mult_distribs>(m, pen, hyper, x0, u0, 1e-3);
  MESSAGE("multinomial correlated: grad err ", c.grad_err, " of ", c.grad_scale, ", hess err ", c.hess_err, " of ",
          c.hess_scale);
  CHECK(c.grad_err <= bound_grad * (1.0 + c.grad_scale));
  CHECK(c.hess_err <= bound_hess * (1.0 + c.hess_scale));
}
