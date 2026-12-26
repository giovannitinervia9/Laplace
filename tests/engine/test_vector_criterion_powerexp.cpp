// Marginal criterion gradient and Hessian against Richardson central differences
// for mvpowerexp1 with correlated group effects.
#include "censored_fit.hpp"
#include "vector_fit_common.hpp"

#include <laplace/distrib/mvpowerexp1.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include <cmath>
#include <numbers>
#include <vector>

namespace {

using namespace vector_fit_test;

constexpr double bound_grad = 1e-9;
constexpr double bound_hess = 5e-12;

using mvpe1_t = ld::mvpowerexp1_distrib<log_chol>;
using powerexp_distribs = le::distrib_list<mvpe1_t>;

}  // namespace

TEST_CASE("engine vector: power exponential marginal criterion gradient and Hessian with correlated group effects") {
  constexpr int n = 240;
  constexpr int G = 8;
  engine_test::rng r(2026122631ULL);

  std::vector<double> one(n, 1.0), x(n), y(static_cast<std::size_t>(n) * 2), u0g(G), u1g(G);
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
    const double l00 = std::exp(-0.2 + 0.25 * x[static_cast<std::size_t>(i)]);
    const double l10 = 0.2 - 0.15 * x[static_cast<std::size_t>(i)];
    const double l11 = std::exp(-0.3 - 0.2 * x[static_cast<std::size_t>(i)]);
    const double a = 2.0 * std::numbers::pi * r.unif();
    const double t = r.gamma(5.0 / 3.0) * std::pow(r.unif(), 1.5);  // gamma with shape 2 / 3
    const double s = std::pow(2.0 * t, 1.0 / 3.0);
    const double e0 = s * std::cos(a);
    const double e1 = s * std::sin(a);
    y[static_cast<std::size_t>(i) * 2] =
        0.3 + 0.5 * x[static_cast<std::size_t>(i)] + u0g[static_cast<std::size_t>(g)] + l00 * e0;
    y[static_cast<std::size_t>(i) * 2 + 1] =
        -0.2 + 0.4 * x[static_cast<std::size_t>(i)] + u1g[static_cast<std::size_t>(g)] + l10 * e0 + l11 * e1;
  }

  le::row_model_spec s;
  s.n_predictors = 6;
  s.distrib = 0;
  s.response_dimension = 2;
  s.y = y;
  s.n_global = 11;
  s.n_groups = G;
  s.group_width = 2;
  s.group = group;
  for (int p = 0; p < 5; ++p) {
    s.design.push_back(le::design_column(p, one, 2 * p));
    s.design.push_back(le::design_column(p, x, 2 * p + 1));
  }
  s.design.push_back(le::design_column(5, one, 10));
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.design.push_back(le::design_group_effect(s, 1, one, 1));
  s.nodes = {make_link_node(5, lb::scalar_bijector_map::log)};
  s.param_value = {0, 1, 2, 3, 4, 6};
  s.distrib_instance = le::make_row_distrib_instance(mvpe1_t(log_chol(2)));
  const le::row_model m = le::build_row_model(s, 6, 8);

  log_chol S_prior;
  S_prior.dim = 2;
  S_prior.b = lb::log_cholesky_bijector{2};
  std::vector<std::vector<int>> reps;
  for (int g = 0; g < G; ++g) reps.push_back({s.n_global + 2 * g, s.n_global + 2 * g + 1});
  const std::vector<le::penalty_term> pen = {
      le::make_penalty_term(lpen::distrib_penalty<mvg1_t>{mvg1_t(S_prior)}, reps, {0, 1, 2})};
  const std::vector<le::penalty_hyperparameter> hyper = {{}, {}, {}};

  // The start is the truth without the group effects.
  std::vector<double> x0 = {0.3, 0.5, -0.2, 0.4, -0.2, 0.25, 0.2, -0.15, -0.3, -0.2, std::log(1.5)};
  x0.resize(static_cast<std::size_t>(m.n_coordinates()), 0.0);
  const std::vector<double> u0 = {-0.7, 0.1, -1.0};

  const auto c = censored_fit_test::check_criterion<powerexp_distribs>(m, pen, hyper, x0, u0, 1e-3);
  MESSAGE("mvpowerexp1 correlated: grad err ", c.grad_err, " of ", c.grad_scale, ", hess err ", c.hess_err, " of ",
          c.hess_scale);
  CHECK(c.grad_err <= bound_grad * (1.0 + c.grad_scale));
  CHECK(c.hess_err <= bound_hess * (1.0 + c.hess_scale));
}
