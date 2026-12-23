// Marginal criterion gradient and Hessian against Richardson central differences
// for mvgaussian1 and mvgaussian2 with correlated and shared group effects.
#include "censored_fit.hpp"
#include "vector_fit_common.hpp"

#include <laplace/penalty/distrib_penalty.hpp>

#include <cmath>
#include <string>
#include <vector>

namespace {

using namespace vector_fit_test;

constexpr double bound_grad = 2e-9;
constexpr double bound_hess = 3e-11;

using gauss_distribs = le::distrib_list<mvg1_t, mvg2_t>;

void simulate_gaussian_data(int n, int G, std::uint64_t seed, std::vector<double>& y, std::vector<double>& x,
                            std::vector<int>& group) {
  engine_test::rng r(seed);
  x.resize(static_cast<std::size_t>(n));
  group.resize(static_cast<std::size_t>(n));
  y.resize(static_cast<std::size_t>(n) * 2);
  std::vector<double> u0(static_cast<std::size_t>(G)), u1(static_cast<std::size_t>(G));
  for (int g = 0; g < G; ++g) {
    const double a = r.norm(), b = r.norm();
    u0[static_cast<std::size_t>(g)] = 0.4 * a;
    u1[static_cast<std::size_t>(g)] = 0.15 * a + 0.35 * b;
  }
  for (int i = 0; i < n; ++i) {
    const int g = i % G;
    group[static_cast<std::size_t>(i)] = g;
    x[static_cast<std::size_t>(i)] = r.unif() - 0.5;
    const double l00 = std::exp(-0.2 + 0.3 * x[static_cast<std::size_t>(i)]);
    const double l10 = 0.25 - 0.2 * x[static_cast<std::size_t>(i)];
    const double l11 = std::exp(-0.3 - 0.25 * x[static_cast<std::size_t>(i)]);
    const double z0 = r.norm(), z1 = r.norm();
    y[static_cast<std::size_t>(i) * 2] = 0.4 + 0.6 * x[static_cast<std::size_t>(i)] + u0[static_cast<std::size_t>(g)] + l00 * z0;
    y[static_cast<std::size_t>(i) * 2 + 1] = -0.3 + 0.5 * x[static_cast<std::size_t>(i)] + u1[static_cast<std::size_t>(g)] + l10 * z0 + l11 * z1;
  }
}

template <class D>
void run_correlated_case(const std::string& label, int distrib_index, bool missing = false) {
  constexpr int n = 240;
  constexpr int G = 8;
  std::vector<double> y, x;
  std::vector<int> group;
  simulate_gaussian_data(n, G, 2026122231ULL, y, x, group);
  if (missing)  // by i mod 5, unit i misses the first component, the second, both or none
    for (int i = 0; i < n; ++i) {
      if (i % 5 == 1 || i % 5 == 3) y[2 * i] = std::nan("");
      if (i % 5 == 2 || i % 5 == 3) y[2 * i + 1] = std::nan("");
    }
  const std::vector<double> one(n, 1.0);

  le::row_model_spec s;
  s.n_predictors = 5;
  s.distrib = distrib_index;
  s.response_dimension = 2;
  s.y = y;
  s.n_global = 10;
  s.n_groups = G;
  s.group_width = 2;
  s.group = group;
  for (int r = 0; r < 5; ++r) {
    s.design.push_back(le::design_column(r, one, 2 * r));
    s.design.push_back(le::design_column(r, x, 2 * r + 1));
  }
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.design.push_back(le::design_group_effect(s, 1, one, 1));
  s.param_value = {0, 1, 2, 3, 4};
  s.distrib_instance = le::make_row_distrib_instance(D(log_chol(2)));
  const le::row_model m = le::build_row_model(s, 5, 8);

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

  const auto c = censored_fit_test::check_criterion<gauss_distribs>(m, pen, hyper, x0, u0, 1e-3);
  MESSAGE(label, ": grad err ", c.grad_err, " of ", c.grad_scale, ", hess err ", c.hess_err, " of ", c.hess_scale);
  CHECK(c.grad_err <= bound_grad * (1.0 + c.grad_scale));
  CHECK(c.hess_err <= bound_hess * (1.0 + c.hess_scale));
}

template <class D>
void run_shared_case(const std::string& label, int distrib_index) {
  constexpr int n = 240;
  constexpr int G = 8;
  std::vector<double> y, x;
  std::vector<int> group;
  simulate_gaussian_data(n, G, 2026122232ULL, y, x, group);
  const std::vector<double> one(n, 1.0);

  le::row_model_spec s;
  s.n_predictors = 5;
  s.distrib = distrib_index;
  s.response_dimension = 2;
  s.y = y;
  s.n_global = 10;
  s.n_groups = G;
  s.group_width = 1;
  s.group = group;
  for (int r = 0; r < 5; ++r) {
    s.design.push_back(le::design_column(r, one, 2 * r));
    s.design.push_back(le::design_column(r, x, 2 * r + 1));
  }
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.design.push_back(le::design_group_effect(s, 1, one, 0));
  s.design.push_back(le::design_group_effect(s, 2, one, 0));
  s.param_value = {0, 1, 2, 3, 4};
  s.distrib_instance = le::make_row_distrib_instance(D(log_chol(2)));
  const le::row_model m = le::build_row_model(s, 5, 8);

  const std::vector<le::penalty_term> pen = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{engine_test::log_link()}};
  const std::vector<double> x0(static_cast<std::size_t>(m.n_coordinates()), 0.0);
  const std::vector<double> u0 = {std::log(0.4)};

  const auto c = censored_fit_test::check_criterion<gauss_distribs>(m, pen, hyper, x0, u0, 1e-3);
  MESSAGE(label, ": grad err ", c.grad_err, " of ", c.grad_scale, ", hess err ", c.hess_err, " of ", c.hess_scale);
  CHECK(c.grad_err <= bound_grad * (1.0 + c.grad_scale));
  CHECK(c.hess_err <= bound_hess * (1.0 + c.hess_scale));
}

}  // namespace

TEST_CASE("engine vector: Gaussian marginal criterion gradient and Hessian with correlated group effects") {
  run_correlated_case<mvg1_t>("mvgaussian1 correlated", 0);
  run_correlated_case<mvg2_t>("mvgaussian2 correlated", 1);
}

TEST_CASE("engine vector: Gaussian marginal criterion gradient and Hessian with missing components") {
  run_correlated_case<mvg1_t>("mvgaussian1 missing", 0, true);
  run_correlated_case<mvg2_t>("mvgaussian2 missing", 1, true);
}

TEST_CASE("engine vector: Gaussian marginal criterion gradient and Hessian with a shared group effect") {
  run_shared_case<mvg1_t>("mvgaussian1 shared", 0);
  run_shared_case<mvg2_t>("mvgaussian2 shared", 1);
}
