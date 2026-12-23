// Marginal criterion gradient and Hessian against Richardson central differences
// for elliptical_copula_distrib with gamma1 and weibull margins, with correlated
// group intercepts and with a single shared group intercept.
#include <doctest/doctest.h>

#include <laplace/bijector/log_cholesky.hpp>
#include <laplace/bijector/scalar.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include "copula_instances.hpp"
#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
namespace lb = laplace::bijector;
namespace lpen = laplace::penalty;

using copula_test_inst::copula_law;
using copula_test_inst::corr;
using log_chol = lp::unstructured_pdmat<lb::log_cholesky_bijector>;
using prior_mvg1 = ld::mvgaussian1_distrib<log_chol>;

using copula_list = le::distrib_list<copula_law>;

constexpr double bound_grad = 1e-9;
constexpr double bound_hess = 1e-9;

lo::optimizer_vector to_vec(const std::vector<double>& v) {
  lo::optimizer_vector x("v", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

lo::newton_optimizer<> tight_newton() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
}

le::pointwise_node make_log_link(int input) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::link;
  nd.input[0] = input;
  nd.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
  return nd;
}

struct derivative_check {
  double grad_err = 0.0;
  double grad_scale = 0.0;
  double hess_err = 0.0;
  double hess_scale = 0.0;
};

derivative_check check_criterion(const le::row_model& m, const std::vector<le::penalty_term>& pen,
                                 const std::vector<le::penalty_hyperparameter>& hyper, const std::vector<double>& x0,
                                 const std::vector<double>& u0, double h) {
  std::vector<double> nat(hyper.size());
  for (std::size_t a = 0; a < hyper.size(); ++a) nat[a] = hyper[a].map.inverse(u0[a]);
  le::row_model_objective<copula_list, lo::sparse_curvature_matrix> pre(m, pen, nat, le::row_curvature::observed);
  const auto pre_rep = le::fit_inner(pre, to_vec(x0), tight_newton());
  REQUIRE(lo::optimizer_succeeded(pre_rep.optimizer.status));
  std::vector<double> xstart(static_cast<std::size_t>(m.n_coordinates()));
  for (int j = 0; j < m.n_coordinates(); ++j) xstart[static_cast<std::size_t>(j)] = pre_rep.optimizer.point(j);

  le::laplace_marginal_criterion<copula_list> crit(m, pen, hyper, {}, {}, xstart, tight_newton());
  const int A = crit.n_outer();
  REQUIRE(A == static_cast<int>(u0.size()));
  lo::optimizer_vector g("g", A);
  lo::dense_curvature_matrix H("H", A, A);
  const double v0 = crit.value_gradient_curvature(to_vec(u0), g, H);
  REQUIRE(std::isfinite(v0));

  std::vector<double> g0(static_cast<std::size_t>(A));
  std::vector<double> H0(static_cast<std::size_t>(A) * A);
  for (int a = 0; a < A; ++a) {
    g0[static_cast<std::size_t>(a)] = g(a);
    for (int b = 0; b < A; ++b) H0[static_cast<std::size_t>(a) + static_cast<std::size_t>(A) * b] = H(a, b);
  }
  const std::vector<double> xhat0 = crit.inner_point();

  derivative_check c;
  for (int a = 0; a < A; ++a) {
    double dv[2];
    std::vector<double> dg[2];
    for (int k = 0; k < 2; ++k) {
      const double hk = k == 0 ? h : 0.5 * h;
      std::vector<double> up = u0;
      std::vector<double> um = u0;
      up[static_cast<std::size_t>(a)] += hk;
      um[static_cast<std::size_t>(a)] -= hk;
      le::laplace_marginal_criterion<copula_list> cp(m, pen, hyper, {}, {}, xhat0, tight_newton());
      le::laplace_marginal_criterion<copula_list> cm(m, pen, hyper, {}, {}, xhat0, tight_newton());
      const double vp = cp.value_gradient(to_vec(up), g);
      std::vector<double> gp(static_cast<std::size_t>(A));
      for (int b = 0; b < A; ++b) gp[static_cast<std::size_t>(b)] = g(b);
      const double vm = cm.value_gradient(to_vec(um), g);
      dv[k] = (vp - vm) / (2.0 * hk);
      dg[k].resize(static_cast<std::size_t>(A));
      for (int b = 0; b < A; ++b) dg[k][static_cast<std::size_t>(b)] = (gp[static_cast<std::size_t>(b)] - g(b)) / (2.0 * hk);
    }
    const double g_ref = (4.0 * dv[1] - dv[0]) / 3.0;
    c.grad_err = std::max(c.grad_err, std::abs(g_ref - g0[static_cast<std::size_t>(a)]));
    c.grad_scale = std::max(c.grad_scale, std::abs(g0[static_cast<std::size_t>(a)]));
    for (int b = 0; b < A; ++b) {
      const double h_ref = (4.0 * dg[1][static_cast<std::size_t>(b)] - dg[0][static_cast<std::size_t>(b)]) / 3.0;
      const double h_val = H0[static_cast<std::size_t>(b) + static_cast<std::size_t>(A) * a];
      c.hess_err = std::max(c.hess_err, std::abs(h_ref - h_val));
      c.hess_scale = std::max(c.hess_scale, std::abs(h_val));
    }
  }
  return c;
}

void simulate_gamma_weibull_data(const copula_law& law, int n, int G, bool shared_effect, std::uint64_t seed,
                                 std::vector<double>& y, std::vector<double>& cov, std::vector<int>& group) {
  std::mt19937_64 gen(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::uniform_real_distribution<double> ux(-0.5, 0.5);

  cov.resize(static_cast<std::size_t>(n));
  group.resize(static_cast<std::size_t>(n));
  y.resize(static_cast<std::size_t>(n) * 2);

  std::vector<double> u0(static_cast<std::size_t>(G));
  std::vector<double> u1(static_cast<std::size_t>(G));
  for (int g = 0; g < G; ++g) {
    const double a = nd(gen);
    const double b = nd(gen);
    u0[static_cast<std::size_t>(g)] = 0.25 * a;
    u1[static_cast<std::size_t>(g)] = shared_effect ? (0.25 * a) : (0.10 * a + 0.25 * b);
  }

  std::vector<double> w(static_cast<std::size_t>(std::max(1, law.rng_scratch_size())));
  double par[5];
  for (int i = 0; i < n; ++i) {
    const int g = i % G;
    group[static_cast<std::size_t>(i)] = g;
    const double xi = ux(gen);
    cov[static_cast<std::size_t>(i)] = xi;

    par[0] = std::exp(0.6 + 0.5 * xi + u0[static_cast<std::size_t>(g)]);  // gamma1 mean
    par[1] = std::exp(-0.8);                                              // gamma1 dispersion
    par[2] = std::exp(0.5 - 0.4 * xi + u1[static_cast<std::size_t>(g)]);  // weibull mean
    par[3] = std::exp(0.4);                                               // weibull shape
    par[4] = 0.3 + 0.4 * xi;                                              // partial correlation coordinate

    law.rng(par, seed + 1000ULL, static_cast<std::uint64_t>(i), &y[static_cast<std::size_t>(i) * 2], w.data());
  }
}

le::row_model_spec make_spec(const copula_law& law, const std::vector<double>& y, const std::vector<double>& cov,
                             const std::vector<int>& group, int G, bool shared_effect) {
  const int n = static_cast<int>(cov.size());
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);

  le::row_model_spec s;
  s.n_predictors = 5;
  s.distrib = 0;
  s.response_dimension = 2;
  s.y = y;
  s.n_global = 8;
  s.n_groups = G;
  s.group_width = shared_effect ? 1 : 2;
  s.group = group;

  // Predictor 0: log(gamma1 mean), 1: log(gamma1 dispersion),
  // Predictor 2: log(weibull mean), 3: log(weibull shape), 4: eta.
  s.design.push_back(le::design_column(0, one, 0));
  s.design.push_back(le::design_column(0, cov, 1));
  s.design.push_back(le::design_column(1, one, 2));
  s.design.push_back(le::design_column(2, one, 3));
  s.design.push_back(le::design_column(2, cov, 4));
  s.design.push_back(le::design_column(3, one, 5));
  s.design.push_back(le::design_column(4, one, 6));
  s.design.push_back(le::design_column(4, cov, 7));

  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.design.push_back(le::design_group_effect(s, 2, one, shared_effect ? 0 : 1));

  s.nodes = {make_log_link(0), make_log_link(1), make_log_link(2), make_log_link(3)};
  s.param_value = {5, 6, 7, 8, 4};
  s.distrib_instance = le::make_row_distrib_instance(law);
  return s;
}

}  // namespace

TEST_CASE("engine copula: gamma1-weibull marginal criterion with correlated group intercepts") {
  constexpr int G = 10;
  constexpr int n = G * 6;
  const copula_law law(corr(2), {1, 2});

  std::vector<double> y, cov;
  std::vector<int> group;
  simulate_gamma_weibull_data(law, n, G, false, 2026122311ULL, y, cov, group);

  const le::row_model_spec s = make_spec(law, y, cov, group, G, false);
  const le::row_model m = le::build_row_model(s, 5, 8);

  log_chol S_prior;
  S_prior.dim = 2;
  S_prior.b = lb::log_cholesky_bijector{2};
  std::vector<std::vector<int>> reps;
  for (int g = 0; g < G; ++g) reps.push_back({s.n_global + 2 * g, s.n_global + 2 * g + 1});
  const std::vector<le::penalty_term> pen = {
      le::make_penalty_term(lpen::distrib_penalty<prior_mvg1>{prior_mvg1(S_prior)}, reps, {0, 1, 2})};
  const std::vector<le::penalty_hyperparameter> hyper = {{}, {}, {}};
  const std::vector<double> x0(static_cast<std::size_t>(m.n_coordinates()), 0.0);

  const std::vector<std::vector<double>> outer_points = {
      {-0.8, 0.15, -0.9},
      {-0.5, -0.20, -0.6},
  };

  for (std::size_t p = 0; p < outer_points.size(); ++p) {
    const auto c = check_criterion(m, pen, hyper, x0, outer_points[p], 1e-3);
    MESSAGE("copula correlated point ", p, ": grad err ", c.grad_err, " of ", c.grad_scale, ", hess err ", c.hess_err,
            " of ", c.hess_scale);
    CHECK(c.grad_err <= bound_grad * (1.0 + c.grad_scale));
    CHECK(c.hess_err <= bound_hess * (1.0 + c.hess_scale));
  }
}

TEST_CASE("engine copula: gamma1-weibull marginal criterion with a shared group intercept") {
  constexpr int G = 10;
  constexpr int n = G * 6;
  const copula_law law(corr(2), {1, 2});

  std::vector<double> y, cov;
  std::vector<int> group;
  simulate_gamma_weibull_data(law, n, G, true, 2026122312ULL, y, cov, group);

  const le::row_model_spec s = make_spec(law, y, cov, group, G, true);
  const le::row_model m = le::build_row_model(s, 5, 8);

  const std::vector<le::penalty_term> pen = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{engine_test::log_link()}};
  const std::vector<double> x0(static_cast<std::size_t>(m.n_coordinates()), 0.0);

  const std::vector<std::vector<double>> outer_points = {
      {std::log(0.35)},
      {std::log(0.60)},
  };

  for (std::size_t p = 0; p < outer_points.size(); ++p) {
    const auto c = check_criterion(m, pen, hyper, x0, outer_points[p], 1e-3);
    MESSAGE("copula shared point ", p, ": grad err ", c.grad_err, " of ", c.grad_scale, ", hess err ", c.hess_err,
            " of ", c.hess_scale);
    CHECK(c.grad_err <= bound_grad * (1.0 + c.grad_scale));
    CHECK(c.hess_err <= bound_hess * (1.0 + c.hess_scale));
  }
}
