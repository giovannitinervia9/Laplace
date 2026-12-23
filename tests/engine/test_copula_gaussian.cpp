// Equivalence between an elliptical copula with Gaussian margins and the
// multivariate Gaussian with covariance D R D (unit_diagonal_scaled_pdmat):
// inner fit without random effects, and Laplace marginal criterion value,
// gradient, and Hessian with correlated random intercepts.
#include <doctest/doctest.h>

#include <laplace/bijector/log_cholesky.hpp>
#include <laplace/bijector/scalar.hpp>
#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include "copula_instances.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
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
using copula_test_inst::scaled_gaussian;
using log_chol = lp::unstructured_pdmat<lb::log_cholesky_bijector>;
using prior_mvg1 = ld::mvgaussian1_distrib<log_chol>;

using both_list = le::distrib_list<copula_law, scaled_gaussian>;

constexpr double bound_fit = 1e-13;
constexpr double bound_criterion = 1e-13;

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

struct simulated_sample {
  std::vector<double> y;
  std::vector<double> cov;
  std::vector<double> weight;
  std::vector<int> group;
};

simulated_sample simulate_gaussian_sample(int n, int G, std::uint64_t seed) {
  std::mt19937_64 gen(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::uniform_real_distribution<double> ux(-0.5, 0.5);
  std::uniform_real_distribution<double> uw(0.5, 2.0);

  simulated_sample data;
  data.y.resize(static_cast<std::size_t>(n) * 2);
  data.cov.resize(static_cast<std::size_t>(n));
  data.weight.resize(static_cast<std::size_t>(n));
  data.group.resize(static_cast<std::size_t>(n));

  std::vector<double> u0(static_cast<std::size_t>(G));
  std::vector<double> u1(static_cast<std::size_t>(G));
  for (int g = 0; g < G; ++g) {
    const double a = nd(gen);
    const double b = nd(gen);
    u0[static_cast<std::size_t>(g)] = 0.35 * a;
    u1[static_cast<std::size_t>(g)] = 0.15 * a + 0.30 * b;
  }

  for (int i = 0; i < n; ++i) {
    const int g = i % G;
    data.group[static_cast<std::size_t>(i)] = g;
    const double xi = ux(gen);
    data.cov[static_cast<std::size_t>(i)] = xi;
    data.weight[static_cast<std::size_t>(i)] = uw(gen);

    const double mu1 = 0.4 + 0.6 * xi + u0[static_cast<std::size_t>(g)];
    const double mu2 = -0.3 + 0.5 * xi + u1[static_cast<std::size_t>(g)];
    const double s1 = std::exp(-0.15);
    const double s2 = std::exp(0.10);
    const double eta = 0.25 + 0.35 * xi;
    const double rho = std::tanh(eta);

    const double z0 = nd(gen);
    const double z1 = rho * z0 + std::sqrt(1.0 - rho * rho) * nd(gen);
    data.y[static_cast<std::size_t>(i) * 2] = mu1 + s1 * z0;
    data.y[static_cast<std::size_t>(i) * 2 + 1] = mu2 + s2 * z1;
  }
  return data;
}

// Builds either the Gaussian-margin copula (is_copula = true) or the matching
// scaled multivariate Gaussian (is_copula = false) with identical coordinate order:
//   0, 1: mu_1 intercept and slope
//   2, 3: mu_2 intercept and slope
//   4:    log sigma_1 intercept
//   5:    log sigma_2 intercept
//   6, 7: eta intercept and slope
// followed, when with_groups is true, by 2 * G group intercepts (u_1g, u_2g).
le::row_model build_model(const simulated_sample& data, int G, bool with_groups, bool is_copula) {
  const int n = static_cast<int>(data.cov.size());
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);

  le::row_model_spec s;
  s.n_predictors = 5;
  s.distrib = is_copula ? 0 : 1;
  s.response_dimension = 2;
  s.y = data.y;
  s.weight = data.weight;
  s.n_global = 8;
  if (with_groups) {
    s.n_groups = G;
    s.group_width = 2;
    s.group = data.group;
  }

  s.design.push_back(le::design_column(0, one, 0));
  s.design.push_back(le::design_column(0, data.cov, 1));
  s.design.push_back(le::design_column(1, one, 2));
  s.design.push_back(le::design_column(1, data.cov, 3));
  s.design.push_back(le::design_column(2, one, 4));
  s.design.push_back(le::design_column(3, one, 5));
  s.design.push_back(le::design_column(4, one, 6));
  s.design.push_back(le::design_column(4, data.cov, 7));

  if (with_groups) {
    s.design.push_back(le::design_group_effect(s, 0, one, 0));
    s.design.push_back(le::design_group_effect(s, 1, one, 1));
  }

  if (is_copula) {
    s.nodes = {make_log_link(2), make_log_link(3)};
    // Copula parameter order: (mu_1, sigma_1, mu_2, sigma_2, eta).
    s.param_value = {0, 5, 1, 6, 4};
    s.distrib_instance = le::make_row_distrib_instance(copula_law(corr(2), {0, 0}));
  } else {
    // Scaled Gaussian parameter order: (mu_1, mu_2, log_sd_1, log_sd_2, eta).
    s.param_value = {0, 1, 2, 3, 4};
    s.distrib_instance = le::make_row_distrib_instance(scaled_gaussian(lp::unit_diagonal_scaled_pdmat<corr>(corr(2))));
  }

  return le::build_row_model(s, 5, 8);
}

struct crit_eval {
  double value = 0.0;
  std::vector<double> gradient;
  std::vector<double> hessian;
};

crit_eval eval_criterion(const le::row_model& m, const std::vector<le::penalty_term>& pen,
                         const std::vector<le::penalty_hyperparameter>& hyper, const std::vector<double>& x0,
                         const std::vector<double>& u0) {
  std::vector<double> nat(hyper.size());
  for (std::size_t a = 0; a < hyper.size(); ++a) nat[a] = hyper[a].map.inverse(u0[a]);
  le::row_model_objective<both_list, lo::sparse_curvature_matrix> pre(m, pen, nat, le::row_curvature::observed);
  const auto pre_rep = le::fit_inner(pre, to_vec(x0), tight_newton());
  REQUIRE(lo::optimizer_succeeded(pre_rep.optimizer.status));
  std::vector<double> xstart(static_cast<std::size_t>(m.n_coordinates()));
  for (int j = 0; j < m.n_coordinates(); ++j) xstart[static_cast<std::size_t>(j)] = pre_rep.optimizer.point(j);

  le::laplace_marginal_criterion<both_list> crit(m, pen, hyper, {}, {}, xstart, tight_newton());
  const int A = crit.n_outer();
  REQUIRE(A == static_cast<int>(u0.size()));
  lo::optimizer_vector g("g", A);
  lo::dense_curvature_matrix H("H", A, A);
  crit_eval out;
  out.value = crit.value_gradient_curvature(to_vec(u0), g, H);
  REQUIRE(std::isfinite(out.value));
  out.gradient.resize(static_cast<std::size_t>(A));
  out.hessian.resize(static_cast<std::size_t>(A) * A);
  for (int a = 0; a < A; ++a) {
    out.gradient[static_cast<std::size_t>(a)] = g(a);
    for (int b = 0; b < A; ++b) out.hessian[static_cast<std::size_t>(a) * A + b] = H(a, b);
  }
  return out;
}

}  // namespace

TEST_CASE("engine copula: Gaussian margins match scaled multivariate Gaussian in inner fit") {
  constexpr int n = 60;
  constexpr int G = 12;
  const simulated_sample data = simulate_gaussian_sample(n, G, 2026122301ULL);

  const le::row_model m_cop = build_model(data, G, false, true);
  const le::row_model m_gau = build_model(data, G, false, false);

  const std::vector<double> x0(static_cast<std::size_t>(m_cop.n_coordinates()), 0.0);
  le::row_model_objective<both_list, lo::sparse_curvature_matrix> o_cop(m_cop, {});
  le::row_model_objective<both_list, lo::sparse_curvature_matrix> o_gau(m_gau, {});

  const auto r_cop = le::fit_inner(o_cop, to_vec(x0), tight_newton()).optimizer;
  const auto r_gau = le::fit_inner(o_gau, to_vec(x0), tight_newton()).optimizer;
  REQUIRE(lo::optimizer_succeeded(r_cop.status));
  REQUIRE(lo::optimizer_succeeded(r_gau.status));

  const double obj_err = std::abs(r_cop.value - r_gau.value);
  const double obj_scale = std::max(1.0, std::abs(r_gau.value));
  double est_err = 0.0;
  double est_scale = 0.0;
  for (int j = 0; j < m_cop.n_coordinates(); ++j) {
    est_err = std::max(est_err, std::abs(r_cop.point(j) - r_gau.point(j)));
    est_scale = std::max(est_scale, std::abs(r_gau.point(j)));
  }
  const double est_rel = est_err / std::max(1.0, est_scale);
  const double obj_rel = obj_err / obj_scale;

  MESSAGE("inner fit copula vs scaled Gaussian: obj rel diff ", obj_rel, " (abs ", obj_err, " of ", obj_scale,
          "), est rel diff ", est_rel, " (abs ", est_err, " of ", est_scale, ")");
  CHECK(obj_rel <= bound_fit);
  CHECK(est_rel <= bound_fit);
}

TEST_CASE("engine copula: Gaussian margins match scaled multivariate Gaussian in marginal criterion") {
  constexpr int n = 60;
  constexpr int G = 12;
  const simulated_sample data = simulate_gaussian_sample(n, G, 2026122302ULL);

  const le::row_model m_cop = build_model(data, G, true, true);
  const le::row_model m_gau = build_model(data, G, true, false);

  log_chol S_prior;
  S_prior.dim = 2;
  S_prior.b = lb::log_cholesky_bijector{2};
  std::vector<std::vector<int>> reps;
  for (int g = 0; g < G; ++g) reps.push_back({8 + 2 * g, 8 + 2 * g + 1});
  const std::vector<le::penalty_term> pen = {
      le::make_penalty_term(lpen::distrib_penalty<prior_mvg1>{prior_mvg1(S_prior)}, reps, {0, 1, 2})};
  const std::vector<le::penalty_hyperparameter> hyper = {{}, {}, {}};
  const std::vector<double> x0(static_cast<std::size_t>(m_cop.n_coordinates()), 0.0);

  const std::vector<std::vector<double>> outer_points = {
      {-0.7, 0.1, -1.0},
      {-0.4, -0.25, -0.6},
  };

  for (std::size_t p = 0; p < outer_points.size(); ++p) {
    const crit_eval ec = eval_criterion(m_cop, pen, hyper, x0, outer_points[p]);
    const crit_eval eg = eval_criterion(m_gau, pen, hyper, x0, outer_points[p]);

    const double v_err = std::abs(ec.value - eg.value);
    const double v_scale = std::abs(eg.value);
    double g_err = 0.0;
    double g_scale = 0.0;
    for (std::size_t i = 0; i < eg.gradient.size(); ++i) {
      g_err = std::max(g_err, std::abs(ec.gradient[i] - eg.gradient[i]));
      g_scale = std::max(g_scale, std::abs(eg.gradient[i]));
    }
    double h_err = 0.0;
    double h_scale = 0.0;
    for (std::size_t i = 0; i < eg.hessian.size(); ++i) {
      h_err = std::max(h_err, std::abs(ec.hessian[i] - eg.hessian[i]));
      h_scale = std::max(h_scale, std::abs(eg.hessian[i]));
    }

    const double v_rel = v_err / std::max(1.0, v_scale);
    const double g_rel = g_err / std::max(1.0, g_scale);
    const double h_rel = h_err / std::max(1.0, h_scale);

    MESSAGE("criterion point ", p, ": val rel diff ", v_rel, " (abs ", v_err, " of ", v_scale, "), grad rel diff ",
            g_rel, " (abs ", g_err, " of ", g_scale, "), hess rel diff ", h_rel, " (abs ", h_err, " of ", h_scale,
            ")");
    CHECK(v_rel <= bound_criterion);
    CHECK(g_rel <= bound_criterion);
    CHECK(h_rel <= bound_criterion);
  }
}
