// Parameter recovery for a three-dimensional heterogeneous elliptical copula
// (gaussian1, gamma1, weibull margins) and engine refusals (expected determinant
// information and data-driven start value).
#include <doctest/doctest.h>

#include <laplace/bijector/scalar.hpp>
#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#include "copula_instances.hpp"
#include "engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace lp = laplace::pdmat;
namespace lb = laplace::bijector;

using copula_test_inst::copula_law;
using copula_test_inst::corr;
using copula_list = le::distrib_list<copula_law>;

lo::optimizer_vector to_vec(const std::vector<double>& v) {
  lo::optimizer_vector x("v", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

le::pointwise_node make_log_link(int input) {
  le::pointwise_node nd;
  nd.kind = le::pointwise_node_kind::link;
  nd.input[0] = input;
  nd.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
  return nd;
}

std::vector<double> spd_inverse(const std::vector<double>& A, int d) {
  std::vector<double> L(static_cast<std::size_t>(d) * d, 0.0);
  for (int i = 0; i < d; ++i) {
    for (int j = 0; j <= i; ++j) {
      double s = A[static_cast<std::size_t>(i) * d + j];
      for (int k = 0; k < j; ++k) s -= L[static_cast<std::size_t>(i) * d + k] * L[static_cast<std::size_t>(j) * d + k];
      if (i == j) {
        if (!(s > 0.0)) throw std::invalid_argument("spd_inverse: matrix is not positive definite");
        L[static_cast<std::size_t>(i) * d + i] = std::sqrt(s);
      } else {
        L[static_cast<std::size_t>(i) * d + j] = s / L[static_cast<std::size_t>(j) * d + j];
      }
    }
  }
  std::vector<double> inv(static_cast<std::size_t>(d) * d, 0.0);
  std::vector<double> y(static_cast<std::size_t>(d), 0.0);
  std::vector<double> x(static_cast<std::size_t>(d), 0.0);
  for (int col = 0; col < d; ++col) {
    for (int i = 0; i < d; ++i) {
      double s = (i == col) ? 1.0 : 0.0;
      for (int k = 0; k < i; ++k) s -= L[static_cast<std::size_t>(i) * d + k] * y[static_cast<std::size_t>(k)];
      y[static_cast<std::size_t>(i)] = s / L[static_cast<std::size_t>(i) * d + i];
    }
    for (int i = d - 1; i >= 0; --i) {
      double s = y[static_cast<std::size_t>(i)];
      for (int k = i + 1; k < d; ++k) s -= L[static_cast<std::size_t>(k) * d + i] * x[static_cast<std::size_t>(k)];
      x[static_cast<std::size_t>(i)] = s / L[static_cast<std::size_t>(i) * d + i];
    }
    for (int i = 0; i < d; ++i) inv[static_cast<std::size_t>(i) * d + col] = x[static_cast<std::size_t>(i)];
  }
  return inv;
}

}  // namespace

TEST_CASE("engine copula: 3D heterogeneous inner fit recovers parameters within 5 standard errors") {
  constexpr int n = 4000;
  constexpr std::uint64_t seed = 2026122321ULL;
  const copula_law law(corr(3), {0, 1, 2});

  // True coordinates (15 total):
  //   0, 1:   gaussian1 mu (intercept, slope)
  //   2:      gaussian1 log sigma (intercept)
  //   3, 4:   gamma1 log mu (intercept, slope)
  //   5:      gamma1 log phi (intercept)
  //   6, 7:   weibull log m (intercept, slope)
  //   8:      weibull log sigma (intercept)
  //   9, 10:  eta_0 (intercept, slope)
  //   11, 12: eta_1 (intercept, slope)
  //   13, 14: eta_2 (intercept, slope)
  const std::vector<double> truth = {
      0.5, 0.7, -0.2,
      0.6, 0.4, -0.7,
      0.4, -0.5, 0.35,
      0.3, 0.4,
      -0.25, 0.3,
      0.2, -0.35,
  };
  const int N = static_cast<int>(truth.size());

  std::mt19937_64 gen(seed);
  std::uniform_real_distribution<double> ux(-0.5, 0.5);
  std::vector<double> cov(static_cast<std::size_t>(n));
  std::vector<double> y(static_cast<std::size_t>(n) * 3);
  std::vector<double> w(static_cast<std::size_t>(std::max(1, law.rng_scratch_size())));

  double par[9];
  for (int i = 0; i < n; ++i) {
    const double xi = ux(gen);
    cov[static_cast<std::size_t>(i)] = xi;
    par[0] = truth[0] + truth[1] * xi;
    par[1] = std::exp(truth[2]);
    par[2] = std::exp(truth[3] + truth[4] * xi);
    par[3] = std::exp(truth[5]);
    par[4] = std::exp(truth[6] + truth[7] * xi);
    par[5] = std::exp(truth[8]);
    par[6] = truth[9] + truth[10] * xi;
    par[7] = truth[11] + truth[12] * xi;
    par[8] = truth[13] + truth[14] * xi;
    law.rng(par, seed + 1000ULL, static_cast<std::uint64_t>(i), &y[static_cast<std::size_t>(i) * 3], w.data());
  }

  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec s;
  s.n_predictors = 9;
  s.distrib = 0;
  s.response_dimension = 3;
  s.y = y;
  s.n_global = N;

  s.design.push_back(le::design_column(0, one, 0));
  s.design.push_back(le::design_column(0, cov, 1));
  s.design.push_back(le::design_column(1, one, 2));
  s.design.push_back(le::design_column(2, one, 3));
  s.design.push_back(le::design_column(2, cov, 4));
  s.design.push_back(le::design_column(3, one, 5));
  s.design.push_back(le::design_column(4, one, 6));
  s.design.push_back(le::design_column(4, cov, 7));
  s.design.push_back(le::design_column(5, one, 8));
  s.design.push_back(le::design_column(6, one, 9));
  s.design.push_back(le::design_column(6, cov, 10));
  s.design.push_back(le::design_column(7, one, 11));
  s.design.push_back(le::design_column(7, cov, 12));
  s.design.push_back(le::design_column(8, one, 13));
  s.design.push_back(le::design_column(8, cov, 14));

  s.nodes = {make_log_link(1), make_log_link(2), make_log_link(3), make_log_link(4), make_log_link(5)};
  s.param_value = {0, 9, 10, 11, 12, 13, 6, 7, 8};
  s.distrib_instance = le::make_row_distrib_instance(law);

  const le::row_model m = le::build_row_model(s, 9, 16);

  std::vector<double> x0(static_cast<std::size_t>(N));
  for (int j = 0; j < N; ++j) x0[static_cast<std::size_t>(j)] = truth[static_cast<std::size_t>(j)] + 0.1;

  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-8;
  le::row_model_objective<copula_list, lo::dense_curvature_matrix> obj(m, {}, {}, le::row_curvature::observed);
  const auto rep = le::fit_inner(obj, to_vec(x0), nt);
  const auto& opt = rep.optimizer;
  REQUIRE(lo::optimizer_succeeded(opt.status));

  lo::optimizer_vector g("g", N);
  lo::dense_curvature_matrix H("H", N, N);
  (void)obj.value_gradient_curvature(opt.point, g, H);

  double grad_inf = 0.0;
  double grad_sq = 0.0;
  std::vector<double> H_mat(static_cast<std::size_t>(N) * N);
  for (int i = 0; i < N; ++i) {
    grad_inf = std::max(grad_inf, std::abs(g(i)));
    grad_sq += g(i) * g(i);
    for (int j = 0; j < N; ++j) H_mat[static_cast<std::size_t>(i) * N + j] = H(i, j);
  }
  const double grad_norm = std::sqrt(grad_sq);
  const std::vector<double> H_inv = spd_inverse(H_mat, N);

  double max_z = 0.0;
  for (int j = 0; j < N; ++j) {
    const double var_j = H_inv[static_cast<std::size_t>(j) * N + j];
    REQUIRE(var_j > 0.0);
    const double se_j = std::sqrt(var_j);
    const double z_j = std::abs(opt.point(j) - truth[static_cast<std::size_t>(j)]) / se_j;
    max_z = std::max(max_z, z_j);
    CHECK(z_j <= 5.0);
  }

  MESSAGE("3D copula fit: ", opt.iterations, " iterations, grad_inf ", grad_inf, ", grad_norm ", grad_norm,
          ", max |est - true| / se ", max_z);
  CHECK(grad_norm < nt.stop_rule.tolerance);
}

TEST_CASE("engine copula: refusals for expected determinant information and data-driven start") {
  constexpr int G = 3;
  constexpr int n = 12;
  const copula_law law(corr(2), {0, 1});

  std::vector<double> y(static_cast<std::size_t>(n) * 2);
  std::vector<int> group(static_cast<std::size_t>(n));
  std::vector<double> w(static_cast<std::size_t>(std::max(1, law.rng_scratch_size())));
  const double par[5] = {0.2, 1.0, 1.5, 0.5, 0.2};
  for (int i = 0; i < n; ++i) {
    group[static_cast<std::size_t>(i)] = i % G;
    law.rng(par, 2026122322ULL, static_cast<std::uint64_t>(i), &y[static_cast<std::size_t>(i) * 2], w.data());
  }

  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec s;
  s.n_predictors = 5;
  s.distrib = 0;
  s.response_dimension = 2;
  s.y = y;
  s.n_global = 5;
  s.n_groups = G;
  s.group_width = 1;
  s.group = group;
  for (int r = 0; r < 5; ++r) s.design.push_back(le::design_column(r, one, r));
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.nodes = {make_log_link(1), make_log_link(2), make_log_link(3)};
  s.param_value = {0, 5, 6, 7, 4};
  s.distrib_instance = le::make_row_distrib_instance(law);

  const le::row_model m = le::build_row_model(s, 5, 8);

  bool start_threw = false;
  std::string start_msg;
  try {
    (void)le::row_model_start_value<copula_list>(m);
  } catch (const std::exception& e) {
    start_threw = true;
    start_msg = e.what();
  }
  CHECK(start_threw);
  CHECK(start_msg.find("give x0") != std::string::npos);

  const std::vector<le::penalty_term> pen = {engine_test::group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{engine_test::log_link()}};
  const std::vector<double> x0 = {0.2, 0.0, std::log(1.5), std::log(0.5), 0.2, 0.0, 0.0, 0.0};
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-12;
  le::row_model_objective<copula_list, lo::sparse_curvature_matrix> pre(m, pen, {0.4}, le::row_curvature::observed);
  const auto pre_rep = le::fit_inner(pre, to_vec(x0), nt);
  REQUIRE(lo::optimizer_succeeded(pre_rep.optimizer.status));
  std::vector<double> xstart(static_cast<std::size_t>(m.n_coordinates()));
  for (int j = 0; j < m.n_coordinates(); ++j) xstart[static_cast<std::size_t>(j)] = pre_rep.optimizer.point(j);
  le::laplace_marginal_criterion<copula_list> crit(m, pen, hyper, {}, {}, xstart, nt);
  auto eval_expected = [&]() {
    crit.set_determinant_information(le::marginal_determinant_information::expected);
    (void)crit.value(to_vec({std::log(0.4)}));
  };
  CHECK_THROWS_AS(eval_expected(), std::invalid_argument);
}
