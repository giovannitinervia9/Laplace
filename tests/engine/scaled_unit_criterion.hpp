// Marginal criterion of a model with a bivariate response and correlated group intercepts, for
// two test units: one with the unit kernel of the law, one through the block kernel.
#pragma once

#include <doctest/doctest.h>

#include <laplace/bijector/log_cholesky.hpp>
#include <laplace/bijector/scalar.hpp>
#include <laplace/engine/marginal_criterion.hpp>
#include <laplace/penalty/distrib_penalty.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

namespace scaled_criterion_test {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
namespace lp = laplace::pdmat;
namespace lb = laplace::bijector;

struct sample {
  std::vector<double> y;
  std::vector<double> x;
  std::vector<int> group;
};

// Two responses, G groups of ten units; t responses with 5 degrees of freedom when heavy_tails.
inline sample simulate(int G, bool heavy_tails, std::uint64_t seed) {
  std::mt19937_64 gen(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::uniform_real_distribution<double> ux(-0.5, 0.5);
  std::chi_squared_distribution<double> chi2(5.0);
  sample s;
  std::vector<double> u;
  for (int g = 0; g < G; ++g) {
    const double a = nd(gen);
    u.push_back(0.35 * a);
    u.push_back(0.15 * a + 0.3 * nd(gen));
  }
  for (int i = 0; i < 10 * G; ++i) {
    const int g = i % G;
    const double x = ux(gen);
    const double w = heavy_tails ? std::sqrt(5.0 / chi2(gen)) : 1.0;
    const double rho = std::tanh(0.25 + 0.35 * x);
    const double z0 = nd(gen);
    const double z1 = rho * z0 + std::sqrt(1.0 - rho * rho) * nd(gen);
    s.y.push_back(0.4 + 0.6 * x + u[2 * g] + 0.86 * w * z0);
    s.y.push_back(-0.3 + 0.5 * x + u[2 * g + 1] + 1.1 * w * z1);
    s.x.push_back(x);
    s.group.push_back(g);
  }
  return s;
}

struct evaluation {
  std::vector<double> value, gradient, hessian;
};

// One predictor per parameter: intercept and x on both means and on the last parameter of the
// matrix, intercept alone on the others, log link on nu; a pair of correlated group intercepts.
template <class Law>
evaluation evaluate(const Law& law, const sample& data, int G, bool has_shape, const std::vector<double>& u0) {
  const int P = 2 + law.theta_size();
  const int last = P - 1 - (has_shape ? 1 : 0);
  const std::vector<double> one(data.x.size(), 1.0);
  le::row_model_spec s;
  s.n_predictors = P;
  s.distrib = 0;
  s.response_dimension = 2;
  s.y = data.y;
  s.n_global = P + 3;
  s.n_groups = G;
  s.group_width = 2;
  s.group = data.group;
  int c = 0;
  for (int k = 0; k < P; ++k) {
    s.design.push_back(le::design_column(k, one, c++));
    if (k < 2 || k == last) s.design.push_back(le::design_column(k, data.x, c++));
    s.param_value.push_back(k);
  }
  for (int k = 0; k < 2; ++k) s.design.push_back(le::design_group_effect(s, k, one, k));
  if (has_shape) {
    le::pointwise_node nd;
    nd.kind = le::pointwise_node_kind::link;
    nd.input[0] = P - 1;
    nd.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
    s.nodes = {nd};
    s.param_value.back() = P;
  }
  s.distrib_instance = le::make_row_distrib_instance(law);
  const le::row_model m = le::build_row_model(s, P, s.n_global);

  using log_chol = lp::unstructured_pdmat<lb::log_cholesky_bijector>;
  using prior = ld::mvgaussian1_distrib<log_chol>;
  std::vector<std::vector<int>> reps;
  for (int g = 0; g < G; ++g) reps.push_back({s.n_global + 2 * g, s.n_global + 2 * g + 1});
  const std::vector<le::penalty_term> pen = {
      le::make_penalty_term(laplace::penalty::distrib_penalty<prior>{prior(log_chol(2))}, reps, {0, 1, 2})};
  const std::vector<le::penalty_hyperparameter> hyper = {{}, {}, {}};

  std::vector<double> x0(static_cast<std::size_t>(m.n_coordinates()), 0.0);
  if (has_shape) x0[static_cast<std::size_t>(P + 2)] = 1.5;
  lo::newton_optimizer<> newton;
  newton.stop_rule.tolerance = 1e-15;
  le::laplace_marginal_criterion<le::distrib_list<Law>> crit(m, pen, hyper, {}, {}, x0, newton);
  lo::optimizer_vector u("u", 3), g("g", 3);
  lo::dense_curvature_matrix H("H", 3, 3);
  for (int a = 0; a < 3; ++a) u(a) = u0[static_cast<std::size_t>(a)];
  evaluation e;
  e.value.push_back(crit.value_gradient_curvature(u, g, H));
  REQUIRE(std::isfinite(e.value[0]));
  for (int a = 0; a < 3; ++a) {
    e.gradient.push_back(g(a));
    for (int b = 0; b < 3; ++b) e.hessian.push_back(H(a, b));
  }
  return e;
}

inline double relative_difference(const std::vector<double>& a, const std::vector<double>& b) {
  double diff = 0.0, scale = 1.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    diff = std::max(diff, std::abs(a[i] - b[i]));
    scale = std::max(scale, std::abs(b[i]));
  }
  return diff / scale;
}

inline constexpr int n_test_groups = 12;
inline constexpr std::uint64_t test_seed = 2026122321ULL;

/// The criterion of the D R D model through the block kernel (test_scaled_unit_criterion_blocks.cpp).
evaluation scaled_student_through_blocks();

}  // namespace scaled_criterion_test
