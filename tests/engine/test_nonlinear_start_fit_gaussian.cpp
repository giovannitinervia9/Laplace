// Inner-fit tests from nonlinear_start_values() on Gaussian models.

#include <doctest/doctest.h>

#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/nonlinear_models.hpp>
#include <laplace/engine/nonlinear_start.hpp>

#include "nonlinear_start_cases.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lb = laplace::bijector;
namespace lo = laplace::optimizers;
using namespace nonlinear_start_test;

// Largest difference measured on gcc: 1.2e-13.
constexpr double bound_fit = 1e-9;

lo::optimizer_vector to_point(const std::vector<double>& v) {
  lo::optimizer_vector x("x0", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

lo::newton_optimizer<> fit_newton() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-12;
  return nt;
}

}  // namespace

TEST_CASE("nonlinear start fit: gaussian 12 table curves") {
  const auto& table = le::nonlinear_model_table();
  REQUIRE(table.size() == 12);
  for (const auto& entry : table) {
    const auto c = make_case(entry.kind, nl_response_law::gaussian_noise);
    const auto m = le::build_row_model(c.spec, c.n_params);
    const auto starts = le::nonlinear_start_values<nl_distribs>(m, c.spec, c.curve);
    REQUIRE(!starts.empty());

    le::row_model_objective<nl_distribs> obj(m, c.penalties, {}, le::row_curvature::observed_else_expected);
    const auto nt = fit_newton();
    const auto r_starts = le::fit_inner_from_starts(obj, starts, nt);
    const auto r_truth = le::fit_inner(obj, to_point(c.x_true), nt);

    INFO("kind: ", entry.name);
    CHECK(lo::optimizer_succeeded(r_starts.optimizer.status));
    CHECK(lo::optimizer_succeeded(r_truth.optimizer.status));
    const double diff = r_starts.optimizer.value - r_truth.optimizer.value;
    std::printf("MEASURE %s %.6g %d\n", entry.name.c_str(), diff, r_starts.optimizer.iterations);
    CHECK(diff <= bound_fit);
  }
}

TEST_CASE("nonlinear start fit: gaussian logistic3 with random xm") {
  const int G = 20;
  const int per_group = 10;
  const int n = G * per_group;
  const double tau = 0.8;
  const double sigma = 0.05;
  nl_rng rng(20261224ull);

  le::row_model_spec s;
  s.n_predictors = 4;
  s.n_global = 4;
  s.n_groups = G;
  s.group_width = 1;
  s.distrib = NL_GAUSS;
  s.group.resize(static_cast<std::size_t>(n));
  s.y.resize(static_cast<std::size_t>(n));
  std::vector<double> t(static_cast<std::size_t>(n));
  std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  std::vector<double> u(static_cast<std::size_t>(G));
  for (int g = 0; g < G; ++g) u[static_cast<std::size_t>(g)] = tau * rng.normal();

  for (int g = 0; g < G; ++g) {
    for (int k = 0; k < per_group; ++k) {
      const int i = g * per_group + k;
      s.group[static_cast<std::size_t>(i)] = g;
      t[static_cast<std::size_t>(i)] = k == 0 ? 0.0 : 0.1 + (10.0 - 0.1) * static_cast<double>(k - 1) / static_cast<double>(per_group - 2);
      const double xm = 5.0 + u[static_cast<std::size_t>(g)];
      const double mu = 1.0 / (1.0 + std::exp(-(t[static_cast<std::size_t>(i)] - xm) / 0.8));
      s.y[static_cast<std::size_t>(i)] = mu + sigma * rng.normal();
    }
  }

  for (int r = 0; r < 4; ++r) s.design.push_back(le::design_column(r, one, r));
  s.design.push_back(le::design_group_effect(s, 1, one, 0));
  s.data_column = {t};
  const int curve = le::add_nonlinear_model(s, le::nonlinear_model_kind::logistic3, {0, 1, 2}, {0});
  le::pointwise_node lnk;
  lnk.kind = le::pointwise_node_kind::link;
  lnk.input[0] = 3;
  lnk.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
  s.nodes.push_back(lnk);
  s.param_value = {curve, 4 + static_cast<int>(s.nodes.size()) - 1};

  const std::vector<le::penalty_term> penalties = {engine_test::group_gaussian_prior(s, 0, -1, tau)};
  const auto m = le::build_row_model(s, 2);

  std::vector<double> x_true(static_cast<std::size_t>(m.n_coordinates()), 0.0);
  x_true[0] = 1.0;
  x_true[1] = 5.0;
  x_true[2] = std::log(0.8);
  x_true[3] = std::log(sigma);
  for (int g = 0; g < G; ++g) x_true[static_cast<std::size_t>(4 + g)] = u[static_cast<std::size_t>(g)];

  const auto starts = le::nonlinear_start_values<nl_distribs>(m, s, curve, le::penalty_set(penalties, {}, m.n_coordinates()));
  REQUIRE(!starts.empty());

  le::row_model_objective<nl_distribs, lo::sparse_curvature_matrix> obj(
      m, penalties, {}, le::row_curvature::observed_else_expected);
  const auto nt = fit_newton();
  const auto r_starts = le::fit_inner_from_starts(obj, starts, nt);
  const auto r_truth = le::fit_inner(obj, to_point(x_true), nt);

  CHECK(lo::optimizer_succeeded(r_starts.optimizer.status));
  CHECK(lo::optimizer_succeeded(r_truth.optimizer.status));
  const double diff = r_starts.optimizer.value - r_truth.optimizer.value;
  std::printf("MEASURE logistic3_random_xm %.6g %d\n", diff, r_starts.optimizer.iterations);
  CHECK(diff <= bound_fit);
}
