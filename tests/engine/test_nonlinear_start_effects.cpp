// Inner-fit test from nonlinear_start_values() with random effects of different laws.

#include <doctest/doctest.h>

#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/gaussian1.hpp>
#include <laplace/distrib/generic_quantile.hpp>
#include <laplace/distrib/mvgaussian1.hpp>
#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/nonlinear_models.hpp>
#include <laplace/engine/nonlinear_start.hpp>
#include <laplace/engine/penalty_term.hpp>
#include <laplace/pdmat/ar1.hpp>
#include <laplace/penalty/normal_score_penalty.hpp>

#include "nonlinear_start_cases.hpp"

#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lb = laplace::bijector;
namespace ld = laplace::distrib;
namespace lo = laplace::optimizers;
namespace lpd = laplace::pdmat;
namespace lpen = laplace::penalty;
using namespace nonlinear_start_test;

// Largest difference measured on gcc: 1.2e-13.
constexpr double bound_fit = 1e-9;

using PenGG = lpen::normal_score_penalty<ld::mvgaussian1_distrib<lpd::ar1_pdmat>, ld::gaussian1_distrib,
                                         ld::gamma1_distrib>;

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

TEST_CASE("nonlinear start fit: effects of different laws") {
  const int G = 15;
  const int per_group = 10;
  const int n = G * per_group;
  const double sigma = 0.05;
  nl_rng rng(20261225ull);

  le::row_model_spec s;
  s.n_predictors = 4;
  s.n_global = 3;
  s.n_groups = G;
  s.group_width = 2;
  s.distrib = NL_GAUSS;
  s.group.resize(static_cast<std::size_t>(n));
  s.y.resize(static_cast<std::size_t>(n));
  std::vector<double> t(static_cast<std::size_t>(n));
  std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  std::vector<double> b0(static_cast<std::size_t>(G));
  std::vector<double> b1(static_cast<std::size_t>(G));
  for (int g = 0; g < G; ++g) {
    b0[static_cast<std::size_t>(g)] = 0.5 * rng.normal();
    b1[static_cast<std::size_t>(g)] = rng.gamma_int(16) / 16.0;
  }

  for (int g = 0; g < G; ++g) {
    for (int k = 0; k < per_group; ++k) {
      const int i = g * per_group + k;
      s.group[static_cast<std::size_t>(i)] = g;
      t[static_cast<std::size_t>(i)] =
          k == 0 ? 0.0 : 0.1 + (10.0 - 0.1) * static_cast<double>(k - 1) / static_cast<double>(per_group - 2);
      const double mu =
          b1[static_cast<std::size_t>(g)] /
          (1.0 + std::exp(-(t[static_cast<std::size_t>(i)] - 5.0 - b0[static_cast<std::size_t>(g)]) / 0.8));
      s.y[static_cast<std::size_t>(i)] = mu + sigma * rng.normal();
    }
  }

  s.design.push_back(le::design_group_effect(s, 0, one, 1));
  s.design.push_back(le::design_column(1, one, 0));
  s.design.push_back(le::design_group_effect(s, 1, one, 0));
  s.design.push_back(le::design_column(2, one, 1));
  s.design.push_back(le::design_column(3, one, 2));
  s.data_column = {t};
  const int curve = le::add_nonlinear_model(s, le::nonlinear_model_kind::logistic3, {0, 1, 2}, {0});
  le::pointwise_node lnk;
  lnk.kind = le::pointwise_node_kind::link;
  lnk.input[0] = 3;
  lnk.link = lb::scalar_bijector{lb::scalar_bijector_map::log};
  s.nodes.push_back(lnk);
  s.param_value = {curve, 4 + static_cast<int>(s.nodes.size()) - 1};

  const PenGG pen(ld::mvgaussian1_distrib<lpd::ar1_pdmat>(lpd::ar1_pdmat(2)), ld::gaussian1_distrib{},
                  ld::gamma1_distrib{});
  std::vector<std::vector<int>> reps;
  reps.reserve(static_cast<std::size_t>(G));
  for (int g = 0; g < G; ++g) reps.push_back({3 + 2 * g, 3 + 2 * g + 1});
  const std::vector<int> theta_source(5, -1);
  // Hyperparameters of normal_score_penalty: margin 0 (mu, sigma), margin 1 (mu, phi), coupling (ar1 theta).
  const std::vector<double> theta_value = {0.0, 0.5, 1.0, 1.0 / 16.0, 0.0};
  const std::vector<le::penalty_term> penalties = {
      le::make_penalty_term(pen, std::move(reps), theta_source, theta_value)};
  const auto m = le::build_row_model(s, 2);

  const auto starts =
      le::nonlinear_start_values<nl_distribs>(m, s, curve, le::penalty_set(penalties, {}, m.n_coordinates()));
  REQUIRE(!starts.empty());

  const double med = ld::distrib_quantile(ld::gamma1_distrib{1.0, 1.0 / 16.0}, 0.5);
  for (int g = 0; g < G; ++g) {
    CHECK(std::abs(starts[0].x[static_cast<std::size_t>(3 + 2 * g)]) <= 1e-14);
    CHECK(std::abs(starts[0].x[static_cast<std::size_t>(4 + 2 * g)] - med) <= 1e-14);
  }

  std::vector<double> x_true(static_cast<std::size_t>(m.n_coordinates()), 0.0);
  x_true[0] = 5.0;
  x_true[1] = std::log(0.8);
  x_true[2] = std::log(sigma);
  for (int g = 0; g < G; ++g) {
    x_true[static_cast<std::size_t>(3 + 2 * g)] = b0[static_cast<std::size_t>(g)];
    x_true[static_cast<std::size_t>(4 + 2 * g)] = b1[static_cast<std::size_t>(g)];
  }

  le::row_model_objective<nl_distribs, lo::sparse_curvature_matrix> obj(
      m, penalties, {}, le::row_curvature::observed_else_expected);
  const auto nt = fit_newton();
  const auto r_starts = le::fit_inner_from_starts(obj, starts, nt);
  const auto r_truth = le::fit_inner(obj, to_point(x_true), nt);

  CHECK(lo::optimizer_succeeded(r_starts.optimizer.status));
  CHECK(lo::optimizer_succeeded(r_truth.optimizer.status));
  const double diff = r_starts.optimizer.value - r_truth.optimizer.value;
  std::printf("MEASURE logistic3_effects %.6g %d\n", diff, r_starts.optimizer.iterations);
  CHECK(diff <= bound_fit);
}
