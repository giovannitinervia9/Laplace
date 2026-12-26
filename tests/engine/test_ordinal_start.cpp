// Marginal criterion evaluation and outer optimization for a cumulative logit
// model where the linearly predicted inner mode leaves the admissible domain.
#include "ordinal_fit_common.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

TEST_CASE("engine ordinal: the search of the criterion where the predicted mode is outside the domain") {
  using namespace ordinal_fit_test;

  constexpr int K = 3;
  constexpr int n = 120;
  constexpr int G = 10;
  constexpr int trials = 3;
  engine_test::rng r(2026122621ULL);
  const ord_t law(K, ld::ordinal_comparison::cumulative, lb::scalar_bijector_map::logit, false,
                  static_cast<double>(trials));

  std::vector<double> one(n, 1.0), x(n), y(static_cast<std::size_t>(n) * K, 0.0), ug(G);
  std::vector<int> group(n);
  for (int g = 0; g < G; ++g) ug[static_cast<std::size_t>(g)] = 0.6 * r.norm();
  for (int i = 0; i < n; ++i) {
    const int g = i % G;
    group[static_cast<std::size_t>(i)] = g;
    x[static_cast<std::size_t>(i)] = 2.0 * r.unif() - 1.0;
    const double eta0 = -1.0 + 0.8 * x[static_cast<std::size_t>(i)] + ug[static_cast<std::size_t>(g)];
    const double eta1 = 1.0 - 0.8 * x[static_cast<std::size_t>(i)] + ug[static_cast<std::size_t>(g)];
    const std::vector<double> counts = draw_counts({eta0, eta1}, K, law, trials, r);
    for (int j = 0; j < K; ++j) y[static_cast<std::size_t>(i) * K + j] = counts[static_cast<std::size_t>(j)];
  }

  le::row_model_spec s;
  s.n_predictors = 2;
  s.distrib = 0;
  s.response_dimension = K;
  s.y = y;
  s.n_global = 4;
  s.n_groups = G;
  s.group_width = 1;
  s.group = group;
  s.design = {
      le::design_column(0, one, 0),
      le::design_column(1, one, 1),
      le::design_column(0, x, 2),
      le::design_column(1, x, 3),
      le::design_group_effect(s, 0, one, 0),
      le::design_group_effect(s, 1, one, 0),
  };
  s.param_value = {0, 1};
  s.distrib_instance = le::make_row_distrib_instance(law);
  const le::row_model m = le::build_row_model(s, 2, 8);

  const std::vector<le::penalty_term> pen = {
      engine_test::group_gaussian_prior(s, 0, 0, 1.0),
      engine_test::univariate_prior(ld::gaussian1_distrib{}, 2, 2, 1, {1}, {1.0}),
  };
  const std::vector<le::penalty_hyperparameter> hyper = {
      le::penalty_hyperparameter{engine_test::log_link()},
      le::penalty_hyperparameter{engine_test::log_link()},
  };
  std::vector<double> x0(static_cast<std::size_t>(m.n_coordinates()), 0.0);
  x0[0] = -1.0;
  x0[1] = 1.0;

  auto make_criterion = [&]() {
    return le::laplace_marginal_criterion<ord_distribs>(m, pen, hyper, {}, {}, x0, tight());
  };

  const std::vector<double> u0 = {std::log(0.5), std::log(0.2)};
  auto c0 = make_criterion();
  lo::optimizer_vector g("g", 2);
  REQUIRE(std::isfinite(c0.value_gradient(vec(u0), g)));
  const std::vector<double> x0hat = c0.inner_point();

  constexpr double h = 1e-4;
  auto cp = make_criterion();
  auto cm = make_criterion();
  REQUIRE(std::isfinite(cp.value(vec({u0[0], u0[1] + h}))));
  REQUIRE(std::isfinite(cm.value(vec({u0[0], u0[1] - h}))));
  const std::vector<double> xp = cp.inner_point();
  const std::vector<double> xm = cm.inner_point();
  const std::size_t n_coord = x0hat.size();
  std::vector<double> dx_du1(n_coord, 0.0);
  for (std::size_t j = 0; j < n_coord; ++j) dx_du1[j] = (xp[j] - xm[j]) / (2.0 * h);

  const std::vector<double> dus = {0.5, 1.0, 2.0, 3.0, 4.0};
  bool any_nonpositive = false;
  for (double du : dus) {
    std::vector<double> x_pred(n_coord);
    for (std::size_t j = 0; j < n_coord; ++j) x_pred[j] = x0hat[j] + du * dx_du1[j];
    double min_gap = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; ++i) {
      const double u_i = x_pred[static_cast<std::size_t>(4 + group[static_cast<std::size_t>(i)])];
      const double eta1 = x_pred[0] + x_pred[2] * x[static_cast<std::size_t>(i)] + u_i;
      const double eta2 = x_pred[1] + x_pred[3] * x[static_cast<std::size_t>(i)] + u_i;
      min_gap = std::min(min_gap, eta2 - eta1);
    }
    MESSAGE("du ", du, ": smallest predicted gap ", min_gap);
    if (!(min_gap > 0.0)) any_nonpositive = true;
  }
  CHECK(any_nonpositive);

  lo::dense_curvature_matrix H("H", 2, 2);
  for (double du : dus) {
    auto cw = make_criterion();
    REQUIRE(std::isfinite(cw.value_gradient_curvature(vec(u0), g, H)));
    const std::vector<double> u_step = {u0[0], u0[1] + du};
    const double vw = cw.value(vec(u_step));
    auto cf = make_criterion();
    const double vf = cf.value(vec(u_step));
    CHECK(std::isfinite(vw));
    CHECK(std::isfinite(vf));
    CHECK(std::abs(vw - vf) <= 1e-8 * (1.0 + std::abs(vf)));
  }

  const std::vector<std::vector<double>> starts = {
      {std::log(0.5), std::log(0.2)},
      {std::log(0.05), std::log(0.05)},
      {std::log(3.0), std::log(3.0)},
  };
  std::vector<double> values;
  for (const auto& st : starts) {
    auto c = make_criterion();
    const auto res = le::fit_marginal(c, vec(st));
    CHECK(lo::optimizer_succeeded(res.optimizer.status));
    CHECK(res.counts.inner_failures == 0);
    MESSAGE("fit_marginal: value ", res.optimizer.value, ", predicted_starts ", res.counts.predicted_starts,
            ", refused_trials ", res.counts.refused_trials);
    values.push_back(res.optimizer.value);
  }
  for (std::size_t k = 1; k < values.size(); ++k) {
    CHECK(std::abs(values[k] - values[0]) <= 1e-8 * (1.0 + std::abs(values[0])));
  }
}
