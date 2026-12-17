// Tests for starting values and multistart inner fits on recursive row models:
// row_model_start_values on atanh, identity, and non-recursive models,
// fit_inner without x0 over the four starts, branch switches in laplace_marginal_criterion,
// and refusal when a step value's predictor has no intercept.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#include "recursion_models.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace le = laplace::engine;
namespace lo = laplace::optimizers;
namespace ld = laplace::distrib;
using namespace engine_test;

lo::newton_optimizer<> tight() {
  lo::newton_optimizer<> nt;
  nt.stop_rule.tolerance = 1e-15;
  return nt;
}

lo::optimizer_vector vec(const std::vector<double>& v) {
  lo::optimizer_vector x("u", v.size());
  for (std::size_t j = 0; j < v.size(); ++j) x(j) = v[j];
  return x;
}

// Simulated gas(1, 1) Student t (nu = 5) specification with group effects (atanh chart for xi when xi_atanh is true,
// identity otherwise).
le::row_model_spec path_spec(int n_series, int T, double kappa, double xi, std::uint64_t seed,
                             std::vector<double>* truth = nullptr, bool xi_atanh = true) {
  constexpr double b0 = 0.3;
  constexpr double b1 = -0.4;
  constexpr double g0 = -0.2;
  constexpr double g1 = 0.25;

  rng r(seed);
  std::vector<double> u_group(static_cast<std::size_t>(n_series));
  for (int g = 0; g < n_series; ++g) u_group[static_cast<std::size_t>(g)] = 0.3 * r.norm();
  if (truth != nullptr) {
    *truth = {b0, b1, g0, g1, kappa, xi_atanh ? std::atanh(xi) : xi};
    truth->insert(truth->end(), u_group.begin(), u_group.end());
  }

  const int n = n_series * T;
  std::vector<int> ser;
  std::vector<double> ord, y, z, w;
  ser.reserve(static_cast<std::size_t>(n));
  ord.reserve(static_cast<std::size_t>(n));
  y.reserve(static_cast<std::size_t>(n));
  z.reserve(static_cast<std::size_t>(n));
  w.reserve(static_cast<std::size_t>(n));

  for (int s_idx = 0; s_idx < n_series; ++s_idx) {
    double f = 0.0;
    const double ug = u_group[static_cast<std::size_t>(s_idx)];
    for (int t = 0; t < T; ++t) {
      const double zv = r.norm();
      const double wv = r.norm();
      const double mu = b0 + b1 * zv + ug + f;
      const double sigma = std::exp(g0 + g1 * wv);
      const double e = r.norm() / std::sqrt(2.0 * r.gamma(2.5) / 5.0);
      const double yv = mu + sigma * e;
      const double res = yv - mu;
      const double score = 6.0 * res / (5.0 * sigma * sigma + res * res);
      f = kappa * score + xi * f;
      ser.push_back(s_idx);
      ord.push_back(static_cast<double>(t));
      y.push_back(yv);
      z.push_back(zv);
      w.push_back(wv);
    }
  }

  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec s;
  s.n_predictors = 4;
  s.y = y;
  s.n_global = 6;
  s.group = ser;
  s.n_groups = n_series;
  s.group_width = 1;
  s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
              le::design_column(1, w, 3),   le::design_column(2, one, 4), le::design_column(3, one, 5)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  le::pointwise_node sig;
  sig.kind = le::pointwise_node_kind::link;
  sig.input[0] = 1;
  sig.link = log_link();
  s.nodes = {sig};  // value 4
  int xi_val = 3;
  if (xi_atanh) {
    le::pointwise_node ch;
    ch.kind = le::pointwise_node_kind::link;
    ch.input[0] = 3;
    ch.link = laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::atanh};
    s.nodes.push_back(ch);  // value 5
    xi_val = 5;
  }
  s.param_value = {0, 4};
  s.distrib_instance = le::make_row_distrib_instance(
      ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0));
  s.reduction.kind = le::row_reduction_kind::recursion;
  s.reduction.recursion.series = ser;
  s.reduction.recursion.order = ord;
  s.reduction.recursion.state_predictor = 0;
  s.reduction.recursion.step_value = {2, xi_val};
  return s;
}

}  // namespace

TEST_CASE("engine: recursion start values") {
  constexpr double kappas[4] = {0.05, 0.05, 0.2, 0.2};
  constexpr double xis[4] = {0.0, 0.5, 0.0, 0.9};

  for (const bool xi_atanh : {true, false}) {
    const le::row_model_spec s = gas_simulated_spec(6, 40, false, 7, nullptr, xi_atanh);
    const le::row_model m = le::build_row_model(s, 2);
    const std::vector<double> base = le::row_model_start_value<recursive_distribs>(m);
    const std::vector<std::vector<double>> xs = le::row_model_start_values<recursive_distribs>(m);
    REQUIRE(xs.size() == 4);
    for (int k = 0; k < 4; ++k) {
      REQUIRE(xs[k].size() == base.size());
      for (std::size_t j = 0; j < base.size(); ++j) {
        if (j == 4 || j == 5) continue;
        CHECK(xs[k][j] == base[j]);
      }
      CHECK(std::abs(xs[k][4] - kappas[k]) <= 1e-15);
      const double expected_xi = xi_atanh ? std::atanh(xis[k]) : xis[k];
      CHECK(std::abs(xs[k][5] - expected_xi) <= 1e-14);
    }
  }

  le::row_model_spec s_sum = gas_simulated_spec(6, 40, false, 7);
  s_sum.reduction.kind = le::row_reduction_kind::sum;
  const le::row_model m_sum = le::build_row_model(s_sum, 2);
  const std::vector<double> base_sum = le::row_model_start_value<recursive_distribs>(m_sum);
  const std::vector<std::vector<double>> xs_sum = le::row_model_start_values<recursive_distribs>(m_sum);
  REQUIRE(xs_sum.size() == 1);
  CHECK(xs_sum[0] == base_sum);
}

TEST_CASE("engine: recursion fit_inner from the four starts") {
  const le::row_model_spec s = gas_simulated_spec(6, 40, false, 7);
  const le::row_model m = le::build_row_model(s, 2);
  le::row_model_objective<recursive_distribs, lo::dense_curvature_matrix> obj(m, {});

  const le::inner_fit_report rep = le::fit_inner(obj);
  REQUIRE(lo::optimizer_succeeded(rep.optimizer.status));
  CHECK(rep.starts == 4);
  REQUIRE(rep.start_kept >= 0);
  REQUIRE(rep.start_kept < 4);

  const std::vector<std::vector<double>> xs = le::row_model_start_values<recursive_distribs>(m);
  REQUIRE(xs.size() == 4);
  for (int k = 0; k < 4; ++k) {
    const le::inner_fit_report rk = le::fit_inner(obj, vec(xs[k]));
    if (lo::optimizer_succeeded(rk.optimizer.status)) {
      CHECK(rep.optimizer.value <= rk.optimizer.value + 1e-9);
    }
    if (k == rep.start_kept) {
      REQUIRE(lo::optimizer_succeeded(rk.optimizer.status));
      CHECK(std::abs(rep.optimizer.value - rk.optimizer.value) <= 1e-9);
    }
  }
}

TEST_CASE("engine: recursion criterion branch switch at kappa = 0") {
  if (!engine_test::recursion_outer_on_host) {
    MESSAGE("skipped: the outer passes of a recursion run on the host only");
    return;
  }
  lo::newton_optimizer<> outer;
  outer.stop_rule.tolerance = 1e-10;

  {
    const le::row_model_spec s = path_spec(6, 40, 0.0, 0.7, 16, nullptr, false);
    const le::row_model m = le::build_row_model(s, 2, 16);
    const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
    const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
    const std::vector<std::vector<double>> starts = le::row_model_start_values<recursive_distribs>(m);
    le::laplace_marginal_criterion<recursive_distribs> crit(m, pen, hyper, {}, {}, starts[1], tight());
    (void)lo::minimize(outer, crit, vec({std::log(0.1)}));
    MESSAGE(std::string("none seed 16: branch_switches="), crit.counts().branch_switches);
    CHECK(crit.counts().branch_switches > 0);
  }

  {
    const le::row_model_spec s = path_spec(6, 40, 0.6, 0.7, 1, nullptr, false);
    const le::row_model m = le::build_row_model(s, 2, 16);
    const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
    const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
    const std::vector<std::vector<double>> starts = le::row_model_start_values<recursive_distribs>(m);
    le::laplace_marginal_criterion<recursive_distribs> crit(m, pen, hyper, {}, {}, starts[1], tight());
    (void)lo::minimize(outer, crit, vec({std::log(0.1)}));
    MESSAGE(std::string("base seed 1: branch_switches="), crit.counts().branch_switches);
    CHECK(crit.counts().branch_switches == 0);
  }
}

TEST_CASE("engine: recursion start refusal") {
  le::row_model_spec s = gas_simulated_spec(3, 10, false, 7);
  const std::size_t n = s.y.size();
  std::vector<double> cov(n);
  for (std::size_t i = 0; i < n; ++i) cov[i] = static_cast<double>(i + 1) / static_cast<double>(n);
  // Replace kappa predictor's intercept column (predictor 2, coordinate 4) with a covariate.
  s.design[4] = le::design_column(2, cov, 4);
  const le::row_model m = le::build_row_model(s, 2);
  CHECK_THROWS_WITH_AS((void)le::row_model_start_values<recursive_distribs>(m), doctest::Contains("no intercept"),
                       std::invalid_argument);
}
