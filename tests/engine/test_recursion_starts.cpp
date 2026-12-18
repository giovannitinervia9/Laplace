// Tests for starting values and multistart inner fits on recursive row models:
// row_model_start_values on atanh, identity, and non-recursive models,
// fit_inner without x0 over the four starts, branch switches in laplace_marginal_criterion,
// fit_marginal's final check of the starts, the criterion's switch,
// and refusal when a step value's predictor has no intercept.
// Host code: the kernels are launched by the library's functions.

#include <doctest/doctest.h>

#include <laplace/engine/inner_fit.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#include "recursion_models.hpp"

#include <algorithm>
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

// Per-step S4 reference: the same criterion with the starts at every evaluation, minimized directly.
lo::optimizer_report fit_with_starts_every_step(const le::row_model& m, const std::vector<le::penalty_term>& pen,
                                                const std::vector<le::penalty_hyperparameter>& hyper,
                                                const std::vector<double>& x0, const lo::newton_optimizer<>& outer) {
  le::laplace_marginal_criterion<recursive_distribs> c(m, pen, hyper, {}, {}, x0, tight());
  return lo::minimize(outer, c, vec({std::log(0.1)}));
}

// Weak kappa (6 x 40, kappa 0.02): seed 4 restarts after a converged first fit, seed 22 after a stalled one
// (measured over seeds 1 to 30). The restarted V is higher than the first fit's (the inner optimum moves to the
// lower branch); it equals the fit with the starts at every step.
TEST_CASE("engine: fit_marginal checks the recursion starts at the end, weak kappa") {
  for (const std::uint64_t seed : {std::uint64_t{4}, std::uint64_t{22}}) {
    const le::row_model_spec s = path_spec(6, 40, 0.02, 0.7, seed, nullptr, false);
    const le::row_model m = le::build_row_model(s, 2, 16);
    const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
    const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
    const std::vector<std::vector<double>> starts = le::row_model_start_values<recursive_distribs>(m);
    le::laplace_marginal_criterion<recursive_distribs> crit(m, pen, hyper, {}, {}, starts[1], tight());
    lo::newton_optimizer<> outer;
    outer.stop_rule.tolerance = 1e-10;

    const le::marginal_fit_report r = le::fit_marginal(crit, vec({std::log(0.1)}), outer);
    const lo::optimizer_report ref = fit_with_starts_every_step(m, pen, hyper, starts[1], outer);
    le::laplace_marginal_criterion<recursive_distribs> crit2(m, pen, hyper, {}, {}, r.inner_point, tight());
    const double v2 = crit2.value(r.optimizer.point);
    const double eV = std::abs(r.optimizer.value - ref.value) / (1.0 + std::abs(ref.value));
    const double eu = std::abs(r.optimizer.point(0) - ref.point(0)) / (1.0 + std::abs(ref.point(0)));
    const double e2 = std::abs(v2 - r.optimizer.value) / (1.0 + std::abs(r.optimizer.value));
    MESSAGE("weak kappa seed ", seed, ": F warm ", r.inner_value_warm_at_check, " F start ", r.inner_value_start_at_check,
            ", V before restart ", r.value_before_restart, " (", r.outer_iterations_before_restart, " iterations), V ",
            r.optimizer.value, " (", r.optimizer.iterations, "), per-step starts V ", ref.value, " u ", ref.point(0),
            ": rel errors V ", eV, " u ", eu, ", recheck ", e2, ", inner fits ", r.counts.inner_fits);
    REQUIRE(lo::optimizer_succeeded(r.optimizer.status));
    REQUIRE(lo::optimizer_succeeded(ref.status));
    CHECK(r.recursion_start_checked);
    REQUIRE(r.recursion_start_restarted);
    CHECK(r.inner_value_start_at_check < r.inner_value_warm_at_check - 1e-6);
    CHECK(std::isfinite(r.value_before_restart));
    CHECK(crit.recursion_starts());
    CHECK(!crit2.last_branch_switch());  // no start beats the restarted point
    CHECK(e2 <= 1e-8);  // measured 0 and 1.7e-16
    CHECK(eV <= 1e-8);  // measured 1.1e-14 and 3.3e-14
    // both outer fits stop on Newton's decrement at 1e-10, which leaves u known to about its square root:
    // measured 5.0e-7 (seed 4) and 7.9e-7 (seed 22), while V agrees to 3.3e-14
    CHECK(eu <= 2e-6);
  }
}

TEST_CASE("engine: fit_marginal checks the recursion starts at the end, identified") {
  const le::row_model_spec s = path_spec(10, 100, 0.6, 0.7, 1, nullptr, false);
  const le::row_model m = le::build_row_model(s, 2, 16);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
  const std::vector<std::vector<double>> starts = le::row_model_start_values<recursive_distribs>(m);
  le::laplace_marginal_criterion<recursive_distribs> c_on(m, pen, hyper, {}, {}, starts[1], tight());
  le::laplace_marginal_criterion<recursive_distribs> c_off(m, pen, hyper, {}, {}, starts[1], tight());
  c_off.set_recursion_starts(false);
  lo::newton_optimizer<> outer;
  outer.stop_rule.tolerance = 1e-10;
  const lo::optimizer_vector u0 = vec({std::log(0.1)});

  const le::marginal_fit_report ron = le::fit_marginal(c_on, u0, outer);
  const le::marginal_fit_report roff = le::fit_marginal(c_off, u0, outer);
  REQUIRE(lo::optimizer_succeeded(ron.optimizer.status));
  REQUIRE(lo::optimizer_succeeded(roff.optimizer.status));
  CHECK(ron.recursion_start_checked);
  CHECK(!ron.recursion_start_restarted);
  CHECK(!roff.recursion_start_checked);
  CHECK(!roff.recursion_start_restarted);
  CHECK(!c_off.recursion_starts());
  CHECK(ron.inner_value_start_at_check >= ron.inner_value_warm_at_check - 1e-6);

  // the two fits run the same outer path; on CUDA the outer passes add through atomics whose order
  // varies between runs, so the results agree to rounding, not bit for bit (gcc: identical)
  const double dV = std::abs(ron.optimizer.value - roff.optimizer.value) / (1.0 + std::abs(roff.optimizer.value));
  const double du = std::abs(ron.optimizer.point(0) - roff.optimizer.point(0)) / (1.0 + std::abs(roff.optimizer.point(0)));
  REQUIRE(ron.inner_point.size() == roff.inner_point.size());
  double dx = 0.0;
  for (std::size_t i = 0; i < ron.inner_point.size(); ++i)
    dx = std::max(dx, std::abs(ron.inner_point[i] - roff.inner_point[i]) / (1.0 + std::abs(roff.inner_point[i])));
  MESSAGE("identified: rel differences V ", dV, " u ", du, " inner point ", dx);
  // CUDA, 8 runs: V at most 7.8e-16, inner point at most 3.7e-16, u 4.7e-8 to 6.3e-7 (u, the log variance of the
  // group effect, ends near -13.2, where the criterion is flat and Newton's stop on its decrement leaves u loose)
  CHECK(dV <= 1e-14);
  CHECK(du <= 2e-6);
  CHECK(ron.optimizer.iterations == roff.optimizer.iterations);
  CHECK(dx <= 1e-14);

  CHECK(c_on.n_recursion_starts() == 4);
  CHECK(ron.counts.inner_fits == roff.counts.inner_fits + 1 + c_on.n_recursion_starts());
  CHECK(ron.counts.branch_switches == 0);

  MESSAGE(std::string("identified: inner_fits_on="), ron.counts.inner_fits,
          std::string(" inner_fits_off="), roff.counts.inner_fits,
          std::string(" branch_switches="), ron.counts.branch_switches,
          std::string(" value_on="), ron.optimizer.value,
          std::string(" value_off="), roff.optimizer.value,
          std::string(" inner_warm="), ron.inner_value_warm_at_check,
          std::string(" inner_start="), ron.inner_value_start_at_check);
}

TEST_CASE("engine: recursion starts switch of the criterion") {
  const le::row_model_spec s = path_spec(6, 40, 0.6, 0.7, 1, nullptr, false);
  const le::row_model m = le::build_row_model(s, 2, 16);
  const std::vector<le::penalty_term> pen = {group_gaussian_prior(s, 0, 0, 1.0)};
  const std::vector<le::penalty_hyperparameter> hyper = {{log_link()}};
  const std::vector<std::vector<double>> starts = le::row_model_start_values<recursive_distribs>(m);
  le::laplace_marginal_criterion<recursive_distribs> crit(m, pen, hyper, {}, {}, starts[1], tight());

  CHECK(crit.recursion_starts());
  CHECK(crit.n_recursion_starts() == 4);

  const double v1 = crit.value(vec({std::log(0.2)}));
  CHECK(crit.counts().inner_fits == 5);
  CHECK(std::isfinite(crit.last_warm_inner_value()));
  CHECK(std::isfinite(crit.last_start_inner_value()));
  const double warm1 = crit.last_warm_inner_value();
  const double start1 = crit.last_start_inner_value();

  crit.set_recursion_starts(false);
  const double v2 = crit.value(vec({std::log(0.3)}));
  CHECK(crit.counts().inner_fits == 6);
  CHECK(std::isnan(crit.last_warm_inner_value()));
  CHECK(std::isnan(crit.last_start_inner_value()));

  (void)crit.value(vec({std::log(0.3)}));
  CHECK(crit.counts().inner_fits == 6);

  crit.set_recursion_starts(true);
  const double v3 = crit.value(vec({std::log(0.3)}));
  CHECK(crit.counts().inner_fits == 11);

  MESSAGE(std::string("switch: v1="), v1,
          std::string(" warm1="), warm1,
          std::string(" start1="), start1,
          std::string(" v2="), v2,
          std::string(" v3="), v3,
          std::string(" inner_fits="), crit.counts().inner_fits);

  const le::row_model_spec sg = gauss_spec(400, 10, 31);
  const le::row_model mg = le::build_row_model(sg, 2, 16);
  const std::vector<le::penalty_term> peng = {group_gaussian_prior(sg, 0, 0, 1.0)};
  const std::vector<double> x0g(static_cast<std::size_t>(sg.n_global + sg.n_groups), 0.0);
  le::laplace_marginal_criterion<engine_distribs> critg(mg, peng, hyper, {}, {}, x0g, tight());
  CHECK(critg.n_recursion_starts() == 0);
  lo::newton_optimizer<> outer;
  outer.stop_rule.tolerance = 1e-10;
  const le::marginal_fit_report rg = le::fit_marginal(critg, vec({std::log(0.1)}), outer);
  REQUIRE(lo::optimizer_succeeded(rg.optimizer.status));
  CHECK(!rg.recursion_start_checked);
  CHECK(!rg.recursion_start_restarted);
  MESSAGE(std::string("non-recursive gauss: value="), rg.optimizer.value,
          std::string(" inner_fits="), rg.counts.inner_fits);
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
