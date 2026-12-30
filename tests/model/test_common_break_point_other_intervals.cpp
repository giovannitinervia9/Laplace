// Intervals and profiles of the numbers beside break-points at places common to all the rows, against least squares and
// against fits with the number held.
#include "common_break_point_data.hpp"

#include <laplace/model/confidence_intervals.hpp>
#include <laplace/model/profile.hpp>

#include <tuple>

using namespace common_break_point_test;

namespace {

constexpr double chi2_95 = 3.841458820694124;
constexpr double half_chi2_95 = 1.920729410347062;

struct jump_data {
  numbers y, z;
  lm::data_table table;
  explicit jump_data(int n = 60) {
    et::rng r(91);
    for (int i = 0; i < n; ++i) {
      z.push_back(10.0 * (i + r.unif()) / n);
      const double eta = z.back() > 3.7 ? 1.9 : 0.8;
      y.push_back(eta + 0.5 * r.norm());
    }
    table.add_column("y", y), table.add_column("z", z);
  }
};

struct grouped_slope_data {
  numbers y, z;
  lm::data_table table;
  grouped_slope_data() {
    et::rng r(23);
    numbers u;
    std::vector<int> g;
    for (int k = 0; k < 8; ++k) u.push_back(0.8 * r.norm());
    for (int i = 0; i < 120; ++i) {
      z.push_back(10.0 * (i + r.unif()) / 120.0), g.push_back(i % 8);
      y.push_back(1.0 + 0.5 * std::max(z.back() - 4.0, 0.0) + u[static_cast<std::size_t>(i % 8)] + 0.4 * r.norm());
    }
    table.add_column("y", y), table.add_column("z", z);
    table.add_factor("g", std::move(g), {"a", "b", "c", "d", "e", "f", "g", "h"});
  }
};

double jump_min_rss(const jump_data& d) {
  const numbers unit(d.y.size(), 1.0), v = distinct(d.z);
  double best = std::numeric_limits<double>::infinity();
  for (std::size_t k = 2; k + 3 < v.size(); ++k) best = std::min(best, regress({unit, after(d.z, v[k])}, d.y).rss);
  return best;
}

// Smallest residual sum of squares over every admissible place v[k], with either the level (hold_change == false) or the
// change (hold_change == true) held at `t` and the other estimated.
double jump_rss_held(const jump_data& d, double t, bool hold_change) {
  const numbers unit(d.y.size(), 1.0), v = distinct(d.z);
  double best = std::numeric_limits<double>::infinity();
  for (std::size_t k = 2; k + 3 < v.size(); ++k) {
    const numbers step = after(d.z, v[k]);
    numbers adj(d.y.size());
    if (hold_change) {
      for (std::size_t i = 0; i < d.y.size(); ++i) adj[i] = d.y[i] - t * step[i];
      best = std::min(best, regress({unit}, adj).rss);
    } else {
      for (std::size_t i = 0; i < d.y.size(); ++i) adj[i] = d.y[i] - t;
      best = std::min(best, regress({step}, adj).rss);
    }
  }
  return best;
}

}  // namespace

TEST_CASE("common break-point other intervals: a jump by maximum likelihood") {
  const jump_data d;
  const lm::fitted_model f = lm::fit(model_of(one() + breaks(lm::jump_change)), d.table, likelihood_options());
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double n = static_cast<double>(d.y.size());
  const double S = jump_min_rss(d);
  const double s = std::sqrt(S / n);

  const auto check_coef = [&](const lm::fitted_quantity& q, bool hold_change, const std::string& label) {
    const lm::result_table ci = lm::confidence_intervals(f, d.table, {q}, {.statistic = lm::lrt_statistic{}});
    REQUIRE(ci.row_count() == 1);
    const double est = ci.numbers("estimate")[0];
    const double rss_est = jump_rss_held(d, est, hold_change);
    int found = 0;
    for (const auto& [end_col, state_col, lr_col] :
         std::vector<std::tuple<const char*, const char*, const char*>>{
             {"lower", "lower_state", "lower_likelihood_ratio"}, {"upper", "upper_state", "upper_likelihood_ratio"}}) {
      if (ci.text(state_col)[0] != "found") continue;
      ++found;
      const double t = ci.numbers(end_col)[0];
      const double exact = n * std::log(jump_rss_held(d, t, hold_change) / rss_est);
      check_close(label + " " + end_col + " exact", exact, chi2_95, 1e-5);
      check_close(label + " " + end_col + " lr", ci.numbers(lr_col)[0], exact, 1e-5);
    }
    CHECK(found == 2);
  };

  check_coef({"mu.change[1]", "intercept", "intercept"}, true, "jump change");
  check_coef({"mu", "intercept", "intercept"}, false, "jump level");

  const lm::result_table ci_sigma = lm::confidence_intervals(f, d.table, {{"sigma"}}, {.statistic = lm::lrt_statistic{}});
  REQUIRE(ci_sigma.row_count() == 1);
  int found_sigma = 0;
  for (const auto& [end_col, state_col, lr_col] :
       std::vector<std::tuple<const char*, const char*, const char*>>{
           {"lower", "lower_state", "lower_likelihood_ratio"}, {"upper", "upper_state", "upper_likelihood_ratio"}}) {
    if (ci_sigma.text(state_col)[0] != "found") continue;
    ++found_sigma;
    const double t = ci_sigma.numbers(end_col)[0];
    const double exact = 2.0 * (n * std::log(t) + S / (2.0 * t * t) - n * std::log(s) - 0.5 * n);
    check_close(std::string("jump sigma ") + end_col + " exact", exact, chi2_95, 1e-5);
    check_close(std::string("jump sigma ") + end_col + " lr", ci_sigma.numbers(lr_col)[0], exact, 1e-5);
  }
  CHECK(found_sigma == 2);
}

TEST_CASE("common break-point other intervals: a slope, against fits with the number held") {
  const slope_data d;
  const lm::fitted_model f = lm::fit(model_of(one() + lm::linear_term("z") + breaks()), d.table, likelihood_options());
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const auto check_held = [&](const lm::fitted_quantity& q, const auto& model_at, const std::string& label) {
    const lm::result_table ci = lm::confidence_intervals(f, d.table, {q}, {.statistic = lm::lrt_statistic{}});
    REQUIRE(ci.row_count() == 1);
    int found = 0;
    for (const auto& [end_col, state_col] :
         std::vector<std::pair<const char*, const char*>>{{"lower", "lower_state"}, {"upper", "upper_state"}}) {
      if (ci.text(state_col)[0] != "found") continue;
      ++found;
      const lm::fitted_model held = lm::fit(model_at(ci.numbers(end_col)[0]), d.table, likelihood_options());
      CAPTURE(held.certificate().reason);
      REQUIRE(held.certificate().state == lm::certificate_state::converged);
      check_close(label + " " + end_col, 2.0 * (held.criterion().value - f.criterion().value), chi2_95, 1e-7);
    }
    CHECK(found == 2);
  };

  check_held({"mu", "linear(z)", "z"},
             [](double t) { return model_of(one() + lm::linear_term("z").hold(t) + breaks()); }, "slope z");
  check_held({"mu.change[1]", "intercept", "intercept"},
             [](double t) { return model_of(one() + lm::linear_term("z") + breaks().change(lm::intercept_term().hold(t))); },
             "slope change");
}

TEST_CASE("common break-point other intervals: score and gradient") {
  const slope_data d;
  const lm::fitted_model f = lm::fit(model_of(one() + lm::linear_term("z") + breaks()), d.table, likelihood_options());
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::fitted_quantity change{"mu.change[1]", "intercept", "intercept"};
  const double estimate = coefficient(f, "mu.change[1]", "intercept");
  const auto V = [&](double t) {
    const lm::fitted_model held =
        lm::fit(model_of(one() + lm::linear_term("z") + breaks().change(lm::intercept_term().hold(t))), d.table,
                likelihood_options());
    CAPTURE(held.certificate().reason);
    REQUIRE(held.certificate().state == lm::certificate_state::converged);
    return held.criterion().value;
  };
  constexpr double h = 1e-3;

  const lm::result_table score_ci = lm::confidence_intervals(f, d.table, {change}, {.statistic = lm::score_statistic{}});
  REQUIRE(score_ci.row_count() == 1);
  int score_found = 0;
  for (const auto& [end_col, state_col] :
       std::vector<std::pair<const char*, const char*>>{{"lower", "lower_state"}, {"upper", "upper_state"}}) {
    if (score_ci.text(state_col)[0] != "found") continue;
    ++score_found;
    const double t = score_ci.numbers(end_col)[0];
    const double vp = V(t + h), v0 = V(t), vm = V(t - h);
    const double slope = (vp - vm) / (2.0 * h);
    const double curvature = (vp - 2.0 * v0 + vm) / (h * h);
    check_close(std::string("score ") + end_col, slope * slope / curvature, chi2_95, 1e-4);
  }
  CHECK(score_found == 2);

  const lm::result_table grad_ci = lm::confidence_intervals(f, d.table, {change}, {.statistic = lm::gradient_statistic{}});
  REQUIRE(grad_ci.row_count() == 1);
  int grad_found = 0;
  for (const auto& [end_col, state_col] :
       std::vector<std::pair<const char*, const char*>>{{"lower", "lower_state"}, {"upper", "upper_state"}}) {
    if (grad_ci.text(state_col)[0] != "found") continue;
    ++grad_found;
    const double t = grad_ci.numbers(end_col)[0];
    const double slope = (V(t + h) - V(t - h)) / (2.0 * h);
    check_close(std::string("gradient ") + end_col, slope * (t - estimate), chi2_95, 1e-4);
  }
  CHECK(grad_found == 2);
}

TEST_CASE("common break-point other intervals: the marginal criterion") {
  const grouped_slope_data d;
  const lm::fitted_model f = lm::fit(model_of(one() + lm::random_term("g") + breaks(lm::slope_change)), d.table);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const auto check_held = [&](const lm::fitted_quantity& q, const auto& model_at, const std::string& label) {
    const lm::result_table ci = lm::confidence_intervals(f, d.table, {q}, {.statistic = lm::lrt_statistic{}});
    REQUIRE(ci.row_count() == 1);
    int found = 0;
    for (const auto& [end_col, state_col] :
         std::vector<std::pair<const char*, const char*>>{{"lower", "lower_state"}, {"upper", "upper_state"}}) {
      if (ci.text(state_col)[0] != "found") continue;
      ++found;
      const lm::fitted_model held = lm::fit(model_at(ci.numbers(end_col)[0]), d.table);
      CAPTURE(held.certificate().reason);
      REQUIRE(held.certificate().state == lm::certificate_state::converged);
      check_close(label + " " + end_col, held.criterion().value - f.criterion().value, half_chi2_95, 1e-5);
    }
    CHECK(found >= 1);
  };

  check_held({"sigma"},
             [](double s) {
               lm::model_description m = model_of(one() + lm::random_term("g") + breaks(lm::slope_change));
               m.parameter("sigma") = lm::intercept_term().hold(std::log(s));
               return m;
             },
             "marginal sigma");

  check_held({"mu", "random(g)", "sd[1]"},
             [](double s) {
               return model_of(one() + lm::random_term("g", {.hyper = {{"sd[1]", lm::hold_value(s)}}}) +
                               breaks(lm::slope_change));
             },
             "marginal sd[1]");
}

TEST_CASE("common break-point other intervals: a profile") {
  const jump_data d;
  const lm::fitted_model f = lm::fit(model_of(one() + breaks(lm::jump_change)), d.table, likelihood_options());
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const double n = static_cast<double>(d.y.size());
  const double S = jump_min_rss(d);
  const double s = std::sqrt(S / n);

  const lm::fitted_profile p = lm::profile(f, d.table, {"sigma"});
  REQUIRE(p.points.row_count() >= 23);
  for (std::size_t i = 0; i < p.points.row_count(); ++i) {
    CHECK(p.points.text("state")[i] == "estimated");
    const double t = p.points.numbers("value")[i];
    const double expected = n * std::log(t) + S / (2.0 * t * t) - n * std::log(s) - 0.5 * n;
    check_close("profile sigma difference", p.points.numbers("criterion_difference")[i], expected, 1e-7);
  }

  const lm::result_table ci = lm::confidence_intervals(f, d.table, {{"sigma"}}, {.statistic = lm::lrt_statistic{}});
  REQUIRE(ci.row_count() == 1);
  check_close("profile lower vs lrt", p.interval.numbers("lower")[0], ci.numbers("lower")[0], 1e-6);
  check_close("profile upper vs lrt", p.interval.numbers("upper")[0], ci.numbers("upper")[0], 1e-6);
}

TEST_CASE("common break-point other intervals: Satterthwaite") {
  const grouped_slope_data d;
  const lm::fitted_model f = lm::fit(model_of(one() + lm::random_term("g") + breaks(lm::slope_change)), d.table);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);

  const lm::fitted_quantity change{"mu.change[1]", "intercept", "intercept"};
  const lm::result_table satt = lm::confidence_intervals(
      f, d.table, {change}, {.statistic = lm::wald_statistic{.reference = lm::wald_reference::satterthwaite}});
  const lm::result_table wald = lm::confidence_intervals(
      f, d.table, {change}, {.statistic = lm::wald_statistic{.covariance = lm::covariance_kind::conditional}});
  REQUIRE(satt.row_count() == 1);
  REQUIRE(wald.row_count() == 1);
  CHECK(satt.text("lower_state")[0] == "found");
  CHECK(satt.text("upper_state")[0] == "found");
  const double est = satt.numbers("estimate")[0];
  const double lo = satt.numbers("lower")[0], hi = satt.numbers("upper")[0];
  CHECK(std::isfinite(lo));
  CHECK(std::isfinite(hi));
  CHECK(lo < est);
  CHECK(est < hi);
  CHECK(hi - lo > wald.numbers("upper")[0] - wald.numbers("lower")[0]);
}
