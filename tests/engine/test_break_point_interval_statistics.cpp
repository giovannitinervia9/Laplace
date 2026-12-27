// Intervals of break-point fits with the four statistics of interval_request: score, gradient, Wald, inflection and
// refused requests.
#include "break_point_slopes.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

using namespace break_point_slopes_test;

namespace {

le::break_point_fit_options without_intervals() {
  le::break_point_fit_options o = by_likelihood();
  o.level_intervals = false;
  return o;
}

}  // namespace

TEST_CASE("break-point interval: score and gradient limits by their definition" * doctest::skip(on_device)) {
  const problem p = slopes(1002, 20, 1.0);
  const std::vector<le::break_point_held> base_held{{6, 0.0}, {3, std::log(0.7)}};
  const double h = 0.05;

  const auto check_statistic = [&](const le::interval_statistic& stat_kind, const std::string& kind_name, bool is_score) {
    le::break_point_fit_options o = by_likelihood();
    o.held = base_held;
    o.interval.statistic = stat_kind;
    const fitted f(p, histories, o);
    REQUIRE(f.r.converged);
    REQUIRE(f.r.levels.size() == 1);
    const auto& l = f.r.levels[0];
    const double M_hat = -f.r.log_likelihood;

    for (const bool is_lower : {true, false}) {
      const auto& side = is_lower ? l.lower : l.upper;
      const std::string where = is_lower ? "lower" : "upper";
      CAPTURE(kind_name);
      CAPTURE(where);
      REQUIRE(side.state == le::break_point_limit_state::found);
      const double e = side.value;

      const auto fit_at = [&](double val) {
        auto at = without_intervals();
        at.held = base_held;
        at.held.push_back({8, val});
        const fitted g(p, histories, at);
        REQUIRE(g.r.converged);
        return -g.r.log_likelihood;
      };
      const double M_minus = fit_at(e - h);
      const double M0 = fit_at(e);
      const double M_plus = fit_at(e + h);
      const double slope = (M_plus - M_minus) / (2.0 * h);
      const double curvature = (M_plus - 2.0 * M0 + M_minus) / (h * h);
      const double stat = is_score ? slope * slope / curvature : slope * (e - l.estimate);
      const double lr_ref = 2.0 * (M0 - M_hat);
      MESSAGE("MEASURE " << kind_name << " " << where << ": stat " << stat << " diff " << (stat - 3.8415) << " lr "
                         << side.likelihood_ratio << " ref " << lr_ref << " lr_diff " << (side.likelihood_ratio - lr_ref));
      CHECK(std::abs(stat - 3.8415) < 3e-3);
      CHECK(std::abs(side.likelihood_ratio - lr_ref) < 2e-4);
    }
  };

  check_statistic(le::score_statistic{}, "score", true);
  check_statistic(le::gradient_statistic{}, "gradient", false);
}

TEST_CASE("break-point interval: Wald, and what it needs" * doctest::skip(on_device)) {
  const problem p = slopes(1002, 20, 1.0);
  le::break_point_fit_options o = by_likelihood();
  o.held = {{6, 0.0}, {3, std::log(0.7)}};
  o.interval.statistic = le::wald_statistic{};
  fitted f(p, histories, o);
  REQUIRE(f.r.converged);
  REQUIRE(f.r.levels.size() == 1);
  const auto& l = f.r.levels[0];
  REQUIRE(l.lower.state == le::break_point_limit_state::found);
  REQUIRE(l.upper.state == le::break_point_limit_state::found);
  CHECK(std::isnan(l.lower.likelihood_ratio));
  CHECK(std::isnan(l.upper.likelihood_ratio));
  const double want_lo = l.estimate - 1.959964 * l.standard_error;
  const double want_hi = l.estimate + 1.959964 * l.standard_error;
  MESSAGE("MEASURE wald: lower diff " << (l.lower.value - want_lo) << " upper diff " << (l.upper.value - want_hi) << " se "
                                      << l.standard_error);
  CHECK(std::abs(l.lower.value - want_lo) < 1e-6 * l.standard_error);
  CHECK(std::abs(l.upper.value - want_hi) < 1e-6 * l.standard_error);
  CHECK(says(f.r.message, "Wald interval"));
  CHECK(says(f.r.message, "By the likelihood ratio the lower limit is"));
  CHECK(l.lower.searches > 0);

  o.level_intervals = false;
  const auto [lo, hi] = std::minmax_element(p.terms[0].z.begin(), p.terms[0].z.end());
  const auto direct = le::break_point_profile_interval(f.c, f.r, l.weights, *lo, *hi, o, 0, 0);
  REQUIRE(direct.lower.state == le::break_point_limit_state::found);
  REQUIRE(direct.upper.state == le::break_point_limit_state::found);
  MESSAGE("MEASURE wald direct: lower diff " << (direct.lower.value - l.lower.value) << " upper diff "
                                             << (direct.upper.value - l.upper.value));
  CHECK(std::abs(direct.lower.value - l.lower.value) < 1e-12);
  CHECK(std::abs(direct.upper.value - l.upper.value) < 1e-12);
  CHECK(direct.lower.searches == 0);
  // the kind left to the library is `conditional`
  o.interval.statistic = le::wald_statistic{.covariance = le::covariance_kind::conditional};
  const auto named = le::break_point_profile_interval(f.c, f.r, l.weights, *lo, *hi, o, 0, 0);
  CHECK(named.lower.value == direct.lower.value);
  CHECK(named.upper.value == direct.upper.value);
  CHECK(direct.upper.searches == 0);
}

TEST_CASE("break-point interval: a score limit at an inflection" * doctest::test_suite("slow") * doctest::skip(on_device)) {
  const problem p = slopes(1004, 40, 0.35);
  fitted f(p, histories, without_intervals());
  REQUIRE(f.r.converged);
  host_vector w(f.r.estimate.size(), 0.0);
  w[3] = 1.0;

  const auto by_lrt = le::break_point_profile_interval(f.c, f.r, w, -12.0, 5.0);
  // A far fit ends here without settling, with a loss above that of a limit: the search must not close in on it.
  CHECK(by_lrt.lower.state == le::break_point_limit_state::open);
  CHECK(by_lrt.lower.loss < 1.0);

  le::break_point_fit_options o = by_likelihood();
  o.interval.statistic = le::score_statistic{};
  const auto by_score = le::break_point_profile_interval(f.c, f.r, w, -12.0, 5.0, o);
  REQUIRE(by_score.lower.state == le::break_point_limit_state::found);
  CHECK(by_score.lower.from_inflection);
  CHECK(by_score.lower.likelihood_ratio < 3.8415);
  CHECK(says(by_score.message, "comes from the inflection"));
  CHECK_FALSE(by_score.upper.from_inflection);

  auto at = without_intervals();
  at.held = {{3, by_score.lower.value}};
  const fitted edge(p, histories, at);
  REQUIRE(edge.r.converged);
  const double lr_ref = 2.0 * (f.r.log_likelihood - edge.r.log_likelihood);
  MESSAGE("MEASURE inflection: limit " << by_score.lower.value << " lr " << by_score.lower.likelihood_ratio << " ref " << lr_ref
                                       << " diff " << (by_score.lower.likelihood_ratio - lr_ref));
  CHECK(std::abs(by_score.lower.likelihood_ratio - lr_ref) < 0.01);
}

TEST_CASE("break-point interval: requests that are refused" * doctest::skip(on_device)) {
  const problem p = slopes(1002, 20, 1.0);
  const le::row_model model = le::build_row_model(p.spec, 2, 4);
  le::break_point_subjects_options so;
  so.route = histories;
  le::break_point_subjects<distribs> c(model, p.terms, p.laws,
                                       std::vector<le::penalty_hyperparameter>(static_cast<std::size_t>(p.n_hyperparameters)), so);

  for (const double level : {0.0, 1.0, std::numeric_limits<double>::quiet_NaN()}) {
    le::break_point_fit_options o = by_likelihood();
    o.interval.level = level;
    CHECK_THROWS_AS(le::fit_break_points(c, {p.start}, o), std::invalid_argument);
  }
  {
    le::break_point_fit_options o = by_likelihood();
    o.interval.iteration_budget = 0;
    CHECK_THROWS_AS(le::fit_break_points(c, {p.start}, o), std::invalid_argument);
  }
  {
    le::break_point_fit_options o = by_likelihood();
    o.interval.statistic = le::wald_statistic{le::covariance_kind::with_criterion_uncertainty, le::wald_reference::chi_squared};
    CHECK_THROWS_AS(le::fit_break_points(c, {p.start}, o), std::invalid_argument);
  }
  {
    le::break_point_fit_options o = by_likelihood();
    o.interval.statistic = le::wald_statistic{le::covariance_kind::conditional, le::wald_reference::satterthwaite};
    CHECK_THROWS_AS(le::fit_break_points(c, {p.start}, o), std::invalid_argument);
  }

  fitted f(slopes(1023, 40, 0.35), histories, without_intervals());
  REQUIRE(f.r.converged);
  REQUIRE(std::count(f.r.at_limit.begin(), f.r.at_limit.end(), 3) == 1);
  host_vector w(f.r.estimate.size(), 0.0);
  w[3] = 1.0;

  le::break_point_fit_options o = by_likelihood();
  o.interval.statistic = le::wald_statistic{};
  CHECK_THROWS_AS(le::break_point_profile_interval(f.c, f.r, w, -12.0, 5.0, o), std::invalid_argument);

  o.interval.statistic = le::gradient_statistic{};
  CHECK_THROWS_AS(le::break_point_profile_interval(f.c, f.r, w, -12.0, 5.0, o), std::invalid_argument);

  o.interval.statistic = le::score_statistic{};
  const auto by_score = le::break_point_profile_interval(f.c, f.r, w, -12.0, 5.0, o);
  CHECK(by_score.lower.state == le::break_point_limit_state::open);
  CHECK(by_score.upper.state == le::break_point_limit_state::found);
  CHECK(std::isfinite(by_score.upper.value));
}
