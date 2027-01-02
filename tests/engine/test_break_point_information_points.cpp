// Standard errors by weighted points that depend on the choice of the points, computed again with more of them.
#include "break_point_slopes.hpp"

#include <algorithm>
#include <cmath>

using namespace break_point_slopes_test;

namespace {

// The standard deviation of the position is held, and the starts are the estimates by merged histories.
struct with_and_without {
  le::break_point_fit_options o = by_likelihood();
  problem p;
  fitted without, with;

  with_and_without(int seed, double sd) : p(slopes(seed, 8, 1.0)), without(start(seed, sd)), with(again()) {}

 private:
  fitted start(int, double sd) {
    o.held = {{3, std::log(sd)}};
    const fitted exact(p, histories, o);
    p.start = exact.r.estimate;
    o.first_points = o.last_points = o.max_points = 4096;
    o.level_intervals = false;
    o.refine_standard_errors = false;
    return fitted(p, points, o);
  }
  fitted again() {
    o.refine_standard_errors = true;
    return fitted(p, points, o);
  }
};

}  // namespace

TEST_CASE("fit_break_points: standard errors that depend on the points are computed again with more of them" *
          doctest::test_suite("slow") * doctest::skip(on_device)) {
  with_and_without b(1005, 0.1);
  const auto &old = b.without.r, &now = b.with.r;
  MESSAGE("MEASURE change " << old.standard_error_change << " then " << now.standard_error_change << " with "
                            << now.standard_error_points << " points");
  // Left out by the option: the warning stays.
  CHECK(old.standard_error_change > 0.1);
  CHECK(old.standard_error_points == 0);
  CHECK(old.search_root.empty());
  CHECK(says(old.message, "above the limit of 10"));
  // Computed again: the warning goes, and only the second derivatives change.
  CHECK(now.standard_error_change < 0.1);
  CHECK(now.standard_error_points == 16384);
  CHECK_FALSE(says(now.message, "above the limit of 10"));
  CHECK(says(now.message, "computed with 16384 points"));
  CHECK(now.estimate == old.estimate);
  CHECK(now.log_likelihood == old.log_likelihood);
  CHECK(now.n_points == old.n_points);
  CHECK(now.converged == old.converged);
  CHECK(now.search_root == old.covariance_root);
  CHECK(now.covariance_root != old.covariance_root);

  const auto weights = le::break_point_level_weights(b.with.c.terms()[0], 0, b.with.c.n_hyperparameters(), b.with.c.n_outer());
  const auto& z = b.with.c.terms()[0].z;
  const auto [lo, hi] = std::minmax_element(z.begin(), z.end());
  auto o = b.o;
  // The limits by likelihood ratio do not move by a bit, and the standard error beside them is the new one.
  const auto ratio = le::break_point_profile_interval(b.with.c, now, weights, *lo, *hi, o, 0, 0);
  const auto ratio_old = le::break_point_profile_interval(b.without.c, old, weights, *lo, *hi, o, 0, 0);
  CHECK(ratio.lower.value == ratio_old.lower.value);
  CHECK(ratio.upper.value == ratio_old.upper.value);
  CHECK(ratio.standard_error != ratio_old.standard_error);
  // A Wald interval reads the same covariance matrix.
  o.interval.statistic = laplace::engine::wald_statistic{};
  const auto wald = le::break_point_profile_interval(b.with.c, now, weights, *lo, *hi, o, 0, 0);
  CHECK(wald.standard_error == ratio.standard_error);
}

TEST_CASE("fit_break_points: standard errors that do not depend on the points are left as they are" *
          doctest::test_suite("slow") * doctest::skip(on_device)) {
  with_and_without b(1003, 0.1);
  const auto &old = b.without.r, &now = b.with.r;
  CHECK(now.standard_error_points == 0);
  CHECK(now.search_root.empty());
  CHECK(now.estimate == old.estimate);
  CHECK(now.covariance_root == old.covariance_root);
  CHECK(now.standard_error_change == old.standard_error_change);
  CHECK(now.message == old.message);
}
