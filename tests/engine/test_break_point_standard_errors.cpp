// The standard errors by weighted points, compared with those of a second choice of the points.
#include "break_point_slopes.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

using namespace break_point_slopes_test;

namespace {
le::break_point_fit_options held_deviation(double sd) {
  auto o = by_likelihood();
  o.held = {{3, std::log(sd)}};  // the standard deviation of the position
  o.first_points = o.last_points = o.max_points = 1024;
  o.level_intervals = false;
  o.refine_standard_errors = false;
  return o;
}
}  // namespace

TEST_CASE("fit_break_points: standard errors that depend on the choice of the points are flagged" * doctest::test_suite("slow") *
          doctest::skip(on_device)) {
  problem p = slopes(1005, 40, 0.35);
  // Merged histories have no points to choose again.
  const fitted exact(p, histories);
  CHECK(std::isnan(exact.r.standard_error_change));
  p.start = exact.r.estimate;
  const fitted narrow(p, points, held_deviation(0.05));
  const fitted wide(p, points, held_deviation(0.35));
  MESSAGE("MEASURE change at 0.05 " << narrow.r.standard_error_change << " | " << narrow.r.message);
  MESSAGE("MEASURE change at 0.35 " << wide.r.standard_error_change << " | " << wide.r.message);
  CHECK(narrow.r.standard_error_change > 0.1);
  CHECK(says(narrow.r.message, "above the limit of 10"));
  CHECK(says(narrow.r.message, "break-point 1 of term 1, with a standard deviation of 0.05"));
  CHECK(wide.r.standard_error_change < 0.1);
  CHECK(wide.r.standard_error_change > 0.0);
  CHECK_FALSE(says(wide.r.message, "above the limit of 10"));
}
