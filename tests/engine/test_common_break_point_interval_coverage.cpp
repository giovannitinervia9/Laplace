// How often the 95 per cent set of a common break-point holds the true place, on 200 simulated samples a model.
#include "common_break_point_models.hpp"

#include <laplace/engine/common_break_point_interval.hpp>
#include <doctest/doctest.h>

#include <cstdint>
#include <vector>

namespace {
using namespace common_bp_test;

// The mean is 1 + 0.2 z, with a jump and a change of slope at 6, on z uniform between 0 and 10, plus the levels of `groups`
// groups (standard deviation 0.7); the noise has standard deviation 1.
built_problem draw(int seed, le::break_point_kind kind, int n, double jump, double slope, int groups) {
  engine_test::rng r(static_cast<std::uint64_t>(seed));
  std::vector<double> level, z, y;
  std::vector<int> group;
  for (int i = 0; i < groups; ++i) level.push_back(0.7 * r.norm());
  for (int j = 0; j < n; ++j) {
    z.push_back(10.0 * r.unif());
    if (groups > 0) group.push_back(j % groups);
    const double change = z.back() > 6.0 ? jump + slope * (z.back() - 6.0) : 0.0;
    y.push_back(1.0 + 0.2 * z.back() + change + (groups > 0 ? level[static_cast<std::size_t>(j % groups)] : 0.0) + r.norm());
  }
  const bool counted = groups > 0 && kind != le::break_point_kind::slope;
  return make_problem(z, y, true, kind, 1, group, groups, groups > 0, counted);
}

// The share of 200 samples whose set holds the place 6.
double coverage(const le::interval_statistic& statistic, le::break_point_kind kind, int n, double jump, double slope, int groups) {
  constexpr int samples = 200;
  int inside = 0;
  for (int s = 1; s <= samples; ++s) {
    CAPTURE(s);
    const built_problem bp = draw(s, kind, n, jump, slope, groups);
    const le::common_break_point_options<bp_distribs> opt;
    const auto found = le::find_common_break_points<bp_distribs>(bp.problem, opt);
    const auto ci = le::common_break_point_interval_of<bp_distribs>(bp.problem, opt, found, 0, 0, {statistic});
    REQUIRE_FALSE(ci.piece.empty());
    bool holds = false;
    for (const auto& p : ci.piece) holds = holds || (p.lower <= 6.0 && 6.0 <= p.upper);
    inside += holds;
  }
  const double share = static_cast<double>(inside) / samples;
  MESSAGE("coverage ", share);
  return share;
}
}  // namespace

// The place found leaves three rows before it, and the coefficients there are far from those at the other places.
TEST_CASE("common break-point interval coverage: the estimate at an end of the range") {
  const built_problem bp = draw(443, le::break_point_kind::slope_and_jump, 100, 0.5, 0.15, 0);
  const le::common_break_point_options<bp_distribs> opt;
  const auto found = le::find_common_break_points<bp_distribs>(bp.problem, opt);
  REQUIRE(found.place[0][0] < 0.2);
  const auto ci = le::common_break_point_interval_of<bp_distribs>(bp.problem, opt, found, 0, 0);
  CHECK(ci.status == le::common_break_point_interval_status::computed);
  CHECK(ci.message.empty());
}

// The standard error of a share near 0.95 is 0.015. The expected shares are those of longer simulations (docs/numerics.md).
TEST_CASE("common break-point interval coverage: a slope" * doctest::test_suite("slow")) {
  const auto kind = le::break_point_kind::slope;
  CHECK(coverage(le::lrt_statistic{}, kind, 100, 0.0, 1.0, 0) == doctest::Approx(0.925).epsilon(0.045));
  CHECK(coverage(le::score_statistic{}, kind, 100, 0.0, 1.0, 0) == doctest::Approx(0.945).epsilon(0.045));
}

TEST_CASE("common break-point interval coverage: a jump" * doctest::test_suite("slow")) {
  const auto kind = le::break_point_kind::jump;
  CHECK(coverage(le::lrt_statistic{}, kind, 100, 1.0, 0.0, 0) == doctest::Approx(0.943).epsilon(0.045));
  CHECK(coverage(le::lrt_statistic{}, kind, 150, 1.0, 0.0, 15) == doctest::Approx(0.936).epsilon(0.045));
}

TEST_CASE("common break-point interval coverage: a slope and a jump" * doctest::test_suite("slow")) {
  const auto kind = le::break_point_kind::slope_and_jump;
  CHECK(coverage(le::lrt_statistic{}, kind, 100, 2.0, 0.6, 0) == doctest::Approx(0.975).epsilon(0.045));
}
