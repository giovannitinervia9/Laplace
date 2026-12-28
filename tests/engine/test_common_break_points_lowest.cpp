// The search for a common break-point in the logarithm of a standard deviation against the fit of every place, where the
// scan at the fit without the change ranks the places badly.
#include "common_break_point_models.hpp"

#include <laplace/engine/common_break_points.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
namespace le = laplace::engine;
using common_bp_test::bp_distribs;

struct sample {
  std::vector<double> z, y;
};

// normal with mean 0 and log standard deviation: size at z > 6, size at 3 < z <= 7 with two jumps, or size (z - 6)_+; z sorted
sample draw(std::uint64_t seed, bool slope, int in_data, double size, int n) {
  engine_test::rng r(seed);
  sample s;
  for (int j = 0; j < n; ++j) s.z.push_back(10.0 * r.unif());
  std::sort(s.z.begin(), s.z.end());
  for (double z : s.z) {
    const bool inside = in_data == 2 ? z > 3.0 && z <= 7.0 : z > 6.0;
    s.y.push_back(std::exp(size * (slope ? std::max(z - 6.0, 0.0) : (inside ? 1.0 : 0.0))) * r.norm());
  }
  return s;
}

// the mean is a constant; the log standard deviation has a constant, a line for a slope, and K changes
le::common_break_point_problem scale_problem(const sample& s, bool slope, int K) {
  const std::vector<double> one(s.z.size(), 1.0);
  le::common_break_point_problem p;
  p.spec.n_predictors = 2, p.spec.distrib = common_bp_test::kGauss, p.spec.y = s.y;
  int c = 0;
  p.spec.design = {le::design_column(0, one, c++), le::design_column(1, one, c++)};
  if (slope) p.spec.design.push_back(le::design_column(1, s.z, c++));
  le::common_break_point_term term;
  term.kind = slope ? le::break_point_kind::slope : le::break_point_kind::jump;
  term.z = s.z;
  for (int k = 0; k < K; ++k) {
    le::common_break_point_change ch;
    (slope ? ch.slope_entries : ch.jump_entries).assign(1, static_cast<int>(p.spec.design.size()));
    p.spec.design.push_back(le::design_column(1, one, c++));
    if (slope) {
      ch.working_entry = static_cast<int>(p.spec.design.size());
      p.spec.design.push_back(le::design_column(1, one, c++));
    }
    term.change.push_back(ch);
  }
  p.spec.nodes = {engine_test::link_node(1)};
  p.spec.param_value = {0, 2};
  p.spec.n_global = c;
  p.start.assign(static_cast<std::size_t>(c), 0.0);
  p.terms = {term};
  p.build = [](const le::row_model_spec& spec) { return le::build_row_model(spec, 2); };
  return p;
}

// the lowest F of the fits that start at every `step`-th place and try no other
double lowest_from_places(le::common_break_point_problem p, int K, std::size_t step) {
  const std::vector<double> z = p.terms[0].z;
  le::common_break_point_options<bp_distribs> opt;
  opt.trial = false;
  double lowest = std::numeric_limits<double>::infinity();
  const auto from = [&](std::vector<double> places) {
    p.terms[0].start = std::move(places);
    const double f = le::find_common_break_points<bp_distribs>(p, opt).objective;
    if (f < lowest) lowest = f;
  };
  const auto place = [&](std::size_t i) { return 0.5 * (z[i] + z[i + 1]); };
  for (std::size_t i = 2; i + 3 < z.size(); i += step) {
    if (K == 1) from({place(i)});
    for (std::size_t l = i + 3; K == 2 && l + 3 < z.size(); l += step) from({place(i), place(l)});
  }
  return lowest;
}

// the search does not guarantee the lowest place: `missed` is the number of the ten samples in which it ends above it, and
// `worst` the largest excess; in_data changes are in the data, K in the model
void check_lowest(bool slope, int in_data, int K, double size, int n, std::size_t step, int missed, double worst) {
  int above = 0;
  double largest = 0.0;
  for (std::uint64_t seed = 1; seed <= 10; ++seed) {
    CAPTURE(seed);
    const auto p = scale_problem(draw(seed, slope, in_data, size, n), slope, K);
    const auto res = le::find_common_break_points<bp_distribs>(p);
    REQUIRE(res.status == le::common_break_point_status::converged);
    const double excess = res.objective - lowest_from_places(p, K, step);
    above += excess > 1e-6;
    largest = std::max(largest, excess);
    CHECK(res.places_tried[0] < res.places_possible[0]);
  }
  MESSAGE("above the lowest: ", above, " of 10, largest excess ", largest);
  CHECK(above <= missed);
  CHECK(largest <= worst);
}
}  // namespace

TEST_CASE("common break-points lowest: a jump in the log standard deviation") { check_lowest(false, 1, 1, 1.3, 200, 1, 0, 1e-6); }

TEST_CASE("common break-points lowest: a slope in the log standard deviation") { check_lowest(true, 1, 1, 1.0, 200, 8, 0, 1e-6); }

TEST_CASE("common break-points lowest: two jumps in the log standard deviation") { check_lowest(false, 2, 2, 1.3, 60, 1, 0, 1e-6); }

TEST_CASE("common break-points lowest: two jumps where the data have one") {
  check_lowest(false, 1, 2, 1.3, 40, 1, 1, 1.7);  // measured: one sample, 1.631; without the ranking of pairs two, 3.11
}
