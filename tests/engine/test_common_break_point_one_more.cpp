// The scan of one more break-point beside those found, against the score statistic written out for a Gaussian model, its
// refusals, and the share of samples rejected with one break-point in the data and in the model.
#include "common_break_point_models.hpp"

#include <laplace/engine/common_break_points.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {
using namespace common_bp_test;
using kind_type = le::break_point_kind;
using matrix = std::vector<std::vector<double>>;

// solves a x = b by elimination with row exchanges
std::vector<double> solve(matrix a, std::vector<double> b) {
  const std::size_t n = b.size();
  for (std::size_t i = 0; i < n; ++i) {
    std::size_t top = i;
    for (std::size_t r = i + 1; r < n; ++r)
      if (std::abs(a[r][i]) > std::abs(a[top][i])) top = r;
    std::swap(a[i], a[top]);
    std::swap(b[i], b[top]);
    for (std::size_t r = i + 1; r < n; ++r) {
      const double f = a[r][i] / a[i][i];
      for (std::size_t c = i; c < n; ++c) a[r][c] -= f * a[i][c];
      b[r] -= f * b[i];
    }
  }
  for (std::size_t i = n; i-- > 0;) {
    for (std::size_t c = i + 1; c < n; ++c) b[i] -= a[i][c] * b[c];
    b[i] /= a[i][i];
  }
  return b;
}

// U^2 / J of the column `x`, with U = x' e / s2 and J = (x' x - x' Z H^-1 Z' x / s2) / s2, H = Z' Z / s2 + penalty; e the
// residuals and s2 the variance of the fit. The columns Z: line, change at `place`, its working column when it is a slope,
// one column for each group, whose coefficients have the variance `group_variance`.
double statistic_of(const ref_data& d, const std::vector<double>& y, const std::vector<double>& x, kind_type kind, double place,
                    double effect, double s2, const std::vector<double>& fitted, bool groups, double group_variance) {
  const std::size_t n = y.size();
  matrix z(n);
  for (std::size_t j = 0; j < n; ++j) {
    z[j] = {1.0, d.z[j]};
    const double after = d.z[j] > place ? 1.0 : 0.0;
    if (kind == kind_type::slope) {
      z[j].push_back(after * (d.z[j] - place));
      z[j].push_back(-effect * after);
    } else {
      z[j].push_back(after);
    }
    if (groups)
      for (int g = 0; g < 4; ++g) z[j].push_back(d.g[j] == g ? 1.0 : 0.0);
  }
  const std::size_t p = z[0].size();
  matrix h(p, std::vector<double>(p, 0.0));
  std::vector<double> zx(p, 0.0);
  double u = 0.0, xx = 0.0;
  for (std::size_t j = 0; j < n; ++j) {
    u += x[j] * (y[j] - fitted[j]) / s2;
    xx += x[j] * x[j] / s2;
    for (std::size_t a = 0; a < p; ++a) {
      zx[a] += z[j][a] * x[j] / s2;
      for (std::size_t b = 0; b < p; ++b) h[a][b] += z[j][a] * z[j][b] / s2;
    }
  }
  if (groups)
    for (std::size_t a = p - 4; a < p; ++a) h[a][a] += 1.0 / group_variance;
  const std::vector<double> w = solve(h, zx);
  for (std::size_t a = 0; a < p; ++a) xx -= zx[a] * w[a];
  return u * u / xx;
}

// the statistics of a term with one change found against the formula
void check_against_formula(const case_desc& cd) {
  const ref_data d = load_data();
  const std::vector<double>& y = case_y(d, cd.id);
  const built_problem bp = cd.has_groups ? make_problem(d.z, y, cd.gaussian, cd.kind, cd.K, d.g, 4, true, true)
                                         : make_reference_problem(d, cd);
  const le::common_break_point_options<bp_distribs> opt;
  const auto found = le::find_common_break_points<bp_distribs>(bp.problem, opt);
  REQUIRE(found.status == le::common_break_point_status::converged);
  REQUIRE(found.on_value[0][0] == 0);
  const auto scan = le::scan_one_more_break_point<bp_distribs>(bp.problem, opt, found, 0);
  REQUIRE(scan.place.size() > 5);
  const double place = found.place[0][0], effect = found.x[static_cast<std::size_t>(bp.effect_coords[0])];
  const double sd = std::exp(found.x[static_cast<std::size_t>(bp.log_sd_coord)]);
  const std::size_t N = found.x.size();
  std::vector<double> fitted;
  for (std::size_t j = 0; j < y.size(); ++j) {
    const double after = d.z[j] > place ? 1.0 : 0.0;
    double m = found.x[0] + found.x[1] * d.z[j] + effect * after * (cd.kind == kind_type::slope ? d.z[j] - place : 1.0);
    if (cd.has_groups) m += found.x[N - 4 + static_cast<std::size_t>(d.g[j])];
    fitted.push_back(m);
  }
  const double group_variance = cd.has_groups ? std::exp(2.0 * found.hyperparameter[0]) : 1.0;
  double worst = 0.0;
  int used = 0;
  for (std::size_t c = 0; c < scan.place.size(); ++c) {
    if (!scan.usable[c]) continue;
    ++used;
    std::vector<double> x;
    for (double z : d.z) x.push_back(cd.kind == kind_type::slope ? std::max(z - scan.place[c], 0.0) : (z > scan.place[c] ? 1.0 : 0.0));
    const double expected =
        statistic_of(d, y, x, cd.kind, place, effect, sd * sd, fitted, cd.has_groups, group_variance);
    worst = std::max(worst, std::abs(scan.statistic[c] - expected) / (1.0 + expected));
  }
  MESSAGE("case ", cd.id, ": ", used, " places, largest relative error ", worst);
  CHECK(used > 5);
  CHECK(worst <= 1e-6);
}

// share of 500 samples with one change of size `size` at 6 that the test of a second one rejects at 0.05, and by the curve bound
void check_size(kind_type kind, double size) {
  constexpr int samples = 500, n = 100;
  int by_draws = 0, by_bound = 0;
  for (int s = 1; s <= samples; ++s) {
    engine_test::rng r(static_cast<std::uint64_t>(s));
    std::vector<double> z, y;
    for (int j = 0; j < n; ++j) {
      z.push_back(10.0 * r.unif());
      const double change = z.back() > 6.0 ? size * (kind == kind_type::slope ? z.back() - 6.0 : 1.0) : 0.0;
      y.push_back(1.0 + 0.05 * z.back() + change + r.norm());
    }
    const auto bp = make_problem(z, y, true, kind, 1);
    const auto found = le::find_common_break_points<bp_distribs>(bp.problem);
    const auto scan = le::scan_one_more_break_point<bp_distribs>(bp.problem, {}, found, 0);
    by_draws += le::largest_score_normal_draws(scan, 2000, static_cast<std::uint64_t>(1000 + s)) <= 0.05;
    if (kind == kind_type::slope) by_bound += le::largest_score_curve_bound(scan) <= 0.05;
  }
  MESSAGE("rejected of ", samples, ": ", by_draws, " by the draws, ", by_bound, " by the bound");
  // four standard errors about 0.05
  CHECK(by_draws >= 6);
  CHECK(by_draws <= 44);
  CHECK(by_bound <= 44);
}
}  // namespace

TEST_CASE("common break-point one more: the statistics of a Gaussian model from the formula") {
  const auto cases = all_cases();
  for (std::size_t id : {std::size_t{0}, std::size_t{3}, std::size_t{7}, std::size_t{8}}) {
    CAPTURE(id);
    check_against_formula(cases[id]);
  }
  check_against_formula({7, true, kind_type::jump, 1, true});  // a jump beside random effects
}

TEST_CASE("common break-point one more: the places, and what is refused") {
  const ref_data d = load_data();
  const auto cases = all_cases();
  built_problem bp = make_reference_problem(d, cases[0]);
  const le::common_break_point_options<bp_distribs> opt;
  auto found = le::find_common_break_points<bp_distribs>(bp.problem, opt);
  const auto scan = [&](int term, const std::vector<double>& place = {}) {
    return le::scan_one_more_break_point<bp_distribs>(bp.problem, opt, found, term, place);
  };
  const double at = found.place[0][0];
  for (double c : scan(0).place) CHECK(le::break_point_places_are_admissible(d.z, {std::min(c, at), std::max(c, at)}));
  CHECK(scan(0, {at - 0.01, at + 3.0}).place == std::vector<double>{at + 3.0});
  CHECK_THROWS_AS((void)scan(0, {at + 0.01}), std::invalid_argument);
  CHECK_THROWS_AS((void)scan(1), std::invalid_argument);
  bp.problem.terms[0].same_equation = false;
  CHECK_THROWS_AS((void)scan(0), std::invalid_argument);
  bp.problem.terms[0].same_equation = true;
  found.status = le::common_break_point_status::fit_failed;
  CHECK_THROWS_AS((void)scan(0), std::invalid_argument);
  found.status = le::common_break_point_status::converged;
  found.x.pop_back();
  CHECK_THROWS_AS((void)scan(0), std::invalid_argument);
}

TEST_CASE("common break-point one more: the share of samples rejected with one slope" * doctest::test_suite("slow")) {
  check_size(kind_type::slope, 1.0);
}

TEST_CASE("common break-point one more: the share of samples rejected with one jump" * doctest::test_suite("slow")) {
  check_size(kind_type::jump, 2.0);
}
