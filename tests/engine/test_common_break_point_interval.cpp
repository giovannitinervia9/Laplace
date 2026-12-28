// The confidence set of a common break-point against mpmath, its refusals, and a profile fitted another way.
#include "common_break_point_models.hpp"

#include <laplace/engine/common_break_point_interval.hpp>
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace {
using namespace common_bp_test;
using interval_status = le::common_break_point_interval_status;

le::interval_statistic statistic_of(int code) {
  switch (code) {
    case 0: return le::wald_statistic{};
    case 1: return le::lrt_statistic{};
    case 2: return le::score_statistic{};
    default: return le::gradient_statistic{};
  }
}

struct reference_end {
  bool open;
  double value;
};

using set_key = std::tuple<int, int, int, std::string>;  // case, change, statistic, level

std::map<set_key, std::vector<reference_end>> load_ends() {
  std::ifstream in(std::string(LAPLACE_REFERENCE_DIR) + "/engine_common_break_point_interval.csv");
  REQUIRE(in.good());
  std::map<set_key, std::vector<reference_end>> out;
  std::string line;
  std::getline(in, line);
  while (std::getline(in, line)) {
    std::stringstream s(line);
    std::vector<std::string> f;
    for (std::string field; std::getline(s, field, ',');) f.push_back(field);
    if (f.size() < 7) continue;
    out[{std::stoi(f[0]), std::stoi(f[1]), std::stoi(f[2]), f[3]}].push_back(
        {f[5] == "1", std::strtod(f[6].c_str(), nullptr)});
  }
  return out;
}

// the largest distance of the ends of case `id` from the reference
double worst_end(int id) {
  const ref_data d = load_data();
  const auto cases = all_cases();
  const built_problem bp = make_reference_problem(d, cases[static_cast<std::size_t>(id)]);
  const le::common_break_point_options<bp_distribs> opt;
  const auto found = le::find_common_break_points<bp_distribs>(bp.problem, opt);
  REQUIRE(found.status == le::common_break_point_status::converged);
  double worst = 0.0;
  int sets = 0;
  for (const auto& [key, ends] : load_ends()) {
    if (std::get<0>(key) != id) continue;
    ++sets;
    CAPTURE(std::get<1>(key));
    CAPTURE(std::get<2>(key));
    CAPTURE(std::get<3>(key));
    const auto ci = le::common_break_point_interval_of<bp_distribs>(
        bp.problem, opt, found, 0, std::get<1>(key),
        {statistic_of(std::get<2>(key)), std::strtod(std::get<3>(key).c_str(), nullptr)});
    CHECK(ci.status == interval_status::computed);
    CHECK(ci.message.empty());
    CHECK(ci.places_tried == ci.places_possible);
    REQUIRE(2 * ci.piece.size() == ends.size());
    for (std::size_t i = 0; i < ci.piece.size(); ++i) {
      CHECK(ci.piece[i].lower_found != ends[2 * i].open);
      CHECK(ci.piece[i].upper_found != ends[2 * i + 1].open);
      worst = std::max({worst, std::abs(ci.piece[i].lower - ends[2 * i].value), std::abs(ci.piece[i].upper - ends[2 * i + 1].value)});
    }
  }
  CHECK(sets > 0);
  MESSAGE("case ", id, ": ", sets, " sets, largest distance ", worst);
  return worst;
}
}  // namespace

TEST_CASE("common break-point interval: a slope against mpmath") {
  // the bisection stops at 1e-7 of the range of z, about 1.1e-6
  CHECK(worst_end(0) <= 1.2e-6);
  CHECK(worst_end(2) <= 1.2e-6);
  CHECK(worst_end(8) <= 1.2e-6);
}

TEST_CASE("common break-point interval: a slope beside random effects against mpmath") { CHECK(worst_end(7) <= 2e-6); }

TEST_CASE("common break-point interval: the kinds with a jump against mpmath") {
  for (int id : {3, 4, 5, 6}) CHECK(worst_end(id) == 0.0);
}

TEST_CASE("common break-point interval: the limits and the requests that are refused") {
  using law = le::likelihood_ratio_law;
  CHECK(le::likelihood_ratio_limit(law::chi_squared, 0.95) == doctest::Approx(3.841458820694124).epsilon(1e-14));
  CHECK(le::likelihood_ratio_limit(law::hansen, 0.95) == doctest::Approx(7.352276694155741).epsilon(1e-14));
  CHECK_THROWS_AS((void)le::likelihood_ratio_limit(law::hansen, 1.0), std::invalid_argument);

  using kind = le::break_point_kind;
  const auto check = [](const le::interval_statistic& s, kind k, double level = 0.95, int budget = 50) {
    le::check_common_break_point_interval_request({s, level, budget}, k);
  };
  for (int code : {0, 1, 2, 3}) CHECK_NOTHROW(check(statistic_of(code), kind::slope));
  for (kind k : {kind::jump, kind::slope_and_jump}) {
    CHECK_NOTHROW(check(le::lrt_statistic{}, k));
    for (int code : {0, 2, 3}) CHECK_THROWS_AS(check(statistic_of(code), k), std::invalid_argument);
  }
  CHECK_NOTHROW(check(le::wald_statistic{le::covariance_kind::conditional}, kind::slope));
  CHECK_THROWS_AS(check(le::wald_statistic{le::covariance_kind::with_criterion_uncertainty}, kind::slope), std::invalid_argument);
  CHECK_THROWS_AS(check(le::wald_statistic{{}, le::wald_reference::satterthwaite}, kind::slope), std::invalid_argument);
  CHECK_THROWS_AS(check(le::lrt_statistic{}, kind::slope, 0.0), std::invalid_argument);
  CHECK_THROWS_AS(check(le::lrt_statistic{}, kind::slope, 0.95, 0), std::invalid_argument);

  const ref_data d = load_data();
  const auto cases = all_cases();
  const built_problem bp = make_reference_problem(d, cases[6]);
  le::common_break_point_options<bp_distribs> opt;
  auto found = le::find_common_break_points<bp_distribs>(bp.problem, opt);
  const auto set = [&](int term, int change) {
    return le::common_break_point_interval_of<bp_distribs>(bp.problem, opt, found, term, change);
  };
  CHECK_THROWS_AS((void)set(1, 0), std::invalid_argument);
  CHECK_THROWS_AS((void)set(0, 1), std::invalid_argument);
  const auto ci = set(0, 0);
  CHECK(ci.law == law::hansen);
  CHECK_FALSE(ci.law_is_known);
  CHECK(std::isnan(ci.variance));

  opt.trace = [](const le::common_break_point_progress& p) {
    return p.fits < 5 ? laplace::optimizers::optimizer_request::proceed : laplace::optimizers::optimizer_request::stop;
  };
  CHECK(set(0, 0).status == interval_status::stopped);
  CHECK(set(0, 0).piece.empty());
  found.status = le::common_break_point_status::fit_failed;
  CHECK(set(0, 0).status == interval_status::no_estimate);
  found.x.pop_back();
  CHECK_THROWS_AS((void)set(0, 0), std::invalid_argument);
}

// With two changes of slope, a place held is a column of the design and the other place a search of its own: at every end
// that is not one of the range, twice the increase of the minimum is the limit.
TEST_CASE("common break-point interval: one of two slopes against a search with the other place alone") {
  const ref_data d = load_data();
  const auto cases = all_cases();
  const built_problem two = make_reference_problem(d, cases[1]);
  const le::common_break_point_options<bp_distribs> opt;
  const auto found = le::find_common_break_points<bp_distribs>(two.problem, opt);
  REQUIRE(found.status == le::common_break_point_status::converged);
  int ends = 0;
  for (int change : {0, 1}) {
    const auto ci = le::common_break_point_interval_of<bp_distribs>(two.problem, opt, found, 0, change);
    CHECK(ci.status == interval_status::computed);
    for (const auto& piece : ci.piece)
      for (const auto& [end, is_found] : {std::pair{piece.lower, piece.lower_found}, std::pair{piece.upper, piece.upper_found}}) {
        if (!is_found) continue;
        CAPTURE(change);
        CAPTURE(end);
        built_problem one = make_problem(d.z, case_y(d, 1), true, le::break_point_kind::slope, 1);
        auto& p = one.problem;
        std::vector<double> beyond;
        for (double z : d.z) beyond.push_back(std::max(z - end, 0.0));
        p.spec.design.push_back(le::design_column(0, beyond, p.spec.n_global++));
        p.start.push_back(0.0);
        // the other place on its side of this one, from several starts
        double lowest = std::numeric_limits<double>::infinity();
        for (double start : {2.2, 3.2, 4.2, 5.2, 6.2, 7.2, 8.2, 9.2}) {
          if (change == 0 ? start < end + 1.5 : start > end - 1.5) continue;
          p.terms[0].start = {start};
          le::common_break_point_options<bp_distribs> no_trial;
          no_trial.trial = false;
          const auto other = le::find_common_break_points<bp_distribs>(p, no_trial);
          if (change == 0 ? other.place[0][0] > end : other.place[0][0] < end) lowest = std::min(lowest, other.objective);
        }
        CHECK(2.0 * (lowest - found.objective) == doctest::Approx(ci.limit).epsilon(1e-5));
        ++ends;
      }
  }
  CHECK(ends > 0);
}
