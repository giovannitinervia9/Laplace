// Reference accuracy of find_common_break_points() for non-marginal cases 0..6 and 8.

#include "common_break_point_models.hpp"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

using namespace common_bp_test;

constexpr double bound_place = 1e-11;
constexpr double bound_share = 1e-13;
constexpr double bound_objective = 1e-13;
constexpr double bound_effect = 2e-10;
constexpr double bound_log_sd = 2e-8;

}  // namespace

TEST_CASE("common break-points: reference cases 0 to 6 and 8") {
  const ref_data d = load_data();
  const std::vector<ref_case> refs = load_reference();
  const double range = z_range(d.z);

  double max_err_place = 0.0;
  double max_err_share = 0.0;
  double max_err_obj = 0.0;
  double max_err_effect = 0.0;
  double max_err_log_sd = 0.0;

  for (const case_desc& cd : all_cases()) {
    if (cd.has_groups) continue;  // case 7 is marginal, tested in test_common_break_points_marginal.cpp
    CAPTURE(cd.id);
    const ref_case& rc = refs[static_cast<std::size_t>(cd.id)];
    const built_problem bp = make_reference_problem(d, cd);
    const le::common_break_point_options<bp_distribs> opt;
    const le::common_break_points res = le::find_common_break_points<bp_distribs>(bp.problem, opt);

    CHECK(res.status == le::common_break_point_status::converged);
    CHECK(res.message.empty());
    CHECK(std::isnan(res.criterion));
    REQUIRE(res.place.size() == 1);
    REQUIRE(static_cast<int>(res.place[0].size()) == cd.K);
    REQUIRE(static_cast<int>(res.share[0].size()) == cd.K);
    REQUIRE(static_cast<int>(res.on_value[0].size()) == cd.K);
    REQUIRE(static_cast<int>(res.step.size()) == cd.K);

    for (int k = 0; k < cd.K; ++k) {
      const double ep = std::abs(res.place[0][static_cast<std::size_t>(k)] - rc.place[static_cast<std::size_t>(k)]);
      const double es = std::abs(res.share[0][static_cast<std::size_t>(k)] - rc.share[static_cast<std::size_t>(k)]);
      max_err_place = std::max(max_err_place, ep);
      max_err_share = std::max(max_err_share, es);
      CHECK(ep <= bound_place);
      CHECK(es <= bound_share);
      CHECK(static_cast<int>(res.on_value[0][static_cast<std::size_t>(k)]) == rc.on_value[static_cast<std::size_t>(k)]);
      CHECK(std::abs(res.step[static_cast<std::size_t>(k)]) <= opt.place_tolerance * range);
    }

    const double eo = std::abs(res.objective - rc.objective);
    max_err_obj = std::max(max_err_obj, eo);
    CHECK(eo <= bound_objective);

    REQUIRE(bp.effect_coords.size() == rc.effect.size());
    for (std::size_t i = 0; i < bp.effect_coords.size(); ++i) {
      const double ee = std::abs(res.x[static_cast<std::size_t>(bp.effect_coords[i])] - rc.effect[i]);
      max_err_effect = std::max(max_err_effect, ee);
      CHECK(ee <= bound_effect);
    }

    if (cd.gaussian) {
      const double el = std::abs(res.x[static_cast<std::size_t>(bp.log_sd_coord)] - rc.log_sd);
      max_err_log_sd = std::max(max_err_log_sd, el);
      CHECK(el <= bound_log_sd);
    }
  }

  MESSAGE("max errors: place " << max_err_place << ", share " << max_err_share << ", objective " << max_err_obj
                               << ", effect " << max_err_effect << ", log_sd " << max_err_log_sd);
}
