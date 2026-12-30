// What the certificate says of the search for places common to all the rows, and what is refused after such a fit.
#include "common_break_point_data.hpp"

#include <laplace/model/profile.hpp>

using namespace common_break_point_test;

TEST_CASE("fit, common break-points: a search that is stopped has not converged") {
  const slope_data d;
  const lm::fitted_model f = lm::fit(model_of(one() + lm::linear_term("z") + breaks()), d.table, likelihood_options(),
                                     [](const lm::fit_progress& p) {
                                       return p.phase == lm::fit_phase::break_point_places ? lm::fit_request::stop : lm::fit_request::proceed;
                                     });
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::not_converged);
  REQUIRE(f.certificate().common_break_points);
  CHECK(f.certificate().common_break_points->status == "stopped");
  CHECK(std::isfinite(f.break_point_table().numbers("position")[0]));
}

TEST_CASE("fit, common break-points: a change beyond the last place that is allowed is a boundary") {
  // the slope changes at the last value but one: fewer than three values are beyond it
  numbers y, z;
  for (int i = 0; i < 30; ++i) {
    z.push_back(i);
    y.push_back(0.1 * i + (i > 28 ? 40.0 : 0.0) + 0.05 * ((i * 7) % 5 - 2));
  }
  lm::data_table t;
  t.add_column("y", y), t.add_column("z", z);
  const lm::fitted_model f = lm::fit(model_of(one() + lm::linear_term("z") + breaks()), t, likelihood_options());
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::boundary);
  CHECK(f.certificate().common_break_points->status == "at_limit");
  REQUIRE_FALSE(f.certificate().boundary.empty());
  CHECK(f.certificate().boundary.back().name == "position");
  CHECK(coefficient(f, "mu.position[1]", "intercept") == f.break_point_table().numbers("position")[0]);
  CHECK(std::isnan(f.break_point_table().numbers("standard_error")[0]));
  CHECK(f.coefficient_table().text("state")[row_of(f.coefficient_table(), {{"equation", "mu.position[1]"}})] == "boundary");
  // the last fit holds the place there: the other numbers are those of least squares with it
  const numbers unit(y.size(), 1.0);
  const double rss = regress({unit, z, beyond(z, f.break_point_table().numbers("position")[0])}, y).rss;
  check_close("at the limit: sigma", constant(f, "sigma"), std::sqrt(rss / static_cast<double>(y.size())), 1e-7);
  // the place still counts one, although the last fit held it
  CHECK(criterion_number(f, "conditional_aic", "degrees_of_freedom") == doctest::Approx(5.0).epsilon(1e-6));
  const lm::result_table count = f.degrees_of_freedom_table();
  CHECK(count.numbers("degrees_of_freedom")[count.row_count() - 1] == doctest::Approx(5.0).epsilon(1e-6));
}

TEST_CASE("fit, common break-points: a change held at a value leaves its place free, unless the value is 0") {
  const slope_data d;
  const auto held_at = [](double t) { return model_of(one() + lm::linear_term("z") + breaks().change(lm::intercept_term().hold(t))); };
  // with the change held at the slope of the best place, that place is still the best
  const best_slope best = search_slope(d.z, d.y);
  REQUIRE(best.inside);
  const double change = regress({numbers(d.z.size(), 1.0), d.z, beyond(d.z, best.place)}, d.y).beta[2];
  const double n = static_cast<double>(d.y.size());
  for (const bool marginal : {false, true}) {
    const lm::fit_options o = marginal ? lm::fit_options{.inner_tolerance = 1e-12, .outer_tolerance = 1e-10} : likelihood_options();
    const lm::fitted_model f = lm::fit(held_at(change), d.table, o);
    CAPTURE(f.certificate().reason);
    CHECK(f.certificate().state == lm::certificate_state::converged);
    check_close("change held: place", f.break_point_table().numbers("position")[0], best.place, 1e-6);
    // the marginal criterion integrates the constant, the slope and the place
    check_close("change held: sigma", constant(f, "sigma"), std::sqrt(best.rss / (marginal ? n - 3.0 : n)), 1e-6);
  }
  const lm::fitted_model none = lm::fit(held_at(0.0), d.table, likelihood_options());
  CHECK(none.certificate().state == lm::certificate_state::unknown);
  CHECK(none.certificate().reason.find("do not locate `mu.position[1]`") != std::string::npos);
}

TEST_CASE("fit, common break-points: the place has no profile") {
  const slope_data d;
  const lm::fitted_model f = lm::fit(model_of(one() + lm::linear_term("z") + breaks()), d.table);
  const lm::result_table& c = f.coefficient_table();
  const std::size_t row = row_of(c, {{"equation", "mu.position[1]"}});
  const lm::fitted_quantity place{c.text("equation")[row], c.text("term")[row], c.text("label")[row]};
  const lm::model_error e = error_of([&] { (void)lm::profile(f, d.table, place); });
  CHECK(e.code() == code::not_applicable);
  CHECK(std::string(e.what()).find("has no profile") != std::string::npos);
  CHECK(e.remedy().find("confidence interval") != std::string::npos);
}
