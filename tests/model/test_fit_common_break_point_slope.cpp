// fit() with changes of slope at places common to all the rows: against least squares in every cell of the column, the
// delta method, and the same model with the columns at the place given as data.
#include "common_break_point_data.hpp"

#include <laplace/model/confidence_intervals.hpp>

using namespace common_break_point_test;

TEST_CASE("fit, common break-points: the place of a slope is that of least squares, and its error that of the delta method") {
  const slope_data d;
  const best_slope best = search_slope(d.z, d.y);
  REQUIRE(best.inside);
  const lm::fitted_model f = lm::fit(model_of(one() + lm::linear_term("z") + breaks()), d.table, likelihood_options());
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  REQUIRE(f.certificate().common_break_points);
  CHECK(f.certificate().common_break_points->status == "converged");
  CHECK_FALSE(f.certificate().break_points);

  const lm::result_table& t = f.break_point_table();
  REQUIRE(t.row_count() == 1);
  check_close("slope: place", t.numbers("position")[0], best.place, 1e-6);
  const double n = static_cast<double>(d.y.size());
  check_close("slope: sigma", constant(f, "sigma"), std::sqrt(best.rss / n), 1e-7);
  const numbers unit(d.y.size(), 1.0);
  const least_squares at = regress({unit, d.z, beyond(d.z, best.place)}, d.y);
  check_close("slope: level", coefficient(f, "mu", "intercept"), at.beta[0], 1e-6);
  check_close("slope: slope", coefficient(f, "mu", "z"), at.beta[1], 1e-6);
  check_close("slope: change", coefficient(f, "mu.change[1]", "intercept"), at.beta[2], 1e-6);

  // the coefficient of the working column is the step of the place, and its variance that of the place
  numbers working = after(d.z, best.place);
  for (double& v : working) v *= -at.beta[2];
  const least_squares linear = regress({unit, d.z, beyond(d.z, best.place), working}, d.y);
  const double error = std::sqrt(best.rss / n * linear.inverse[15]);
  check_close("slope: error of the place", t.numbers("standard_error")[0], error, 1e-6);
  check_close("slope: place among the coefficients", coefficient(f, "mu.position[1]", "intercept"), best.place, 1e-6);
  check_close("slope: its error there", coefficient(f, "mu.position[1]", "intercept", "standard_error"), error, 1e-6);
  CHECK(t.text("lower_state")[0] == "not_computed");
  CHECK(std::isnan(t.numbers("between_lower")[0]));
  CHECK(f.subject_break_points().row_count() == 0);

  // two coefficients of the line, the change, the place and sigma
  CHECK(criterion_number(f, "conditional_aic", "degrees_of_freedom") == doctest::Approx(5.0).epsilon(1e-8));

  // the rows of the fit as new rows, in another order
  lm::data_table back;
  back.add_column("z", numbers(d.z.rbegin(), d.z.rend()));
  const lm::result_table p = f.predict(back);
  double worst = 0.0;
  for (std::size_t i = 0; i < d.z.size(); ++i) {
    const double z = d.z[d.z.size() - 1 - i];
    worst = std::max(worst, std::fabs(p.numbers("mu")[i] - (at.beta[0] + at.beta[1] * z + at.beta[2] * std::max(z - best.place, 0.0))));
  }
  check_close("slope: new rows", worst, 0.0, 1e-6);

  // one row alone, which has fewer values than a fit needs; a value that is not finite is still refused
  for (const std::size_t i : {std::size_t{0}, d.z.size() / 2}) {
    lm::data_table single;
    single.add_column("z", numbers{d.z[d.z.size() - 1 - i]});
    CHECK(f.predict(single).numbers("mu") == numbers{p.numbers("mu")[i]});
  }
  lm::data_table infinite;
  infinite.add_column("z", numbers{std::numeric_limits<double>::infinity()});
  CHECK(error_of([&] { (void)f.predict(infinite); }).code() == code::invalid_number);

  // the curve of the term far beyond the place: change * (z - place), with the gradient (z - place, -change)
  lm::data_table grid;
  grid.add_column("z", numbers{2.0, 15.0});
  const lm::result_table c = f.term_table("mu", "break_point(z)", grid);
  CHECK(c.text("covariance")[0] == f.coefficient_table().text("covariance")[0]);
  CHECK(c.numbers("estimate")[0] == 0.0);
  check_close("slope: curve", c.numbers("estimate")[1], at.beta[2] * (15.0 - best.place), 1e-6);
  const double g2 = 15.0 - best.place, g3 = -at.beta[2];
  const double v = g2 * g2 * linear.inverse[10] + 2.0 * g2 * g3 * linear.inverse[11] + g3 * g3 * linear.inverse[15];
  check_close("slope: error of the curve", c.numbers("standard_error")[1], std::sqrt(best.rss / n * v), 1e-6);
}

TEST_CASE("fit, common break-points: a place that is a value of the column has a share of the rows there") {
  numbers y, z;
  for (int i = 1; i <= 24; ++i) {
    z.push_back(i);
    y.push_back(1.0 + 0.5 * i - 1.1 * std::max(i - 11.0, 0.0) + 0.2 * ((i * 7) % 5 - 2) + (i == 11 ? 1.0 : 0.0));
  }
  lm::data_table t;
  t.add_column("y", y), t.add_column("z", z);
  const best_slope best = search_slope(z, y);
  REQUIRE_FALSE(best.inside);
  REQUIRE(best.place == 11.0);
  const lm::fitted_model f = lm::fit(model_of(one() + lm::linear_term("z") + breaks()), t, likelihood_options());
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  CHECK(f.break_point_table().numbers("position")[0] == 11.0);

  // the derivative of the sum of squares in the place changes sign there; with this share of that row it is zero
  const numbers unit(y.size(), 1.0);
  const numbers beta = regress({unit, z, beyond(z, 11.0)}, y).beta;
  double at = 0.0, past = 0.0;
  for (std::size_t i = 0; i < y.size(); ++i) {
    const double e = y[i] - beta[0] - beta[1] * z[i] - beta[2] * std::max(z[i] - 11.0, 0.0);
    if (z[i] > 11.0) past += e;
    if (z[i] == 11.0) at += e;
  }
  const double share = -past / at;
  REQUIRE(share > 0.1);
  REQUIRE(share < 0.9);
  const numbers working = map(z, [&](double v) { return v > 11.0 ? -beta[2] : v == 11.0 ? -share * beta[2] : 0.0; });
  const double error = std::sqrt(best.rss / static_cast<double>(y.size()) * regress({unit, z, beyond(z, 11.0), working}, y).inverse[15]);
  check_close("on a value: error of the place", f.break_point_table().numbers("standard_error")[0], error, 1e-6);
}

TEST_CASE("fit, common break-points: under the marginal criterion the place is a coefficient that is integrated") {
  const slope_data d;
  const best_slope best = search_slope(d.z, d.y);
  const lm::fit_options o{.inner_tolerance = 1e-12, .outer_tolerance = 1e-10};
  const lm::fitted_model f = lm::fit(model_of(one() + lm::linear_term("z") + breaks()), d.table, o);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  check_close("marginal: place", f.break_point_table().numbers("position")[0], best.place, 1e-6);
  // four integrated coefficients: the divisor of the restricted likelihood
  check_close("marginal: sigma", constant(f, "sigma"), std::sqrt(best.rss / (static_cast<double>(d.y.size()) - 4.0)), 1e-6);
  CHECK(criterion_number(f, "marginal_aic", "degrees_of_freedom") == doctest::Approx(5.0));

  const lm::result_table w = lm::confidence_intervals(f, d.table, {{"mu.change[1]", "intercept", "intercept"}}, {.statistic = le::wald_statistic{}});
  CHECK(w.text("lower_state")[0] == "found");
  // the place does not depend on sigma: the criterion with sigma held is that of least squares with this place
  const lm::result_table r = lm::confidence_intervals(f, d.table, {lm::fitted_quantity{"sigma"}}, {.statistic = le::lrt_statistic{}});
  const double free_rows = static_cast<double>(d.y.size()) - 4.0;
  for (const char* end : {"lower", "upper"}) {
    CHECK(r.text(std::string(end) + "_state")[0] == "found");
    const double t = r.numbers(end)[0];
    check_close(std::string("marginal: ratio at the ") + end + " end of sigma",
                2.0 * free_rows * std::log(t) + best.rss / (t * t) - free_rows * std::log(best.rss / free_rows) - free_rows,
                3.841458820694124, 1e-8);
  }
}

TEST_CASE("fit, common break-points: a change on the criterion takes its place there") {
  // two integrated coefficients, and a determinant that does not depend on the change: least squares, with this divisor
  const slope_data d;
  const best_slope best = search_slope(d.z, d.y);
  const lm::fit_options o{.inner_tolerance = 1e-12, .outer_tolerance = 1e-10};
  const lm::fitted_model f = lm::fit(
      model_of(one() + lm::linear_term("z") + breaks().change(lm::intercept_term().role(lm::on_criterion))), d.table, o);
  CAPTURE(f.certificate().reason);
  CHECK(f.certificate().state == lm::certificate_state::converged);
  check_close("on the criterion: place", f.break_point_table().numbers("position")[0], best.place, 1e-6);
  const double n = static_cast<double>(d.y.size());
  check_close("on the criterion: sigma", constant(f, "sigma"), std::sqrt(best.rss / (n - 2.0)), 1e-6);
  const lm::result_table& t = f.coefficient_table();
  CHECK(t.text("role")[row_of(t, {{"equation", "mu.position[1]"}})] == t.text("role")[row_of(t, {{"equation", "mu.change[1]"}})]);
  CHECK(t.text("role")[row_of(t, {{"equation", "mu.position[1]"}})] != t.text("role")[row_of(t, {{"equation", "mu"}, {"label", "intercept"}})]);
}

TEST_CASE("fit, common break-points: two changes of slope, each with its own place") {
  const slope_data d(120, true);
  const lm::fitted_model f = lm::fit(model_of(one() + lm::linear_term("z") + breaks(lm::slope_change, 2)), d.table, likelihood_options());
  CHECK(f.certificate().state == lm::certificate_state::converged);
  const numbers place = f.break_point_table().numbers("position");
  REQUIRE(place.size() == 2);
  CHECK(place[0] < place[1]);
  const numbers unit(d.y.size(), 1.0);
  const auto rss = [&](double a, double b) { return regress({unit, d.z, beyond(d.z, a), beyond(d.z, b)}, d.y).rss; };
  const double here = rss(place[0], place[1]);
  check_close("two slopes: sigma", constant(f, "sigma"), std::sqrt(here / static_cast<double>(d.y.size())), 1e-7);
  // no better pair on a grid, nor near the estimate
  double lowest = here;
  for (double a = 1.0; a < 18.0; a += 0.25)
    for (double b = a + 1.0; b < 19.0; b += 0.25) lowest = std::min(lowest, rss(a, b));
  for (const double h : {-1e-3, 1e-3}) lowest = std::min({lowest, rss(place[0] + h, place[1]), rss(place[0], place[1] + h)});
  CHECK(here <= lowest * (1.0 + 1e-12));
}

TEST_CASE("fit, common break-points: starts given by the user, and the calls of the progress") {
  const slope_data d;
  const lm::model_description m = model_of(one() + lm::linear_term("z") + breaks());
  lm::fit_options o = likelihood_options();
  o.starts = {{"mu.position[1]", "intercept", "intercept", 12.0}};
  int calls = 0;
  const lm::fitted_model f = lm::fit(m, d.table, o, [&](const lm::fit_progress& p) {
    calls += p.phase == lm::fit_phase::break_point_places;
    return lm::fit_request::proceed;
  });
  CHECK(calls > 0);
  check_close("start of the user: place", f.break_point_table().numbers("position")[0], search_slope(d.z, d.y).place, 1e-6);

  // from the best place itself the search has no start to choose
  o.starts[0].value = search_slope(d.z, d.y).place;
  const lm::fitted_model near = lm::fit(m, d.table, o), none = lm::fit(m, d.table, likelihood_options());
  CHECK(near.certificate().common_break_points->scans < none.certificate().common_break_points->scans);
}
