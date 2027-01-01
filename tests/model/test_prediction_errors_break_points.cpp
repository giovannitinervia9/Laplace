// The standard errors of predict() with break-points: at places common to all the rows against differences, at places of
// each subject against the covariance of the shared coefficients.
#include "on_device.hpp"
#include "common_break_point_data.hpp"
#include "prediction_error_reference.hpp"

using namespace prediction_error_test;
namespace common = common_break_point_test;

TEST_CASE("prediction errors: a change of slope common to all the rows") {
  const common::slope_data d;
  const lm::fitted_model f = lm::fit(common::model_of(common::one() + lm::linear_term("z") + common::breaks()), d.table,
                                     common::likelihood_options());
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  lm::data_table at;
  at.add_column("z", numbers{1.0, 2.0, 3.0, 5.0, 9.0, 14.0, 18.0});
  check_errors("common break-point", f, at, {.quantities = both}, joint, 1e-9);
  // the line and the change of slope together have the error of the equation; the level is the intercept's
  const lm::result_table sum = f.term_sum_table("mu", {"linear(z)", "break_point(z)"}, at);
  CHECK(sum.text("no_error_because")[0].empty());
  const lm::result_table line = f.term_table("mu", "linear(z)", at);
  CHECK(sum.numbers("standard_error")[0] == doctest::Approx(line.numbers("standard_error")[0]).epsilon(1e-12));
}

TEST_CASE("prediction errors: break-points of each subject" * doctest::skip(on_device)) {
  et::rng r(311);
  numbers y, z;
  std::vector<int> id;
  labels names;
  for (int g = 0; g < 16; ++g) {
    names.push_back("s" + std::to_string(g + 1));
    const double psi = 5.0 + 0.6 * r.norm(), level = 1.0 + 0.5 * r.norm();
    for (int j = 0; j < 12; ++j) {
      z.push_back(10.0 * (j + r.unif()) / 12), id.push_back(g);
      y.push_back(level + 0.2 * z.back() + 0.9 * std::max(z.back() - psi, 0.0) + 0.4 * r.norm());
    }
  }
  lm::data_table t;
  t.add_column("y", y), t.add_column("z", z), t.add_factor("id", id, names);
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = lm::intercept_term() + lm::linear_term("z") + lm::random_term("id") +
                      lm::break_point_term("z", {.kind = lm::slope_change}).position(lm::intercept_term() + lm::random_term("id"));
  lm::fit_options o;
  o.break_points = lm::break_point_fit_settings{.points = 256, .max_points = 256, .tolerance = 10.0, .places = 3, .intervals = false};
  const lm::fitted_model f = lm::fit(m, t, o);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  lm::data_table at;
  at.add_column("z", numbers{1.0, 7.5, 12.0});
  at.add_factor("id", std::vector<int>{0, 0, 0}, {"s3"});
  const lm::prediction_request average{.quantities = both, .effects = lm::effect_reading::at_zero, .standard_errors = true};
  const lm::result_table p = f.predict(at, average);
  CHECK(p.text("covariance")[0] == "conditional");

  // mu = a + b z + c (z - psi)_+, by the covariance of the numbers on the criterion
  const lm::named_covariance v = f.criterion_covariance();
  const std::size_t n = v.names.row_count();
  const auto place = [&](const char* equation, const char* label) {
    return row_of(v.names, {{"equation", equation}, {"name", label}});
  };
  const std::vector<std::size_t> j{place("mu", "intercept"), place("mu", "z"), place("mu.change[1]", "intercept"),
                                   place("mu.position[1]", "intercept")};
  const double change = coefficient(f, "mu.change[1]", "intercept"), psi = coefficient(f, "mu.position[1]", "intercept");
  for (std::size_t i = 0; i < 3; ++i) {
    const double at_z = numbers{1.0, 7.5, 12.0}[i], past = std::max(at_z - psi, 0.0);
    const numbers g{1.0, at_z, past, past > 0.0 ? -change : 0.0};
    double s = 0.0;
    for (std::size_t a = 0; a < 4; ++a)
      for (std::size_t b = 0; b < 4; ++b) s += g[a] * g[b] * v.values[j[a] * n + j[b]];
    check_close("the average subject", p.numbers("mu.standard_error")[i], std::sqrt(s), 1e-10);
  }
  const lm::result_table own = f.predict(at, {.standard_errors = true});
  for (std::size_t i = 0; i < 3; ++i) {
    CHECK(std::isfinite(own.numbers("mu.standard_error")[i]));
    CHECK(own.numbers("mu.standard_error")[i] > 0.0);
    CHECK(own.numbers("sigma.standard_error")[i] > 0.0);
    CHECK(own.text("no_error_because")[i].empty());
  }
  CHECK(error_of([&] { (void)f.predict(at, {.covariance = joint}); }).code() == code::not_applicable);
}
