// The standard errors of predict() where a parameter is a curve, or a smooth of a value or of a curve, against differences.
#include "prediction_error_reference.hpp"

using namespace prediction_error_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};

lm::data_table curve_table() {
  et::rng r(61);
  numbers y, time;
  for (int i = 0; i < 200; ++i) {
    time.push_back(10.0 * r.unif());
    const double mean = 1.0 + 3.0 / (1.0 + std::exp(-(time.back() - 5.0) / 0.8));
    y.push_back(mean + std::exp(-1.5 + std::sin(2.0 * mean)) * r.norm());
  }
  lm::data_table t;
  t.add_column("y", std::move(y));
  t.add_column("time", std::move(time));
  return t;
}

}  // namespace

TEST_CASE("prediction errors: a smooth of a linear value") {
  et::rng r(23);
  numbers y, dose;
  for (int i = 0; i < 200; ++i) {
    dose.push_back(r.unif());
    const double eta = 1.0 + 2.0 * dose.back();
    y.push_back(eta + std::exp(-1.0 + std::sin(2.5 * eta)) * r.norm());
  }
  lm::data_table t;
  t.add_column("y", std::move(y));
  t.add_column("dose", std::move(dose));
  lm::model_description m;
  const auto eta = m.value("eta", lm::intercept_term() + lm::linear_term("dose"));
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = eta;
  m.parameter("sigma") = lm::smooth_of_term(eta, {.dimension = 7, .range = lm::value_range{0.0, 4.0}});
  const lm::fitted_model f = lm::fit(m, t, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  lm::data_table at;
  at.add_column("dose", numbers{0.13, 0.52, 0.91});
  for (const auto kind : {joint, conditional})
    check_errors(kind == joint ? "smooth of a value, joint" : "smooth of a value, conditional", f, at, {.quantities = both},
                 kind, 1e-9);
}

TEST_CASE("prediction errors: a curve, and a smooth of the curve") {
  const lm::data_table t = curve_table();
  lm::data_table at;
  at.add_column("time", numbers{2.0, 4.7, 8.5});
  for (const bool smooth : {false, true}) {
    lm::model_description m;
    const auto eta = m.value("eta", lm::curve_term("logistic4", "time"));
    m.response("y", lm::named_distrib("gaussian1"));
    m.parameter("mu") = eta;
    if (smooth) m.parameter("sigma") = lm::intercept_term() + lm::smooth_of_term(eta, {.dimension = 6});
    const lm::fitted_model f = lm::fit(m, t, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    for (const auto kind : {joint, conditional})
      check_errors(std::string(smooth ? "smooth of a curve" : "curve") + (kind == joint ? ", joint" : ", conditional"), f, at,
                   {.quantities = both}, kind, 1e-9);
  }
}
