// The standard errors of predict() for what is a function of several parameters: correlations, weights of components, the
// probabilities of categories, and the mean and the variance of a response of several numbers, against differences.
#include "ordinal_common.hpp"
#include "prediction_error_reference.hpp"

using namespace prediction_error_test;

namespace {

const lm::fit_options tight{.inner_tolerance = 1e-12, .outer_tolerance = 1e-12};

lm::data_table at_x() {
  lm::data_table t;
  t.add_column("x", numbers{-0.8, 0.1, 0.9});
  return t;
}

}  // namespace

TEST_CASE("prediction errors: correlations of a vector response") {
  et::rng r(92);
  numbers y1, y2, y3, x;
  for (int i = 0; i < 200; ++i) {
    x.push_back(2.0 * r.unif() - 1.0);
    const double z1 = r.norm(), z2 = r.norm(), rho = std::tanh(0.2 + 0.6 * x.back());
    y1.push_back(z1), y2.push_back(rho * z1 + std::sqrt(1.0 - rho * rho) * z2), y3.push_back(0.4 * z1 - 0.3 * z2 + r.norm());
  }
  lm::data_table t;
  t.add_column("y1", y1), t.add_column("y2", y2), t.add_column("y3", y3), t.add_column("x", x);
  lm::model_description two;
  two.response(lm::column_response({"y1", "y2"}), lm::mvgaussian_distrib());
  two.parameter("correlation") = lm::intercept_term() + lm::linear_term("x");
  lm::model_description three;
  three.response(lm::column_response({"y1", "y2", "y3"}), lm::mvgaussian_distrib());
  const std::vector<lm::predicted_quantity> all{lm::predicted_parameters(), lm::predicted_link_values(),
                                                lm::predicted_correlations(), lm::predicted_mean(), lm::predicted_variance()};
  for (const auto* m : {&two, &three}) {
    const lm::fitted_model f = lm::fit(*m, t, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    check_errors(m == &two ? "two components" : "three components", f, at_x(), {.quantities = all}, joint, 1e-9);
  }
}

TEST_CASE("prediction errors: the weights of two components") {
  et::rng r(5);
  numbers y, x;
  for (int i = 0; i < 150; ++i) {
    x.push_back(2.0 * r.unif() - 1.0);
    const double u = r.unif();
    y.push_back(std::floor((u < 0.3 ? 1.0 : 9.0) + 1.5 * r.unif() + (u < 0.3 ? 0.0 : 2.0 * r.norm() + 2.0)));
    y.back() = std::fmax(y.back(), 0.0);
  }
  lm::data_table t;
  t.add_column("y", y), t.add_column("x", x);
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson").mixture(2));
  m.parameter("mu").per_component() = lm::intercept_term();
  m.component_weight(1) = lm::intercept_term() + lm::linear_term("x");
  const lm::fitted_model f = lm::fit(m, t, tight);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  check_errors("components", f, at_x(), {.quantities = both}, joint, 1e-9);
}

TEST_CASE("prediction errors: the probabilities of ordered categories") {
  const lm::data_table data = ordinal_test::oracle_table();
  for (const lm::ordinal_comparison type :
       {lm::ordinal_comparison::cumulative, lm::ordinal_comparison::adjacent, lm::ordinal_comparison::sequential}) {
    lm::model_description m = ordinal_test::ordinal_model({.type = type});
    const auto common = m.value("common", lm::linear_term("x"));
    m.parameter("mu") = lm::intercept_term() + common;
    const lm::fitted_model f = lm::fit(m, data, tight);
    REQUIRE(f.certificate().state == lm::certificate_state::converged);
    const auto p = check_errors("ordinal", f, at_x(),
                                {.quantities = {lm::predicted_category_probabilities(), lm::predicted_link_values(), lm::predicted_mean(),
                                                lm::predicted_variance()}}, joint, 1e-9);
    // the first cumulative probability is that of the first category
    if (type != lm::ordinal_comparison::cumulative) continue;
    const auto mu = f.predict(at_x(), {.covariance = joint});
    for (std::size_t i = 0; i < 3; ++i)
      check_close("the first category", p.numbers("probability[none].standard_error")[i], mu.numbers("mu[1].standard_error")[i], 1e-13);
  }
}
