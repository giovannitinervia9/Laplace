// The likelihood ratio test of models with a recursion written as a term: the options must be the same, the lags and the equations
// are counted as coefficients, and there is no chi-squared law against a model without the recursion.
#include "recursion_equation_data.hpp"

#include <laplace/model/fit_comparison.hpp>

#include <cmath>
#include <string>
#include <utility>

using namespace fit_test;

namespace {

lm::model_term one() { return lm::intercept_term().role(lm::on_criterion); }

lm::model_description with_recursion(lm::score_driven_options o) {
  o.order = "day", o.series = "g";
  lm::model_description m;
  m.response("y", lm::named_distrib("poisson"));
  m.parameter("mu") = one() + lm::score_driven_term(std::move(o));
  return m;
}

lm::fitted_model fitted(const lm::model_description& m, const count_series& d) {
  lm::fitted_model f = lm::fit(m, d.table);
  CAPTURE(f.certificate().reason);
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  return f;
}

void refused(const lm::fitted_model& smaller, const lm::fitted_model& larger, const std::string& text) {
  const lm::model_error e = error_of([&] { (void)lm::likelihood_ratio_test(smaller, larger); });
  const std::string said = e.what();
  CAPTURE(said);
  CHECK(e.code() == code::not_applicable);
  CHECK(said.find(text) != std::string::npos);
}

}  // namespace

TEST_CASE("fit: likelihood ratio of two recursions with other options") {
  const count_series d;
  const lm::fitted_model plain = fitted(with_recursion({}), d);
  const lm::fitted_model scaled = fitted(with_recursion({.scaling = 0.5}), d);
  const lm::fitted_model free = fitted(with_recursion({.start = lm::free_start(one())}), d);
  refused(plain, scaled, "differ in the scaling of the score, so the larger model does not contain the smaller one");
  refused(scaled, plain, "differ in the scaling of the score");
  refused(plain, free, "differ in the start");
  refused(scaled, free, "differ in the scaling of the score, the start");

  // an option written with its default is the same recursion
  const lm::fitted_model written = fitted(with_recursion({.scaling = 0.0, .start = lm::stationary_start()}), d);
  CHECK(lm::likelihood_ratio_test(plain, written).text("no_p_value_because")[0] == "the two models estimate the same numbers");
}

TEST_CASE("fit: likelihood ratio of a recursion against none and against one more lag") {
  const count_series d;
  lm::model_description constant;
  constant.response("y", lm::named_distrib("poisson"));
  constant.parameter("mu") = one();
  const lm::fitted_model none = fitted(constant, d), plain = fitted(with_recursion({}), d);

  const lm::result_table t = lm::likelihood_ratio_test(none, plain);
  CHECK(t.numbers("statistic")[0] > 0.0);
  CHECK(t.numbers("added_coefficients")[0] == 2.0);
  CHECK(t.text("reference")[0].empty());
  CHECK(std::isnan(t.numbers("p_value")[0]));
  CHECK(t.text("no_p_value_because")[0].starts_with("the statistic has no chi-squared law for the recursion of `mu`"));
  refused(plain, none, "the smaller model has a recursion of `mu`, which the larger one does not have");

  for (const lm::score_driven_options& o : {lm::score_driven_options{.score_lags = 2}, lm::score_driven_options{.state_lags = 2}}) {
    const lm::result_table lag = lm::likelihood_ratio_test(plain, fitted(with_recursion(o), d));
    CHECK(lag.text("reference")[0] == "chi-squared(1)");
    CHECK(lag.numbers("added_coefficients")[0] == 1.0);
    CHECK(std::isfinite(lag.numbers("p_value")[0]));
  }
}
