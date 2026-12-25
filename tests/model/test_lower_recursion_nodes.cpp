// lower_plain_model(), a recursion driven by scores in a model with formulas and with the value of another parameter.
#include <doctest/doctest.h>

#ifdef LAPLACE_TEST_HAS_FORMULA

#include "recursion_lowering_common.hpp"

#include <string>
#include <utility>

using namespace lower_test;

namespace {

lm::score_driven_model_term state() { return lm::score_driven_term({.order = "day", .series = "g"}); }
lm::model_term slope(const char* name) { return lm::formula_term(std::string(name) + " * x", {{name, lm::intercept_term()}}); }

void check_builds(const lm::lowered_model& m) {
  CHECK_NOTHROW(le::build_row_model(m.spec, static_cast<int>(m.spec.param_value.size())));
}

}  // namespace

TEST_CASE("recursion lowering: a state beside a formula") {
  auto m = lowered(gaussian(slope("a") + lm::intercept_term() + state()));
  // predictors the linear terms of mu, a, sigma; nodes the formula, the sum, the link
  CHECK(m.spec.param_value == codes{4, 5});
  CHECK(m.spec.formulas.at(1).input == codes{0, 3});
  CHECK(m.spec.reduction.recursion.step == 1);
  CHECK(m.spec.reduction.recursion.state_predictor == 0);
  check_coordinates(m, {"mu | intercept | intercept", "mu.a | intercept | intercept", "sigma | intercept | intercept",
                        "mu.kappa[1] | intercept | intercept", "mu.xi[1] | intercept | intercept"});
  CHECK(m.coordinates[3].parameters == codes{0});
  CHECK(m.nonlinear_terms.at(0).value == 3);
  check_builds(m);

  // the predictors of the two coefficients come before the nodes
  lm::model_description d = gaussian(
      lm::formula_term("exp(x / 10)") + lm::intercept_term() +
      state().coefficient("kappa[1]", lm::intercept_term() + lm::linear_term("x")));
  m = lowered(d);
  CHECK(m.spec.n_predictors == 4);
  CHECK(m.spec.reduction.recursion.step == 0);
  CHECK(m.spec.reduction.recursion.step_value == codes{2, 7});
  CHECK(m.spec.param_value == codes{5, 6});
  CHECK(m.spec.formulas.at(1).input == codes{0, 4});
  CHECK(m.nonlinear_terms.at(0).value == 4);
  CHECK(m.coordinates.back().parameters == codes{0});
  check_builds(m);
}

TEST_CASE("recursion lowering: the state of a parameter that another equation reads") {
  lm::model_description d;
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = lm::linear_term("x") + d.parameter("sigma").value();
  d.parameter("sigma") = lm::intercept_term() + state();
  const auto m = lowered(d);
  CHECK(m.spec.reduction.recursion.state_predictor == 1);
  REQUIRE(m.recursion);
  CHECK(m.recursion->levels.at(0).parameter == 1);
  check_coordinates(m, {"mu | linear(x) | x", "sigma | intercept | intercept", "sigma.kappa[1] | intercept | intercept",
                        "sigma.xi[1] | intercept | intercept"});
  for (const int c : {1, 2, 3}) CHECK(m.coordinates[static_cast<std::size_t>(c)].parameters == codes{0, 1});
  check_builds(m);
}

TEST_CASE("recursion lowering: scores and terms that a model with formulas does not have") {
  const auto driven_by_mu = [](lm::term_sum mu) {
    lm::model_description d;
    d.response("y", lm::named_distrib("gaussian1"));
    auto f = d.score_driven("f", {.order = "day", .series = "g"});
    f.level("sigma").score_of("mu", {1});
    d.parameter("mu") = std::move(mu);
    d.parameter("sigma") = lm::intercept_term() + f["sigma"];
    return d;
  };
  check_refused(driven_by_mu(slope("a")), code::unsupported_combination,
                "recursion of `sigma`: it needs the score of `mu`, whose equation has no term linear in its coefficients. Add "
                "`intercept_term()` to the equation of `mu`");
  const auto m = lowered(driven_by_mu(slope("a") + lm::intercept_term()));
  CHECK(m.spec.reduction.recursion.driver_predictors == codes{0});
  check_builds(m);

  lm::model_description same;
  same.response("y", lm::named_distrib("gaussian1"));
  same.parameter("sigma").link(lm::identity_map()) = lm::intercept_term() + state();
  same.parameter("mu") = same.parameter("sigma").value();
  check_refused(same, code::unsupported_combination,
                "recursion of `mu`: it needs the score of `mu`, whose linear terms are also those of `sigma`, so the two "
                "scores are one");

  // refused before the lowering
  std::string said;
  try {
    lowered(gaussian(lm::formula_term("a * x", {{"a", lm::intercept_term() + state()}})));
  } catch (const lm::model_error& e) {
    CHECK(static_cast<int>(e.code()) == static_cast<int>(code::not_applicable));
    said = e.what();
  }
  CHECK(said.find("it is moved by the score of the parameter in whose equation it is, and this is not the equation of a "
                  "parameter") != std::string::npos);
}

#endif
