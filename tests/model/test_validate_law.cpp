// validate(): the response, its law, the properties and the settings stated on it.
#include "validate_common.hpp"

using namespace validate_test;
using lm::named_distrib;

namespace {
lm::response_description counts() { return lm::column_response("count").field("size", "size"); }
}  // namespace

TEST_CASE("validate law: names of laws, data and parameters") {
  check_error(with_law("y", named_distrib("gausian1")), code::unknown_name,
              "response: the catalogue has no law `gausian1`; its laws are `gaussian1`, `gaussian2`, `gaussian3`, "
              "`gamma1`, `mvgaussian`, `mvgaussian2`, `gamma2`, `negbin1`, `cauchy`, `gumbel` and 35 more");
  check_error(with_law("count", named_distrib("binomial")), code::missing_statement,
              "response: `binomial` needs `size`, the number of trials, an integer >= y. Name the column of the data that has "
              "it");
  check_error(with_law(lm::column_response("y").field("size", "size"), named_distrib("gaussian1")), code::unknown_name,
              "response: `gaussian1` asks for no datum `size`");
  check_error(with_law("g", named_distrib("gaussian1")), code::wrong_kind,
              "response: column `g` is a factor, not a numeric column");
  check_error(with_law({"y", "y2"}, named_distrib("gaussian1")), code::length_mismatch,
              "response: `gaussian1` is the law of one number, and the response has 2 columns. Use the law of a vector, such "
              "as `copula`");
  check_valid(with_law(counts(), named_distrib("binomial")));
}

TEST_CASE("validate law: settings of the parameters") {
  lm::model_description m = with_law("y", named_distrib("student_t1").hold("nu", 5.0));
  check_valid(m);
  m.parameter("nu") = lm::intercept_term();
  check_error(m, code::contradictory_statement,
              "parameter `nu`: it is held at a value and has an equation. Remove the setting of the law or the equation");
  m = with_law("y", named_distrib("student_t1").hyper("nu", lm::candidate_values({3.0, 5.0})));
  check_valid(m);
  m.parameter("nu") = lm::intercept_term();
  check_error(m, code::contradictory_statement,
              "parameter `nu`: it is chosen among candidate values and has an equation. Remove the setting of the law or "
              "the equation");
  const lm::model_error_place place =
      check_error(with_law("y", named_distrib("gaussian1").hold("sigma", -1.0)), code::invalid_number,
                  "response: `sigma` of `gaussian1` is given the value -1, and its values are numbers above 0");
  CHECK(place.parameter == "sigma");
  check_error(with_law("y", named_distrib("gaussian1").hyper("sigma", lm::candidate_values(std::vector<double>{}))),
              code::missing_statement, "response: `sigma` has no candidate values");
}

TEST_CASE("validate law: properties that a kind of law does not take") {
  check_error(with_law("count", named_distrib("poisson").transformed(lm::log_map())), code::not_applicable,
              "response: `poisson` is a discrete law and takes no transformation");
  check_error(with_law("y", named_distrib("gaussian1").inflated_at(0.0)), code::not_applicable,
              "response: `gaussian1` is a continuous law and gives no mass to 0 that could be inflated. Use an adjusted law, "
              "which adds a point of mass to a continuous one");
  check_error(with_law("count", named_distrib("poisson").inflated_at(0.5)), code::invalid_number,
              "response: `poisson` takes integers, and the point of mass 0.5 is not one");
  check_error(with_law("y", named_distrib("vonmises").truncated({.above = 0.0})), code::not_applicable,
              "response: `vonmises` is the law of an angle and takes no truncation");
  check_error(with_law("y", named_distrib("gamma1").truncated({.below = -1.0})), code::outside_support,
              "response: the truncation leaves no value to `gamma1`, whose values are numbers above 0");
  check_error(with_law("count", named_distrib("poisson").truncated({.above = 3.0, .below = 4.0})), code::outside_support,
              "response: the truncation leaves no value to `poisson`, whose values are integers from 0 on");
  check_valid(with_law("y", named_distrib("gaussian1").transformed(lm::log_map())));
  check_error(with_law("y", named_distrib("gamma1").transformed(lm::upper_bounded_map(-1.0))), code::not_applicable,
              "response: the map `upper_bounded` takes numbers below -1, and no value of `gamma1` is in it");
  check_error(with_law("y", named_distrib("gaussian1").transformed({"lgo", {}})), code::unknown_name,
              "response: there is no map `lgo`; the maps are `log`, `exp`, `logit`, `loglog`, `cloglog`, "
              "`sqrt`, `asinh`, `atanh`, `power`, `probit` and 11 more");
  check_valid(with_law("count", named_distrib("poisson").inflated_at(0.0)));
  check_valid(with_law("y", named_distrib("gamma1").truncated({.below = 4.0})));
}

TEST_CASE("validate law: components") {
  check_error(with_law("y", named_distrib("gaussian1").hidden_states(2, {.order = ""})), code::missing_statement,
              "response: the column `order`, which orders the rows, is missing");
  check_error(with_law("y", named_distrib("gaussian1").latent_classes(2, {.by = ""})), code::missing_statement,
              "response: the latent classes need the grouping `by`");
  check_error(with_law("y", named_distrib("gaussian1").latent_classes(2, {.by = "x"})), code::wrong_kind,
              "response: column `x` is a numeric column, not a factor");
  lm::model_description m = with_law("y", named_distrib("gaussian1").mixture(2));
  check_valid(m);
  m.parameter("mu") = lm::intercept_term();
  check_error(m, code::not_identified,
              "response: no parameter differs between the 2 components, which are then one law. Give a parameter one equation "
              "per component");
  m.parameter("mu").component(3) = lm::intercept_term();
  check_error(m, code::invalid_number, "parameter `mu` of component 3: the law has 2 components");
  m = with_law("y", named_distrib("gaussian1"));
  m.parameter("mu").per_component() = lm::intercept_term();
  check_error(m, code::not_applicable, "parameter `mu`: it has an equation per component, and the law has no components");
}

TEST_CASE("validate law: weights and transitions") {
  lm::model_description m = with_law("y", named_distrib("gaussian1"));
  m.component_weight() = lm::intercept_term();
  check_error(m, code::not_applicable, "component weights: the law has no components");
  m = with_law("y", named_distrib("gaussian1").mixture(2));
  m.component_weight(2) = lm::intercept_term();
  check_error(m, code::invalid_number,
              "weight of component 2: the weight of the last component follows from the others and has no equation");
  m = with_law("y", named_distrib("gaussian1").hidden_states(2, {.order = "x"}));
  m.component_weight() = lm::intercept_term();
  check_error(m, code::not_applicable,
              "component weights: hidden states have no weights. Give equations to the transitions between the states");
  m = with_law("y", named_distrib("gaussian1"));
  m.transition(1, 2) = lm::intercept_term();
  check_error(m, code::not_applicable, "transition from state 1 to state 2: the law has no hidden states");
  m = with_law("y", named_distrib("gaussian1").hidden_states(2, {.order = "x"}));
  m.transition(1, 3) = lm::intercept_term();
  check_error(m, code::invalid_number, "transition from state 1 to state 3: the law has 2 hidden states");
  m = with_law("y", named_distrib("gaussian1").hidden_states(2, {.order = "x"}));
  m.transition(1, 2) = lm::intercept_term() + lm::linear_term("z");
  check_valid(m);
  m = with_law("y", named_distrib("gaussian1").latent_classes(2, {.by = "g"}));
  m.component_weight() = lm::intercept_term() + lm::linear_term("of_g");
  check_valid(m);
  m.component_weight() = lm::intercept_term() + lm::linear_term("z");
  check_error(m, code::not_constant_in_level,
              "component weights: column `z` must have one value in each level of `g`, and in the level `a` it is 0.5 at row "
              "1 and -1 at row 2");
}

TEST_CASE("validate law: vectors") {
  using lm::copula_distrib;
  const lm::structure_description free = lm::unstructured_correlation();
  check_error(with_law({"y", "y2"}, copula_distrib({named_distrib("gamma1"), named_distrib("binomial")}, free)),
              code::not_applicable,
              "response: `copula`: the margin of `y2`, `binomial`, needs `size`, a number for each row, which a margin "
              "does not take in this version. With one trial for each row, take `bernoulli`");
  check_error(with_law({"y", "y2"},
                       copula_distrib({named_distrib("gamma1"), named_distrib("poisson")}, lm::student_coupling(free))),
              code::not_applicable,
              "response: `copula`: the margin of `y2`, `poisson`, is discrete, and a Student t copula joins continuous "
              "laws only. Take the Gaussian copula");
  lm::model_description m =
      with_law({"y", "y2"}, copula_distrib({named_distrib("gamma1"), named_distrib("gamma1")}, free));
  check_valid(m);
  m.parameter("y.sigma") = lm::intercept_term();
  check_error(m, code::unknown_name,
              "`copula` has no parameter `y.sigma`; its parameters are `y.mu`, `y.phi`, `y2.mu`, `y2.phi`, `correlation`");
  lm::model_description t = with_law(
      {"y", "y2"}, copula_distrib({named_distrib("gamma1"), named_distrib("gamma1")}, lm::student_coupling(free)));
  t.parameter("nu") = lm::intercept_term() + lm::linear_term("x");
  check_valid(t);
  m = with_law({"y", "y2"}, copula_distrib({named_distrib("gamma1"), named_distrib("gamma1")}, free));
  m.parameter("nu") = lm::intercept_term();
  check_error(m, code::unknown_name,
              "`copula` has no parameter `nu`; its parameters are `y.mu`, `y2.mu`, `y.phi`, `y2.phi`, `correlation`");
  check_error(with_law({"y", "y2"}, copula_distrib({named_distrib("gamma1"), named_distrib("gamma1")},
                                                   lm::student_coupling(free)).hold("nu", -1.0)),
              code::invalid_number,
              "response: `nu` of `copula` is given the value -1, and its values are numbers above 0");
  check_error(with_law(lm::interval_response("y", "y2"), lm::mvgaussian_distrib()), code::unsupported_combination,
              "response: `mvgaussian` is the law of a vector, whose values cannot be censored, limited to a window or "
              "transformed in this version");
  check_error(with_law({"y", "y2"}, lm::mvgaussian_distrib().mixture(2)), code::unsupported_combination,
              "response: `mvgaussian` is the law of a vector, which has no components in this version");
  check_valid(with_law({"y", "y2"}, lm::mvgaussian_distrib(lm::unstructured_structure())));
}

TEST_CASE("validate law: the link of an equation") {
  lm::model_description m = with_law("y", named_distrib("gamma1"));
  const lm::plain_term curve =
      lm::formula_term("exp(a + b * x)", {{"a", lm::intercept_term()}, {"b", lm::intercept_term()}});
  m.parameter("mu") = curve;
  check_valid(m);  // the default link `log` applies to a formula as to any equation
  m.parameter("mu").link(lm::identity_map()) = curve;
  check_valid(m);
  m = with_law("y", named_distrib("gamma1"));  // through a named value
  m.parameter("mu") = m.value("curve", curve);
  check_valid(m);
  check_valid(gaussian(curve));
  m = with_law("y", named_distrib("gamma1"));
  m.parameter("mu").link({"power", {}}) = lm::intercept_term();
  check_error(m, code::invalid_number, "parameter `mu`: the map `power`: it takes 1 numbers, not 0");
}
