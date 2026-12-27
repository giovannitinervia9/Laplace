// Refusals of the ordinal law during validation.
#include <doctest/doctest.h>

#include "validate_common.hpp"

#include <string>

using namespace validate_test;

TEST_CASE("ordinal refusals: cumulative thresholds without a term that sets them apart") {
  const std::string expected =
      "response: nothing sets the thresholds of `mu[1]` and `mu[2]` apart, and the category between them would have "
      "probability zero. Give each comparison a constant of its own";

  lm::model_description shared = with_law("g", lm::ordinal_distrib());
  const auto common = shared.value("common", lm::linear_term("x"));
  shared.parameter("mu") = common;
  check_error(shared, code::not_identified, expected);

  lm::model_description linear = with_law("g", lm::ordinal_distrib());
  linear.parameter("mu") = lm::linear_term("x");
  check_error(linear, code::not_identified, expected);

  lm::model_description adj_shared = with_law("g", lm::ordinal_distrib({.type = lm::ordinal_comparison::adjacent}));
  const auto adj_common = adj_shared.value("common", lm::linear_term("x"));
  adj_shared.parameter("mu") = adj_common;
  check_valid(adj_shared);

  lm::model_description adj_linear = with_law("g", lm::ordinal_distrib({.type = lm::ordinal_comparison::adjacent}));
  adj_linear.parameter("mu") = lm::linear_term("x");
  check_valid(adj_linear);

  lm::model_description one_intercept = with_law("g", lm::ordinal_distrib());
  one_intercept.parameter("mu[1]") = lm::intercept_term() + lm::linear_term("x");
  one_intercept.parameter("mu[2]") = lm::linear_term("x");
  check_valid(one_intercept);
}

TEST_CASE("ordinal refusals: components, response kind, link on equation and empty category") {
  check_error(with_law("g", lm::ordinal_distrib().mixture(2)), code::unsupported_combination,
              "response: `ordinal` is the law of a vector, which has no components in this version");

  check_error(with_law("x", lm::ordinal_distrib()), code::wrong_kind,
              "response: `ordinal` needs one factor, whose labels are the categories in their order, and `x` is not one");

  check_error(with_law({"count", "size"}, lm::ordinal_distrib()), code::length_mismatch,
              "response: `ordinal` needs one factor, whose labels are the categories in their order, and 2 columns are "
              "given. Write counts as one row for each category, with the count as the weight of the row");

  lm::model_description with_link = with_law("g", lm::ordinal_distrib());
  with_link.parameter("mu").link(lm::probit_map());
  try {
    (void)lm::validate(with_link, small_table());
    FAIL_CHECK("nothing was refused");
  } catch (const lm::model_validation_error& error) {
    CHECK(static_cast<int>(error.code()) == static_cast<int>(code::unsupported_combination));
    const std::string what = error.what();
    const std::string tail = "Give the link to the law";
    CHECK_MESSAGE(what.ends_with(tail),
                  what);
  }

  lm::data_table t;
  t.add_factor("f", codes{0, 0, 1, 1, 0, 1}, labels{"a", "b", "never"});
  check_error(with_law("f", lm::ordinal_distrib()), t, code::not_identified,
              "response: no row has the category `never`. Leave it out: its probability would be estimated at zero");
}
