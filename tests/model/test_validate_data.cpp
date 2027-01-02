// validate(): the values of the response against its law, missing values, weights and the columns that order the rows.
#include "validate_common.hpp"

#include <cmath>

using namespace validate_test;
using lm::named_distrib;

namespace {
const double missing = std::nan("");
const double infinite = INFINITY;
}  // namespace

TEST_CASE("validate data: exact values") {
  const lm::model_error_place place =
      check_error(with_law("z", named_distrib("gamma1")), code::outside_support,
                  "response: column `z` is -1 at row 2 (3 such rows), and the values of `gamma1` are numbers above 0");
  CHECK(place.column == "z");
  CHECK(place.row == 2);
  check_error(with_law("y", named_distrib("poisson")), code::outside_support,
              "response: column `y` is 1.5 at row 1 (3 such rows), and the values of `poisson` are integers from 0 on");
  check_error(with_law("w", named_distrib("gaussian1")), with_column("w", {1, 2, infinite, 4, 5, 6}), code::outside_support,
              "response: column `w` is inf at row 3, and the values of `gaussian1` are the real numbers");
  // a point of mass outside the values of the law
  const lm::data_table zeros = with_column("w", {0, 2, 0, 4, 5, 6});
  check_error(with_law("w", named_distrib("gamma1")), zeros, code::outside_support,
              "response: column `w` is 0 at row 1 (2 such rows), and the values of `gamma1` are numbers above 0");
  check_valid(with_law("w", named_distrib("gamma1").adjusted_at(0.0)), zeros);
  check_error(with_law("x", named_distrib("gamma1").truncated({.below = 5.0})), code::outside_support,
              "response: column `x` is 5 at row 5 (2 such rows), and the values of `gamma1` are numbers above 0 and below 5");
  check_error(with_law(lm::box_cox_response("z"), named_distrib("gaussian1")), code::outside_support,
              "response: column `z` is -1 at row 2 (3 such rows), and a Box-Cox transform takes numbers above 0");
}

TEST_CASE("validate data: the number of trials") {
  const auto binomial = [](const std::string& y, const std::string& size) {
    return with_law(lm::column_response(y).field("size", size), named_distrib("binomial"));
  };
  check_error(binomial("x", "size"), code::outside_support,
              "response: column `x` is 6 at row 6, and the values of `binomial` are integers from 0 on, up to `size`, here 5");
  check_error(binomial("count", "y"), code::invalid_number,
              "response: `size` must be an integer from 0 on, and column `y` is 1.5 at row 1 (3 such rows)");
}

TEST_CASE("validate data: intervals and events") {
  const lm::distrib_description weibull = named_distrib("weibull");
  lm::data_table t = with_column("upper", {2, 3, 1, 2, infinite, 1});
  check_error(with_law(lm::interval_response("y", "upper"), weibull), t, code::bounds_out_of_order,
              "response: the lower end of an interval is above the upper one, 3 and 2, at row 4");
  t.add_column("below", numbers{-3, 1, 1, 1, 1, 1});
  t.add_column("zero", numbers{-1, 2, 2, 2, 2, 2});
  check_error(with_law(lm::interval_response("below", "zero"), weibull), t, code::outside_support,
              "response: no value of `weibull` agrees with what is observed at row 1; its values are numbers above 0");
  t.add_column("both", numbers{infinite, 4, 4, 4, 4, 4});
  check_error(with_law(lm::interval_response("both", "both"), weibull), t, code::outside_support,
              "response: column `both` is inf at row 1, and the values of `weibull` are numbers above 0");
  t.add_column("event", numbers{1, 0, 1, 0, 2, 1});
  check_error(with_law(lm::right_censored_response("y", "event"), weibull), t, code::invalid_number,
              "response: the event must be 0 or 1, and column `event` is 2 at row 5");
  t.add_column("seen", numbers{1, 0, 1, 0, 1, 1});
  check_valid(with_law(lm::right_censored_response("y", "seen"), weibull), t);
  check_valid(with_law(lm::left_censored_response("y", "seen"), weibull), t);
  // a count above 5 out of 5
  check_error(with_law(lm::right_censored_response("size", "seen").field("size", "size"), named_distrib("binomial")), t,
              code::outside_support,
              "response: no value of `binomial` agrees with what is observed at row 2 (2 such rows); its values are integers "
              "from 0 on");
}

TEST_CASE("validate data: a point of mass at a censoring time") {
  lm::data_table t = with_column("share", {1, 0.5, 1, 0.25, 0, 0.75});
  t.add_column("seen", numbers{1, 0, 0, 1, 1, 0});
  const lm::distrib_description law = named_distrib("beta").adjusted_at(0.0).adjusted_at(1.0);
  const lm::model_error_place place =
      check_error(with_law(lm::right_censored_response("share", "seen"), law), t, code::outside_support,
                  "response: column `share` is 1 at row 3, where the event is 0, and no value of `beta` is larger: the point "
                  "of mass is at the time itself. Set the event to 1 where the value is the time itself");
  CHECK(place.column == "share");
  CHECK(place.row == 3);
  check_valid(with_law(lm::left_censored_response("share", "seen"), law), t);  // below 1 there are the law and the point 0
  t.add_column("seen0", numbers{1, 1, 1, 1, 0, 1});
  check_error(with_law(lm::left_censored_response("share", "seen0"), law), t, code::outside_support,
              "response: column `share` is 0 at row 5, where the event is 0, and no value of `beta` is smaller: the point of "
              "mass is at the time itself. Set the event to 1 where the value is the time itself");
  check_valid(with_law(lm::right_censored_response("share", "seen0"), law), t);
  // the end of an interval belongs to it
  check_valid(with_law(lm::interval_response("share", "one"), law), t);
  t.add_column("none", numbers(6, 0.0));
  // intervals that have only the point of mass, at their upper and at their lower end
  t.add_column("minus", numbers(6, -1.0));
  t.add_column("two", numbers(6, 2.0));
  check_valid(with_law(lm::interval_response("minus", "none"), law), t);
  check_valid(with_law(lm::interval_response("one", "two"), law), t);
  // whole numbers: a point of mass at 0 is not below 0
  check_error(with_law(lm::left_censored_response("none", "seen0"), named_distrib("poisson").inflated_at(0.0)), t,
              code::outside_support,
              "response: column `none` is 0 at row 5, where the event is 0, and no value of `poisson` is smaller: the point of "
              "mass is at the time itself. Set the event to 1 where the value is the time itself");
}

TEST_CASE("validate data: windows") {
  const lm::distrib_description weibull = named_distrib("weibull");
  lm::data_table t = with_column("start", {1, 1, 1, 1, 1, 0.5});
  t.add_column("zero", numbers{0, 0, 0, 0, 7, 0});
  t.add_column("stop", numbers{7, 7, 7, 7, 7, 7});
  check_error(with_law(lm::column_response("y").entry("start"), weibull), t, code::outside_support,
              "response: column `y` is 0.5 at row 3, and only values above 1 are observed there");
  check_error(with_law(lm::column_response("x").entry("zero").exit("stop"), weibull), t, code::bounds_out_of_order,
              "response: the entry is not below the exit, 7 and 7, at row 5");
  t.add_column("stop2", numbers{3, 3, 3, 4, 5, 4});
  check_error(with_law(lm::column_response("x").entry("day").exit("stop2"), weibull), t, code::outside_support,
              "response: column `x` is 1 at row 1 (3 such rows), and only values above 1 and up to 3 are observed there");
}

TEST_CASE("validate data: vectors") {
  using lm::copula_distrib;
  lm::data_table t = with_column("p", {0.2, 0.3, 0.4, 0.5, 0.6, 0.7});
  t.add_column("q", numbers{0.8, 0.7, 0.6, 0.5, 0.4, 0.2});
  check_error(with_law({"p", "q"}, lm::dirichlet_distrib()), t, code::outside_support,
              "response: the shares sum to 0.8999999999999999 at row 6, not to 1");
  t.add_column("rest", numbers{5, 2, 4, 3, 1, 1});
  check_error(with_law(lm::column_response({"count", "rest"}).field("size", "size"), lm::multinomial_distrib()), t,
              code::outside_support, "response: the counts sum to 6 at row 5, not to `size`, 5");
  // the number of trials may differ between rows, and the counts of each row are compared with their own
  t.add_column("others", numbers{5, 2, 4, 3, 0, 1});
  t.add_column("trials", numbers{5, 5, 6, 5, 7, 5});
  t.add_column("rest6", numbers{5, 2, 5, 3, 2, 1});
  check_valid(with_law(lm::column_response({"count", "others"}).field("size", "size"), lm::multinomial_distrib()), t);
  check_valid(with_law(lm::column_response({"count", "rest6"}).field("size", "trials"), lm::multinomial_distrib()), t);
  check_error(with_law(lm::column_response({"count", "others"}).field("size", "trials"), lm::multinomial_distrib()), t,
              code::outside_support, "response: the counts sum to 5 at row 3 (2 such rows), not to `size`, 6");
  for (const char* law : {"binomial", "betabinom"})
    check_valid(with_law(lm::column_response("count").field("size", "trials"), named_distrib(law)), t);
  check_error(with_law({"z", "y"}, copula_distrib({named_distrib("gamma1"), named_distrib("gamma1")},
                                                  lm::unstructured_correlation())),
              code::outside_support,
              "response: column `z` is -1 at row 2 (3 such rows), and the values of `gamma1` are numbers above 0");
}

TEST_CASE("validate data: weights of the rows") {
  lm::model_description m = gaussian(lm::intercept_term());
  m.weights("y");
  check_valid(m);
  m.weights("z");
  check_error(m, code::invalid_number,
              "weights: column `z` is -1 at row 2 (2 such rows), and a weight is not negative");
  m.weights("none");
  check_error(m, with_column("none", numbers(6, 0.0)), code::invalid_number, "weights: column `none` is zero in every row");
}

TEST_CASE("validate data: missing values") {
  lm::data_table t = with_column("w", {1, missing, 3, 4, missing, 6});
  const lm::model_description m = gaussian(lm::intercept_term() + lm::linear_term("w"));
  const lm::model_error_place place =
      check_error(m, t, code::missing_value,
                  "column `w` has a missing value at row 2 (2 rows with missing values in this column). Remove the rows with "
                  "missing values, or fit with `missing = drop_rows`");
  CHECK(place.column == "w");
  CHECK(place.row == 2);
  CHECK(lm::validate(m, t, lm::missing_rule::drop_rows) == std::vector<std::int64_t>{0, 2, 3, 5});
  // a column that the model does not read
  CHECK(lm::validate(gaussian(lm::intercept_term()), t).size() == 6);
  check_error(gaussian(lm::linear_term("empty")), with_column("empty", numbers(6, missing)), code::missing_value,
              "no row is left after those with missing values are dropped", lm::missing_rule::drop_rows);
  // a row dropped inside a series
  check_error(gaussian(lm::intercept_term() + lm::linear_term("w") + lm::score_driven_term({.order = "x"})), t,
              code::missing_value,
              "a value is missing at row 2 (2 such rows), which lies inside a series ordered by `x`: dropping it would join "
              "two rows that do not follow each other. Give the missing values, or cut the series there",
              lm::missing_rule::drop_rows);
  CHECK(lm::validate(gaussian(lm::intercept_term() + lm::linear_term("w") +
                              lm::score_driven_term({.order = "day", .series = "g"})),
                     t, lm::missing_rule::drop_rows)
            .size() == 4);
}

TEST_CASE("validate data: a vector response with missing components") {
  lm::data_table t = with_column("a", {1, missing, 3, 4, missing, 6});
  t.add_column("b", numbers{1, 2, missing, 1, missing, 2});
  const lm::model_description m = with_law({"a", "b"}, lm::mvgaussian_distrib(lm::unstructured_structure()));
  check_error(m, t, code::missing_value,
              "response: every value is missing at row 5. Remove the rows without a response, or fit with `missing = "
              "drop_rows`");
  CHECK(lm::validate(m, t, lm::missing_rule::drop_rows) == std::vector<std::int64_t>{0, 1, 2, 3, 5});
  // the other laws of a vector need every component
  CHECK(lm::validate(with_law({"a", "b"}, lm::copula_distrib({named_distrib("gaussian1"), named_distrib("gaussian1")},
                                                             lm::unstructured_correlation())),
                     t, lm::missing_rule::drop_rows) == std::vector<std::int64_t>{0, 3, 5});
}

TEST_CASE("validate data: keep_observed") {
  lm::data_table t = with_column("a", {1, missing, 3, 4, missing, 6});
  t.add_column("b", numbers{1, 2, missing, 1, missing, 2});
  const lm::distrib_description copula =
      lm::copula_distrib({named_distrib("gaussian1"), named_distrib("gaussian1")}, lm::unstructured_correlation());
  const std::vector<std::int64_t> some{0, 1, 2, 3, 5};
  const auto gaussian_vector = lm::mvgaussian_distrib(lm::unstructured_structure());
  const auto student_vector = lm::mvstudent_distrib(lm::unstructured_structure());
  CHECK(lm::validate(with_law({"a", "b"}, gaussian_vector), t, lm::missing_rule::keep_observed) == some);
  CHECK(lm::validate(with_law({"a", "b"}, student_vector), t, lm::missing_rule::keep_observed) == some);
  const lm::model_description copula_model = with_law({"a", "b"}, copula);
  CHECK(lm::validate(copula_model, t, lm::missing_rule::keep_observed) == some);
  CHECK_THROWS_AS(lm::validate(copula_model, t), lm::model_validation_error);
  CHECK(lm::validate(copula_model, t, lm::missing_rule::drop_rows) == std::vector<std::int64_t>{0, 3, 5});

  t.add_column("w", numbers{1, 2, missing, 4, 5, 6});
  for (const lm::distrib_description& law : {gaussian_vector, student_vector, copula}) {
    lm::model_description m = with_law({"a", "b"}, law);
    m.parameter("a.mu") = lm::intercept_term() + lm::linear_term("w");
    check_error(m, t, code::missing_value,
                "column `w` has a missing value at row 3 (1 row with missing values in this column). Remove the rows with "
                "missing values, or fit with `missing = drop_rows`",
                lm::missing_rule::keep_observed);
  }

  check_error(with_law("y", named_distrib("gaussian1")), t, code::not_applicable,
              "option `missing`: `keep_observed` keeps the rows with some components of a vector, and `gaussian1` is the "
              "law of one number. Drop the rows with missing values instead",
              lm::missing_rule::keep_observed);
  t.add_column("p", numbers{0.2, 0.3, 0.4, 0.5, 0.6, 0.7});
  t.add_column("q", numbers{0.8, 0.7, 0.6, 0.5, 0.4, 0.3});
  check_error(with_law({"p", "q"}, lm::dirichlet_distrib()), t, code::not_applicable,
              "option `missing`: `keep_observed` keeps the rows with some components of a vector, and `dirichlet` needs "
              "every component. Drop the rows with missing values instead",
              lm::missing_rule::keep_observed);
  check_error(with_law("a", lm::mvgaussian_distrib()), t, code::not_applicable,
              "option `missing`: `keep_observed` keeps the rows with some components of a vector, and the response has one "
              "column. Drop the rows with missing values instead",
              lm::missing_rule::keep_observed);

  t.add_column("none", numbers(6, missing));
  check_error(with_law({"none", "b"}, copula), t, code::not_identified,
              "response: no row has a value of the column `none`. Leave the column out", lm::missing_rule::keep_observed);
}

// Only unstructured_structure() takes a row with some of its components: with another one the row is incomplete.
TEST_CASE("validate data: missing components and the structure of a vector") {
  lm::data_table t = with_column("a", {1, missing, 3, 4, missing, 6});
  t.add_column("b", numbers{1, 2, missing, 1, missing, 2});
  const std::vector<std::int64_t> some{0, 1, 2, 3, 5}, complete{0, 3, 5};
  const lm::structure_description correlation = lm::unstructured_correlation();
  std::vector<std::optional<lm::structure_description>> others{
      std::nullopt,  // the default, scaled_structure(unstructured_correlation())
      lm::scaled_structure(correlation), lm::scaled_structure(lm::ar1_correlation()),
      lm::scaled_structure(lm::compound_symmetry_correlation()), lm::scaled_structure(lm::toeplitz_correlation()),
      lm::common_scale_structure(correlation), lm::diagonal_structure(), lm::scaled_identity_structure(),
      lm::factor_structure(1)};
  for (const char* name : {"mvgaussian", "mvgaussian2", "mvstudent", "mvstudent2"}) {
    CAPTURE(name);
    lm::distrib_description law = named_distrib(name);
    law.structure = lm::unstructured_structure();
    const lm::model_description free = with_law({"a", "b"}, law);
    CHECK(lm::validate(free, t, lm::missing_rule::drop_rows) == some);
    CHECK(lm::validate(free, t, lm::missing_rule::keep_observed) == some);
    check_error(free, t, code::missing_value,
                "response: every value is missing at row 5. Remove the rows without a response, or fit with `missing = "
                "drop_rows`");
    for (const auto& s : others) {
      CAPTURE((s ? s->name : std::string("default")));
      law.structure = s;
      const lm::model_description m = with_law({"a", "b"}, law);
      CHECK(lm::validate(m, t, lm::missing_rule::drop_rows) == complete);
      try {
        (void)lm::validate(m, t);
        FAIL_CHECK("a missing component was accepted");
      } catch (const lm::model_validation_error& e) {
        CHECK(e.errors().size() == 2);
        for (const auto& one : e.errors()) CHECK(one.code() == code::missing_value);
        CHECK(e.errors().front().place().column == "a");
        CHECK(e.errors().front().place().row == 2);
      }
      check_error(m, t, code::not_applicable,
                  "option `missing`: `keep_observed` keeps the rows with some components of a vector, and `" +
                      std::string(name) + "` takes a missing one only with the structure `unstructured`. Use that "
                                          "structure, or drop the rows with missing values",
                  lm::missing_rule::keep_observed);
    }
  }
}

TEST_CASE("validate data: columns of terms") {
  check_error(gaussian(lm::intercept_term() + lm::linear_term("w")), with_column("w", {1, 2, infinite, 4, 5, 6}),
              code::invalid_number, "column `w` is infinite at row 3");
  check_error(gaussian(lm::intercept_term() + lm::linear_term("one")), code::not_identified,
              "parameter `mu`: column `one` is 1 in every row: it cannot be told from the constant of the equation");
  check_valid(gaussian(lm::linear_term("one")));
  check_error(gaussian(lm::intercept_term() + lm::smooth_term("one")), code::not_identified,
              "parameter `mu`, term `smooth(one)`: column `one` is 1 in every row: it has no curve");
  check_error(gaussian(lm::intercept_term() + lm::score_driven_term({.order = "day"})), code::repeated_position,
              "parameter `mu`, term `score_driven(day)`: the rows 1 and 3 have the same value of `day`, 1. Give `series` if "
              "the data have several series");
  check_error(gaussian(lm::intercept_term() + lm::score_driven_term({.order = "one", .series = "g"})),
              code::repeated_position,
              "parameter `mu`, term `score_driven(one)`: the rows 1 and 2 have the same value of `one`, 1 in the "
              "series `a`");
}
