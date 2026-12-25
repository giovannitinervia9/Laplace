// lower_new_rows() on models with nodes: formulas, named curves and smooths of a value.
#include <doctest/doctest.h>

#include "new_rows_common.hpp"

#include <limits>
#include <optional>
#include <stdexcept>

using namespace new_rows_test;

TEST_CASE("new rows: smooths of a value") {
#ifdef LAPLACE_TEST_HAS_FORMULA  // the sum of a constant and a curve is a formula
  const auto one = lm::intercept_term();
  for (const auto basis : {lm::smooth_basis::bspline, lm::smooth_basis::legendre}) {
    const lm::smooth_of_term_options options{.basis = basis, .dimension = 5, .range = lm::value_range{-4.0, 12.0}};
    // with a constant beside it a coefficient is held at zero, and that is not decided again
    const auto d = gaussian(one + lm::smooth_of_term(lm::linear_term("x") + lm::linear_term("g") + lm::random_term("h"), options));
    CHECK(lowered(d, fit_table()).held.size() == 1);
    check_rows_of_fit(d);
  }
#endif
  // the knots belong to the new model, which may outlive the fit
  const auto d = gaussian(lm::smooth_of_term(lm::linear_term("x"), {.dimension = 5, .range = lm::value_range{0.0, 10.0}}));
  auto fit = std::make_optional(lowered(d, fit_table()));
  lm::data_table t;
  t.add_column("x", numbers{20});
  const auto m = lm::lower_new_rows(d, *fit, t, all_of(t));
  REQUIRE(m.value_bases.size() == 1);
  CHECK(m.value_bases[0] != fit->value_bases.at(0));
  CHECK(m.spec.smooths.at(0).spline.knots == m.value_bases[0]->knots().data());
  fit.reset();
  CHECK_NOTHROW(le::build_row_model(m.spec, 2));
}

#ifdef LAPLACE_TEST_HAS_FORMULA

TEST_CASE("new rows: formulas and curves") {
  const auto one = lm::intercept_term();
  const auto growth = lm::formula_term("Asym / (1 + exp((xmid - x) / scal)) + 0 * size",
                                       {{"Asym", one + lm::random_term("h"), {}, 4.0},
                                        {"xmid", one + lm::linear_term("g")},
                                        {"scal", one + lm::smooth_term("z", {.dimension = 4}), lm::log_map()}});
  check_rows_of_fit(gaussian(growth));
  check_rows_of_fit(gaussian(lm::linear_term("z") + growth));
  check_rows_of_fit(gaussian(lm::curve_term("logistic3", "x", {{"A", one + lm::linear_term("h") + lm::random_term("g")}})));

  // a value that two parameters read, and a formula of a formula
  lm::model_description d;
  const auto eta = d.value("eta", one + lm::linear_term("x"));
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = eta;
  d.parameter("sigma") = lm::linear_term("z") + lm::formula_term("a * e", {{"a", lm::formula_term("exp(b * size)", {{"b", one}})}, {"e", eta}});
  check_rows_of_fit(d);
}

TEST_CASE("new rows: the columns that a formula reads") {
  const auto one = lm::intercept_term();
  const auto formula = [&](const char* text) { return gaussian(lm::formula_term(text, {{"a", one}, {"b", one + lm::linear_term("z")}})); };
  const auto d = formula("a * exp(-b * x)");
  const auto fit = lowered(d, fit_table());
  using kind = lm::column_kind;
  CHECK(fit.columns == std::vector<lm::lowered_column>{{"x", kind::numeric, 1}, {"z", kind::numeric, 1}});
  lm::data_table t;
  t.add_column("x", numbers{2, 20, std::numeric_limits<double>::quiet_NaN()});
  t.add_column("z", numbers{0, 1, 2});
  t.add_column("size", numbers{1, 2, 3});
  CHECK(lm::lower_new_rows(d, fit, t, {1, 0}).spec.data_column == std::vector<numbers>{{20, 2}});
  check_new_refused(code::missing_value, "column `x` has a missing value in row 3", {.column = "x", .row = 3},
                    [&] { lm::lower_new_rows(d, fit, t, all_of(t)); });
  // the same coordinates, but another column
  CHECK_THROWS_WITH_AS(lm::lower_new_rows(formula("a * exp(-b * size)"), fit, t, {0}),
                       "lower_new_rows: `fitted` is not the lowering of `model`", std::invalid_argument);

  // beside a window, whose limits are data columns too
  auto censored = with_law(lm::right_censored_response("y", "event"), lm::named_distrib("weibull"));
  censored.parameter("m").link(lm::log_map()) = lm::formula_term("a * x", {{"a", one}});
  const auto m = lm::lower_new_rows(censored, lowered(censored, fit_table()), t, {1});
  const double inf = std::numeric_limits<double>::infinity();
  CHECK(m.spec.data_column == std::vector<numbers>{{-inf}, {inf}, {inf}, {20}});
  CHECK(m.spec.formulas.at(0).data_column == std::vector<int>{3});
}

#endif
