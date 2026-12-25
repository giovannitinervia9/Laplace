// lower_plain_model() on smooths of a value of the model: the engine's own models, the constraint, and what is refused.
#include <doctest/doctest.h>

#include "../engine/formula_nested_models.hpp"
#include "../engine/multi_smooth_models.hpp"
#include "lower_common.hpp"

#include <array>
#include <cmath>
#include <string>
#include <vector>

using namespace lower_test;
namespace ms = multi_smooth_test;

namespace {

lm::smooth_of_term_options from_to(double from, double to, int dimension, lm::smooth_basis basis = lm::smooth_basis::bspline) {
  return {.basis = basis, .dimension = dimension, .range = lm::value_range{from, to}};
}

lm::model_description curve_of_mean(lm::term_sum sigma_without_curve, lm::smooth_of_term_options o) {
  lm::model_description m;
  const auto eta = m.value("eta", lm::intercept_term() + lm::linear_term("x"));
  m.response("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = eta;
  m.parameter("sigma") = std::move(sigma_without_curve) + lm::smooth_of_term(eta, std::move(o));
  return m;
}

}  // namespace

TEST_CASE("lowering: the engine's models with smooths of predictors") {
  for (const std::string name : {"one", "two"}) {
    CAPTURE(name);
    const le::row_model_spec s = ms::make_model(name, 60, 7, 5).spec;
    lm::data_table t;
    t.add_column("y", s.y);
    t.add_column("x", s.design[0].value);
    t.add_column("w", s.design[1].value);
    t.add_column("z", s.design[2].value);
    labels levels;
    for (int g = 0; g < s.n_groups; ++g) levels.push_back("g" + std::to_string(g));
    t.add_factor("g", s.group, levels);
    lm::model_description d;
    const auto options = from_to(-3.5, 3.5, ms::smooth_dimension);
    d.response("y", lm::named_distrib("gaussian1"));
    d.parameter("mu") = lm::smooth_of_term(lm::linear_term("x") + lm::random_term("g"), options);
    const lm::term_sum second = lm::linear_term({"w", "z"});
    d.parameter("sigma") = name == "one" ? second : lm::term_sum(lm::smooth_of_term(second, options));
    const auto m = lowered(d, t);
    check_same_spec(m.spec, s);
    CHECK_NOTHROW(le::build_row_model(m.spec, 2));
    CHECK(m.held.empty());
    // the knots belong to the model and to its copies
    REQUIRE(m.value_bases.size() == m.spec.smooths.size());
    const lm::lowered_model copy = m;
    for (std::size_t k = 0; k < copy.value_bases.size(); ++k)
      CHECK(copy.spec.smooths[k].spline.knots == copy.value_bases[k]->knots().data());
    CHECK(m.coordinates.back() == lm::lowered_coordinate{"mu.argument", "random(g)", "g[g6]", {0}});
  }
}

TEST_CASE("lowering: the matrices of the penalty are those of a column on the same interval") {
  const lm::value_range range{1.0, 6.0};  // that of x
  for (const auto basis : {lm::smooth_basis::bspline, lm::smooth_basis::legendre}) {
    lm::model_description of_value = gaussian(lm::smooth_of_term(lm::linear_term("x"), {.basis = basis, .dimension = 6, .range = range}));
    const auto a = lowered(of_value);
    const auto b = lowered(gaussian(lm::smooth_term("x", {.basis = basis, .dimension = 6})));
    REQUIRE(a.smooths.size() == 1);
    CHECK(a.smooths[0].penalty == b.smooths.at(0).penalty);
    CHECK(a.smooths[0].columns == 6);
    CHECK(a.smooths[0].margins.at(0).column == "");
    CHECK(a.smooths[0].first == 2);  // after the slope of the argument and the constant of sigma
    REQUIRE(a.terms.back().source);
    CHECK(*a.terms.back().source == *of_value.content().parameters.at("mu").equation.terms->terms.begin());
  }
}

#ifdef LAPLACE_TEST_HAS_FORMULA

TEST_CASE("lowering: the engine's models with a smooth of a formula") {
  std::vector<std::array<double, 4>> e;
  numbers t, y;
  lm::data_table table;
  for (int i = 0; i < 12; ++i) {
    e.push_back({0.1 * i, std::sin(1.0 * i), std::cos(2.0 * i), 0.0});
    t.push_back(0.5 + 0.25 * i), y.push_back(1.0 + 0.5 * std::sin(3.0 * i));
  }
  for (std::size_t r = 0; r < 3; ++r) {
    numbers column;
    for (const auto& row : e) column.push_back(row[r]);
    table.add_column("e" + std::to_string(r), std::move(column));
  }
  table.add_column("t", numbers(t));
  table.add_column("y", numbers(y));
  for (const std::string name : {"smooth_gaussian", "smooth_gamma"}) {
    CAPTURE(name);
    const bool gauss = name == "smooth_gaussian";
    const char* scale = gauss ? "sigma" : "phi";
    lm::model_description m;
    const auto e0 = m.value("first", lm::linear_term("e0"));
    const auto f = lm::smooth_of_term(
        lm::formula_term("e0 * exp(-e1 * t)", {{"e0", e0}, {"e1", lm::linear_term("e1")}}),
        from_to(-1.5, 2.5, 6, lm::smooth_basis::legendre));
    m.response("y", lm::named_distrib(gauss ? "gaussian1" : "gamma1"));
    m.parameter("mu").link(lm::identity_map()) =
        gauss ? lm::formula_term("f + 0.1 * sigma * exp(f / 2)", {{"f", f}, {"sigma", m.parameter("sigma").value()}})
              : lm::formula_term("exp(f + e0 / 4)", {{"f", f}, {"e0", e0}});
    m.parameter(scale) = lm::linear_term("e2");
    const auto low = lowered(m, table);
    check_same_spec(low.spec, formula_nested_test::nested_spec(name, e, t, y));
    CHECK_NOTHROW(le::build_row_model(low.spec, 2));
  }
}

TEST_CASE("lowering: the standard deviation as a smooth of the mean") {
  auto m = lowered(curve_of_mean(lm::intercept_term(), from_to(-1.0, 4.0, 8)));
  // predictors eta and the constant of sigma; nodes the curve, the sum, the link
  CHECK(m.spec.n_predictors == 2);
  CHECK(m.spec.nodes.size() == 3);
  CHECK(m.spec.nodes[0].input[0] == 0);
  CHECK(m.spec.formulas.at(0).input == std::vector<int>{1, 2});
  CHECK(m.spec.param_value == std::vector<int>{0, 4});
  CHECK(m.spec.n_global == 11);
  CHECK(m.coordinates[0].parameters == std::vector<int>{0, 1});
  CHECK(m.coordinates[2].parameters == std::vector<int>{1});
  CHECK(m.coordinates[10].parameters == std::vector<int>{1});
  CHECK(m.held == std::vector<lm::held_coordinate>{{10, 0.0}});
  const std::string term = m.smooths.at(0).term;
  CHECK(decided(m, "sigma", term, "The basis of the argument is B-spline with 8 functions of degree 3 from -1 to 4; its "
                                  "penalty is on the derivative of order 2."));
  CHECK(decided(m, "sigma", term, "Where the argument is outside this interval, the curve goes on as a straight line."));
  CHECK(decided(m, "sigma", term, "The coefficient `basis[8]` is held at 0, because the constant is in the equation or "
                                  "belongs to another term."));
  CHECK_NOTHROW(le::build_row_model(m.spec, 2));

  // the first function of a Legendre basis is the constant
  m = lowered(curve_of_mean(lm::intercept_term(), from_to(-1.0, 4.0, 5, lm::smooth_basis::legendre)));
  CHECK(m.held == std::vector<lm::held_coordinate>{{3, 0.0}});
  // no constant in the sum
  CHECK(lowered(curve_of_mean(lm::linear_term("z"), from_to(-1.0, 4.0, 8))).held.empty());
  // a smooth of a column has kept the constant
  CHECK(lowered(curve_of_mean(lm::smooth_term("z", {.dimension = 4}), from_to(-1.0, 4.0, 8))).held.size() == 1);

  // the constant that a user has fixed already is not fixed twice
  lm::model_description own;
  const auto eta = own.value("eta", lm::intercept_term() + lm::linear_term("x"));
  own.response("y", lm::named_distrib("gaussian1"));
  own.parameter("mu") = eta;
  own.parameter("sigma") = lm::intercept_term() + lm::smooth_of_term(eta, from_to(-1.0, 4.0, 8)).hold("basis[8]", 0.5);
  CHECK(lowered(own).held == std::vector<lm::held_coordinate>{{10, 0.5}});
}

#endif

TEST_CASE("lowering: smooths of a value that are refused") {
  const auto refused = [](lm::smooth_of_term_options o, code expected, const std::string& text) {
    lm::model_description m = gaussian(lm::smooth_of_term(lm::linear_term("x"), std::move(o)));
    const std::string term = lm::term_identifier(*m.content().parameters.at("mu").equation.terms->terms.begin());
    check_refused(m, expected, "equation of `mu`, term `" + term + "`: " + text);
  };
  refused({}, code::missing_statement,
          "the basis needs the interval of its argument, which is a value of the model and not a column. Give `range`");
  refused(from_to(0.0, 1.0, 5, lm::smooth_basis::cyclic), code::unsupported_combination,
          "a smooth of a value of the model has a B-spline or a Legendre basis, not a periodic one, in this version");
  refused(from_to(0.0, 1.0, 33, lm::smooth_basis::legendre), code::capacity_exceeded,
          "the basis has 33 functions that are not zero at a point, and the engine holds 32. Use a B-spline, or a smaller "
          "dimension");

  lm::model_description two;
  two.response({"y", "y2"}, lm::named_distrib("mvgaussian"));
  two.parameter("mu") = lm::smooth_of_term(lm::linear_term("x"), from_to(0.0, 6.0, 5));
  const std::string term = lm::term_identifier(*two.content().parameters.at("mu").equation.terms->terms.begin());
  check_refused(two, code::unsupported_combination,
                "equation of `y2.mu`, term `" + term + "`: it is the second smooth of a value of the model, and a model with "
                "the law of a vector takes one in this version");
}
