// The terms of an equation (laplace/model/terms.hpp): every term, option, method and refusal, and term_identifier().
#include <doctest/doctest.h>

#include "description_models.hpp"

#include <string>
#include <vector>

using namespace model_description_test;

namespace {
template <class Content>
const Content& content_of(const lm::model_term& t) {
  return std::get<Content>(t.content);
}
}  // namespace

TEST_CASE("terms: sums keep the order written") {
  const lm::term_sum s = lm::intercept_term() + lm::offset_term("a") + (lm::offset_term("b") + lm::offset_term("c"));
  REQUIRE(s.terms.size() == 4);
  CHECK(content_of<lm::offset_content>(s.terms[1]).column == "a");
  CHECK(content_of<lm::offset_content>(s.terms[3]).column == "c");
  CHECK(equations_differ({lm::term_sum{}, lm::offset_term("a"), lm::offset_term("a") + lm::offset_term("b"),
                          lm::offset_term("b") + lm::offset_term("a"), s}));
}

TEST_CASE("terms: linear, offset and random") {
  CHECK(content_of<lm::linear_content>(lm::linear_term({"a", "b"})).columns == std::vector<std::string>{"a", "b"});
  CHECK(lm::random_term("g") == lm::random_term("g", {"1"}));
  CHECK(lm::random_term("g", {.hyper = {{"sd", lm::hold_value(1.0)}}}) ==
        lm::random_term("g", "1", {.hyper = {{"sd", lm::hold_value(1.0)}}}));
  CHECK(equations_differ(
      {lm::intercept_term(), lm::linear_term("a"), lm::linear_term({"a", "b"}),
       lm::linear_term("a", {.coding = lm::factor_coding::treatment}),
       lm::linear_term("a", {.coding = lm::factor_coding::sum}),
       lm::linear_term("a", {.coding = lm::factor_coding::full}), lm::offset_term("a"), lm::random_term("g"),
       lm::random_term("g", {"1", "a"}), lm::random_term("g", {.law = lm::mvstudent_distrib()}),
       lm::random_term("g", {.structure = lm::diagonal_structure()}),
       lm::random_term("g", {.hyper = {{"sd", lm::hold_value(1.0)}}}),
       lm::random_term("g", {"1", "a"}, {.structure = lm::diagonal_structure()})}));
}

TEST_CASE("terms: smooths") {
  CHECK(equations_differ(
      {lm::smooth_term("t"), lm::smooth_term("u"), lm::smooth_term("t", {.basis = lm::smooth_basis::bspline}),
       lm::smooth_term("t", {.basis = lm::smooth_basis::cyclic}),
       lm::smooth_term("t", {.basis = lm::smooth_basis::fourier}),
       lm::smooth_term("t", {.basis = lm::smooth_basis::cyclic, .period = 12.0}),
       lm::smooth_term("t", {.basis = lm::smooth_basis::cyclic, .period = 12.0, .origin = 1.0}),
       lm::smooth_term("t", {.basis = lm::smooth_basis::legendre}), lm::smooth_term("t", {.dimension = 9}),
       lm::smooth_term("t", {.degree = 2}), lm::smooth_term("t", {.penalty = lm::derivative_penalty(1)}),
       lm::smooth_term("t", {.penalty = lm::derivative_penalty(2)}),
       lm::smooth_term("t", {.penalty = lm::oscillator_penalty(12.0)}),
       lm::smooth_term("t", {.penalty = lm::oscillator_penalty(12.0, 2)}),
       lm::smooth_term("t", {.penalty = lm::harmonic_penalty(12.0)}), lm::smooth_term("t", {.by = "g"}),
       lm::smooth_term("t", {.hyper = {{"smoothing", lm::shared("s")}}}), lm::tensor_smooth_term({"t", "u"}),
       lm::tensor_smooth_term({"t", "u"}, {.margins = {{.dimension = 5}, {.dimension = 6}}}),
       lm::tensor_smooth_term({"t", "u"}, {.margins = {{.dimension = 6}, {.dimension = 5}}}),
       lm::tensor_smooth_term({"t", "u"}, {.margins = {{.basis = lm::smooth_basis::cyclic}, {}}}),
       lm::tensor_smooth_term({"t", "u"}, {.margins = {{.basis = lm::smooth_basis::cyclic, .period = 12.0}, {}}}),
       lm::tensor_smooth_term({"t", "u"}, {.margins = {{.basis = lm::smooth_basis::cyclic, .period = 12.0, .origin = 1.0}, {}}}),
       lm::tensor_smooth_term({"t", "u"}, {.margins = {{.degree = 1}, {.penalty = lm::derivative_penalty(1)}}}),
       lm::tensor_smooth_term({"t", "u"}, {.by = "g"}),
       lm::tensor_smooth_term({"t", "u"}, {.hyper = {{"smoothing[1]", lm::hold_value(2.0)}}})}));
  const auto eta = lm::linear_term("x");
  CHECK(equations_differ(
      {lm::smooth_of_term(eta), lm::smooth_of_term(eta + lm::intercept_term()),
       lm::smooth_of_term(eta, {.basis = lm::smooth_basis::bspline}), lm::smooth_of_term(eta, {.dimension = 8}),
       lm::smooth_of_term(eta, {.degree = 3}), lm::smooth_of_term(eta, {.penalty = lm::derivative_penalty(2)}),
       lm::smooth_of_term(eta, {.range = lm::value_range{-1.0, 1.0}}),
       lm::smooth_of_term(eta, {.range = lm::value_range{-1.0, 2.0}}),
       lm::smooth_of_term(eta, {.hyper = {{"smoothing", lm::hold_value(2.0)}}})}));
}

TEST_CASE("terms: penalized coefficients") {
  const auto law = lm::lasso_law();
  CHECK(equations_differ({lm::penalized_term("X", law), lm::penalized_term({"a", "b"}, law),
                          lm::penalized_term("X", lm::ridge_law()), lm::penalized_term("X", law, {.groups = {1, 1, 2}}),
                          lm::penalized_term("X", law, {.weights = {1.0, 2.0}}),
                          lm::penalized_term("X", law, {.difference_order = 1}),
                          lm::penalized_term("X", law).joined("a"), lm::penalized_term("X", law).joined("b")}));
}

TEST_CASE("terms: formulas and curves") {
  const auto one = lm::intercept_term();
  CHECK(equations_differ(
      {lm::formula_term("a * x"), lm::formula_term("a + x"), lm::formula_term("a * x", {{"a", one}}),
       lm::formula_term("a * x", {{"b", one}}), lm::formula_term("a * x", {{"a", one + lm::linear_term("z")}}),
       lm::formula_term("a * x", {{"a", one, lm::log_map()}}),
       lm::formula_term("a * x", {{"a", one, lm::log_map(), 2.0}}),
       lm::formula_term("a * x", {{.name = "a", .equation = one, .start = 2.0}}),
       lm::formula_term("a * x", {{"a", lm::formula_term("b * z", {{"b", one}})}}), lm::curve_term("hill", "dose"),
       lm::curve_term("gompertz", "dose"), lm::curve_term("hill", "x"),
       lm::curve_term("hill", "dose", {{"K", one + lm::random_term("g")}})}));
}

TEST_CASE("terms: a recursion written in an equation") {
  const auto r = [](lm::score_driven_options o = {.order = "day"}) { return lm::score_driven_term(o); };
  CHECK(equations_differ(
      {r(), r({.order = "t"}), r({.order = "day", .series = "s"}), r({.order = "day", .score_lags = 2}),
       r({.order = "day", .state_lags = 2}), r({.order = "day", .scaling = 0.5}), r().start(lm::stationary_start()),
       r().start(lm::given_start("z1")), r().start(lm::free_start(lm::intercept_term())),
       r().start(lm::free_start(lm::random_term("s"))), r().coefficient("kappa[1]", lm::intercept_term()),
       r().coefficient("xi[1]", lm::intercept_term()),
       r().coefficient("kappa[1]", lm::intercept_term() + lm::linear_term("x"))}));
  CHECK(r({.order = "day", .start = lm::given_start("z1")}) == r().start(lm::given_start("z1")));
}

TEST_CASE("terms: break-points") {
  const auto one = lm::intercept_term();
  const auto b = [](lm::break_point_change kind, int count) {
    return lm::break_point_term("t", {.kind = kind, .count = count});
  };
  CHECK(lm::break_point_term("t") == b(lm::slope_change, 1));
  CHECK(equations_differ(
      {b(lm::slope_change, 1), b(lm::jump_change, 1), b(lm::slope_and_jump_change, 1), b(lm::slope_change, 2),
       lm::break_point_term("u"), b(lm::slope_change, 1).position(one), b(lm::slope_change, 1).change(one),
       b(lm::slope_change, 1).position(1, one), b(lm::slope_change, 2).position(2, one),
       b(lm::slope_change, 2).position(1, one), b(lm::slope_change, 2).change(2, one),
       b(lm::slope_and_jump_change, 2).change(one), b(lm::slope_and_jump_change, 2).jump(one),
       b(lm::slope_and_jump_change, 2).jump(2, one)}));
  CHECK(refusal([&] { b(lm::slope_change, 0); }) == lm::model_error_code::invalid_number);
  CHECK(refusal([&] { b(lm::slope_change, 1).position(2, one); }) == lm::model_error_code::invalid_number);
  CHECK(refusal([&] { b(lm::slope_change, 1).change(0, one); }) == lm::model_error_code::invalid_number);
  CHECK(refusal([&] { b(lm::slope_change, 1).jump(one); }) == lm::model_error_code::not_applicable);
  CHECK(refusal([&] { b(lm::jump_change, 1).jump(1, one); }) == lm::model_error_code::not_applicable);
  CHECK(refusal([&] { b(lm::slope_and_jump_change, 1).jump(2, one); }) == lm::model_error_code::invalid_number);
}

TEST_CASE("terms: what every term has") {
  const auto t = [] { return lm::linear_term({"a", "b"}); };
  CHECK(equations_differ({t(), t().named("trend"), t().named("other"), t().role(lm::integrated),
                          t().role(lm::on_criterion), t().role("a", lm::on_criterion), t().role("b", lm::on_criterion),
                          t().hold(1.0), t().hold({1.0, 2.0}), t().hold("a", 1.0), t().hold("b", 1.0)}));
  // the common methods keep the type of the term, so its own methods can follow
  const auto p = lm::penalized_term("X", lm::lasso_law()).named("p").role(lm::integrated).joined("s");
  CHECK(p.identifier == "p");
  CHECK(content_of<lm::penalized_content>(p).joined_name == "s");
  // a term held inside the equation of another
  CHECK(equations_differ({lm::formula_term("a", {{"a", lm::intercept_term()}}),
                          lm::formula_term("a", {{"a", lm::intercept_term().hold(3.0)}})}));
}

TEST_CASE("terms: identifiers") {
  lm::model_description m;
  auto u = m.effects("subject", {.by = "Subject", .size = 2});
  auto pair = m.coefficients("pair", {.size = 2, .copies = 3});
  auto g = m.score_driven("volatility", {.order = "day"});
  const auto eta = m.value("eta", lm::intercept_term());
  const std::vector<std::pair<lm::model_term, std::string>> cases = {
      {lm::intercept_term(), "intercept"},
      {lm::linear_term({"x1", "x2"}), "linear(x1, x2)"},
      {lm::offset_term("c"), "offset(c)"},
      {lm::smooth_term("times"), "smooth(times)"},
      {lm::smooth_term("times", {.by = "g"}), "smooth(times, by = g)"},
      {lm::tensor_smooth_term({"a", "b"}), "tensor_smooth(a, b)"},
      {lm::tensor_smooth_term({"a", "b"}, {.by = "g"}), "tensor_smooth(a, b, by = g)"},
      {lm::random_term("plate"), "random(plate)"},
      {lm::random_term("Subject", {"1", "age"}), "random(Subject: 1, age)"},
      {lm::penalized_term("X", lm::lasso_law()), "penalized(X)"},
      {lm::formula_term("a * x"), "formula(a * x)"},
      {lm::curve_term("hill", "dose"), "curve(hill, dose)"},
      {eta, "eta"},
      {m.parameter("mu").value(), "value(mu)"},
      {m.parameter("mu").component(2).value(), "value(mu[2])"},
      {u[1], "subject[1]"},
      {pair.copy(2)[1], "pair[2][1]"},
      {u[1].at("first"), "subject[1].at(first)"},
      {u[2] * lm::column("age"), "subject[2] * age"},
      {g["mu"], "volatility[mu]"},
      {lm::smooth_of_term(eta + lm::linear_term("x")), "smooth_of(eta + linear(x))"},
      {lm::score_driven_term({.order = "day"}), "score_driven(day)"},
      {lm::break_point_term("t"), "break_point(t)"},
      {lm::smooth_term("times").named("trend"), "trend"},
  };
  for (const auto& [term, expected] : cases) CHECK(lm::term_identifier(term) == expected);
}
