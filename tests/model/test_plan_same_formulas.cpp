// check() and the lowering on one model: formulas and named curves, which need the component for formulas.
#ifdef LAPLACE_TEST_HAS_FORMULA
#include "plan_same_common.hpp"

using namespace plan_same_test;
using namespace lm;

namespace {

term_sum one() { return intercept_term(); }
term_sum slope(const std::string& column) { return formula_term("a * " + column, {{"a", one()}}); }

}  // namespace

TEST_CASE("plan and lowering: formulas and named curves") {
  check_same("a formula", gaussian(formula_term("a * exp(-b * x)", {{"a", one() + random_term("g")}, {"b", one() + linear_term("z"), log_map()}})));
  check_same("in a sum", gaussian(one() + linear_term("z") + slope("x")));
  check_same("a curve", gaussian(curve_term("logistic3", "x", {{"A", one() + random_term("g")}, {"xm", one() + linear_term("z")}})));
  check_same("links of a curve", gaussian(curve_term("logistic3", "x", {{"s", one(), identity_map()}, {"A", one(), log_map()}})));
  check_same("a curve of two columns", gaussian(curve_term("compartment1", {"size", "x"})));
  check_same("with a smooth of a value", gaussian(slope("x") + smooth_of_term(linear_term("z"), {.range = value_range{-2.0, 3.0}})));
  check_same("with a smooth of a value by a number",
             gaussian(slope("x") + smooth_of_term(linear_term("z"), {.range = value_range{-2.0, 3.0}, .by = "x"})));
  model_description m = with_law("y", named_distrib("gaussian1").mixture(2));
  m.parameter("mu").per_component() = one();
  m.parameter("sigma").per_component() = one() + formula_term("a * m", {{"a", one()}, {"m", m.parameter("mu").value()}});
  check_same("of the mean of its component", m);
  m = with_law(box_cox_response("y"), named_distrib("gaussian1"));
  m.parameter("mu") = one() + formula_term("a * l", {{"a", one()}, {"l", m.parameter("exponent").value()}});
  check_same("of the exponent of a transform", m);
}

TEST_CASE("plan and lowering: the default link applies to a formula and to a curve that is a whole equation") {
  for (const term_sum& whole : {term_sum(formula_term("a * exp(-b * x)", {{"a", one() + random_term("g")}, {"b", one()}})),
                                term_sum(curve_term("logistic3", "x"))}) {
    model_description m = with_law("y", named_distrib("gamma1")), written = m;
    m.parameter("mu") = whole;
    written.parameter("mu").link(log_map()) = whole;
    check_same("default", m);
    check_same("written", written);
    const model_plan p = plan_of(m, same_table()), q = plan_of(written, same_table());
    CHECK(count_of(p, "nodes") == count_of(q, "nodes"));
    CHECK(count_of(p, "linear predictors") == count_of(q, "linear predictors"));
  }
}

TEST_CASE("plan and lowering: a score needs a linear predictor of its own") {
  model_description m = with_law("y", named_distrib("gaussian1"));
  auto f = m.score_driven("f", {.order = "x"});
  f.level("mu").score_of("sigma", {1});
  m.parameter("mu") = one() + f["mu"];
  m.parameter("sigma").link(identity_map()) = formula_term("exp(a)", {{"a", one()}});
  check_both_refuse("none", m, code::unsupported_combination,
                    "recursion of `mu`: it needs the score of `sigma`, whose equation has no term linear in its coefficients");
}
#endif
