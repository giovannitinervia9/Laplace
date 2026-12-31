// check() and the lowering on one model: equations for the coefficients of score-driven recursions.
#include "plan_same_common.hpp"

using namespace plan_same_test;
using namespace lm;

namespace {

term_sum one() { return intercept_term(); }

score_driven_options by_day(int score_lags = 1, int state_lags = 1) {
  return {.order = "day", .series = "g", .score_lags = score_lags, .state_lags = state_lags};
}

score_driven_model_term state(int score_lags = 1, int state_lags = 1) {
  return score_driven_term(by_day(score_lags, state_lags));
}

template <class F>
model_description two_levels(F&& more, bool only_mu = false) {
  model_description m = with_law("y", named_distrib("gaussian1"));
  auto f = m.score_driven("f", {.order = "day", .series = "g"});
  f.level("mu");
  if (!only_mu) f.level("sigma");
  more(m, f);
  m.parameter("mu") = one() + f["mu"];
  if (only_mu)
    m.parameter("sigma") = one();
  else
    m.parameter("sigma") = one() + f["sigma"];
  return m;
}

}  // namespace

TEST_CASE("plan and lowering: equations on coefficients of score-driven recursions") {
  check_same("two lags of the score", gaussian(one() + state(2, 1).coefficient("kappa[1]", one() + linear_term("z"))));
  check_same("two lags of the state, xi[1]",
             gaussian(one() + state(1, 2).coefficient("xi[1]", one() + linear_term("z"))));
  check_same("two lags of the state, xi[2]",
             gaussian(one() + state(1, 2).coefficient("xi[2]", one() + linear_term("z"))));
  check_same("two levels", two_levels([](auto&, auto& f) {
               f.level("mu").coefficient("kappa[1]", one() + linear_term("z"));
               f.level("sigma").coefficient("xi[1]", one() + random_term("g"));
             }));
  check_same("a cross coefficient and a circle", two_levels([](auto&, auto& f) {
               f.level("mu")
                   .level_of("sigma", {1})
                   .coefficient("xi[1]", one() + linear_term("z"))
                   .coefficient("xi[sigma, 1]", one() + linear_term("z"));
               f.level("sigma").level_of("mu", {1});
             }));
  check_same("a gap in own state lags",
             two_levels([](auto&, auto& f) {
               f.level("mu").level_of("mu", {2, 4}).coefficient("xi[2]", one() + linear_term("z"));
             }, true));

  model_description one_in_place = with_law("y", named_distrib("student_t1"));
  one_in_place.parameter("mu") = one() + state().coefficient("kappa[1]", one() + linear_term("z"));
  check_same("one predictor in place of two", one_in_place);

  check_same("no constant, step 0", gaussian(one() + state().coefficient("kappa[1]", linear_term("z"))));
  check_same("no constant, step 1", gaussian(one() + state(2, 1).coefficient("kappa[1]", linear_term("z"))));
  check_same("no constant, step 2",
             two_levels([](auto&, auto& f) { f.level("mu").coefficient("kappa[1]", linear_term("z")); }));
  check_same("no constant, random effect", gaussian(one() + state().coefficient("kappa[1]", random_term("g"))));
  check_same("no constant, full factor",
             gaussian(one() + state().coefficient("kappa[1]", linear_term("g", {.coding = factor_coding::full}))));

  check_same("declared value on kappa[1] of two levels", two_levels([](auto& m, auto& f) {
               const auto v = m.value("v", one() + linear_term("z"));
               f.level("mu").coefficient("kappa[1]", v);
               f.level("sigma").coefficient("kappa[1]", v);
             }));

  model_description three_lags = with_law("count", named_distrib("poisson"));
  three_lags.parameter("mu") = one() + state(1, 3).coefficient("xi[2]", one() + linear_term("z"));
  check_same("three state lags, xi[2]", three_lags);
}

TEST_CASE("plan and lowering: refusal and step choices for coefficient equations") {
  model_description too_many = with_law("y", named_distrib("student_t1"));
  too_many.parameter("mu") = one() + state(1, 2).coefficient("xi[1]", one() + linear_term("z"));
  check_both_refuse("too many predictors with two state lags", too_many, code::capacity_exceeded,
                    "the model needs 5 linear predictors and a score-driven recursion holds 4");

  model_description one_in_place = with_law("y", named_distrib("student_t1"));
  one_in_place.parameter("mu") = one() + state().coefficient("kappa[1]", one() + linear_term("z"));
  CHECK(plan_of(one_in_place, same_table()).step == recursion_step_choice::several_lags);

  const model_description step0 = gaussian(one() + state().coefficient("kappa[1]", one() + linear_term("z")));
  const model_description step1 = gaussian(one() + state(2, 1).coefficient("kappa[1]", one() + linear_term("z")));
  const model_description step2 =
      two_levels([](auto&, auto& f) { f.level("mu").coefficient("kappa[1]", one() + linear_term("z")); });
  CHECK(plan_of(step0, same_table()).step == recursion_step_choice::one_lag);
  CHECK(plan_of(step1, same_table()).step == recursion_step_choice::several_lags);
  CHECK(plan_of(step2, same_table()).step == recursion_step_choice::joint_levels);
}
