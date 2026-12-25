// check(): the step that a score-driven recursion or a hidden chain runs, and what no step holds.
#include "plan_common.hpp"

using namespace plan_test;
using step = lm::recursion_step_choice;

namespace {

lm::model_description with_recursion(const lm::score_driven_model_term& term) {
  return gaussian(lm::intercept_term() + term);
}
lm::score_driven_model_term lags(int scores, int states) {
  return lm::score_driven_term({.order = "x", .score_lags = scores, .state_lags = states});
}

// a recursion with a level in each parameter of a Gaussian law
struct two_levels {
  lm::model_description m = gaussian(lm::intercept_term());
  lm::recursion_handle g = m.score_driven("f", {.order = "x"});
  two_levels() {
    m.parameter("mu") = lm::intercept_term() + g["mu"];
    m.parameter("sigma") = lm::intercept_term() + g["sigma"];
    g.level("mu");
    g.level("sigma");
  }
};

}  // namespace

TEST_CASE("plan recursion: the step that is chosen") {
  using namespace lm;
  CHECK(plan_of(gaussian(intercept_term())).step == step::none);
  CHECK(plan_of(with_recursion(lags(1, 1))).step == step::several_lags);
  CHECK(plan_of(with_recursion(lags(4, 2))).step == step::several_lags);
  const auto moving = lags(1, 1).coefficient("kappa[1]", intercept_term() + linear_term("z"));
  const model_plan p = plan_of(with_recursion(moving));
  CHECK(p.step == step::one_lag);
  CHECK(count_of(p, "linear predictors") == 4);
  CHECK(count_of(p, "nodes") == 2);
  CHECK(plan_of(two_levels().m).step == step::joint_levels);
  // terms inside the step, and a lag that leaves a gap, need the joint step
  model_description m = gaussian(intercept_term());
  auto g = m.score_driven("f", {.order = "x"});
  g.level("mu").inside(linear_term("z"));
  m.parameter("mu") = intercept_term() + g["mu"];
  CHECK(plan_of(m).step == step::joint_levels);
}

TEST_CASE("plan recursion: a chain with transitions that move or not") {
  using namespace lm;
  model_description m = with_law("count", named_distrib("poisson").hidden_states(2, {.order = "x"}));
  CHECK(plan_of(m).step == step::several_states);
  m.transition(1, 2) = intercept_term() + linear_term("z");
  CHECK(plan_of(m).step == step::two_states);
  m = with_law("count", named_distrib("poisson").hidden_states(3, {.order = "x"}));
  m.transition(1, 2) = intercept_term() + linear_term("z");
  check_refusal(m, code::unsupported_combination,
                "transitions: one has an equation beyond a constant, which needs 2 hidden states, and the law has 3. Leave the "
                "transitions constant");
}

TEST_CASE("plan recursion: refusals of the steps") {
  using namespace lm;
  model_description m = with_recursion(lags(1, 1));
  m.parameter("sigma") = intercept_term() + score_driven_term({.order = "x"});
  check_refusal(m, code::unsupported_combination,
                "the model has 2 score-driven recursions and the engine holds one. Declare one with `score_driven()` and give "
                "it a level in each parameter");

  auto moving = lags(2, 1).coefficient("kappa[1]", intercept_term() + linear_term("z"));
  check_refusal(with_recursion(moving), code::unsupported_combination,
                "recursion `score_driven(x)`, level of `mu`, coefficient `kappa[1]`: it has an equation beyond a constant, "
                "which needs a recursion with one level, one lag of its score, one of its state and no terms inside the step. "
                "Leave the coefficients constant, or keep only the first lags");

  two_levels starts;
  starts.g.level("sigma").start(free_start(intercept_term()));
  check_refusal(starts.m, code::unsupported_combination,
                "recursion `f`, level of `sigma`: its start is not of the same kind as that of the level of `mu`, and the "
                "engine has one kind for all the levels. Give all the levels a stationary start, or all a given one, or all a "
                "free one");

  two_levels inside;
  inside.g.level("mu").inside(smooth_term("z"));
  check_refusal(inside.m, code::unsupported_combination,
                "recursion `f`, level of `mu`: terms inside the step: `smooth(z)` is not a linear term, the only kind that the "
                "step holds");

  two_levels still;
  still.g.level("mu").score_of("mu", {}).level_of("mu", {});
  check_refusal(still.m, code::not_applicable,
                "recursion `f`, level of `mu`: nothing moves the level: it has no lag of a score and none of a level. Give it "
                "a lag in `score_of()` or in `level_of()`");
}

TEST_CASE("plan recursion: the largest lags of the levels, at the limit and one above") {
  two_levels r;
  r.g.level("mu").level_of("mu", {4});
  r.g.level("sigma").level_of("sigma", {4});
  CHECK(accepted(r.m) == "");
  two_levels above;
  above.g.level("mu").level_of("mu", {4});
  above.g.level("sigma").level_of("sigma", {5});
  check_refusal(above.m, code::capacity_exceeded,
                "recursion `f`: the sum of the largest lags of its levels is 9 and the engine holds 8");
}

TEST_CASE("plan recursion: its coefficients are on the criterion, and the terms of a location inside it are not") {
  using namespace lm;
  model_description m = gaussian(intercept_term());
  auto g = m.score_driven("f", {.order = "x"});
  g.level("mu").inside(linear_term("z"));
  m.parameter("mu") = intercept_term() + g["mu"];
  CHECK(roles(plan_of(m)) == std::vector<std::string>{
                                 "mu: intercept -> integrated", "sigma: intercept -> criterion",
                                 "mu.kappa[1]: intercept -> criterion", "mu.xi[1]: intercept -> criterion",
                                 "mu.step: linear(z) -> integrated"});
}
