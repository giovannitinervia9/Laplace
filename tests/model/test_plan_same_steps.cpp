// check() and the lowering on one model: recursions driven by scores and chains of hidden states.
#include "plan_same_common.hpp"

using namespace plan_same_test;
using namespace lm;

namespace {

term_sum one() { return intercept_term(); }

score_driven_options by_day() { return {.order = "day", .series = "g"}; }

model_description starting(const term_sum& start) {
  score_driven_options o = by_day();
  o.start = free_start(start);
  return gaussian(one() + score_driven_term(o));
}

// two levels, with what `more` says of them
template <class F>
model_description two_levels(F&& more) {
  model_description m = with_law("y", named_distrib("gaussian1"));
  auto f = m.score_driven("f", {.order = "x"});
  more(m, f);
  m.parameter("mu") = one() + f["mu"];
  m.parameter("sigma") = one() + f["sigma"];
  return m;
}

}  // namespace

TEST_CASE("plan and lowering: the start of a recursion") {
  const auto all = linear_term("g", {.coding = factor_coding::full});
  check_same("one", starting(one()));
  check_same("effects", starting(random_term("g")));
  check_same("free by series", starting(all));
  model_description m = with_law("y", named_distrib("gaussian1"));
  auto f = m.score_driven("f", {.order = "day", .series = "g"});
  f.level("mu").start(free_start(all));
  f.level("sigma").start(free_start(one()));
  m.parameter("mu") = one() + f["mu"];
  m.parameter("sigma") = one() + f["sigma"];
  check_same("free by series, two levels", m);
}

TEST_CASE("plan and lowering: starts that the engine does not hold") {
  const std::string kind = " is not a constant, a linear term or a random effect";
  check_both_refuse("offset", starting(offset_term("z")), code::unsupported_combination,
                    "recursion of `mu`, start: `offset(z)`" + kind);
  check_both_refuse("smooth", starting(one() + smooth_term("z", {.dimension = 4})), code::unsupported_combination,
                    "recursion of `mu`, start: `smooth(z)`" + kind);
  check_both_refuse("full coding beside another term", starting(linear_term("h", {.coding = factor_coding::full}) + linear_term("z")),
                    code::unsupported_combination, "recursion of `mu`, start: `linear(h)` contains the constant");
  check_both_refuse("a level where no series begins", starting(linear_term("h", {.coding = factor_coding::full})), code::not_identified,
                    "recursion of `mu`, start: no series begins in the level `v` of `h`, whose start has no data");
}

TEST_CASE("plan and lowering: explanatory variables of a start") {
  check_same("constant and slope", starting(one() + linear_term("z")));
  check_same("slope alone", starting(linear_term("z")));
  check_same("random intercept and slope", starting(random_term("g", {"1", "z"})));
  check_same("constant and random effect", starting(one() + random_term("g")));
  model_description m = with_law("y", named_distrib("gaussian1"));
  auto f = m.score_driven("f", {.order = "day", .series = "g"});
  f.level("mu").start(free_start(one() + linear_term("z")));
  f.level("sigma").start(free_start(linear_term("z") + random_term("g")));
  m.parameter("mu") = one() + f["mu"];
  m.parameter("sigma") = one() + f["sigma"];
  check_same("two levels with different starts", m);
}

TEST_CASE("plan and lowering: the coefficients of a recursion") {
  const auto with = [](const std::string& name, const term_sum& equation, int state_lags = 1) {
    score_driven_options o = by_day();
    o.state_lags = state_lags;
    return gaussian(one() + score_driven_term(o).coefficient(name, equation));
  };
  check_same("held", with("xi[1]", intercept_term().hold(0.1)));
  check_same("an equation", with("xi[1]", one() + linear_term("z")));
  check_both_refuse("one of two held", with("xi[1]", intercept_term().hold(0.1), 2), code::not_applicable,
                    "recursion of `mu`, coefficient `xi[1]`: it cannot be held alone: the 2 coefficients of the past states");
  check_both_refuse("held where they are placed", gaussian(one() + score_driven_term(by_day()).hold(0.1)), code::not_applicable,
                    "recursion of `mu`: its coefficients are held in their own equations");

  const auto shared = [](const std::string& coefficient, bool circle = false) {
    return two_levels([&](auto& m, auto& f) {
      const auto k = m.value("k", one());
      f.level("mu").coefficient(coefficient, k);
      f.level("sigma");
      if (circle) f.level("mu").level_of("sigma", {1}), f.level("sigma").level_of("mu", {1});
    });
  };
  check_same("a declared value", shared("kappa[1]"));
  check_same("a declared value on no scale of its own", shared("xi[1]", true));
  check_both_refuse("a declared value of a past state", shared("xi[1]"), code::unsupported_combination,
                    "recursion of `mu`, coefficient `xi[1]`: it is read from a declared value");
  check_both_refuse("the constant inside the step", two_levels([](auto&, auto& f) {
                      f.level("mu").inside(linear_term("h", {.coding = factor_coding::full}));
                      f.level("sigma");
                    }),
                    code::not_identified, "terms inside the step: `linear(h)` contains the constant, which is that of the equation");

  model_description m = with_law("y", named_distrib("gaussian1"));
  auto f = m.score_driven("f", {.order = "x"});
  f.level("mu");
  m.parameter("mu") = one() + f["mu"] + f["mu"];
  check_both_refuse("a level twice", m, code::contradictory_statement, "recursion of `mu`: its level is twice in the equation");
  m = with_law("y", named_distrib("gaussian1").mixture(2));
  m.parameter("mu").per_component() = one();
  m.parameter("sigma") = one() + score_driven_term({.order = "x"});
  check_both_refuse("a mixture", m, code::unsupported_combination, "a recursion driven by scores does not go with a mixture");
}

TEST_CASE("plan and lowering: constants of a chain of hidden states") {
  const auto chain = [](const hidden_states_options& options) {
    model_description m = with_law("count", named_distrib("poisson").hidden_states(2, options));
    m.parameter("mu").per_component() = one();
    return m;
  };
  check_same("free first state", chain({.order = "x", .series = "g", .initial = free_initial()}));
  check_both_refuse("free first state of one series", chain({.order = "x", .initial = free_initial()}), code::not_identified,
                    "equation of `initial_state[1]`: there is one series, and one first state says nothing of its probability");
  model_description m = chain({.order = "x", .series = "g"});
  const auto c = m.value("c", one());
  m.parameter("mu").component(1) = c;
  m.transition(1, 2) = c;
  check_both_refuse("a constant of a mean and of a move", m, code::unsupported_combination,
                    "equation of `c`, term `intercept`: a constant is read by a move between states and by an equation that is not "
                    "of a move. Give each its own constant");
}
