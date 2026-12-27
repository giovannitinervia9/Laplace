// lower_plain_model(), recursions driven by scores: the names of their coordinates, starts, scales and terms inside the step,
// what is reported and what is refused.
#include <doctest/doctest.h>

#include "recursion_lowering_common.hpp"

#include <functional>
#include <string>
#include <utility>

using namespace lower_test;

namespace {

lm::score_driven_model_term state(lm::score_driven_options o = {}) {
  o.order = "day", o.series = "g";
  return lm::score_driven_term(std::move(o));
}
lm::term_sum with_state(lm::score_driven_options o = {}) { return lm::intercept_term() + state(std::move(o)); }

// a Gaussian model with a declared recursion, placed in both equations unless `only_mu`
lm::model_description declared(const std::function<void(lm::recursion_handle&)>& say, bool only_mu = false) {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1"));
  auto f = m.score_driven("f", {.order = "day", .series = "g"});
  f.level("mu");
  if (!only_mu) f.level("sigma");
  say(f);
  m.parameter("mu") = lm::intercept_term() + f["mu"];
  if (only_mu)
    m.parameter("sigma") = lm::intercept_term();
  else
    m.parameter("sigma") = lm::intercept_term() + f["sigma"];
  return m;
}

lm::model_description driven_mean(lm::score_driven_model_term t) { return gaussian(lm::intercept_term() + std::move(t)); }

void check_builds(const lm::lowered_model& m) {
  CHECK_NOTHROW(le::build_row_model(m.spec, static_cast<int>(m.spec.param_value.size())));
}

const std::string kept = "The coefficients of its own past states are estimated on a scale that keeps the recursion stationary.";

}  // namespace

TEST_CASE("recursion lowering: one level with what it takes by default") {
  const auto m = lowered(gaussian(with_state()));
  const le::row_recursion& r = m.spec.reduction.recursion;
  CHECK(r.step == 1);
  CHECK(r.step_slot == codes{2, 3});
  CHECK(r.series == codes{0, 0, 1, 1, 2, 2});
  CHECK(r.order == numbers{1, 2, 1, 2, 1, 2});
  CHECK(r.score_power == 0.0);
  CHECK(chart_slots(m.spec) == std::vector<codes>{{3}});
  check_coordinates(m, {"mu | intercept | intercept", "sigma | intercept | intercept", "mu.kappa[1] | intercept | intercept",
                        "mu.xi[1] | intercept | intercept"});
  CHECK(m.coordinates[3].parameters == codes{0});
  REQUIRE(m.recursion);
  CHECK(*m.recursion == lm::lowered_recursion{{{0, -1, true}},
                                              {{"kappa[1]", "mu.kappa[1]", 0, 0, false, 1, 2, -1},
                                               {"xi[1]", "mu.xi[1]", 0, 0, true, 1, 3, -1}}});
  CHECK(decided(m, "mu", "", "The scores of the recursion are not divided by a power of their information."));
  CHECK(decided(m, "mu", "", "The recursion begins at the value that it returns to."));
  CHECK(decided(m, "mu", "", kept));
  CHECK(m.decisions.size() == 3);
  check_builds(m);
  CHECK_FALSE(lowered(gaussian(lm::intercept_term())).recursion);
}

TEST_CASE("recursion lowering: what is said is not reported, and without a series there is one") {
  lm::data_table t = small_table();
  t.add_column("time", numbers{6, 5, 4, 3, 2, 1});
  t.add_column("start", numbers{1, 2, 3, 4, 5, 6});
  const auto m = lowered(gaussian(lm::score_driven_term({.order = "time", .scaling = 1.0, .start = lm::given_start("start")})), t);
  CHECK(m.spec.reduction.recursion.series == codes(6, 0));
  CHECK(m.spec.reduction.recursion.start_given == numbers{6});  // the last row is the first in time
  CHECK(m.spec.reduction.recursion.level_slot == -1);
  CHECK(m.spec.reduction.recursion.score_power == 1.0);
  CHECK(decided(m, "mu", "", "The step has no constant, because the equation has none."));
  CHECK(decided(m, "mu", "", "The start of each series is the value of `start` in its first row; the column has other values in "
                             "the rows that follow."));
  CHECK(m.decisions.size() == 3);
  check_builds(m);
}

TEST_CASE("recursion lowering: levels of the series without rows") {
  lm::data_table t = small_table();
  t.add_factor("s", codes{3, 3, 1, 1, 3, 1}, labels{"a", "b", "c", "d"});
  t.add_column("time", numbers{2, 1, 1, 2, 3, 3});
  t.add_column("first", numbers{4, 4, 5, 5, 4, 5});
  const auto m = lowered(gaussian(lm::intercept_term() + lm::score_driven_term({.order = "time", .series = "s",
                                                                                .start = lm::given_start("first")})), t);
  CHECK(m.spec.reduction.recursion.series == codes{1, 1, 0, 0, 1, 0});
  CHECK(m.spec.reduction.recursion.start_given == numbers{5, 4});
  CHECK(m.recursion->levels[0].constant == 0);
  CHECK(m.spec.reduction.recursion.level_slot == 0);
  CHECK(m.coordinates[0] == lm::lowered_coordinate{"mu", "intercept", "intercept", {0}});
  CHECK(m.spec.design.size() == 1);  // the constant of sigma
  CHECK(decided(m, "mu", "", "The constant of the equation is added inside the step, because the recursion has a start of its "
                             "own."));
  check_builds(m);
}

TEST_CASE("recursion lowering: free starts") {
  SUBCASE("with a law, in the grouping that other effects share") {
    auto d = gaussian(with_state({.start = lm::free_start(lm::random_term("g"))}));
    d.parameter("sigma") = lm::intercept_term() + lm::random_term("h") + lm::random_term("g", {"1", "x"});
    const auto m = lowered(d);
    CHECK(m.spec.n_global == 4);
    CHECK(m.spec.group_width == 3);
    CHECK(m.spec.reduction.recursion.start_slot == 6);
    CHECK(m.spec.design.size() == 4);  // the start is in no design
    CHECK(m.coordinates[6] == lm::lowered_coordinate{"mu.start", "random(g)", "g[a]", {0}});
    CHECK(m.terms.back() == lm::lowered_term{"mu.start", "random(g)", 2, 1, 0, lm::random_term("g")});
    check_builds(m);
  }
  SUBCASE("in the second grouping") {
    auto d = gaussian(with_state({.start = lm::free_start(lm::random_term("h"))}));
    d.parameter("sigma") = lm::intercept_term() + lm::random_term("g", {"1", "x"});
    const auto m = lowered(d);
    CHECK(m.spec.crossed.size() == 1);
    CHECK(m.spec.reduction.recursion.start_slot == 4 + 2);
    check_builds(m);
  }
  SUBCASE("from a block, with an effect of the same level") {
    lm::model_description d;
    auto b = d.effects("b", {.by = "g", .size = 2});
    d.response("y", lm::named_distrib("gaussian1"));
    d.parameter("mu") = lm::intercept_term() + state({.start = lm::free_start(b[2])});
    d.parameter("sigma") = lm::intercept_term() + b[1];
    const auto m = lowered(d);
    CHECK(m.spec.reduction.recursion.start_slot == 5);
    check_builds(m);
  }
  SUBCASE("held") {
    const auto m = lowered(gaussian(with_state({.start = lm::free_start(lm::intercept_term().hold(0.25))})));
    CHECK(m.spec.reduction.recursion.start_slot == 4);
    CHECK(m.held == std::vector<lm::held_coordinate>{{4, 0.25}});
  }
  SUBCASE("one for each level of a declared recursion") {
    const auto m = lowered(declared([](auto& f) {
      f.start(lm::free_start(lm::intercept_term()));
      f.level("sigma").start(lm::free_start(lm::random_term("g")));
    }));
    CHECK(m.spec.reduction.recursion.start_slots == codes{6, 7});
    CHECK(m.spec.reduction.recursion.level_slots == codes{0, 1});
    CHECK(m.spec.design.empty());
    check_builds(m);
  }
  lm::data_table t = small_table();
  t.add_factor("four", codes{0, 0, 1, 1, 3, 3}, labels{"a", "b", "c", "d"});
  check_refused(gaussian(with_state({.start = lm::free_start(lm::linear_term("four", {.coding = lm::factor_coding::full}))})),
                code::not_identified,
                "recursion of `mu`, start: no series begins in the level `c` of `four`, whose start has no data. Give the starts a "
                "law with `random_term(\"four\")`", t);
  for (const lm::term_sum& equation : {lm::intercept_term() + lm::random_term("g"), lm::term_sum(lm::linear_term("x")),
                                       lm::term_sum(lm::linear_term("g"))})
    check_refused(gaussian(with_state({.start = lm::free_start(equation)})), code::unsupported_combination,
                  "recursion of `mu`, start: its equation is not one coefficient for each series. Write `intercept_term()` for "
                  "one start, `random_term()` with a grouping for starts with a law, or `linear_term()` of a factor with the "
                  "coding `full` for free ones");
}

TEST_CASE("recursion lowering: the scale that keeps it stationary") {
  SUBCASE("one lag alone, not the first") {
    const auto m = lowered(declared([](auto& f) { f.level("mu").level_of("mu", {2}); }, true));
    CHECK(m.spec.reduction.recursion.step == 2);
    CHECK(chart_slots(m.spec) == std::vector<codes>{{3}});
    CHECK(m.recursion->coefficients[1].name == "xi[2]");
    CHECK(decided(m, "mu", "", kept));
    check_builds(m);
  }
  SUBCASE("lags with a gap") {
    const auto m = lowered(declared([](auto& f) { f.level("mu").level_of("mu", {1, 2, 5}); }, true));
    CHECK(m.spec.charts.empty());
    CHECK_FALSE(m.recursion->levels[0].stationary);
    CHECK(decided(m, "mu", "", "Nothing keeps the recursion stationary, because its own past states enter at the lags 1, 2 and 5, "
                               "which are not the first ones."));
    check_builds(m);
  }
  SUBCASE("levels in a circle") {
    const auto m = lowered(declared([](auto& f) {
      f.level("mu").level_of("sigma", {1});
      f.level("sigma").level_of("mu", {2});
    }));
    CHECK(m.spec.charts.empty());
    CHECK(m.recursion->coefficients[4].name == "xi[sigma, 1]");
    CHECK(m.recursion->coefficients[5] ==
          lm::lowered_recursion_coefficient{"xi[mu, 2]", "sigma.xi[mu, 2]", 1, 0, true, 2, 7, -1});
    CHECK(decided(m, "sigma", "", "Nothing keeps the recursion stationary, because its level and that of another parameter move "
                                  "each other."));
    check_builds(m);
  }
  SUBCASE("no past state") {
    const auto m = lowered(declared([](auto& f) { f.level("mu").level_of("mu", {}); }, true));
    CHECK(m.spec.reduction.recursion.step == 2);
    CHECK(m.spec.reduction.recursion.terms.size() == 1);
    CHECK(m.spec.charts.empty());
    CHECK(m.recursion->levels[0].stationary);
    CHECK(m.decisions.size() == 2);
    check_builds(m);
  }
}

TEST_CASE("recursion lowering: coefficients held, shared or with equations") {
  const auto held = lowered(driven_mean(state().coefficient("kappa[1]", lm::intercept_term().hold(0.1))
                                            .coefficient("xi[1]", lm::intercept_term().hold(2.0))));
  CHECK(held.held == std::vector<lm::held_coordinate>{{2, 0.1}, {3, 2.0}});

  lm::model_description d;
  auto k = d.value("k", lm::intercept_term());
  d.response("y", lm::named_distrib("gaussian1"));
  auto f = d.score_driven("f", {.order = "day", .series = "g"});
  f.level("mu").coefficient("kappa[1]", k);
  f.level("sigma").coefficient("kappa[1]", k);
  d.parameter("mu") = lm::intercept_term() + f["mu"];
  d.parameter("sigma") = lm::intercept_term() + f["sigma"];
  const auto shared = lowered(d);
  CHECK(shared.coordinates[2] == lm::lowered_coordinate{"k", "intercept", "intercept", {0, 1}});
  CHECK(shared.spec.reduction.recursion.terms[0].slot == 2);
  CHECK(shared.spec.reduction.recursion.terms[2].slot == 2);

  const auto random = lowered(driven_mean(state().coefficient("xi[1]", lm::intercept_term() + lm::random_term("g"))));
  CHECK(random.spec.n_predictors == 4);
  CHECK(random.spec.reduction.recursion.step == 0);
  CHECK(random.spec.reduction.recursion.step_value == codes{2, 5});
  CHECK(random.spec.nodes[0].input[0] == 1);
  CHECK(random.spec.param_value == codes{0, 4});
  CHECK(random.coordinates.back() == lm::lowered_coordinate{"mu.xi[1]", "random(g)", "g[c]", {0}});
  check_builds(random);

  // a parameter held is an offset, and the two predictors of the coefficients have none
  lm::model_description o;
  o.response("y", lm::named_distrib("gaussian1").hold("sigma", 2.0));
  o.parameter("mu") = lm::intercept_term() +
                      state().coefficient("xi[1]", lm::intercept_term() + lm::linear_term("x"));
  const auto offset = lowered(o);
  CHECK(offset.spec.n_predictors == 4);
  CHECK(offset.spec.offset.size() == 4);
  check_builds(offset);

  const std::string at = "recursion of `mu`, coefficient `xi[1]`: ";
  check_refused(driven_mean(state({.state_lags = 2}).coefficient("xi[1]", lm::intercept_term().hold(0.5))), code::not_applicable,
                at + "it cannot be held alone: the 2 coefficients of the past states are on one scale, which keeps the recursion "
                     "stationary");
  check_refused(driven_mean(state({.score_lags = 2}).coefficient("xi[1]", lm::intercept_term() + lm::linear_term("x"))),
                code::unsupported_combination,
                at + "it has an equation beyond a constant, which needs a recursion with one level, one lag of its score, one of "
                     "its state and no terms inside the step. Leave the coefficients constant, or keep only the first lags");
  lm::model_description v;
  auto xi = v.value("k", lm::intercept_term());
  v.response("y", lm::named_distrib("gaussian1"));
  v.parameter("mu") = lm::intercept_term() + state().coefficient("xi[1]", xi);
  check_refused(v, code::unsupported_combination,
                at + "it is read from a declared value, and it is estimated on a scale of its own, which keeps the recursion "
                     "stationary. Write its equation here");
}

TEST_CASE("recursion lowering: censored rows") {
  lm::model_description d;
  d.response(lm::right_censored_response("y", "event"), lm::named_distrib("gaussian1"));
  d.parameter("mu") = with_state();
  const lm::data_table t = validate_test::with_column("event", {1, 0, 1, 0, 1, 0});
  const auto m = lowered(d, t);
  CHECK(m.windowed);
  CHECK(m.spec.distrib_data == codes{0, 1, 2});  // entry, exit, upper
  CHECK(m.spec.reduction.kind == le::row_reduction_kind::recursion);
  CHECK(m.spec.reduction.recursion.step_slot == codes{2, 3});  // after the constants of the two equations
  CHECK(m.spec.param_value.size() == 2);
  check_builds(m);
  d.parameter("mu") = with_state({.scaling = 0.0});
  CHECK(lowered(d, t).spec.reduction.recursion.score_power == 0.0);
  d.parameter("mu") = with_state({.scaling = 0.5});
  check_refused(d, code::unsupported_combination,
                "the scores of a recursion cannot be scaled when the response is censored or has limits by row, because its law "
                "has no expected information. Leave `scaling` out", t);
}

TEST_CASE("recursion lowering: terms inside the step") {
  const auto m = lowered(declared([](auto& f) {
    f.level("mu").inside(lm::linear_term("h") + lm::linear_term("X"));
    f.level("sigma").inside(lm::linear_term("X"));
  }));
  const le::row_recursion& r = m.spec.reduction.recursion;
  CHECK(r.n_exog == 3);
  CHECK(r.exog == numbers{0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 2, 0, 0, 0, 2, 1, 1, 2});
  REQUIRE(r.exog_terms.size() == 5);
  CHECK(r.exog_terms[3].level == 1);
  CHECK(r.exog_terms[3].covariate == 1);
  CHECK(r.exog_terms[3].slot == 9);
  CHECK(m.coordinates[6] == lm::lowered_coordinate{"mu.step", "linear(h)", "h[v]", {0}});
  CHECK(m.coordinates[10] == lm::lowered_coordinate{"sigma.step", "linear(X)", "X[2]", {1}});
  check_builds(m);

  const std::string at = "recursion of `mu`, terms inside the step: ";
  check_refused(declared([](auto& f) { f.level("mu").inside(lm::random_term("g")); }), code::unsupported_combination,
                at + "`random(g)` is not a linear term, the only kind that the step holds");
  check_refused(declared([](auto& f) { f.level("mu").inside(lm::linear_term("h", {.coding = lm::factor_coding::full})); }),
                code::not_identified,
                at + "`linear(h)` contains the constant, which is that of the equation. Give the factor the coding `treatment` or "
                     "`sum`");
  lm::data_table t = small_table();
  t.add_matrix("wide_x", numbers(6 * 17, 1.0), 6, 17, lm::matrix_order::row_major);
  check_refused(declared([](auto& f) { f.level("mu").inside(lm::linear_term("wide_x")); }), code::capacity_exceeded,
                at + "there are more than 16 coefficients, all the levels included, and the engine holds 16", t);
}

TEST_CASE("recursion lowering: refusals") {
  auto two = gaussian(with_state());
  two.parameter("sigma") = with_state();
  check_refused(two, code::unsupported_combination,
                "the model has 2 score-driven recursions and the engine holds one. Declare one recursion, with a level in "
                "each parameter");

  auto nu = gaussian(lm::intercept_term());
  nu.response("y", lm::named_distrib("student_t1").hold("nu", 5.0));
  nu.parameter("mu") = lm::intercept_term() + state().coefficient("kappa[1]", lm::intercept_term() + lm::linear_term("x"));
  check_refused(nu, code::capacity_exceeded,
                "the model needs 5 linear predictors and a score-driven recursion holds 4: 3 for the equations of the model "
                "and the parameters held, and 2 for the coefficients of the recursion, because one of them has an equation. Leave the "
                "coefficients constant");

  check_refused(declared([](auto& f) { f.level("sigma").start(lm::given_start("of_g")); }), code::unsupported_combination,
                "recursion of `sigma`, start: it is not of the same kind as that of the level of `mu`, and the engine has one kind "
                "for all the levels. Give all the levels a stationary start, or all a given one, or all a free one");
  check_refused(declared([](auto& f) { f.level("sigma").score_of("sigma", {}).level_of("sigma", {}); }), code::not_applicable,
                "recursion of `sigma`: nothing moves the level: it has no lag of a score and none of a level. Give it a lag "
                "of a score or of a level");
  check_refused(declared([](auto& f) { f.level("sigma").coefficient("kappa[2]", lm::intercept_term()); }), code::unknown_name,
                "recursion of `sigma`: the recursion has no coefficient `kappa[2]`; its coefficients are `kappa[1]`, `xi[1]`");
  check_refused(declared([](auto& f) { f.level("sigma").level_of("sigma", {8}); }), code::capacity_exceeded,
                "the largest lags of the levels of the recursion sum to 9 and the engine holds 8");
  check_refused(declared([](auto& f) {
                  f.level("mu").score_of("mu", {1, 2, 3, 4}).score_of("sigma", {1, 2, 3, 4}).level_of("mu", {1, 2, 3, 4});
                  f.level("sigma").score_of("sigma", {1, 2, 3, 4});
                }),
                code::capacity_exceeded, "the recursion has 17 coefficients and the engine holds 16");
  check_refused(driven_mean(state().hold(0.5)), code::not_applicable,
                "recursion of `mu`: its coefficients are held in their own equations. Hold a coefficient in the recursion: "
                "give `kappa[1]`, for example, an equation whose constant is held");
  check_refused(driven_mean(state().coefficient("kappa[1]", lm::term_sum{})), code::missing_statement,
                "recursion of `mu`, coefficient `kappa[1]`: its equation has no terms. Write `intercept_term()` for a constant");

  lm::model_description d;
  auto f = d.score_driven("f", {.order = "day", .series = "g"});
  f.level("mu");
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = lm::intercept_term() + f["mu"] + f["mu"];
  check_refused(d, code::contradictory_statement, "recursion of `mu`: its level is twice in the equation. Keep one of them");

  lm::model_description c;
  auto k = c.value("k", lm::intercept_term());
  c.response("y", lm::named_distrib("gaussian1"));
  c.parameter("mu") = k + state({.start = lm::free_start(lm::intercept_term())});
  c.parameter("sigma") = k;
  check_refused(c, code::unsupported_combination,
                "recursion of `mu`, start: the constant of the equation is added inside the step, and another equation reads it "
                "too. Give each equation a constant of its own, or the recursion a stationary start");
}
