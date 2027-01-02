// check() of models with break-points at places common to all the rows: the plan against the engine's model of the lowering, the
// roles, the starts, and what is refused.
#include "plan_same_common.hpp"

#include "../../src/model/shared_rules.hpp"

#include <laplace/engine/common_break_points.hpp>

#include <functional>

using namespace plan_same_test;
using namespace lm;

namespace {

term_sum one() { return intercept_term(); }
break_point_model_term breaks(int count = 1, break_point_change kind = slope_change) {
  return break_point_term("x", {.kind = kind, .count = count});
}

// twelve rows with twelve values of `x`, enough for three places
data_table long_table() {
  data_table t;
  numbers y, x, w;
  codes g;
  for (int i = 0; i < 12; ++i) y.push_back((i * 5) % 7), x.push_back(i), w.push_back((i * 3) % 5), g.push_back(i % 3);
  t.add_column("y", std::move(y)), t.add_column("x", std::move(x)), t.add_column("z", std::move(w));
  t.add_factor("g", std::move(g), labels{"a", "b", "c"});
  return t;
}

fit_options likelihood() { return {.method = fit_method::penalized_likelihood}; }

void refuse(const std::string& name, const model_description& m, const std::string& text, const fit_options& o = {},
            code expected = code::unsupported_combination) {
  CAPTURE(name);
  const std::vector<std::string> found = refusals(m, long_table(), o);
  REQUIRE(found.size() == 1);
  CAPTURE(found[0]);
  CHECK(found[0].starts_with(std::to_string(static_cast<int>(expected)) + ": "));
  CHECK(found[0].find(text) != std::string::npos);
  CHECK(found[0].find(". ") != std::string::npos);  // it says what to do instead
  CHECK(found[0].find("()") == std::string::npos);  // without a function of C++
}

}  // namespace

TEST_CASE("plan of common break-points: the counts of the engine's model") {
  check_same("slope", gaussian(one() + linear_term("x") + breaks()), long_table());
  check_same("two slopes", gaussian(one() + linear_term("x") + breaks(2)), long_table());
  check_same("jump", gaussian(one() + breaks(1, jump_change)), long_table(), likelihood());
  check_same("slope and jump", gaussian(one() + breaks(1, slope_and_jump_change)), long_table(), likelihood());
  check_same("change with a variable", gaussian(one() + breaks().change(one() + linear_term("z"))), long_table());
  check_same("change with an effect", gaussian(one() + breaks().change(one() + random_term("g"))), long_table());
  check_same("beside an effect", gaussian(one() + linear_term("x") + random_term("g") + breaks()), long_table());
}

TEST_CASE("plan of common break-points: route, roles, starts and remarks") {
  const model_plan p = plan_of(gaussian(one() + breaks(2)), long_table());
  CHECK(p.route == fit_route::marginal_criterion);
  CHECK(roles(p) == std::vector<std::string>{"mu: intercept -> integrated", "mu.change[1]: intercept -> integrated",
                                             "mu.position[1]: intercept -> integrated", "mu.change[2]: intercept -> integrated",
                                             "mu.position[2]: intercept -> integrated", "sigma: intercept -> criterion"});
  const auto says = [](const model_plan& plan, const std::string& start) {
    return std::ranges::any_of(plan.remarks, [&](const std::string& r) { return r.starts_with(start); });
  };
  CHECK(says(p, "The equation of `mu` has a change of slope in `x` and no linear term of it"));
  CHECK(says(p, "The information criteria count one number for each place"));
  CHECK_FALSE(says(p, "The place of a jump is taken as known"));

  // the place of a slope follows its change, and that of a jump has no role
  const auto on = intercept_term().role(on_criterion);
  CHECK(roles(plan_of(gaussian(one() + breaks().change(on)), long_table()))[2] == "mu.position[1]: intercept -> criterion");
  const model_plan jump = plan_of(gaussian(one() + breaks(1, jump_change)), long_table(), likelihood());
  CHECK(roles(jump) == std::vector<std::string>{"mu: intercept -> integrated", "mu.change[1]: intercept -> integrated",
                                                "sigma: intercept -> integrated"});
  CHECK(says(jump, "The place of a jump is taken as known"));

  fit_options o = likelihood();
  o.starts = {{"mu.position[1]", "intercept", "intercept", 5.0}};
  CHECK(accepted(gaussian(one() + breaks(1, jump_change)), long_table(), o) == "");
  CHECK(accepted(gaussian(one() + breaks()), long_table(), o) == "");
  refuse("a start of two", gaussian(one() + breaks(2)), "there are 1 start for 2 places", o, code::missing_statement);
  o.starts[0].value = 1.0;  // two values are not beyond it on the left
  refuse("a start that leaves two values", gaussian(one() + breaks()), "with at least 3 different values of `x`", o, code::invalid_number);
  o.least_distinct_values_per_segment = 2;
  CHECK(accepted(gaussian(one() + breaks()), long_table(), o) == "");
  CHECK(plan_of(gaussian(one() + breaks()), long_table(), o).options.least_distinct_values_per_segment == 2);
  CHECK(p.options.least_distinct_values_per_segment == 3);
}

TEST_CASE("plan of common break-points: what is refused") {
  const std::string constant = "is then one number common to all the rows, a constant";
  refuse("variable in a position", gaussian(one() + breaks().position(one() + linear_term("z"))), constant);
  refuse("held position", gaussian(one() + breaks().position(intercept_term().hold(4.0))), "is held at a value");
  refuse("role of a position", gaussian(one() + breaks().position(intercept_term().role(on_criterion))), "has a role");
  refuse("smooth in a change", gaussian(one() + breaks().change(smooth_term("z"))), "`smooth(z)` is none of these");
  refuse("too few values", gaussian(one() + breaks(4)), "`x` has 12 different values, and 4 break-points need 15", {}, code::not_identified);
  refuse("too few values for the option", gaussian(one() + breaks()), "`x` has 12 different values, and 1 break-point needs 14: 7 before",
         {.least_distinct_values_per_segment = 7}, code::not_identified);
  CHECK(accepted(gaussian(one() + breaks()), long_table(), {.least_distinct_values_per_segment = 6}) == "");
  CHECK(accepted(gaussian(one() + breaks(4)), long_table(), {.least_distinct_values_per_segment = 2}) == "");
  const std::vector<std::string> none = refusals(gaussian(one() + breaks()), long_table(), {.least_distinct_values_per_segment = 0});
  REQUIRE(none.size() == 1);
  CHECK(none[0].find("option `least_distinct_values_per_segment`: it must be at least 1") != std::string::npos);
  refuse("too many", gaussian(one() + breaks(6)), "the search holds 5", {}, code::capacity_exceeded);
  refuse("two roles", gaussian(one() + breaks().change(intercept_term().role(on_criterion) + linear_term("z"))), "have two roles");
  CHECK(accepted(gaussian(one() + breaks(1, jump_change)), long_table()) == "");
  refuse("jump beside a kink", gaussian(one() + penalized_term("z", lasso_law({.lambda = hold_value(1.0)})) + breaks(1, jump_change)),
         "integrates the coefficients of a jump at a place common to all the rows and those of a penalty with kinks");
  refuse("both kinds of place", gaussian(one() + breaks() + break_point_term("z").position(one() + random_term("g"))), "in one model");
  model_description m = gaussian(one());
  auto u = m.effects("u", {.by = "g", .size = 1});
  m.parameter("mu") = one() + u[1] + breaks().change(one() + u[1]);
  refuse("an effect read twice", m, "it is in the equation of a change at a break-point and elsewhere");
}

TEST_CASE("common break-points: the places of the checks are those of the search") {
  const numbers z{5, 1, 1, 2, 3, 3, 4, 6, 7, 8, 9, 10};
  int least = 1;
  const auto same = [&](const numbers& places) {
    CAPTURE(places.size());
    const bool here = detail_shared::places_are_admissible(z, places, least);
    CHECK(here == laplace::engine::break_point_places_are_admissible(z, places, least));
    return here;
  };
  int before = 1000;
  for (; least <= 4; ++least) {
    CAPTURE(least);
    int taken = 0;
    for (double a = 0.0; a <= 11.0; a += 0.5) {
      taken += same({a});
      for (double b = 0.0; b <= 11.0; b += 0.5) taken += same({a, b});
    }
    CHECK(taken > 0);
    CHECK(taken < before);
    before = taken;
  }
}
