// lower_plain_model(), break-point terms: the effects of a subject, the shared coefficients, and one equation given to
// every break-point against one for each.
#include <doctest/doctest.h>

#include "lower_common.hpp"

#include <laplace/model/penalty_lowering.hpp>

using namespace lower_test;

namespace {

using constant = lm::lowered_break_point_constant;

lm::term_sum one() { return lm::intercept_term(); }

}  // namespace

TEST_CASE("break-points: a level, a change of slope and a position by subject from one block") {
  lm::model_description d;
  auto u = d.effects("u", {.by = "g", .size = 3});
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = one() + lm::linear_term("x") + u[1] +
                      lm::break_point_term("x").position(one() + u[2]).change(one() + u[3]);
  const auto m = lowered(d);
  // the coefficients of the rows come first, then those that only the break-point reads
  check_coordinates(m, {"mu | intercept | intercept", "mu | linear(x) | x", "sigma | intercept | intercept",
                        "mu.change[1] | intercept | intercept", "mu.position[1] | intercept | intercept",
                        " | u | g[a], 1", " | u | g[a], 2", " | u | g[a], 3", " | u | g[b], 1", " | u | g[b], 2",
                        " | u | g[b], 3", " | u | g[c], 1", " | u | g[c], 2", " | u | g[c], 3"});
  const lm::lowered_break_point expected{
      .equation = "mu", .term = "break_point(x)", .column = "x", .predictor = 0, .kind = lm::slope_change, .count = 1,
      .z = {1, 2, 3, 4, 5, 6}, .group_effect = {2, 1}, .constants = {constant{0, 3, {}}, constant{1, 4, {}}}};
  REQUIRE(m.break_points.size() == 1);
  CHECK(m.break_points[0] == expected);
  CHECK(m.spec.n_global == 5);
  CHECK(m.spec.n_groups == 3);
  CHECK(m.spec.group_width == 3);
  CHECK(m.spec.design.size() == 4);  // the two constants, `x` and u[1]: nothing of the break-point
  for (const int k : {3, 4, 6, 7}) CHECK(m.coordinates[static_cast<std::size_t>(k)].parameters == codes{0});
  CHECK(m.held.empty());
  CHECK_NOTHROW(le::build_row_model(m.spec, 2));
  CHECK_NOTHROW(lm::lower_penalties(d, small_table(), m));
}

TEST_CASE("break-points: an equation given to every one gives each its own coefficients and effects") {
  const auto two = [](lm::break_point_change kind) { return lm::break_point_term("x", {.kind = kind, .count = 2}); };
  const auto position = one() + lm::random_term("g");
  const auto m = lowered(gaussian(one() + two(lm::slope_and_jump_change).position(position)));
  // for each break-point the change of slope, the jump and the position; an equation left out is a constant
  check_coordinates(m, {"mu | intercept | intercept", "sigma | intercept | intercept",
                        "mu.change[1] | intercept | intercept", "mu.jump[1] | intercept | intercept",
                        "mu.position[1] | intercept | intercept", "mu.change[2] | intercept | intercept",
                        "mu.jump[2] | intercept | intercept", "mu.position[2] | intercept | intercept",
                        "mu.position[1] | random(g) | g[a]", "mu.position[2] | random(g) | g[a]",
                        "mu.position[1] | random(g) | g[b]", "mu.position[2] | random(g) | g[b]",
                        "mu.position[1] | random(g) | g[c]", "mu.position[2] | random(g) | g[c]"});
  REQUIRE(m.break_points.size() == 1);
  CHECK(m.break_points[0].kind == lm::slope_and_jump_change);
  CHECK(m.break_points[0].count == 2);
  CHECK(m.break_points[0].group_effect == codes{-1, -1, 0, -1, -1, 1});
  CHECK(m.break_points[0].constants ==
        std::vector<constant>{{0, 2, {}}, {1, 3, {}}, {2, 4, {}}, {3, 5, {}}, {4, 6, {}}, {5, 7, {}}});

  // the same model with an equation for each
  const auto each = lowered(gaussian(one() + two(lm::slope_and_jump_change).position(1, position).position(2, position)));
  CHECK(each.coordinates == m.coordinates);
  CHECK(each.break_points == m.break_points);

  // the equation of one break-point goes before that of all, and an effect may stand without a constant
  const auto mixed = lowered(gaussian(one() + two(lm::jump_change).position(position).position(2, lm::random_term("g")).change(2, position)));
  REQUIRE(mixed.break_points.size() == 1);
  CHECK(mixed.break_points[0].group_effect == codes{-1, 0, 1, 2});
  CHECK(mixed.break_points[0].constants == std::vector<constant>{{0, 2, {}}, {1, 3, {}}, {2, 4, {}}});
}

TEST_CASE("break-points: a declared value read by two positions is one coefficient") {
  auto d = gaussian(one());
  const auto start = d.value("start", one());
  d.parameter("mu") = one() + lm::break_point_term("x", {.kind = lm::jump_change, .count = 2}).position(start + lm::random_term("g"));
  const auto m = lowered(d);
  REQUIRE(m.break_points.size() == 1);
  CHECK(m.break_points[0].constants == std::vector<constant>{{0, 2, {}}, {1, 3, {}}, {2, 4, {}}, {3, 3, {}}});
  CHECK(m.coordinates[3].equation == "start");
}

TEST_CASE("break-points: on new rows a shared coefficient has one value for each row") {
  const auto d = gaussian(one() + lm::break_point_term("x").position(one() + lm::linear_term("of_g") + lm::random_term("g")));
  const auto data = small_table();
  const auto fitted = lowered(d);
  const auto m = lm::lower_new_rows(d, fitted, data, {1, 2, 1, 4});
  CHECK(m.coordinates == fitted.coordinates);
  REQUIRE(m.break_points.size() == 1);
  const auto& b = m.break_points[0];
  CHECK(b.group_effect == fitted.break_points[0].group_effect);
  CHECK(b.z == numbers{2, 3, 2, 5});
  int columns = 0;
  for (const auto& c : b.constants)
    if (!c.value.empty()) columns += c.value == numbers{7, 8, 7, 9};
  CHECK(columns == 1);
}
