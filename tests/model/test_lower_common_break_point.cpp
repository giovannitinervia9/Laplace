// lower_plain_model() and lower_new_rows() with break-points at places common to all the rows: the columns of the changes hold the
// values of their equations, and the term says where they are.
#include <doctest/doctest.h>

#include "lower_common.hpp"

#include <laplace/model/penalty_lowering.hpp>

using namespace lower_test;

namespace {

lm::term_sum one() { return lm::intercept_term(); }

numbers values(const lm::lowered_model& m, int entry) { return m.spec.design[static_cast<std::size_t>(entry)].value; }

}  // namespace

TEST_CASE("common break-points: a change of slope and its working column") {
  const auto m = lowered(gaussian(one() + lm::linear_term("x") + lm::break_point_term("x").change(one() + lm::linear_term("z"))));
  // the coefficients of the other terms come first, those of every predictor
  check_coordinates(m, {"mu | intercept | intercept", "mu | linear(x) | x", "sigma | intercept | intercept",
                        "mu.change[1] | intercept | intercept", "mu.change[1] | linear(z) | z", "mu.position[1] | intercept | intercept"});
  REQUIRE(m.break_points.size() == 1);
  const lm::lowered_break_point& b = m.break_points[0];
  CHECK(b.common);
  CHECK(b.same_equation);
  CHECK(b.group_effect == codes{-1, -1});
  REQUIRE(b.changes.size() == 1);
  const lm::lowered_break_point_change& c = b.changes[0];
  REQUIRE(c.slope_entries.size() == 2);
  CHECK(c.jump_entries.empty());
  REQUIRE(c.working_entry >= 0);
  CHECK(values(m, c.slope_entries[0]) == numbers(6, 1.0));  // the equation alone, before any place
  CHECK(values(m, c.slope_entries[1]) == numbers{0.5, -1.0, 2.0, 0.0, 1.0, -0.5});
  CHECK(values(m, c.working_entry) == numbers(6, 1.0));
  for (const int e : {c.slope_entries[0], c.slope_entries[1], c.working_entry})
    CHECK(m.spec.design[static_cast<std::size_t>(e)].predictor == 0);
  CHECK(b.places.empty());
}

TEST_CASE("common break-points: a jump has a coordinate for its place, and two changes may differ") {
  auto term = lm::break_point_term("x", {.kind = lm::slope_and_jump_change, .count = 1});
  const auto m = lowered(gaussian(one() + term));
  check_coordinates(m, {"mu | intercept | intercept", "sigma | intercept | intercept", "mu.change[1] | intercept | intercept",
                        "mu.jump[1] | intercept | intercept", "mu.position[1] | intercept | intercept"});
  const lm::lowered_break_point_change& c = m.break_points.at(0).changes.at(0);
  CHECK(c.slope_entries.size() == 1);
  CHECK(c.jump_entries.size() == 1);
  CHECK(c.slope_entries != c.jump_entries);
  REQUIRE(c.working_entry >= 0);
  CHECK(values(m, c.working_entry) == numbers(6, 1.0));

  numbers y, x, w;
  for (int i = 0; i < 9; ++i) y.push_back(i % 4), x.push_back(i), w.push_back(i * i);
  lm::data_table t;
  t.add_column("y", y), t.add_column("x", x), t.add_column("w", w);
  const auto two = lm::break_point_term("x", {.kind = lm::jump_change, .count = 2});
  CHECK(lowered(gaussian(one() + two), t).break_points.at(0).same_equation);
  auto other = lm::break_point_term("x", {.kind = lm::jump_change, .count = 2});
  other.change(2, one() + lm::linear_term("w"));
  const auto d = lowered(gaussian(one() + other), t);
  CHECK_FALSE(d.break_points.at(0).same_equation);
  CHECK(d.break_points[0].changes.at(0).jump_entries.size() == 1);
  CHECK(d.break_points[0].changes.at(1).jump_entries.size() == 2);
}

TEST_CASE("common break-points: an effect of a grouping in the change is a column of the design") {
  const lm::model_description d = gaussian(one() + lm::break_point_term("x", {.kind = lm::jump_change}).change(one() + lm::random_term("g")));
  const auto m = lowered(d);
  const lm::lowered_break_point& b = m.break_points.at(0);
  CHECK(b.common);
  CHECK(b.changes.at(0).jump_entries.size() == 2);
  CHECK(m.spec.n_groups == 3);
  CHECK_NOTHROW(le::build_row_model(m.spec, 2));
  CHECK_NOTHROW(lm::lower_penalties(d, small_table(), m));
}

TEST_CASE("common break-points: new rows have the changes of their own values and the places of the fit") {
  const lm::model_description d = gaussian(one() + lm::break_point_term("x").change(one() + lm::linear_term("z")));
  lm::lowered_model fitted = lowered(d);
  fitted.break_points[0].places = {3.5}, fitted.break_points[0].shares = {0.0};
  lm::data_table t;
  t.add_column("x", numbers{10.0, 2.0});
  t.add_column("z", numbers{4.0, 7.0});
  const auto m = lm::lower_new_rows(d, fitted, t, {0, 1});
  const lm::lowered_break_point& b = m.break_points.at(0);
  CHECK(b.places == numbers{3.5});
  CHECK(b.shares == numbers{0.0});
  CHECK(b.z == numbers{10.0, 2.0});
  CHECK(values(m, b.changes.at(0).slope_entries.at(1)) == numbers{4.0, 7.0});
}
