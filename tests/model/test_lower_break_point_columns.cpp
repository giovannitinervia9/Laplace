// lower_plain_model(), break-point terms: explanatory variables of the subject in the equations of the changes and of the
// positions, terms in two equations, and rows that are not in the order of the subjects.
#include <doctest/doctest.h>

#include "lower_common.hpp"

#include <laplace/model/penalty_lowering.hpp>

using namespace lower_test;

namespace {

using constant = lm::lowered_break_point_constant;

lm::term_sum one() { return lm::intercept_term(); }

// Four subjects of two rows. In the order of the levels a, b, c, d: age 10, 20, 30, 40; arm control, treated, control, treated.
lm::data_table subjects() {
  lm::data_table t;
  t.add_column("y", numbers{1.5, 2.0, 0.5, 3.0, 2.5, 1.0, 0.0, 1.0});
  t.add_column("t", numbers{4, 1, 2, 5, 3, 7, 6, 8});
  t.add_factor("id", codes{2, 0, 1, 0, 3, 2, 1, 3}, labels{"a", "b", "c", "d"});
  t.add_column("age", numbers{30, 10, 20, 10, 40, 30, 20, 40});
  t.add_factor("arm", codes{0, 0, 1, 0, 1, 0, 1, 1}, labels{"control", "treated"});
  t.add_matrix("W", numbers{3, -3, 1, -1, 2, -2, 1, -1, 4, -4, 3, -3, 2, -2, 4, -4}, 8, 2, lm::matrix_order::row_major);
  return t;
}

}  // namespace

TEST_CASE("break-points: the explanatory variables of the subject multiply the shared coefficients") {
  const auto d = gaussian(one() + lm::break_point_term("t", {.kind = lm::jump_change})
                                      .position(one() + lm::linear_term("age") + lm::random_term("id"))
                                      .change(one() + lm::linear_term("arm")));
  const auto m = lowered(d, subjects());
  check_coordinates(m, {"mu | intercept | intercept", "sigma | intercept | intercept",
                        "mu.change[1] | intercept | intercept", "mu.change[1] | linear(arm) | arm[treated]",
                        "mu.position[1] | intercept | intercept", "mu.position[1] | linear(age) | age",
                        "mu.position[1] | random(id) | id[a]", "mu.position[1] | random(id) | id[b]",
                        "mu.position[1] | random(id) | id[c]", "mu.position[1] | random(id) | id[d]"});
  REQUIRE(m.break_points.size() == 1);
  CHECK(m.break_points[0].z == numbers{4, 1, 2, 5, 3, 7, 6, 8});
  CHECK(m.break_points[0].group_effect == codes{-1, 0});
  CHECK(m.break_points[0].constants ==
        std::vector<constant>{{0, 2, {}}, {0, 3, {0, 1, 0, 1}}, {1, 4, {}}, {1, 5, {10, 20, 30, 40}}});
  CHECK(m.spec.group == codes{2, 0, 1, 0, 3, 2, 1, 3});
  CHECK_NOTHROW(lm::lower_penalties(d, subjects(), m));
}

TEST_CASE("break-points: a factor with every level, and a matrix of columns") {
  const auto m = lowered(gaussian(one() + lm::break_point_term("t")
                                              .position(lm::linear_term("arm", {.coding = lm::factor_coding::full}) + lm::random_term("id"))
                                              .change(one() + lm::linear_term("W"))),
                         subjects());
  REQUIRE(m.break_points.size() == 1);
  CHECK(m.break_points[0].constants ==
        std::vector<constant>{{0, 2, {}}, {0, 3, {1, 2, 3, 4}}, {0, 4, {-1, -2, -3, -4}}, {1, 5, {1, 0, 1, 0}}, {1, 6, {0, 1, 0, 1}}});
}

TEST_CASE("break-points: terms in the equations of two parameters, one of them with nothing else") {
  auto d = gaussian(one() + lm::random_term("id") + lm::break_point_term("t").position(one() + lm::random_term("id")));
  d.parameter("sigma") = lm::term_sum(lm::break_point_term("age", {.kind = lm::jump_change}).position(one() + lm::random_term("id")));
  const auto m = lowered(d, subjects());
  REQUIRE(m.break_points.size() == 2);
  CHECK(m.break_points[0].equation == "mu");
  CHECK(m.break_points[0].predictor == 0);
  CHECK(m.break_points[0].group_effect == codes{-1, 1});
  CHECK(m.break_points[1].equation == "sigma");
  CHECK(m.break_points[1].predictor == 1);
  CHECK(m.break_points[1].z == numbers{30, 10, 20, 10, 40, 30, 20, 40});
  CHECK(m.break_points[1].group_effect == codes{-1, 2});
  CHECK(m.spec.n_predictors == 2);
  for (const auto& block : m.spec.design) CHECK(block.predictor == 0);
  // the coefficients of the term on `sigma` feed `sigma`
  for (const auto& c : m.coordinates) CHECK(c.parameters == codes{c.equation.starts_with("sigma") ? 1 : 0});
}
