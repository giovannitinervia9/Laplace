// lower_plain_model(), the coordinates of groupings and blocks: their places, their order, their labels, and two columns that
// read the levels of one factor.
#include <doctest/doctest.h>

#include "lower_common.hpp"

using namespace lower_test;

TEST_CASE("lowering: effects of one factor in several terms and equations share its grouping") {
  auto d = gaussian(lm::intercept_term() + lm::random_term("g", {"1", "x"}));
  d.parameter("sigma") = lm::intercept_term() + lm::random_term("g");
  const auto m = lowered(d);
  CHECK(m.spec.n_groups == 3);
  CHECK(m.spec.group_width == 3);
  CHECK(m.spec.crossed.empty());
  check_coordinates(m, {"mu | intercept | intercept", "sigma | intercept | intercept",
                        "mu | random(g: 1, x) | g[a]", "mu | random(g: 1, x) | g[a], x", "sigma | random(g) | g[a]",
                        "mu | random(g: 1, x) | g[b]", "mu | random(g: 1, x) | g[b], x", "sigma | random(g) | g[b]",
                        "mu | random(g: 1, x) | g[c]", "mu | random(g: 1, x) | g[c], x", "sigma | random(g) | g[c]"});
  REQUIRE(m.spec.design.size() == 5);
  CHECK(m.spec.design[3].value == numbers{1, 2, 3, 4, 5, 6});
  CHECK(m.spec.design[3].coefficient == codes{3, 3, 6, 6, 9, 9});
  CHECK(m.spec.design[4].predictor == 1);
  CHECK(m.spec.design[4].coefficient == codes{4, 4, 7, 7, 10, 10});
  CHECK(m.terms[1] == lm::lowered_term{"mu", "random(g: 1, x)", 0, 2, 0, lm::random_term("g", {"1", "x"})});
  CHECK(m.terms[3] == lm::lowered_term{"sigma", "random(g)", 2, 1, 0, lm::random_term("g")});
  CHECK(m.groupings.at(0) == lm::lowered_grouping{"g", "g", {"a", "b", "c"}, 2, 3, -1});
}

TEST_CASE("lowering: a block without a grouping") {
  lm::model_description d;
  auto b = d.coefficients("b", {.size = 2, .copies = 2});
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = lm::intercept_term() + b.copy(2)[1] * lm::column("x") + b.copy(1)[2] * lm::column("z");
  d.parameter("sigma") = lm::intercept_term() - b.copy(1)[1] * lm::column("x") + b.copy(2)[2];
  const auto m = lowered(d);
  check_coordinates(m, {"mu | intercept | intercept", " | b | copy[1], 1", " | b | copy[1], 2", " | b | copy[2], 1",
                        " | b | copy[2], 2", "sigma | intercept | intercept"});
  CHECK(m.spec.design[1].coefficient == codes(6, 3));
  CHECK(m.spec.design[1].value == numbers{1, 2, 3, 4, 5, 6});
  CHECK(m.spec.design[2].coefficient == codes(6, 2));
  CHECK(m.spec.design[4].coefficient == codes(6, 1));
  CHECK(m.spec.design[4].value == numbers{-1, -2, -3, -4, -5, -6});
  CHECK(m.spec.design[5].coefficient == codes(6, 4));
  CHECK(m.terms[1] == lm::lowered_term{"", "b", 1, 4, -1});
}

TEST_CASE("lowering: two columns that name levels of one factor") {
  lm::data_table t;
  t.add_column("win", numbers{1, 0, 1, 1});
  t.add_column("x", numbers{1, 2, 3, 4});
  t.add_factor("player", codes{0, 1, 2, 0}, labels{"p", "q", "r"});
  t.add_factor("first", codes{0, 1, 1, 0}, labels{"r", "p"});
  t.add_factor("second", codes{0, 0, 1, 1}, labels{"q", "p"});
  lm::model_description d;
  auto a = d.effects("ability", {.by = "player", .size = 1});
  d.response("win", lm::named_distrib("bernoulli"));
  d.parameter("mu") = a[1].at("first") - a[1].at("second");
  const auto m = lowered(d, t);
  // no row reads `player` itself, so the first column gives the coordinates and the second reads them
  CHECK(m.spec.group == codes{2, 0, 0, 2});
  CHECK(m.spec.n_groups == 3);
  REQUIRE(m.spec.crossed.size() == 1);
  CHECK(m.spec.crossed[0].group == codes{1, 1, 0, 0});
  CHECK(m.spec.crossed[0].block == 0);
  CHECK(m.spec.n_global == 0);
  REQUIRE(m.spec.design.size() == 2);
  CHECK(m.spec.design[0].coefficient == codes{2, 0, 0, 2});
  CHECK(m.spec.design[1].coefficient == codes{1, 1, 0, 0});
  CHECK(m.spec.design[1].value == numbers(4, -1.0));
  check_coordinates(m, {" | ability | player[p], 1", " | ability | player[q], 1", " | ability | player[r], 1"});
  CHECK(m.groupings.at(1).read_from == 0);
  CHECK(m.groupings.at(1).column == "second");
  CHECK_NOTHROW(le::build_row_model(m.spec, 1));

  // when a row reads its own level too, the factor itself comes first
  d.parameter("mu") = a[1].at("first") - a[1];
  const auto own = lowered(d, t);
  CHECK(own.spec.group == codes{0, 1, 2, 0});
  CHECK(own.spec.crossed.at(0).group == codes{2, 0, 0, 2});
  CHECK(own.spec.design.at(0).value == numbers(4, -1.0));
}

TEST_CASE("lowering: more groupings than the engine holds") {
  auto t = small_table();
  for (const char* name : {"g1", "g2", "g3"}) t.add_factor(name, codes{0, 0, 1, 1, 2, 2}, labels{"a", "b", "c"});
  lm::model_description d;
  auto u = d.effects("u", {.by = "g", .size = 1});
  d.response("y", lm::named_distrib("gaussian1"));
  // g gives levels through g1 and by itself, and g1 has effects of its own: five maps of three factors
  d.parameter("mu") = lm::intercept_term() + u[1] + u[1].at("g1") + lm::random_term("g1") + lm::random_term("g2") +
                      lm::random_term("g3");
  check_refused(d, code::capacity_exceeded,
                "the model needs 5 groupings, one for each column that gives the level of a row, and the engine holds 4", t);
}
