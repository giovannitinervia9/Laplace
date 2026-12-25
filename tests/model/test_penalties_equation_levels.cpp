// The rows from which an equation of a hyperparameter takes the value of a level.
#include "equation_common.hpp"

#include <chrono>
#include <limits>

using namespace equation_test;

TEST_CASE("hyperparameter equations: levels without rows, rows in any order, rows left out") {
  // row 0 is left out for its response: it is the first of `c`, and its w is not that of the others
  const double nan = std::numeric_limits<double>::quiet_NaN();
  lm::data_table t;
  t.add_column("y", numbers{nan, 1.0, 2.0, 0.5, 1.5, 3.0});
  t.add_column("w", numbers{9.0, 0.7, -0.4, 0.2, 0.7, 0.2});
  t.add_factor("g", codes{2, 2, 0, 3, 2, 3}, labels{"a", "empty", "c", "d"});
  const auto model = with_block([](lm::block_handle& u) { u.hyper("sd") = lm::intercept_term() + lm::linear_term("w"); });
  const lm::lowered_model low = lowered(model, t, lm::missing_rule::drop_rows);
  CHECK(low.rows == std::vector<std::int64_t>{1, 2, 3, 4, 5});
  const lm::lowered_penalties p = lm::lower_penalties(model, t, low);
  REQUIRE(p.blocks.size() == 1);
  CHECK(p.blocks[0].replicates == std::vector<std::vector<int>>{{2}, {4}, {5}});
  CHECK(p.blocks[0].replicate_labels == labels{"a", "c", "d"});
  CHECK(p.blocks[0].sources[0].equation.at(1).weights == numbers{-0.4, 0.7, 0.2});
  CHECK(p.held == std::vector<lm::held_coordinate>{{3, 0.0}});
  CHECK(decided(p, "The effects of the levels of `g` without rows are held at the centre of their law, whose hyperparameters "
                   "have no value there: `empty`."));
  check_values("levels without rows", p, 6, [](const numbers& x, const numbers& u) {
    return gaussian_part(x[2], std::exp(u[0] - 0.4 * u[1])) + gaussian_part(x[4], std::exp(u[0] + 0.7 * u[1])) +
           gaussian_part(x[5], std::exp(u[0] + 0.2 * u[1]));
  });

  // without an equation the level stays in the penalty
  const auto plain = with_block([](lm::block_handle&) {});
  const lm::lowered_penalties q = lm::lower_penalties(plain, t, lowered(plain, t, lm::missing_rule::drop_rows));
  CHECK(q.blocks[0].replicates.size() == 4);
  CHECK(q.held.empty());

  // the centre of a law whose location is held elsewhere
  const auto shifted = with_block([](lm::block_handle& u) {
    u.law(lm::mvgaussian_distrib().hold("mu", 1.5));
    u.hyper("sd") = lm::linear_term("w");
  });
  CHECK(lm::lower_penalties(shifted, t, lowered(shifted, t, lm::missing_rule::drop_rows)).held ==
        std::vector<lm::held_coordinate>{{3, 1.5}});
}

TEST_CASE("hyperparameter equations: a level that rows read through another column only") {
  lm::data_table t;
  t.add_column("y", numbers{1.0, 2.0, 0.5, 1.5});
  t.add_column("w", numbers{0.7, 0.7, -0.4, -0.4});
  t.add_factor("g", codes{0, 0, 2, 2}, labels{"a", "b", "c"});
  t.add_factor("partner", codes{2, 1, 0, 0}, labels{"a", "b", "c"});
  lm::model_description d;
  auto u = d.effects("u", {.by = "g", .size = 1});
  u.hyper("sd") = lm::intercept_term() + lm::linear_term("w");
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = lm::intercept_term() + u[1] + u[1].at("partner");
  check_penalties_refused(d, code::missing_value,
                          "block `u`: the level `b` of `g` has effects in the model and no row of its own, so the equations of "
                          "its hyperparameters have no value there", t);
}

TEST_CASE("hyperparameter equations: 1000 levels with a value each") {
  numbers y, w;
  std::vector<int> g;
  labels names;
  for (int l = 0; l < 1000; ++l) {
    names.push_back("l" + std::to_string(l));
    for (int r = 0; r < 2; ++r) y.push_back(0.1 * r), w.push_back(0.001 * l), g.push_back(l);
  }
  lm::data_table t;
  t.add_column("y", y);
  t.add_column("w", w);
  t.add_factor("g", g, names);
  const auto model = with_block([](lm::block_handle& u) { u.hyper("sd") = lm::intercept_term() + lm::linear_term("w"); });
  const lm::lowered_penalties p = penalties_of(model, t);
  const std::vector<le::penalty_term> terms = lm::make_lowered_penalty_terms(p, 0);
  CHECK(terms.size() == 1000);
  const numbers x = point_of(1002, 1), u{0.2, -0.3};
  const auto start = std::chrono::steady_clock::now();
  const double value = evaluate(terms, lm::lowered_outer_hyperparameters(p), x, u).value;
  const std::chrono::duration<double, std::milli> time = std::chrono::steady_clock::now() - start;
  double expected = 0.0;
  for (std::size_t l = 0; l < 1000; ++l) expected += gaussian_part(x[2 + l], std::exp(0.2 - 0.3 * w[2 * l]));
  CHECK(relative(value, expected) <= 1e-12);
  MESSAGE("value and derivatives of 1000 terms: ", time.count(), " ms");
}
