// lower_penalties(): what is refused, with the whole message.
#include "penalty_common.hpp"

using namespace penalty_test;

namespace {

lm::model_description with_effects(const std::function<void(lm::block_handle&)>& say, int size = 1) {
  lm::model_description d;
  auto u = d.effects("u", {.by = "g", .size = size});
  say(u);
  d.response("y", lm::named_distrib("gaussian1"));
  d.parameter("mu") = size == 1 ? lm::intercept_term() + u[1] : lm::intercept_term() + u[1] + u[2] * lm::column("x");
  return d;
}

lm::model_description penalized(lm::distrib_description law, lm::penalized_term_options options = {}) {
  return gaussian(lm::intercept_term() + lm::penalized_term("X", std::move(law), std::move(options)));
}

}  // namespace

TEST_CASE("lowered penalties: refused hyperparameters") {
  const auto equation = [](lm::block_handle& u) { u.hyper("sd") = lm::intercept_term() + lm::linear_term("of_g"); };
  check_penalties_refused(with_effects(equation), code::unsupported_combination,
                          "block `u`: its hyperparameter `sd` has an equation, which this version does not read. Estimate "
                          "it, hold it or give it candidates");
}

TEST_CASE("lowered penalties: refused laws carry the place of the term") {
  try {
    penalties_of(gaussian(lm::intercept_term() + lm::random_term("g", {.law = lm::mvstudent_distrib()})));
    FAIL_CHECK("nothing was refused");
  } catch (const lm::model_error& e) {
    CHECK(static_cast<int>(e.code()) == static_cast<int>(code::unsupported_combination));
    CHECK(std::string(e.what()).starts_with("equation of `mu`, term `random(g)`: `mvstudent` cannot be the law of a block"));
    CHECK(e.place().parameter == "mu");
    CHECK(e.place().term == "random(g)");
  }
}

TEST_CASE("lowered penalties: refused groups, weights and joined terms") {
  lm::distrib_description lasso = lm::group_lasso_law();
  lasso.hyper("sigma", lm::hold_value(1.0));
  const std::string place = "equation of `mu`, term `penalized(X)`: ";
  check_penalties_refused(penalized(lasso, {.groups = {1, 1}, .weights = {1.0, 2.0}}), code::unsupported_combination,
                          place + "groups cannot be together with weights or differences in this version");
  check_penalties_refused(penalized(lm::ridge_law(), {.groups = {1, 2}}), code::not_applicable,
                          place + "its columns are in groups, and the law `ridge` gives independent coefficients, on which "
                                  "groups have no effect. Leave the groups out, or use a joint law such as `group_lasso`");
  check_penalties_refused(penalized(lm::ridge_law(), {.weights = {0.0, 0.0}}), code::contradictory_statement,
                          place + "every weight of the penalty is zero. Use `linear_term()` for these columns");

  const auto term = [] {
    return lm::penalized_term("X", lm::mvgaussian_distrib(), {.weights = {1.0, 2.0}}).joined("both");
  };
  auto d = gaussian(lm::intercept_term() + term());
  d.parameter("sigma") = lm::intercept_term() + term();
  check_penalties_refused(d, code::unsupported_combination,
                          "terms joined as `both`: their law joins the coefficients of a column, and takes no weights, "
                          "groups, differences or matrix");
}

TEST_CASE("lowered penalties: a penalty on differences whose free constant is in the model already") {
  lm::data_table t = small_table();  // B: the columns of g, whose sum is one
  numbers b(18, 0.0);
  for (std::size_t i = 0; i < 6; ++i) b[3 * i + i / 2] = 1.0;
  t.add_matrix("B", b, 6, 3, lm::matrix_order::row_major);
  const auto term = [](int order) { return lm::penalized_term("B", lm::ridge_law(), {.difference_order = order}); };
  check_penalties_refused(gaussian(lm::intercept_term() + term(1)), code::not_identified,
                          "equation of `mu`, term `penalized(B)`: a penalty on differences leaves the common value of the "
                          "coefficients free, and the rest of the model gives the sum of their columns already. Leave out a "
                          "column, or the constant of the equation",
                          t);
  CHECK(penalties_of(gaussian(term(1)), t).blocks.size() == 1);  // no constant in the equation
  CHECK(penalties_of(gaussian(lm::intercept_term() + lm::penalized_term("B", lm::ridge_law())), t).blocks.size() == 1);
  check_penalties_refused(gaussian(lm::linear_term("of_g") + term(2)), code::not_identified,
                          "equation of `mu`, term `penalized(B)`: a penalty on differences of this order leaves free a "
                          "polynomial of degree 1 in the place of the coefficients, which the rest of the model gives "
                          "already. Leave out a column, or the constant of the equation",
                          t);
}

TEST_CASE("lowered penalties: refused laws across the levels") {
  check_penalties_refused(
      with_effects([](lm::block_handle& u) { u.across_levels(lm::random_walk_structure(1), {.order = "of_g"}); }, 2),
      code::unsupported_combination,
      "block `u`: its levels depend on each other, and so do its coordinates: the two together have no compiled penalty in "
      "this version. Give the block the law `mvgaussian_distrib(diagonal_structure())`, or a block for each coordinate");

  lm::data_table t;
  t.add_column("y", numbers{1.0, 2.0, 0.5, 1.5});
  t.add_column("t", numbers{1.0, 1.0, 2.0, 2.0});
  t.add_factor("g", codes{0, 0, 2, 2}, labels{"a", "empty", "c"});
  check_penalties_refused(
      with_effects([](lm::block_handle& u) { u.across_levels(lm::random_walk_structure(1), {.order = "t"}); }),
      code::missing_value,
      "block `u`: the level `empty` of `g` has no value of `t`, so it has no place among the others. Take the level out of "
      "the factor, or order the levels by the factor itself",
      t);

  lm::data_table more = small_table();
  numbers q(16, 0.0);
  for (std::size_t i = 0; i < 4; ++i) q[5 * i] = 2.0;
  more.add_auxiliary_matrix("K4", lm::dense_matrix(q, 4, 4, lm::matrix_order::row_major), labels{"a", "b", "c", "d"});
  check_penalties_refused(with_effects([](lm::block_handle& u) { u.across_levels(lm::known_precision("K4")); }),
                          code::unknown_label,
                          "block `u`: the matrix `K4` has the row `d`, which is not a level of `g`: leaving it out would "
                          "take its effect as zero. Add the level to the factor; a level may have no rows",
                          more);
}
