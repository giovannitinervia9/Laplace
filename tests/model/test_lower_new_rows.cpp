// lower_new_rows() against lower_plain_model(): the rows of the fit give the design of the fit to the last bit, whichever of
// them are taken and however the levels of the factors are coded, and nothing is chosen again from the new rows.
#include <doctest/doctest.h>

#include "new_rows_common.hpp"

#include <cmath>
#include <limits>

using namespace new_rows_test;
using lm::smooth_basis;

namespace {

constexpr double inf = std::numeric_limits<double>::infinity();

}  // namespace

TEST_CASE("new rows: linear terms") {
  using lm::factor_coding;
  const auto one = lm::intercept_term();
  for (const auto& mu : std::vector<lm::term_sum>{
           one + lm::linear_term("x") + lm::offset_term("z"), one + lm::linear_term("X"), one + lm::linear_term("S"),
           one + lm::linear_term("g") + lm::linear_term("h"), one + lm::linear_term("g", {.coding = factor_coding::sum}),
           lm::linear_term("g", {.coding = factor_coding::full}), one + lm::linear_term({"g", "x"}).hold("g[c]", 0.5),
           one + lm::penalized_term("X", lm::lasso_law({.lambda = lm::hold_value(0.1)}))}) {
    lm::model_description d = gaussian(mu);
    d.parameter("sigma") = lm::intercept_term() + lm::linear_term("h");
    check_rows_of_fit(d);
  }
  // the weights are of the rows of the fit: new rows need no column of them
  lm::model_description weighted = gaussian(one + lm::linear_term("x"));
  weighted.weights("weight");
  check_rows_of_fit(weighted);
}

TEST_CASE("new rows: smooths") {
  const auto one = lm::intercept_term();
  for (const auto& mu : std::vector<lm::term_sum>{
           one + lm::smooth_term("x"), lm::smooth_term("x", {.dimension = 5}),
           one + lm::smooth_term("x", {.basis = smooth_basis::cyclic, .dimension = 5, .period = 4.0, .origin = 0.1}),
           one + lm::smooth_term("x", {.basis = smooth_basis::fourier, .dimension = 5, .period = 7.3}),
           one + lm::smooth_term("x", {.basis = smooth_basis::legendre, .dimension = 5}),
           one + lm::smooth_term("x", {.dimension = 4, .by = "g"}),
           one + lm::linear_term("z") + lm::smooth_term("x", {.basis = smooth_basis::legendre, .dimension = 4, .by = "z"}),
           one + lm::tensor_smooth_term({"x", "z"}, {.margins = {{.dimension = 4}, {.basis = smooth_basis::legendre, .dimension = 3}}}),
           one + lm::tensor_smooth_term({"x", "z"}, {.margins = {{.dimension = 4}, {.dimension = 4}}, .by = "h"})})
    check_rows_of_fit(gaussian(mu));
}

TEST_CASE("new rows: groupings and blocks") {
  auto d = gaussian(lm::intercept_term() + lm::random_term("h") + lm::random_term("g", {"1", "x"}));
  d.parameter("sigma") = lm::intercept_term() + lm::random_term("h");
  check_rows_of_fit(d);

  lm::model_description b;
  auto c = b.coefficients("b", {.size = 2, .copies = 2});
  auto u = b.effects("u", {.by = "g", .size = 2});
  b.response("y", lm::named_distrib("gaussian1"));
  b.parameter("mu") = lm::intercept_term() + c.copy(2)[1] * lm::column("x") + u[1];
  b.parameter("sigma") = lm::intercept_term() - c.copy(1)[2] * lm::column("z") + u[2] * lm::column("x");
  check_rows_of_fit(b);

  // the factor itself is not a column that a new row needs, since only the two others give levels
  lm::model_description p;
  auto a = p.effects("ability", {.by = "player", .size = 1});
  p.response("y", lm::named_distrib("gaussian1"));
  p.parameter("mu") = a[1].at("first") - a[1].at("second");
  check_rows_of_fit(p);
}

TEST_CASE("new rows: what is recorded of the data") {
  auto d = with_law(lm::column_response("count").field("size", "size"), lm::named_distrib("binomial"));
  d.weights("weight");
  d.parameter("mu") = lm::intercept_term() + lm::linear_term({"g", "X"}) + lm::smooth_term("x", {.by = "h"}) + lm::random_term("g");
  const auto m = lowered(d, fit_table());
  using kind = lm::column_kind;
  CHECK(m.columns == std::vector<lm::lowered_column>{{"size", kind::numeric, 1}, {"g", kind::factor, 1}, {"X", kind::dense_matrix, 2},
                                                     {"x", kind::numeric, 1}, {"h", kind::factor, 1}});
  CHECK(m.factors == std::vector<lm::lowered_factor>{{"mu", "linear(g, X)", "g", {"a", "b", "c"}, lm::factor_coding::treatment}});
  // a column of the response is needed only if a term reads it too
  auto e = with_law(lm::column_response("y").exit("size"), lm::named_distrib("gaussian1"));
  CHECK(lowered(e, fit_table()).columns.empty());
  e.parameter("mu") = lm::intercept_term() + lm::linear_term("size");
  CHECK(lowered(e, fit_table()).columns == std::vector<lm::lowered_column>{{"size", kind::numeric, 1}});
}

TEST_CASE("new rows: a smooth beyond the values of the fit") {
  // the basis of the fit goes from 1 to 9: beyond, every function is a straight line
  const auto d = gaussian(lm::intercept_term() + lm::smooth_term("x", {.dimension = 6}));
  const auto fit = lowered(d, fit_table());
  lm::data_table t;
  t.add_column("x", numbers{9, 11, 13, 1, -1, -3});
  const auto m = lm::lower_new_rows(d, fit, t, all_of(t));
  for (const std::size_t from : {std::size_t{0}, std::size_t{3}}) {
    const numbers a = dense_row(m, from), b = dense_row(m, from + 1), c = dense_row(m, from + 2);
    double moved = 0.0;
    for (std::size_t k = 0; k < a.size(); ++k) {
      CHECK(std::fabs(a[k] - 2.0 * b[k] + c[k]) <= 1e-13 * (1.0 + std::fabs(c[k])));
      moved = std::max(moved, std::fabs(c[k] - a[k]));
    }
    CHECK(moved > 0.5);
  }
  // a periodic one repeats
  const auto p = gaussian(lm::intercept_term() + lm::smooth_term("x", {.basis = smooth_basis::cyclic, .dimension = 5, .period = 8.0}));
  const auto cycle = lm::lower_new_rows(p, lowered(p, fit_table()), t, all_of(t));
  const numbers a = dense_row(cycle, 2), b = dense_row(cycle, 5);  // 13 and -3 are two periods apart
  for (std::size_t k = 0; k < a.size(); ++k) CHECK(std::fabs(a[k] - b[k]) <= 1e-13);
}

TEST_CASE("new rows: groupings whose sizes swap keep their order") {
  const auto d = gaussian(lm::intercept_term() + lm::random_term("h") + lm::random_term("g"));
  const auto fit = lowered(d, fit_table());
  REQUIRE(fit.groupings.at(0).factor == "g");
  lm::data_table t;
  t.add_factor("g", codes{1, 0}, labels{"c", "a"});
  t.add_factor("h", codes{4, 0}, labels{"v", "l1", "l2", "l3", "u"});
  const auto m = lm::lower_new_rows(d, fit, t, all_of(t));
  check_records(m, fit);
  CHECK(m.spec.group == codes{0, 2});
  CHECK(m.spec.n_groups == 4);
  CHECK(m.spec.crossed.at(0).group == codes{0, 1});
  // for mu and then for sigma: the two constants, a to d of g, u and v of h
  CHECK(dense_row(m, 0) == numbers{1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0});
  CHECK(dense_row(m, 1) == numbers{1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0});
}

TEST_CASE("new rows: a new level of a grouping") {
  const auto d = gaussian(lm::intercept_term() + lm::random_term("h") + lm::random_term("g", {"1", "x"}));
  const auto fit = lowered(d, fit_table());
  lm::data_table t;
  t.add_column("x", numbers{2.0, 3.0, 4.0});
  t.add_factor("g", codes{0, 1, 1}, labels{"b", "new"});
  t.add_factor("h", codes{1, 0, 1}, labels{"other", "v"});
  check_new_refused(code::unknown_label,
                    "the level `new` of `g` in row 2 is not a level of `g` in the fit. Predict with `new_levels = at_zero` to "
                    "take its effects at zero",
                    {.column = "g", .level = "new", .row = 2}, [&] { lm::lower_new_rows(d, fit, t, {1, 2}); });
  const auto m = lm::lower_new_rows(d, fit, t, all_of(t), lm::new_level_rule::at_zero);
  check_records(m, fit);
  CHECK_NOTHROW(le::build_row_model(m.spec, 2));
  // for mu and then for sigma: two constants, two places for each of a to d, u and v. The effects of known levels stay.
  numbers known(24, 0.0), of_h(24, 0.0), of_neither(24, 0.0);
  known[13] = of_h[13] = of_neither[13] = 1.0;
  known[0] = known[4] = known[11] = 1.0, known[5] = 2.0;
  of_neither[0] = 1.0;
  of_h[0] = of_h[11] = 1.0;
  CHECK(dense_row(m, 0) == known);
  CHECK(dense_row(m, 1) == of_neither);
  CHECK(dense_row(m, 2) == of_h);

  // through a column that names levels
  lm::model_description p;
  auto a = p.effects("ability", {.by = "player", .size = 1});
  p.response("y", lm::named_distrib("gaussian1"));
  p.parameter("mu") = a[1].at("first") - a[1].at("second");
  const auto pairs = lowered(p, fit_table());
  lm::data_table s;
  s.add_factor("first", codes{0, 1}, labels{"p", "t"});
  s.add_factor("second", codes{0, 1}, labels{"s", "q"});  // no row of the fit had `s`, which has an effect all the same
  check_new_refused(code::unknown_label,
                    "the level `t` of `first` in row 2 is not a level of `player` in the fit. Predict with `new_levels = "
                    "at_zero` to take its effects at zero",
                    {.column = "first", .level = "t", .row = 2}, [&] { lm::lower_new_rows(p, pairs, s, all_of(s)); });
  const auto q = lm::lower_new_rows(p, pairs, s, all_of(s), lm::new_level_rule::at_zero);
  CHECK(dense_row(q, 0) == numbers{0, 1, 0, 0, -1, 1, 0, 0, 0, 0});
  CHECK(dense_row(q, 1) == numbers{0, 0, -1, 0, 0, 1, 0, 0, 0, 0});
}

TEST_CASE("new rows: what stands for the response") {
  // the first row of the fit, 8, is more than the size of a new row; the engine takes it
  const auto binomial = with_law(lm::column_response("count").field("size", "size"), lm::named_distrib("binomial"));
  lm::data_table t;
  t.add_column("size", numbers{3, 0});
  const auto m = lm::lower_new_rows(binomial, lowered(binomial, fit_table()), t, all_of(t));
  CHECK(m.spec.y == numbers{8, 8});
  CHECK(m.spec.data_column == std::vector<numbers>{{3, 0}});
  CHECK_NOTHROW(le::build_row_model(m.spec, 1));

  // a window or a censored row: the whole line, within the constant bounds of the law
  lm::data_table x;
  x.add_column("x", numbers{2, 20});
  const auto whole = [&](const lm::model_description& d, const lm::lowered_model& fit, double lower, double upper) {
    const auto n = lm::lower_new_rows(d, fit, x, all_of(x));
    check_records(n, fit);
    CHECK(n.spec.y == numbers{-inf, -inf});
    CHECK(n.spec.distrib_data == std::vector<int>{0, 1, 2});
    CHECK(n.spec.data_column == std::vector<numbers>{{lower, lower}, {upper, upper}, {inf, inf}});
  };
  auto table = fit_table();
  table.add_column("start", numbers(8, 0.25));
  auto censored = with_law(lm::right_censored_response("y", "event").entry("start"), lm::named_distrib("weibull"));
  censored.parameter("m") = lm::intercept_term() + lm::linear_term("x");
  whole(censored, lowered(censored, table), -inf, inf);
  auto bounded = with_law("y", lm::named_distrib("gamma1").truncated({.above = 0.25, .to = 30.0}));
  bounded.parameter("mu") = lm::intercept_term() + lm::linear_term("x");
  auto written = lowered(bounded, fit_table());
  CHECK(lm::lower_new_rows(bounded, written, x, all_of(x)).spec.y == numbers{1.5, 1.5});
  lm::window_exact_response(written);
  whole(bounded, written, 0.25, 30.0);

  // a transform reads the stand-in as it reads a response, and a vector has all its components
  auto box_cox = with_law(lm::box_cox_response("y"), lm::named_distrib("gaussian1"));
  const auto transformed = lm::lower_new_rows(box_cox, lowered(box_cox, fit_table()), x, all_of(x));
  CHECK(transformed.spec.data_column == std::vector<numbers>{{1.5, 1.5}});
  auto pair = with_law(lm::column_response({"y", "count"}), lm::mvgaussian_distrib());
  CHECK(lm::lower_new_rows(pair, lowered(pair, fit_table()), x, all_of(x)).spec.y == numbers{1.5, 8, 1.5, 8});
}
