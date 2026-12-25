// lower_new_rows(): new data that do not have what the fit read, levels without coefficients, and models without new rows.
#include <doctest/doctest.h>

#include "new_rows_common.hpp"

#include <limits>
#include <stdexcept>

using namespace new_rows_test;

namespace {

void check_data_refused(lm::term_sum mu, const lm::data_table& t, code expected, const std::string& text,
                        const lm::model_error_place& place) {
  const auto d = gaussian(std::move(mu));
  const auto fit = lowered(d, fit_table());
  check_new_refused(expected, text, place, [&] { lm::lower_new_rows(d, fit, t, all_of(t)); });
}

}  // namespace

TEST_CASE("new rows: levels without coefficients are refused") {
  lm::data_table t;
  t.add_column("x", numbers{1, 2, 3});
  t.add_factor("g", codes{0, 1, 2}, labels{"a", "new", "d"});
  const auto one = lm::intercept_term();
  const std::string of_fit = " has no coefficients, because no row of the fit had it";
  check_data_refused(one + lm::linear_term("g"), t, code::unknown_label,
                     "equation of `mu`, term `linear(g)`: the level `new` of `g` in row 2" + of_fit,
                     {.column = "g", .level = "new", .row = 2});
  check_data_refused(one + lm::smooth_term("x", {.dimension = 4, .by = "g"}), t, code::unknown_label,
                     "equation of `mu`, term `smooth(x, by = g)`: the level `new` of `g` in row 2" + of_fit,
                     {.column = "g", .level = "new", .row = 2});
  // the table of the fit named `d`, without a row; asking for new levels at zero is for groupings only
  const auto d = gaussian(one + lm::linear_term("g"));
  const auto fit = lowered(d, fit_table());
  check_new_refused(code::unknown_label, "equation of `mu`, term `linear(g)`: the level `d` of `g` in row 3" + of_fit,
                    {.column = "g", .level = "d", .row = 3},
                    [&] { lm::lower_new_rows(d, fit, t, {0, 2}, lm::new_level_rule::at_zero); });
  // the row is not used, so its level does not matter
  CHECK_NOTHROW(lm::lower_new_rows(d, fit, t, {0}));
}

TEST_CASE("new rows: columns that are not those of the fit are refused") {
  const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
  const auto one = lm::intercept_term();
  lm::data_table t;
  t.add_column("z", numbers{1, 2});
  t.add_column("g", numbers{1, 2});
  t.add_factor("x", codes{0, 1}, labels{"1", "2"});
  t.add_matrix("X", numbers{1, 2, 3, 4, 5, 6}, 2, 3, lm::matrix_order::row_major);
  const auto d = gaussian(one + lm::linear_term("h"));
  const auto fit = lowered(d, fit_table());
  CHECK_THROWS_AS(lm::lower_new_rows(d, fit, t, all_of(t)), lm::model_error);
  check_data_refused(one + lm::linear_term("g"), t, code::wrong_kind,
                     "column `g` is a numeric column, and in the data of the fit it was a factor", {.column = "g"});
  check_data_refused(one + lm::linear_term("x"), t, code::wrong_kind,
                     "column `x` is a factor, and in the data of the fit it was a numeric column", {.column = "x"});
  check_data_refused(one + lm::linear_term("X"), t, code::length_mismatch,
                     "matrix `X` has 3 columns, and in the data of the fit it had 2", {.column = "X"});

  lm::data_table gaps;
  gaps.add_column("x", numbers{1, nan, inf});
  gaps.add_factor("g", codes{0, 1, -1}, labels{"a", "b"});
  gaps.add_matrix("X", numbers{1, 2, 3, inf, nan, 6}, 3, 2, lm::matrix_order::row_major);
  gaps.add_sparse_matrix("S", {lm::sparse_format::compressed_rows, 3, 3, std::vector<int>{0, 1, 2, 3}, std::vector<int>{0, 1, 2},
                               numbers{1, 2, inf}});
  check_data_refused(one + lm::linear_term("x"), gaps, code::missing_value, "column `x` has a missing value in row 2",
                     {.column = "x", .row = 2});
  check_data_refused(one + lm::linear_term("g"), gaps, code::missing_value, "column `g` has a missing value in row 3",
                     {.column = "g", .row = 3});
  check_data_refused(one + lm::linear_term("X"), gaps, code::invalid_number, "column `X` is infinite in row 2",
                     {.column = "X", .row = 2});
  check_data_refused(one + lm::linear_term("S"), gaps, code::invalid_number, "column `S` is infinite in row 3",
                     {.column = "S", .row = 3});
  const auto of_x = gaussian(one + lm::linear_term("x"));
  const auto of_x_fit = lowered(of_x, fit_table());
  check_new_refused(code::invalid_number, "column `x` is infinite in row 3", {.column = "x", .row = 3},
                    [&] { lm::lower_new_rows(of_x, of_x_fit, gaps, {0, 2}); });
  CHECK_NOTHROW(lm::lower_new_rows(of_x, of_x_fit, gaps, {0}));

  // a matrix may be stored in another way
  lm::data_table stored;
  stored.add_matrix("S", numbers{0, 1, 0, 2, 0, 3}, 2, 3, lm::matrix_order::row_major);
  const auto of_s = gaussian(one + lm::linear_term("S"));
  CHECK(dense_row(lm::lower_new_rows(of_s, lowered(of_s, fit_table()), stored, {1}), 0) == numbers{1, 2, 0, 3, 0, 0, 0, 0, 0, 1});

  const auto binomial = with_law(lm::column_response("count").field("size", "size"), lm::named_distrib("binomial"));
  const auto counts = lowered(binomial, fit_table());
  lm::data_table sizes;
  sizes.add_column("size", numbers{3, 2.5});
  check_new_refused(code::invalid_number, "`size` must be an integer from 0 on, and column `size` is 2.5 in row 2",
                    {.column = "size", .row = 2}, [&] { lm::lower_new_rows(binomial, counts, sizes, {1}); });
}

TEST_CASE("new rows: a recursion, no rows, and the model of another description") {
  auto table = fit_table();
  table.add_column("time", numbers{1, 2, 3, 4, 5, 6, 7, 8});
  const auto d = gaussian(lm::intercept_term() + lm::score_driven_term({.order = "time"}));
  const auto fit = lowered(d, table);
  check_new_refused(code::unsupported_combination,
                    "new rows of a model with a recursion: their state depends on the rows before them, and it is not computed in "
                    "this version",
                    {}, [&] { lm::lower_new_rows(d, fit, table, all_of(table)); });

  const auto line = gaussian(lm::intercept_term() + lm::linear_term("x"));
  const auto line_fit = lowered(line, table);
  check_new_refused(code::missing_value, "no row is given", {}, [&] { lm::lower_new_rows(line, line_fit, table, {}); });
  const auto other = [&](lm::term_sum mu) {
    CHECK_THROWS_WITH_AS(lm::lower_new_rows(gaussian(std::move(mu)), line_fit, table, all_of(table)),
                         "lower_new_rows: `fitted` is not the lowering of `model`", std::invalid_argument);
  };
  other(lm::intercept_term() + lm::linear_term("z"));
  other(lm::intercept_term() + lm::linear_term("g"));
  other(lm::intercept_term() + lm::smooth_term("x"));
  other(lm::intercept_term() + lm::linear_term("x") + lm::random_term("g"));
}
