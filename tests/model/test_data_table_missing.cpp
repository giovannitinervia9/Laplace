// Missing values of laplace::model::data_table: the complete rows, the map back to the user's rows, and the refusal.
#include "refusal_common.hpp"

#include <doctest/doctest.h>

#include <laplace/model/data_table.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace lm = laplace::model;
using rows = std::vector<std::int64_t>;

constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();

// Missing, by the user's row: y 2 and 5, x 2, g 4, X 6 (column 2), Z 1 (column 1); n and w are complete.
lm::data_table table_with_missing() {
  lm::data_table table;
  table.add_column("y", std::vector<double>{10, nan_value, 30, 40, nan_value, 60});
  table.add_column("x", std::vector<float>{1, std::numeric_limits<float>::quiet_NaN(), 3, 4, 5, 6});
  table.add_factor("g", std::vector<int>{0, 1, 0, -3, 1, 1}, {"a", "b"});
  table.add_column("n", std::vector<std::int32_t>{1, -2, 3, INT32_MIN, 5, 6});
  table.add_column("w", std::vector<double>{std::numeric_limits<double>::infinity(), 2, 3, 4, 5, 6});
  table.add_matrix("X", std::vector<double>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, nan_value}, 6, 2, lm::matrix_order::row_major);
  table.add_sparse_matrix("Z", {lm::sparse_format::compressed_columns, 6, 2, std::vector<int>{0, 2, 3},
                                std::vector<int>{3, 0, 5}, std::vector<double>{1, nan_value, 2}});
  return table;
}

}  // namespace

TEST_CASE("data_table: the rows where a set of columns is complete") {
  const lm::data_table table = table_with_missing();
  CHECK(table.complete_rows({"y"}) == rows{0, 2, 3, 5});
  CHECK(table.complete_rows({"x"}) == rows{0, 2, 3, 4, 5});
  CHECK(table.complete_rows({"y", "g"}) == rows{0, 2, 5});
  CHECK(table.complete_rows({"n", "w"}) == rows{0, 1, 2, 3, 4, 5});
  CHECK(table.complete_rows({"X"}) == rows{0, 1, 2, 3, 4});
  CHECK(table.complete_rows({"Z"}) == rows{1, 2, 3, 4, 5});
  CHECK(table.complete_rows({"y", "x", "g", "n", "w", "X", "Z"}) == rows{2});
  CHECK(table.complete_rows({}) == rows{0, 1, 2, 3, 4, 5});

  std::vector<double> y(6), kept;
  table.read_column("y", y);
  for (const std::int64_t row : table.complete_rows({"y"})) kept.push_back(y[static_cast<std::size_t>(row)]);
  CHECK(kept == std::vector<double>{10, 30, 40, 60});
}

TEST_CASE("data_table: missing values are refused with the column and the user's row") {
  using code = lm::model_error_code;
  const lm::data_table table = table_with_missing();
  const std::string remedy = ". Remove the rows with missing values or give a complete column.";
  table.require_complete({"n", "w"});
  table.require_complete({});
  const auto refused = [&](const std::string& name, const std::string& where) {
    return check_refused(code::missing_value, name,
                         "column `" + name + "` has a missing value at " + where +
                             " with missing values in this column)" + remedy,
                         [&] { table.require_complete({"n", name}); })
        .place()
        .row;
  };
  CHECK(refused("y", "row 2 (2 rows") == 2);
  CHECK(refused("g", "row 4 (1 row") == 4);
  CHECK(refused("X", "row 6, matrix column 2 (1 row") == 6);
  CHECK(refused("Z", "row 1, matrix column 1 (1 row") == 1);
}

TEST_CASE("data_table: the smallest matrix column of the first missing row is named") {
  lm::data_table table;  // rows (1, NaN, NaN), (NaN, 1, 1), by columns
  table.add_matrix("X", std::vector<double>{1, nan_value, nan_value, 1, nan_value, 1}, 2, 3, lm::matrix_order::column_major);
  check_refused(lm::model_error_code::missing_value, "X",
                "column `X` has a missing value at row 1, matrix column 2 (2 rows with missing values in this column). "
                "Remove the rows with missing values or give a complete column.",
                [&] { table.require_complete({"X"}); });
}

TEST_CASE("data_table: the complete rows of an unknown column are refused") {
  lm::data_table table;
  table.add_column("y", std::vector<double>{1, 2});
  check_refused(lm::model_error_code::unknown_name, "z", "the data have no column `z`; their columns are `y`",
                [&] { (void)table.complete_rows({"y", "z"}); });
}
