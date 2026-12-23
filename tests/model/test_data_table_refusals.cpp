// Every refusal of laplace::model::data_table, with its code, its place and the whole text of its message.
#include "refusal_common.hpp"

#include <doctest/doctest.h>

#include <laplace/model/data_table.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace {

namespace lm = laplace::model;
using code = lm::model_error_code;
using lm::matrix_order;

const std::vector<double> y5{1, 2, 3, 4, 5};

lm::data_table table_with_y() {
  lm::data_table table;
  table.add_column("y", y5);
  return table;
}

// Refuses adding `Z` and checks that the table is as it was and takes a correct column of that name.
template <class F>
lm::model_error check_add_refused(code c, const std::string& text, F&& add) {
  lm::data_table table = table_with_y();
  const lm::model_error error = check_refused(c, "Z", text, [&] { add(table); });
  CHECK(table.rows() == 5);
  CHECK(table.column_names() == std::vector<std::string>{"y"});
  CHECK(table.auxiliary_names().empty());
  table.add_column("Z", y5);
  CHECK(table.has_column("Z"));
  return error;
}

// A sparse matrix with compressed rows, 2 rows and 3 columns, over the given vectors.
void check_sparse_refused(const std::string& reason, std::vector<int> offsets, std::vector<int> indices,
                          std::vector<double> values,
                          lm::sparse_format format = lm::sparse_format::compressed_rows) {
  check_add_refused(code::invalid_sparse_structure, "sparse matrix `Z` is not valid: " + reason,
                    [&](lm::data_table& t) {
                      t.add_sparse_matrix("Z", {format, 2, 3, offsets, indices, values});
                    });
}

}  // namespace

TEST_CASE("data_table: refusals of a name") {
  lm::data_table table = table_with_y();
  const auto matrix = lm::dense_matrix(y5, 5, 1, matrix_order::row_major);
  check_refused(code::empty_name, "", "a column needs a name: the name given is empty",
                [&] { table.add_column("", y5); });
  check_refused(code::empty_name, "", "an auxiliary matrix needs a name: the name given is empty",
                [&] { table.add_auxiliary_matrix("", matrix); });
  check_refused(code::duplicate_name, "y",
                "the table already has a column `y`", [&] { table.add_matrix("y", matrix); });
  check_refused(code::duplicate_name, "y", "the table already has a column `y`",
                [&] { table.add_factor("y", std::vector<int>{0}, {"a"}); });
  table.add_auxiliary_matrix("Q", matrix);
  check_refused(code::duplicate_name, "Q", "the table already has an auxiliary matrix `Q`",
                [&] { table.add_auxiliary_matrix("Q", matrix); });
}

TEST_CASE("data_table: refusals of a length") {
  check_add_refused(code::length_mismatch, "column `Z` has 4 rows and the table has 5, fixed by its first column `y`",
                    [](lm::data_table& t) { t.add_column("Z", std::vector<double>(4)); });
  check_add_refused(code::length_mismatch, "column `Z` has 1 row and the table has 5, fixed by its first column `y`",
                    [](lm::data_table& t) { t.add_factor("Z", std::vector<int>{0}, {"a"}); });
  check_add_refused(code::length_mismatch, "column `Z` has 2 rows and the table has 5, fixed by its first column `y`",
                    [](lm::data_table& t) {
                      t.add_matrix("Z", std::vector<double>(6), 2, 3, matrix_order::row_major);
                    });
  check_add_refused(code::length_mismatch, "column `Z` has 1 row and the table has 5, fixed by its first column `y`",
                    [](lm::data_table& t) {
                      t.add_sparse_matrix("Z", {lm::sparse_format::compressed_rows, 1, 2, std::vector<int>{0, 0},
                                                std::vector<int>{}, std::vector<double>{}});
                    });
  lm::data_table empty;
  empty.add_column("none", std::vector<double>{});
  check_refused(code::length_mismatch, "y",
                "column `y` has 5 rows and the table has 0, fixed by its first column `none`",
                [&] { empty.add_column("y", y5); });
}

TEST_CASE("data_table: refusals of a shape") {
  check_add_refused(code::invalid_shape, "column `Z` has an invalid length: -1",
                    [](lm::data_table& t) { t.add_column("Z", lm::numeric_array(y5.data(), -1)); });
  check_add_refused(code::invalid_shape, "column `Z` has no memory: its address is null",
                    [](lm::data_table& t) { t.add_column("Z", lm::numeric_array(static_cast<double*>(nullptr), 5)); });
  check_add_refused(code::invalid_shape, "column `Z` has no memory: its address is null", [](lm::data_table& t) {
    t.add_matrix("Z", lm::dense_matrix(nullptr, lm::element_type::float64, 5, 1, 8, 8));
  });
  check_add_refused(code::invalid_shape, "column `Z` has an invalid shape: 5 rows and 0 columns",
                    [](lm::data_table& t) { t.add_matrix("Z", y5, 5, 0, matrix_order::row_major); });
  check_add_refused(code::invalid_shape, "column `Z` has an invalid shape: -5 rows and -1 columns",
                    [](lm::data_table& t) { t.add_matrix("Z", y5, -5, -1, matrix_order::row_major); });
  check_add_refused(code::invalid_shape,
                    "column `Z` is declared with 5 rows and 2 columns and its values are 9 numbers",
                    [](lm::data_table& t) {
                      t.add_matrix("Z", std::vector<double>(9), 5, 2, matrix_order::column_major);
                    });
  check_refused(code::invalid_shape, "",
                "a dense matrix is declared with 5 rows and 1 column and its values are 1 number",
                [] { (void)lm::dense_matrix(std::vector<double>(1), 5, 1, matrix_order::row_major); });
}

TEST_CASE("data_table: refusals of an element type") {
  check_add_refused(code::wrong_element_type, "the codes of factor `Z` must be 32 or 64 bit integers",
                    [](lm::data_table& t) { t.add_factor("Z", y5, {"a"}); });
  check_add_refused(code::wrong_element_type,
                    "the offsets and the indices of sparse matrix `Z` must be 32 or 64 bit integers",
                    [](lm::data_table& t) {
                      t.add_sparse_matrix("Z", {lm::sparse_format::compressed_rows, 5, 1, std::vector<int>(6),
                                                std::vector<double>{}, std::vector<double>{}});
                    });
}

TEST_CASE("data_table: refusals of labels and codes") {
  const std::vector<int> codes{0, 3, 1, -1, 2};
  const auto twice = check_add_refused(code::duplicate_label, "factor `Z` has the label `a` twice",
                                       [&](lm::data_table& t) { t.add_factor("Z", codes, {"a", "b", "c", "a"}); });
  CHECK(twice.place().level == "a");
  const auto beyond =
      check_add_refused(code::invalid_code, "factor `Z` has the code 3 at row 2, and its 3 labels have codes 0 to 2",
                        [&](lm::data_table& t) { t.add_factor("Z", codes, {"a", "b", "c"}); });
  CHECK(beyond.place().row == 2);
  check_add_refused(code::invalid_code, "factor `Z` has the code 3 at row 2, and its only label has code 0",
                    [&](lm::data_table& t) { t.add_factor("Z", codes, {"a"}); });
  const auto none = check_add_refused(code::invalid_code, "factor `Z` has the code 0 at row 1, and it has no labels",
                                      [&](lm::data_table& t) { t.add_factor("Z", codes, {}); });
  CHECK(none.place().row == 1);
}

TEST_CASE("data_table: refusals of a sparse structure") {
  check_sparse_refused("it has 2 offsets and needs one more than its 2 rows", {0, 1}, {0}, {1});
  check_sparse_refused("it has 1 offset and needs one more than its 3 columns", {0}, {}, {},
                       lm::sparse_format::compressed_columns);
  check_sparse_refused("it has 1 index and 2 values", {0, 1, 2}, {0}, {1, 1});
  check_sparse_refused("it has 3 indices and 1 value", {0, 1, 1}, {0, 1, 2}, {1});
  check_sparse_refused("its first offset is 1 and must be 0", {1, 1, 2}, {0, 1}, {1, 1});
  check_sparse_refused("offset 3 is smaller than the one before it", {0, 2, 1}, {0, 1}, {1, 1});
  check_sparse_refused("its last offset is 5 and it has 2 values", {0, 1, 5}, {0, 1}, {1, 1});
  check_sparse_refused("entry 2 has the index 7 and the matrix has 3 columns", {0, 1, 2}, {0, 7}, {1, 1});
  check_sparse_refused("entry 1 has the index -1 and the matrix has 3 columns", {0, 1, 2}, {-1, 0}, {1, 1});
  check_sparse_refused("entry 1 has the index 2 and the matrix has 2 rows", {0, 1, 1, 1}, {2}, {1},
                       lm::sparse_format::compressed_columns);
  check_add_refused(code::invalid_shape, "column `Z` has no memory: its address is null", [](lm::data_table& t) {
    t.add_sparse_matrix("Z", {lm::sparse_format::compressed_rows, 2, 3,
                              lm::numeric_array(static_cast<int*>(nullptr), 3), std::vector<int>{},
                              std::vector<double>{}});
  });
}

TEST_CASE("data_table: refusals of an auxiliary matrix") {
  lm::data_table table = table_with_y();
  const std::vector<double> v{1, 2, 3, 4, 5, 6, 7, 8, 9};
  const auto square = lm::dense_matrix(v, 3, 3, matrix_order::row_major);
  const auto wide = lm::dense_matrix(v.data(), lm::element_type::float64, 2, 3, 24, 8);
  check_refused(code::invalid_shape, "Q",
                "auxiliary matrix `Q` has labels, so it must be square: it has 2 rows and 3 columns",
                [&] { table.add_auxiliary_matrix("Q", wide, {"a", "b"}); });
  check_refused(code::length_mismatch, "Q", "auxiliary matrix `Q` has 3 rows and 2 labels",
                [&] { table.add_auxiliary_matrix("Q", square, {"a", "b"}); });
  const auto twice = check_refused(code::duplicate_label, "Q", "auxiliary matrix `Q` has the label `b` twice",
                                   [&] { table.add_auxiliary_matrix("Q", square, {"a", "b", "b"}); });
  CHECK(twice.place().level == "b");
  check_refused(code::invalid_shape, "Q", "auxiliary matrix `Q` has an invalid shape: 0 rows and 0 columns",
                [&] { table.add_auxiliary_matrix("Q", lm::dense_matrix()); });
  check_refused(code::unknown_name, "Q", "the table has no auxiliary matrix `Q`; it has no auxiliary matrices",
                [&] { (void)table.auxiliary_rows("Q"); });

  table.add_auxiliary_matrix("Q", square, {"a", "b", "c"});
  table.add_auxiliary_matrix("S", wide);
  check_refused(code::unknown_name, "R", "the table has no auxiliary matrix `R`; its auxiliary matrices are `Q`, `S`",
                [&] { (void)table.auxiliary_labels("R"); });
  const auto unknown = check_refused(code::unknown_label, "Q",
                                     "auxiliary matrix `Q` has no row with the label `d`; its labels are `a`, `b`, `c`",
                                     [&] { (void)table.match_auxiliary_labels("Q", {"a", "d"}); });
  CHECK(unknown.place().level == "d");
  check_refused(code::unknown_label, "S", "auxiliary matrix `S` was given without labels",
                [&] { (void)table.match_auxiliary_labels("S", {"a"}); });
  check_refused(code::wrong_kind, "Q", "auxiliary matrix `Q` is a dense matrix, not a sparse matrix",
                [&] { (void)table.read_auxiliary_sparse_rows("Q"); });
  std::vector<double> small(8);
  check_refused(code::length_mismatch, "Q", "auxiliary matrix `Q` holds 9 numbers and the memory given holds 8",
                [&] { table.read_auxiliary_matrix("Q", small, matrix_order::row_major); });
}

TEST_CASE("data_table: an unknown name lists the existing ones, the closest first") {
  lm::data_table table;
  check_refused(code::unknown_name, "tims", "the table has no column `tims`; it has no columns",
                [&] { (void)table.kind("tims"); });
  for (const char* name : {"accel", "weight", "Times", "time"}) table.add_column(name, y5);
  // distances from `tims`: accel 5, weight 5, Times 1, time 1
  const auto error = check_refused(code::unknown_name, "tims",
                                   "the table has no column `tims`; its columns are `Times`, `time`, `accel`, `weight`",
                                   [&] { (void)table.kind("tims"); });
  CHECK(error.remedy().empty());
  CHECK(error.sentence() == error.what());

  table.add_auxiliary_matrix("Q", lm::dense_matrix(y5, 5, 1, matrix_order::row_major));
  const auto apart = check_refused(
      code::unknown_name, "Q",
      "the table has no column `Q`; its columns are `time`, `accel`, `Times`, `weight`. "
      "An auxiliary matrix has this name; auxiliary matrices are not columns.",
      [&] { (void)table.width("Q"); });
  CHECK(apart.remedy() == "An auxiliary matrix has this name; auxiliary matrices are not columns.");

  lm::data_table many;
  for (int i = 1; i <= 15; ++i) many.add_column("c" + std::to_string(i), y5);
  check_refused(code::unknown_name, "c",
                "the table has no column `c`; its columns are `c1`, `c2`, `c3`, `c4`, `c5`, `c6`, `c7`, `c8`, `c9`, "
                "`c10` and 5 more",
                [&] { (void)many.labels("c"); });
}

TEST_CASE("data_table: refusals of a read") {
  lm::data_table table = table_with_y();
  table.add_factor("g", std::vector<int>{0, 0, 0, 0, 0}, {"a"});
  table.add_matrix("X", std::vector<double>(10), 5, 2, matrix_order::row_major);
  table.add_sparse_matrix("Z", {lm::sparse_format::compressed_rows, 5, 1, std::vector<int>(6), std::vector<int>{},
                                std::vector<double>{}});
  std::vector<double> five(5), four(4), nine(9);
  std::vector<std::int32_t> codes(5), few(1);
  check_refused(code::wrong_kind, "X", "column `X` is a dense matrix, not a numeric column",
                [&] { table.read_column("X", five); });
  check_refused(code::wrong_kind, "g", "column `g` is a factor, not a numeric column",
                [&] { table.read_column("g", five); });
  check_refused(code::wrong_kind, "y", "column `y` is a numeric column, not a factor",
                [&] { table.read_codes("y", codes); });
  check_refused(code::wrong_kind, "Z", "column `Z` is a sparse matrix, not a factor", [&] { (void)table.labels("Z"); });
  check_refused(code::wrong_kind, "y", "column `y` is a numeric column, not a dense or sparse matrix",
                [&] { table.read_matrix("y", five, matrix_order::row_major); });
  check_refused(code::wrong_kind, "X", "column `X` is a dense matrix, not a sparse matrix",
                [&] { (void)table.read_sparse_rows("X"); });
  check_refused(code::length_mismatch, "y", "column `y` holds 5 numbers and the memory given holds 4",
                [&] { table.read_column("y", four); });
  check_refused(code::length_mismatch, "g", "column `g` holds 5 numbers and the memory given holds 1",
                [&] { table.read_codes("g", few); });
  check_refused(code::length_mismatch, "X", "column `X` holds 10 numbers and the memory given holds 9",
                [&] { table.read_matrix("X", nine, matrix_order::column_major); });
}

TEST_CASE("data_table: a 64-bit integer that no double holds is refused at the read") {
  const std::vector<std::int64_t> v{1, 9007199254740993, 2, INT64_MAX};
  lm::data_table table;
  table.add_column("id", v);
  table.add_matrix("X", lm::numeric_array(v.data() + 3, 4, -1), 4, 1, matrix_order::row_major);
  table.add_auxiliary_matrix("Q", lm::dense_matrix(v, 2, 2, matrix_order::row_major));
  std::vector<double> out(4);
  const auto error = check_refused(
      code::inexact_integer, "id",
      "column `id` has the integer 9007199254740993 at row 2, which a double cannot hold exactly",
      [&] { table.read_column("id", out); });
  CHECK(error.place().row == 2);
  check_refused(code::inexact_integer, "X",
                "column `X` has the integer 9223372036854775807 at row 1, matrix column 1, which a double cannot hold "
                "exactly",
                [&] { table.read_matrix("X", out, matrix_order::row_major); });
  check_refused(code::inexact_integer, "Q",
                "auxiliary matrix `Q` has the integer 9007199254740993 at row 1, matrix column 2, which a double "
                "cannot hold exactly",
                [&] { table.read_auxiliary_matrix("Q", out, matrix_order::row_major); });
}
