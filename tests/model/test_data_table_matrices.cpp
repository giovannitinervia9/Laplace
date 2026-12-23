// Dense, sparse and auxiliary matrices of laplace::model::data_table against one matrix written by hand. Reads are
// exact, so every comparison is an equality.
#include <doctest/doctest.h>

#include <laplace/model/data_table.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

namespace {

namespace lm = laplace::model;
using lm::matrix_order;

// 3 rows and 4 columns: (1, 0, 2, 0), (0, 0, 0, 3), (4, 5, 0, 6)
const std::vector<double> a_by_rows{1, 0, 2, 0, 0, 0, 0, 3, 4, 5, 0, 6};
const std::vector<double> a_by_columns{1, 0, 4, 0, 0, 5, 2, 0, 0, 0, 3, 6};

template <class T>
std::vector<T> converted(const std::vector<double>& values) {
  std::vector<T> out;
  for (const double v : values) out.push_back(static_cast<T>(v));
  return out;
}

std::vector<double> matrix_of(const lm::data_table& table, const std::string& name, matrix_order order) {
  std::vector<double> out(static_cast<std::size_t>(table.rows() * table.width(name)), -99.0);
  table.read_matrix(name, out, order);
  return out;
}

void check_is_a(const lm::data_table& table, const std::string& name) {
  CHECK(table.width(name) == 4);
  CHECK(matrix_of(table, name, matrix_order::row_major) == a_by_rows);
  CHECK(matrix_of(table, name, matrix_order::column_major) == a_by_columns);
}

void check_rows_of_a(const lm::sparse_rows& rows) {
  CHECK(rows.rows == 3);
  CHECK(rows.columns == 4);
  CHECK(rows.offsets == std::vector<std::int64_t>{0, 2, 3, 6});
  CHECK(rows.indices == std::vector<std::int64_t>{0, 2, 3, 0, 1, 3});
  CHECK(rows.values == std::vector<double>{1, 2, 3, 4, 5, 6});
}

template <class T>
void check_dense_type() {
  lm::data_table table;
  table.add_matrix("by_rows", converted<T>(a_by_rows), 3, 4, matrix_order::row_major);
  table.add_matrix("by_columns", converted<T>(a_by_columns), 3, 4, matrix_order::column_major);
  check_is_a(table, "by_rows");
  check_is_a(table, "by_columns");
  CHECK(table.kind("by_rows") == lm::column_kind::dense_matrix);
}

// The vectors are temporaries, so the matrices own them.
template <class Index, class T>
lm::sparse_matrix a_compressed_rows() {
  return {lm::sparse_format::compressed_rows, 3, 4, std::vector<Index>{0, 2, 3, 6},
          std::vector<Index>{0, 2, 3, 0, 1, 3}, std::vector<T>{1, 2, 3, 4, 5, 6}};
}

template <class Index, class T>
lm::sparse_matrix a_compressed_columns() {
  return {lm::sparse_format::compressed_columns, 3, 4, std::vector<Index>{0, 2, 3, 4, 6},
          std::vector<Index>{0, 2, 2, 0, 1, 2}, std::vector<T>{1, 4, 5, 2, 3, 6}};
}

template <class Index, class T>
void check_sparse_types() {
  lm::data_table table;
  table.add_sparse_matrix("by_rows", a_compressed_rows<Index, T>());
  table.add_sparse_matrix("by_columns", a_compressed_columns<Index, T>());
  check_is_a(table, "by_rows");
  check_is_a(table, "by_columns");
  check_rows_of_a(table.read_sparse_rows("by_rows"));
  check_rows_of_a(table.read_sparse_rows("by_columns"));
  CHECK(table.kind("by_rows") == lm::column_kind::sparse_matrix);
}

}  // namespace

TEST_CASE("data_table: dense matrices by rows and by columns") {
  check_dense_type<double>();
  check_dense_type<float>();
  check_dense_type<std::int32_t>();
  check_dense_type<std::int64_t>();
}

TEST_CASE("data_table: a dense view with two strides") {
  std::vector<double> v(20);  // 5 rows and 4 columns by rows: entry (i, j) is 10 i + j
  for (std::size_t i = 0; i < 5; ++i)
    for (std::size_t j = 0; j < 4; ++j) v[4 * i + j] = static_cast<double>(10 * i + j);
  const std::ptrdiff_t entry = sizeof(double);
  lm::data_table table;  // rows 4, 2, 0 and columns 3, 1
  table.add_matrix("X", lm::dense_matrix(v.data() + 19, lm::element_type::float64, 3, 2, -8 * entry, -2 * entry));
  CHECK(matrix_of(table, "X", matrix_order::row_major) == std::vector<double>{43, 41, 23, 21, 3, 1});
  CHECK(matrix_of(table, "X", matrix_order::column_major) == std::vector<double>{43, 23, 3, 41, 21, 1});
}

TEST_CASE("data_table: a matrix over a strided array") {
  std::vector<double> v;  // the entries of A by columns, each followed by another number
  for (const double x : a_by_columns) v.insert(v.end(), {x, -1.0});
  lm::data_table table;
  table.add_matrix("X", lm::numeric_array(v.data(), 12, 2), 3, 4, matrix_order::column_major);
  check_is_a(table, "X");
}

TEST_CASE("data_table: sparse matrices in both forms equal the dense one") {
  check_sparse_types<std::int32_t, double>();
  check_sparse_types<std::int64_t, double>();
  check_sparse_types<std::int32_t, float>();
  check_sparse_types<std::int64_t, std::int32_t>();
}

TEST_CASE("data_table: unsorted and repeated entries of a sparse matrix") {
  const std::vector<int> offsets{0, 3}, indices{1, 0, 1};
  const std::vector<double> values{1, 2, 3};
  lm::data_table table;
  table.add_sparse_matrix("Z", {lm::sparse_format::compressed_rows, 1, 2, offsets, indices, values});
  CHECK(matrix_of(table, "Z", matrix_order::row_major) == std::vector<double>{2, 4});
  const lm::sparse_rows rows = table.read_sparse_rows("Z");
  CHECK(rows.offsets == std::vector<std::int64_t>{0, 3});
  CHECK(rows.indices == std::vector<std::int64_t>{1, 0, 1});
  CHECK(rows.values == values);
}

TEST_CASE("data_table: a sparse matrix with empty rows and without entries") {
  lm::data_table table;
  table.add_sparse_matrix("Z", {lm::sparse_format::compressed_columns, 2, 1, std::vector<int>{0, 0},
                                std::vector<int>{}, std::vector<double>{}});
  CHECK(matrix_of(table, "Z", matrix_order::row_major) == std::vector<double>{0, 0});
  CHECK(table.read_sparse_rows("Z").offsets == std::vector<std::int64_t>{0, 0, 0});
}

TEST_CASE("data_table: auxiliary matrices are apart from the columns") {
  const std::vector<double> s{2, -1, -3, 4};
  const std::vector<double> y{1, 2, 3, 4, 5};
  lm::data_table table;
  table.add_auxiliary_matrix("S", lm::dense_matrix(s, 2, 2, matrix_order::row_major));
  CHECK(table.rows() == 0);
  table.add_column("y", y);
  table.add_auxiliary_matrix("y", lm::dense_matrix(s, 1, 4, matrix_order::row_major));
  // Q has the rows (2, -1, 0), (-1, 2, -1), (0, -1, 2)
  table.add_auxiliary_matrix("Q",
                             lm::sparse_matrix{lm::sparse_format::compressed_columns, 3, 3,
                                               std::vector<int>{0, 2, 5, 7}, std::vector<int>{0, 1, 0, 1, 2, 1, 2},
                                               std::vector<double>{2, -1, -1, 2, -1, -1, 2}},
                             {"a", "b", "c"});
  CHECK(table.rows() == 5);
  CHECK(table.column_names() == std::vector<std::string>{"y"});
  CHECK(table.auxiliary_names() == std::vector<std::string>{"S", "y", "Q"});
  CHECK(table.has_auxiliary_matrix("Q"));
  CHECK_FALSE(table.has_column("Q"));
  CHECK_FALSE(table.auxiliary_is_sparse("S"));
  CHECK(table.auxiliary_is_sparse("Q"));
  CHECK(table.auxiliary_rows("y") == 1);
  CHECK(table.auxiliary_columns("y") == 4);
  CHECK(table.auxiliary_labels("S").empty());
  CHECK(table.auxiliary_labels("Q") == std::vector<std::string>{"a", "b", "c"});

  std::vector<double> read(4);
  table.read_auxiliary_matrix("S", read, matrix_order::column_major);
  CHECK(read == std::vector<double>{2, -3, -1, 4});
  read.resize(9);
  table.read_auxiliary_matrix("Q", read, matrix_order::row_major);
  CHECK(read == std::vector<double>{2, -1, 0, -1, 2, -1, 0, -1, 2});
  const lm::sparse_rows rows = table.read_auxiliary_sparse_rows("Q");
  CHECK(rows.offsets == std::vector<std::int64_t>{0, 2, 5, 7});
  CHECK(rows.indices == std::vector<std::int64_t>{0, 1, 0, 1, 2, 1, 2});
  CHECK(rows.values == std::vector<double>{2, -1, -1, 2, -1, -1, 2});
  CHECK(table.match_auxiliary_labels("Q", {"c", "a"}) == std::vector<std::int64_t>{2, 0});
}
