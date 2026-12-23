// Numeric columns and factors of laplace::model::data_table: views of every element type and stride, owned vectors,
// names and rows. Reads are exact, so every comparison is an equality.
#include <doctest/doctest.h>

#include <laplace/model/data_table.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace {

namespace lm = laplace::model;

std::vector<double> column_of(const lm::data_table& table, const std::string& name) {
  std::vector<double> out(static_cast<std::size_t>(table.rows()), -99.0);
  table.read_column(name, out);
  return out;
}

std::vector<std::int32_t> codes_of(const lm::data_table& table, const std::string& name) {
  std::vector<std::int32_t> out(static_cast<std::size_t>(table.rows()), -99);
  table.read_codes(name, out);
  return out;
}

lm::data_table table_of_local_vectors() {
  std::vector<double> y{1.5, 2.5};
  std::vector<std::int64_t> g{1, 0};
  lm::data_table table;
  table.add_column("y", std::move(y));
  table.add_factor("g", std::move(g), {"a", "b"});
  table.add_column("x", std::vector<float>{0.25f, 4.0f});
  return table;
}

}  // namespace

TEST_CASE("data_table: views of the four element types read back exactly") {
  const std::vector<double> a{1.5, -2.0, 3.25};
  const std::vector<float> b{0.5f, -1.25f, 3.0f};
  const std::vector<std::int32_t> c{1, -2, 2147483647};
  const std::vector<std::int64_t> d{1, -2, 9007199254740992};
  lm::data_table table;
  table.add_column("a", a);
  table.add_column("b", b);
  table.add_column("c", c);
  table.add_column("d", d);
  CHECK(column_of(table, "a") == a);
  CHECK(column_of(table, "b") == std::vector<double>{0.5, -1.25, 3.0});
  CHECK(column_of(table, "c") == std::vector<double>{1.0, -2.0, 2147483647.0});
  CHECK(column_of(table, "d") == std::vector<double>{1.0, -2.0, 9007199254740992.0});
  CHECK(table.kind("a") == lm::column_kind::numeric);
  CHECK(table.width("a") == 1);
}

TEST_CASE("data_table: integers beyond 2^53 that a double holds are read") {
  const std::vector<std::int64_t> v{INT64_MIN, std::int64_t{1} << 62, -9007199254740994};
  lm::data_table table;
  table.add_column("v", v);
  CHECK(column_of(table, "v") ==
        std::vector<double>{-9223372036854775808.0, 4611686018427387904.0, -9007199254740994.0});
}

TEST_CASE("data_table: a column is a view and not a copy") {
  std::vector<double> y{1.0, 2.0};
  lm::data_table table;
  table.add_column("y", y);
  y[1] = 7.0;
  CHECK(column_of(table, "y") == std::vector<double>{1.0, 7.0});
}

TEST_CASE("data_table: strided, reversed, repeated and unaligned memory") {
  const std::vector<double> v{0, 1, 2, 3, 4, 5};
  lm::data_table every_second;
  every_second.add_column("v", lm::numeric_array(v.data(), 3, 2));
  CHECK(column_of(every_second, "v") == std::vector<double>{0, 2, 4});

  lm::data_table reversed;
  reversed.add_column("v", lm::numeric_array(v.data() + 5, 6, -1));
  CHECK(column_of(reversed, "v") == std::vector<double>{5, 4, 3, 2, 1, 0});

  lm::data_table repeated;
  repeated.add_column("v", lm::numeric_array(v.data() + 3, lm::element_type::float64, 4, 0));
  CHECK(column_of(repeated, "v") == std::vector<double>{3, 3, 3, 3});

  // records of 9 bytes: one character, then one double
  std::vector<unsigned char> records(27);
  const std::vector<double> field{1.5, -2.5, 1e300};
  for (std::size_t i = 0; i < 3; ++i) std::memcpy(records.data() + 9 * i + 1, &field[i], sizeof(double));
  lm::data_table packed;
  packed.add_column("v", lm::numeric_array(records.data() + 1, lm::element_type::float64, 3, 9));
  CHECK(column_of(packed, "v") == field);
}

TEST_CASE("data_table: vectors moved in are owned, and copies of the table share them") {
  std::optional<lm::data_table> original(table_of_local_vectors());
  const lm::data_table copy = *original;
  original.reset();
  CHECK(column_of(copy, "y") == std::vector<double>{1.5, 2.5});
  CHECK(column_of(copy, "x") == std::vector<double>{0.25, 4.0});
  CHECK(codes_of(copy, "g") == std::vector<std::int32_t>{1, 0});
  CHECK(copy.labels("g") == std::vector<std::string>{"a", "b"});
}

TEST_CASE("data_table: factors with labels and missing codes") {
  const std::vector<std::int32_t> narrow{0, 2, -1, 1, -7};
  const std::vector<std::int64_t> wide{0, 2, -1, 1, INT64_MIN};
  lm::data_table table;
  table.add_factor("narrow", narrow, {"a", "b", "c"});
  table.add_factor("wide", wide, {"a", "b", "c"});
  table.add_factor("reversed", lm::numeric_array(narrow.data() + 4, 5, -1), {"a", "b", "c"});
  const std::vector<std::int32_t> expected{0, 2, -1, 1, -1};
  CHECK(codes_of(table, "narrow") == expected);
  CHECK(codes_of(table, "wide") == expected);
  CHECK(codes_of(table, "reversed") == std::vector<std::int32_t>{-1, 1, -1, 2, 0});
  CHECK(table.labels("narrow") == std::vector<std::string>{"a", "b", "c"});
  CHECK(table.kind("narrow") == lm::column_kind::factor);
  CHECK(table.width("narrow") == 1);
}

TEST_CASE("data_table: names, rows and memory read after the data are gone") {
  std::vector<double> read(2);
  {
    const std::vector<double> z{4.0, 5.0};
    const std::vector<std::int32_t> a{1, 2};
    lm::data_table table;
    CHECK(table.rows() == 0);
    CHECK(table.column_names().empty());
    table.add_column("z", z);
    table.add_column("a", a);
    CHECK(table.rows() == 2);
    CHECK(table.column_names() == std::vector<std::string>{"z", "a"});
    CHECK(table.has_column("a"));
    CHECK_FALSE(table.has_column("A"));
    table.read_column("z", read);
  }
  CHECK(read == std::vector<double>{4.0, 5.0});
}

TEST_CASE("data_table: a table of no rows") {
  lm::data_table table;
  table.add_column("y", std::vector<double>{});
  table.add_factor("g", std::vector<int>{}, {});
  table.add_matrix("X", std::vector<double>{}, 0, 3, lm::matrix_order::column_major);
  CHECK(table.rows() == 0);
  CHECK(column_of(table, "y").empty());
  CHECK(codes_of(table, "g").empty());
  table.read_matrix("X", {}, lm::matrix_order::row_major);
  CHECK(table.complete_rows({"y", "g", "X"}).empty());
}
