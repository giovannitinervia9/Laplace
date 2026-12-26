// Names of matrix columns in data_table, in lowered coordinates, in validation and in new rows.
#include <doctest/doctest.h>

#include "new_rows_common.hpp"

#include <string>
#include <utility>
#include <vector>

using namespace new_rows_test;

namespace {

lm::data_table named(labels names) {
  lm::data_table t = small_table();
  t.add_matrix("N", numbers{1, 0, 0, 1, 1, 1, 2, 0, 0, 2, 1, 2}, 6, 2, lm::matrix_order::row_major, std::move(names));
  return t;
}

void check_names_refused(labels names, code expected, const std::string& text) {
  try {
    (void)named(std::move(names));
  } catch (const lm::model_error& error) {
    CHECK(static_cast<int>(error.code()) == static_cast<int>(expected));
    CHECK(std::string(error.what()) == text);
    return;
  }
  FAIL_CHECK("nothing was refused; expected: " << text);
}

}  // namespace

TEST_CASE("matrix names: they are read back, and a table without them has none") {
  CHECK(named({"x2", "x3"}).matrix_column_names("N") == labels{"x2", "x3"});
  CHECK(small_table().matrix_column_names("X").empty());
  CHECK_THROWS_AS((void)small_table().matrix_column_names("x"), lm::model_error);

  lm::data_table sparse;
  sparse.add_sparse_matrix(
      "S", lm::sparse_matrix{lm::sparse_format::compressed_rows, 2, 2, codes{0, 1, 2}, codes{0, 1}, numbers{1, 2}},
      labels{"a", "b"});
  CHECK(sparse.matrix_column_names("S") == labels{"a", "b"});
}

TEST_CASE("matrix names: refused") {
  check_names_refused({"x2"}, code::length_mismatch, "matrix `N` has 2 columns and 1 column name");
  check_names_refused({"x2", ""}, code::empty_name, "matrix `N`: the name of its column 2 is empty");
  check_names_refused({"x2", "x2"}, code::duplicate_name, "matrix `N` has two columns named `x2`");
}

TEST_CASE("matrix names: the coefficients are called by them") {
  const auto d = gaussian(lm::intercept_term() + lm::linear_term("N").hold("x3", 0.5));
  const auto l = lowered(d, named({"x2", "x3"}));
  check_coordinates(
      l, {"mu | intercept | intercept", "mu | linear(N) | x2", "mu | linear(N) | x3", "sigma | intercept | intercept"});
  CHECK(l.held == std::vector<lm::held_coordinate>{{2, 0.5}});
  const auto plain = lowered(gaussian(lm::intercept_term() + lm::linear_term("N").hold("N[2]", 0.5)), named({}));
  check_same_spec(l.spec, plain.spec);
}

TEST_CASE("matrix names: two equal labels in one term are refused") {
  const auto d = gaussian(lm::intercept_term() + lm::linear_term({"x", "N"}));
  validate_test::check_error(
      d, named({"x", "x3"}), code::duplicate_name,
      "parameter `mu`, term `linear(x, N)`: two of its coefficients have the label `x`. Give one of the columns another name");
  validate_test::check_valid(d, named({"x2", "x3"}));
}

TEST_CASE("matrix names: new rows") {
  const auto d = gaussian(lm::intercept_term() + lm::linear_term("N"));
  const auto fit = lowered(d, named({"x2", "x3"}));

  const lm::data_table same = named({"x2", "x3"});
  CHECK(lm::lower_new_rows(d, fit, same, all_of(same)).coordinates == fit.coordinates);

  const lm::data_table unnamed = named({});
  CHECK(lm::lower_new_rows(d, fit, unnamed, all_of(unnamed)).coordinates == fit.coordinates);

  const lm::data_table swapped = named({"x3", "x2"});
  check_new_refused(code::unknown_label, "column 1 of matrix `N` is `x3`, and in the data of the fit it was `x2`",
                    {.column = "N"}, [&] { (void)lm::lower_new_rows(d, fit, swapped, all_of(swapped)); });
}
