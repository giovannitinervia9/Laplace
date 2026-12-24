// Shared by the tests of validate(): a small table, models with one equation, and the comparison of a refusal with the
// one error it must hold.
#pragma once

#include <doctest/doctest.h>

#include <laplace/model/validate.hpp>

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace validate_test {

namespace lm = laplace::model;
using code = lm::model_error_code;

using numbers = std::vector<double>;
using codes = std::vector<int>;
using labels = std::vector<std::string>;

// Six rows. y is positive, x and z vary, g has the levels a, a, b, b, c, c and of_g is constant within them.
inline lm::data_table small_table() {
  lm::data_table t;
  t.add_column("y", numbers{1.5, 2.0, 0.5, 3.0, 2.5, 1.0});
  t.add_column("y2", numbers{0.5, 1.0, 0.25, 2.0, 1.5, 3.0});
  t.add_column("count", numbers{0, 3, 1, 2, 5, 4});
  t.add_column("size", numbers{5, 5, 5, 5, 5, 5});
  t.add_column("x", numbers{1, 2, 3, 4, 5, 6});
  t.add_column("z", numbers{0.5, -1.0, 2.0, 0.0, 1.0, -0.5});
  t.add_column("one", numbers{1, 1, 1, 1, 1, 1});
  t.add_column("of_g", numbers{7, 7, 8, 8, 9, 9});
  t.add_column("day", numbers{1, 2, 1, 2, 1, 2});
  t.add_factor("g", codes{0, 0, 1, 1, 2, 2}, labels{"a", "b", "c"});
  t.add_factor("h", codes{0, 1, 0, 1, 0, 1}, labels{"u", "v"});
  t.add_factor("single", codes{0, 0, 0, 0, 0, 0}, labels{"only"});
  t.add_matrix("X", numbers{1, 0, 0, 1, 1, 1, 2, 0, 0, 2, 1, 2}, 6, 2, lm::matrix_order::row_major);
  t.add_auxiliary_matrix("K", lm::dense_matrix(numbers{2, 0, 0, 0, 2, 0, 0, 0, 2}, 3, 3, lm::matrix_order::row_major),
                         labels{"a", "b", "c"});
  t.add_auxiliary_matrix("K2", lm::dense_matrix(numbers{2, 0, 0, 2}, 2, 2, lm::matrix_order::row_major), labels{"a", "b"});
  t.add_auxiliary_matrix("wide", lm::dense_matrix(numbers{2, 0}, 1, 2, lm::matrix_order::row_major));
  return t;
}

// The small table with a column of its own numbers.
inline lm::data_table with_column(const std::string& name, numbers values) {
  lm::data_table t = small_table();
  t.add_column(name, std::move(values));
  return t;
}

inline lm::model_description with_law(lm::response_description response, lm::distrib_description law) {
  lm::model_description m;
  m.response(std::move(response), std::move(law));
  return m;
}

// y with a Gaussian law, and this equation of its mean
inline lm::model_description gaussian(lm::term_sum mean) {
  lm::model_description m = with_law("y", lm::named_distrib("gaussian1"));
  m.parameter("mu") = std::move(mean);
  return m;
}

inline void check_errors(const lm::model_validation_error& error, code expected, const std::string& text) {
  CHECK(error.errors().size() == 1);
  CHECK(static_cast<int>(error.code()) == static_cast<int>(expected));
  CHECK(std::string(error.what()) == text);
}

// The model has exactly one error, with this code and this whole text. Returns its place.
inline lm::model_error_place check_error(const lm::model_description& m, const lm::data_table& data, code expected,
                                         const std::string& text, lm::missing_rule missing = lm::missing_rule::refuse) {
  try {
    lm::validate(m, data, missing);
  } catch (const lm::model_validation_error& error) {
    check_errors(error, expected, text);
    return error.place();
  }
  FAIL_CHECK("nothing was refused; expected: " << text);
  return {};
}
inline lm::model_error_place check_error(const lm::model_description& m, code expected, const std::string& text) {
  return check_error(m, small_table(), expected, text);
}

// The model is valid for the table and without it.
inline void check_valid(const lm::model_description& m, const lm::data_table& data = small_table()) {
  std::string text;
  try {
    lm::validate(m);
    CHECK(static_cast<std::int64_t>(lm::validate(m, data).size()) == data.rows());
  } catch (const lm::model_error& error) {
    text = error.what();
  }
  CHECK(text == "");
}

}  // namespace validate_test
