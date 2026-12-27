// lower_plain_model(), lower_new_rows(), validate(), check() and the text of a description for a `range` with one end.
#include "new_rows_common.hpp"
#include "penalty_common.hpp"

#include <laplace/model/validate.hpp>

#include <cmath>
#include <string>

using namespace penalty_test;

namespace {

// the same smooth, to the last digit
void check_same_smooth(const lm::lowered_model& a, const lm::lowered_model& b) {
  REQUIRE(a.smooths.size() == 1);
  CHECK(a.smooths == b.smooths);
  REQUIRE(a.spec.design.size() == b.spec.design.size());
  for (std::size_t k = 0; k < a.spec.design.size(); ++k) {
    CHECK(a.spec.design[k].value == b.spec.design[k].value);
    CHECK(a.spec.design[k].coefficient == b.spec.design[k].coefficient);
  }
}

lm::model_description curve(lm::value_range range) {
  return gaussian(lm::intercept_term() + lm::smooth_term("x", {.dimension = 6, .range = range}));
}
lm::model_description surface(lm::value_range range) {
  return gaussian(lm::intercept_term() +
                  lm::tensor_smooth_term({"x", "z"}, {.margins = {{.dimension = 4, .range = range}, {.dimension = 5}}}));
}
lm::model_description of_value(lm::smooth_of_term_options o) {
  return gaussian(lm::intercept_term() + lm::smooth_of_term(lm::linear_term("z"), std::move(o)));
}

void check_refused_range(const lm::model_description& m, code expected, const std::string& text) {
  try {
    lm::validate(m, small_table());
    FAIL_CHECK("nothing was refused; expected: " << text);
  } catch (const lm::model_validation_error& e) {
    CAPTURE(std::string(e.what()));
    CHECK(static_cast<int>(e.code()) == static_cast<int>(expected));
    CHECK(std::string(e.what()).find(text) != std::string::npos);
  }
}

}  // namespace

TEST_CASE("range with one end: the other end is that of the data") {  // x goes from 1 to 6
  check_same_smooth(lowered(curve({.from = 0.0})), lowered(curve({0.0, 6.0})));
  check_same_smooth(lowered(curve({.to = 10.0})), lowered(curve({1.0, 10.0})));
  check_same_smooth(lowered(surface({.from = 0.0})), lowered(surface({0.0, 6.0})));
  check_same_smooth(lowered(surface({.to = 10.0})), lowered(surface({1.0, 10.0})));
  new_rows_test::check_rows_of_fit(curve({.from = 0.0}));
  new_rows_test::check_rows_of_fit(curve({.to = 10.0}));
}

TEST_CASE("range with one end: the text of a description") {
  const auto text = [](lm::value_range range) { return lm::description_text(curve(range)); };
  const auto packed = [&](lm::value_range range) {
    std::string t = text(range);
    std::erase_if(t, [](char c) { return c == ' ' || c == '\n'; });
    return t;
  };
  CHECK(packed({.from = 0.0}).find("\"range\":[0,null]") != std::string::npos);
  CHECK(packed({.to = 10.0}).find("\"range\":[null,10]") != std::string::npos);
  CHECK(packed({0.0, 10.0}).find("\"range\":[0,10]") != std::string::npos);
  for (const lm::value_range range : {lm::value_range{.from = 0.0}, lm::value_range{.to = 10.0}, lm::value_range{0.0, 10.0}, lm::value_range{}})
    CHECK(lm::description_from_text(text(range)) == curve(range));
}

TEST_CASE("range with one end: what validate() refuses") {
  const std::string at = "term `smooth(x)`: ";
  check_refused_range(curve({}), code::missing_statement,
                      at + "`range` has no end. Give one end or both, or leave `range` out");
  check_refused_range(curve({.from = -INFINITY}), code::invalid_number, at + "the ends of `range` must be finite");
  check_refused_range(curve({.from = 2.0}), code::invalid_number,
                      "column `x` is 1 at row 1, outside the `range` of the basis, which starts at 2. Give a `range` that holds "
                      "the data");
  check_refused_range(curve({.to = 5.0}), code::invalid_number,
                      "column `x` is 6 at row 6, outside the `range` of the basis, which ends at 5. Give a `range` that holds "
                      "the data");
  check_refused_range(of_value({.range = lm::value_range{}}), code::missing_statement, "`range` has no end");
  check_refused_range(of_value({.basis = lm::smooth_basis::cyclic, .range = lm::value_range{.from = 0.0}}), code::missing_statement,
                      "a periodic basis needs its period, which is the length of `range`. Give `range`");
  CHECK_NOTHROW(lm::validate(curve({.from = 0.0}), small_table()));
  CHECK_NOTHROW(lm::validate(surface({.to = 10.0}), small_table()));
  CHECK_NOTHROW(lm::validate(of_value({.range = lm::value_range{.to = 10.0}}), small_table()));
}
