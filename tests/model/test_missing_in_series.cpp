// A row without a response inside a series: what validate() refuses or keeps, how the lowering marks it, and how the text
// of a description holds the option.
#include <doctest/doctest.h>

#include <laplace/model/model_plan.hpp>

#include "lower_common.hpp"

#include <cmath>
#include <limits>

using namespace lower_test;
using validate_test::check_error;

namespace {

constexpr double missing = std::numeric_limits<double>::quiet_NaN();

lm::data_table gaps(numbers y) {
  lm::data_table t = small_table();
  t.remove_column("y");
  t.add_column("y", std::move(y));
  return t;
}

lm::model_description driven(bool keep) {
  return gaussian(lm::intercept_term() + lm::score_driven_term({.order = "x", .zero_score_if_missing = keep}));
}

lm::model_description declared(bool keep) {
  lm::model_description m = gaussian(lm::intercept_term());
  const lm::recursion_handle g = m.score_driven("f", {.order = "x", .zero_score_if_missing = keep});
  m.parameter("mu") = lm::intercept_term() + g["mu"];
  g.level("mu");
  return m;
}

lm::model_description chain() {
  lm::model_description m;
  m.response("y", lm::named_distrib("gaussian1").hidden_states(2, {.order = "x"}));
  m.parameter("mu").per_component() = lm::intercept_term();
  return m;
}

}  // namespace

TEST_CASE("missing in a series: a recursion refuses it, and names the rows and the option") {
  const lm::data_table t = gaps({1.5, missing, 0.5, 3.0, missing, 1.0});
  const std::string refused =
      "column `y` has a missing value at row 2 (2 rows with missing values in this column). Write "
      "`zero_score_if_missing` in the recursion, which keeps these rows with a score of 0: a convention, not the exact "
      "likelihood";
  const std::string dropped =
      "a value is missing at row 2 (2 such rows), which lies inside a series ordered by `x`: dropping it would join two "
      "rows that do not follow each other. Give the missing values, or cut the series there; a missing response can also "
      "be kept, with `zero_score_if_missing` in the recursion";
  for (const lm::model_description& m : {driven(false), declared(false)}) {
    check_error(m, t, code::missing_value, refused);
    check_error(m, t, code::missing_value, dropped, lm::missing_rule::drop_rows);
  }
}

TEST_CASE("missing in a series: the rows kept") {
  const lm::data_table t = gaps({1.5, missing, 0.5, 3.0, missing, 1.0});
  const std::vector<std::int64_t> all{0, 1, 2, 3, 4, 5};
  for (const lm::model_description& m : {driven(true), declared(true), chain()})
    for (const lm::missing_rule rule : {lm::missing_rule::refuse, lm::missing_rule::drop_rows})
      CHECK(lm::validate(m, t, rule) == all);

  // A missing response at the end of a series can be dropped without leaving a gap inside it.
  const lm::data_table end_gap = gaps({1.5, 2.0, 0.5, 3.0, 2.5, missing});
  const std::vector<std::int64_t> five{0, 1, 2, 3, 4};
  for (const lm::model_description& m : {driven(false), declared(false)})
    CHECK(lm::validate(m, end_gap, lm::missing_rule::drop_rows) == five);
}

TEST_CASE("missing in a series: what is still refused") {
  const lm::data_table t = gaps({1.5, missing, 0.5, 3.0, missing, 1.0});
  lm::data_table with_w = t;
  with_w.add_column("w", numbers{1, 2, missing, 4, 5, 6});

  const lm::model_description driven_w =
      gaussian(lm::intercept_term() + lm::linear_term("w") +
               lm::score_driven_term({.order = "x", .zero_score_if_missing = true}));
  lm::model_description chain_w = chain();
  chain_w.parameter("mu").per_component() = lm::intercept_term() + lm::linear_term("w");

  const std::string w_error =
      "column `w` has a missing value at row 3 (1 row with missing values in this column). Remove the rows with missing "
      "values, or fit with `missing = drop_rows`";
  for (const lm::model_description& m : {driven_w, chain_w}) {
    const lm::model_error_place place = check_error(m, with_w, code::missing_value, w_error);
    CHECK(place.column == "w");
    CHECK(place.row == 3);
  }

  // No row has a response at all.
  const lm::data_table none = gaps(numbers(6, missing));
  for (const lm::model_description& m : {driven(true), chain()})
    check_error(m, none, code::missing_value, "response: no row has a response");

  // An interval response with one end missing alone at row 4, and both missing at row 2.
  lm::data_table interval_data = gaps({1.0, missing, 2.0, 3.0, 4.0, 5.0});
  interval_data.remove_column("y2");
  interval_data.add_column("y2", numbers{2.0, missing, 3.0, missing, 5.0, 6.0});
  lm::model_description interval_chain;
  interval_chain.response(lm::interval_response("y", "y2"),
                          lm::named_distrib("gaussian1").hidden_states(2, {.order = "x"}));
  interval_chain.parameter("mu").per_component() = lm::intercept_term();

  check_error(interval_chain, interval_data, code::missing_value,
              "response: one of the two columns of the response is missing at row 4. Give both, or neither for a row "
              "without a response");
  try {
    (void)lm::validate(interval_chain, interval_data, lm::missing_rule::drop_rows);
    FAIL("expected a refusal for a half-missing interval inside the series");
  } catch (const lm::model_validation_error& e) {
    CHECK(e.code() == code::missing_value);
    CHECK(std::string(e.what()).find("a value is missing at row 4") == 0);
  }
}

TEST_CASE("missing in a series: the lowering marks the rows") {
  const lm::data_table t = gaps({1.5, missing, 0.5, 3.0, missing, 1.0});
  const codes expected{0, 1, 0, 0, 1, 0};
  for (const lm::model_description& m : {driven(true), declared(true), chain()}) {
    const lm::lowered_model l = lowered(m, t);
    CHECK(l.spec.reduction.recursion.no_response == expected);
    REQUIRE(l.spec.y.size() == expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) CHECK(std::isnan(l.spec.y[i]) == (expected[i] == 1));
  }

  // With every response present, no_response is empty and the option leaves the specification unchanged.
  const lm::lowered_model keep = lowered(driven(true));
  const lm::lowered_model refuse = lowered(driven(false));
  CHECK(keep.spec.reduction.recursion.no_response.empty());
  check_same_spec(keep.spec, refuse.spec);
}

TEST_CASE("missing in a series: the option in the text of a description") {
  for (const lm::model_description& m : {driven(true), declared(true)}) {
    const std::string text = lm::description_text(m);
    CHECK(lm::description_from_text(text) == m);
    CHECK(text.find("zero_score_if_missing") != std::string::npos);
  }
  for (const lm::model_description& m : {driven(false), declared(false)})
    CHECK(lm::description_text(m).find("zero_score_if_missing") == std::string::npos);
}
