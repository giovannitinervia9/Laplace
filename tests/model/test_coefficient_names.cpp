// coefficient_names() on linear, crossed-effects and smooth-of-value models.
#include <doctest/doctest.h>

#include "../../src/model/coefficient_names.hpp"
#include "model_tables.hpp"

#include <laplace/model/plain_lowering.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace {

namespace lm = laplace::model;
namespace lt = laplace::model::detail_tables;
using texts = std::vector<std::string>;

// every row, and no smooth with its free part on the criterion
const lm::model_plan eight_rows = [] {
  lm::model_plan p;
  p.rows = {0, 1, 2, 3, 4, 5, 6, 7};
  return p;
}();

texts column_names(const lm::result_table& table) {
  texts out;
  out.reserve(table.columns().size());
  for (const lm::result_column& c : table.columns()) out.push_back(c.name);
  return out;
}

#ifdef LAPLACE_TEST_HAS_FORMULA
lm::model_description smooth_of_with_range(std::optional<lm::value_range> range) {
  lm::model_description model = model_description_test::smooth_of_predictor();
  for (lm::model_term& term : model.content().parameters.at("sigma").equation.terms->terms) {
    if (auto* smooth = std::get_if<lm::smooth_of_content>(&term.content)) smooth->options.range = range;
  }
  return model;
}
#endif

}  // namespace

TEST_CASE("coefficient_names: linear_regression") {
  const lm::result_table table = lt::coefficient_names(model_description_test::linear_regression(),
                                                       model_tables::table_of("linear_regression"), eight_rows);
  CHECK(column_names(table) == texts{"equation", "term", "label"});
  CHECK(table.text("equation") == texts{"mu", "mu", "mu", "sigma"});
  CHECK(table.text("term") == texts{"intercept", "linear(x1, x2)", "linear(x1, x2)", "intercept"});
  CHECK(table.text("label") == texts{"intercept", "x1", "x2", "intercept"});
}

TEST_CASE("coefficient_names: crossed_effects") {
  const lm::result_table table = lt::coefficient_names(model_description_test::crossed_effects(),
                                                       model_tables::table_of("crossed_effects"), eight_rows);
  CHECK(column_names(table) == texts{"equation", "term", "label"});
  CHECK(table.text("equation") == texts{"mu", "sigma", "mu", "mu", "mu", "mu", "mu", "mu"});
  CHECK(table.text("term") == texts{"intercept", "intercept", "random(plate)", "random(plate)", "random(plate)",
                                    "random(plate)", "random(sample)", "random(sample)"});
  CHECK(table.text("label") ==
        texts{"intercept", "intercept", "plate[a]", "plate[b]", "plate[c]", "plate[d]", "sample[A]", "sample[B]"});
}

#ifdef LAPLACE_TEST_HAS_FORMULA
TEST_CASE("coefficient_names: smooth_of_predictor without range") {
  const lm::data_table data = model_tables::table_of("smooth_of_predictor");
  const lm::model_description without_range = smooth_of_with_range(std::nullopt);
  const lm::model_description unit_range = smooth_of_with_range(lm::value_range{0.0, 1.0});
  const lm::model_description wide_range = smooth_of_with_range(lm::value_range{-5.0, 5.0});

  const lm::result_table t0 = lt::coefficient_names(without_range, data, eight_rows);
  const lm::result_table t1 = lt::coefficient_names(unit_range, data, eight_rows);
  const lm::result_table t2 = lt::coefficient_names(wide_range, data, eight_rows);

  CHECK(column_names(t0) == texts{"equation", "term", "label"});
  CHECK(t0.row_count() > 0);
  CHECK(t0.columns() == t1.columns());
  CHECK(t0.columns() == t2.columns());

  CHECK(model_description_test::refusal([&] { lm::lower_plain_model(without_range, data, eight_rows.rows); }) ==
        lm::model_error_code::missing_statement);
}
#endif
