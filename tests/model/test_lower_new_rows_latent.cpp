// lower_new_rows() for laws with components: the rows of the fit give its design, and a chain of hidden states is refused.
#include <doctest/doctest.h>

#include "new_rows_common.hpp"

using namespace new_rows_test;

namespace {

lm::model_description counts(const lm::distrib_description& law, bool effects) {
  lm::model_description m = with_law("count", law);
  const lm::term_sum line = lm::intercept_term() + lm::linear_term("x");
  m.parameter("mu").per_component() = effects ? line + m.value("u", lm::random_term("g")) : line;
  return m;
}

lm::distrib_description poisson() { return lm::named_distrib("poisson"); }

}  // namespace

TEST_CASE("new rows: mixtures and latent classes") {
  for (const bool effects : {false, true}) {
    CAPTURE(effects);
    auto m = counts(poisson().mixture(2), effects);
    m.component_weight() = lm::intercept_term() + lm::linear_term("z");
    check_rows_of_fit(m);
    check_rows_of_fit(counts(poisson().latent_classes(2, {.by = "g"}), effects));
  }
}

TEST_CASE("new rows: a new level of the grouping of the latent classes") {
  for (const bool effects : {false, true}) {
    CAPTURE(effects);
    const auto m = counts(poisson().latent_classes(2, {.by = "g"}), effects);
    const auto fit = lowered(m, fit_table());
    lm::data_table t;
    t.add_column("x", numbers{2.0, 3.0});
    t.add_factor("g", codes{0, 1}, labels{"b", "new"});
    check_new_refused(code::unknown_label,
                      "the level `new` of `g` in row 2 is not a level of `g` in the fit. Predict with `new_levels = at_zero` "
                      "to take its effects at zero",
                      {.column = "g", .level = "new", .row = 2}, [&] { lm::lower_new_rows(m, fit, t, all_of(t)); });
    const auto rows = lm::lower_new_rows(m, fit, t, all_of(t), lm::new_level_rule::at_zero);
    check_records(rows, fit);
    CHECK(rows.spec.group == codes{1, 0});
    // the lines at x = 3 and the constant of the weight, without effects of a level
    const std::size_t N = fit.coordinates.size();
    numbers expected(3 * N, 0.0);
    expected[0] = 1.0, expected[1] = 3.0, expected[N + 2] = 1.0, expected[N + 3] = 3.0, expected[2 * N + 4] = 1.0;
    CHECK(dense_row(rows, 1) == expected);
    CHECK_NOTHROW(le::build_row_model(rows.spec, 3));
  }
}

TEST_CASE("new rows: hidden states are refused") {
  auto table = fit_table();
  table.add_column("time", numbers{1, 2, 3, 4, 5, 6, 7, 8});
  const auto m = counts(poisson().hidden_states(2, {.order = "time"}), false);
  const auto fit = lowered(m, table);
  check_new_refused(code::unsupported_combination,
                    "new rows of a model with hidden states: their state depends on the rows before them, and it is not computed "
                    "in this version",
                    {}, [&] { lm::lower_new_rows(m, fit, table, all_of(table)); });
}
