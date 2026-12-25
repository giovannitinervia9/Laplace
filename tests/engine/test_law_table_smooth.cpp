// The table of operations against its list on models with one and with two smooths of a moving value, and the refusal of
// such a model, by name, by a table built on a plain list.
#include "law_table_common.hpp"
#include "multi_smooth_models.hpp"

namespace {
using namespace law_table_test;
using engine_test::engine_distribs;
using engine_test::engine_smooth_distribs;

law_case smooth_case(const std::string& name) {
  const auto mm = multi_smooth_test::make_model(name, 300, 8, 21u);
  constexpr int J = multi_smooth_test::smooth_dimension;
  law_case c;
  c.name = name;
  c.model = le::build_row_model(mm.spec, 2);
  le::attach_law(c.model, le::law_operations_on<engine_smooth_distribs>());
  // the penalties of test_multi_smooth_criterion.cpp
  std::vector<double> P(J * J, 0.0);
  for (int j = 0; j < J; ++j) P[j + J * j] = 0.05;
  for (int j = 0; j + 2 < J; ++j) {
    const double d[3] = {1.0, -2.0, 1.0};
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) P[(j + a) + J * (j + b)] += d[a] * d[b];
  }
  c.u0 = {-1.0};
  c.penalties = {engine_test::group_gaussian_prior(mm.spec, 0, 0, 1.0)};
  c.hyperparameters = {{engine_test::log_link()}};
  for (std::size_t s = 0; s < mm.spec.smooths.size(); ++s) {
    c.u0.push_back(0.5 + 0.4 * static_cast<double>(s));
    c.penalties.push_back(
        engine_test::smooth_prior(mm.spec.smooths[s].coefficient_first, J, P, 1 + static_cast<int>(s), c.u0.back()));
    c.hyperparameters.push_back({});
  }
  c.fixed = {0, 1};
  c.x0 = padded(mm.x0, c.model);
  return c;
}
}  // namespace

TEST_CASE("engine law table: smooths of a moving value, the table equals the list") {
  for (const char* name : {"one", "two"}) {
    const law_case c = smooth_case(name);
    compare_rows<engine_smooth_distribs>(c);
    compare_start<engine_smooth_distribs>(c);
    compare_criterion<engine_smooth_distribs>(c);
  }
}

TEST_CASE("engine law table: a smooth on a table of a plain list is refused by name") {
  law_case c = smooth_case("one");
  le::attach_law(c.model, le::law_operations_on<engine_distribs>());
  const std::string text =
      ": the model needs a smooth of a value, which is not compiled for its law (law 0 of the table, compiled for: plain rows, a third cumulant); attach "
      "law_operations_on() with a smooth_distrib_list, alone or joined with other lists";
  check_uncompiled("rows", rows<le::law_table>(c, le::row_quantity::value), "assemble_row_model" + text);
  check_uncompiled("values of the units", unit_values<le::law_table>(c), "row_model_unit_law_values" + text);
  check_uncompiled("start", start<le::law_table>(c), "row_model_start_value" + text);
  check_uncompiled("criterion", criterion<le::law_table>(c, {}), "row model" + text);
}
