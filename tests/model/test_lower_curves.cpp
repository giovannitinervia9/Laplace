// lower_plain_model() on the named curves, against the engine's own nodes for them.
#include <doctest/doctest.h>

#ifdef LAPLACE_TEST_HAS_FORMULA

#include "../engine/engine_models.hpp"
#include "lower_common.hpp"

#include <laplace/engine/nonlinear_models.hpp>

#include <cmath>
#include <string>
#include <vector>

using namespace lower_test;

namespace {

constexpr int n = 40;

// the specification of tests/engine/test_nonlinear_models_node.cpp
le::row_model_spec curve_spec(const le::nonlinear_model_entry& entry,
                              const std::vector<laplace::bijector::scalar_bijector>& links = {}) {
  numbers one(n, 1.0), t(n), w(n), y(n);
  for (int i = 0; i < n; ++i) t[i] = 0.15 * i, w[i] = std::sin(1.0 * i), y[i] = 1.0 + 0.1 * std::cos(3.0 * i);
  const int J = static_cast<int>(entry.parameters.size());
  le::row_model_spec s;
  s.n_predictors = J + 1;
  s.n_global = 2 * s.n_predictors;
  s.y = y;
  std::vector<int> values;
  for (int r = 0; r < s.n_predictors; ++r) {
    s.design.push_back(le::design_column(r, one, 2 * r));
    s.design.push_back(le::design_column(r, w, 2 * r + 1));
    if (r < J) values.push_back(r);
  }
  std::vector<int> columns = {0};
  s.data_column = {t};
  if (entry.data.size() == 2) s.data_column.push_back(t), s.data_column[0].assign(n, 4.0), columns.push_back(1);
  const int curve = le::add_nonlinear_model(s, entry.kind, values, columns, links);
  s.nodes.push_back(engine_test::link_node(J));
  s.param_value = {curve, s.n_predictors + static_cast<int>(s.nodes.size()) - 1};
  return s;
}

lm::data_table table_of(const le::row_model_spec& s) {
  lm::data_table t;
  t.add_column("y", s.y);
  t.add_column("dose", s.data_column[0]);
  if (s.data_column.size() > 1) t.add_column("time", s.data_column[1]);
  t.add_column("w", s.design[1].value);
  return t;
}

lm::model_description description(const std::string& curve, std::vector<lm::nonlinear_parameter> parameters,
                                  lm::column_list columns = "dose") {
  lm::model_description m = gaussian(lm::curve_term(curve, std::move(columns), std::move(parameters)));
  m.parameter("sigma") = lm::intercept_term() + lm::linear_term("w");
  return m;
}

}  // namespace

TEST_CASE("lowering: the named curves") {
  for (const le::nonlinear_model_entry& entry : le::nonlinear_model_table()) {
    CAPTURE(entry.name);
    // in another order than the curve's
    std::vector<lm::nonlinear_parameter> parameters;
    for (std::size_t j = entry.parameters.size(); j-- > 0;)
      parameters.push_back({entry.parameters[j].name, lm::intercept_term() + lm::linear_term("w")});
    const le::row_model_spec s = curve_spec(entry);
    const lm::column_list columns = entry.data.size() == 2 ? lm::column_list{"dose", "time"} : lm::column_list("dose");
    const auto m = lowered(description(entry.name, parameters, columns), table_of(s));
    check_same_spec(m.spec, s);
    CHECK_NOTHROW(le::build_row_model(m.spec, 2));
  }
}

TEST_CASE("lowering: links, starts and parameters of a curve that are not given") {
  const auto& entry = le::nonlinear_model(le::nonlinear_model_kind::hill);  // L, A, K, h; reads the logarithm of the column
  using map = laplace::bijector::scalar_bijector_map;
  const le::row_model_spec s = curve_spec(entry, {{map::identity}, {map::identity}, {map::sqrt}, {map::log}});
  const lm::term_sum line = lm::intercept_term() + lm::linear_term("w");
  auto m = lowered(description("hill", {{"L", line}, {"A", line}, {"K", line, lm::sqrt_map(), 2.0}, {"h", line}}), table_of(s));
  check_same_spec(m.spec, s);
  REQUIRE(m.nonlinear_terms.size() == 1);
  CHECK(m.nonlinear_terms[0].value == m.spec.param_value[0]);
  CHECK(m.nonlinear_terms[0].parameters ==
        std::vector<lm::lowered_nonlinear_parameter>{{"L", lm::identity_map(), 0, {}}, {"A", lm::identity_map(), 1, {}},
                                                     {"K", lm::sqrt_map(), 2, 2.0}, {"h", lm::log_map(), 3, {}}});

  m = lowered(description("hill", {{"A", line}}), table_of(s));
  CHECK(coordinate_lines(m) == labels{"mu.L | intercept | intercept", "mu.A | intercept | intercept", "mu.A | linear(w) | w",
                                      "mu.K | intercept | intercept", "mu.h | intercept | intercept",
                                      "sigma | intercept | intercept", "sigma | linear(w) | w"});
}

#endif
