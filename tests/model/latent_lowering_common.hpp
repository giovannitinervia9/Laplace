// Shared by the tests of the lowering of laws with components: the table of a specification written by hand, and what
// changes in one when a description says the same model with its parameters in the order of the law.
#pragma once

#include "recursion_lowering_common.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace lower_test {

// y, the grouping `g` of a hand-written model, and the column of its coefficient `x` under that name
inline lm::data_table table_of(const le::row_model_spec& s, int x) {
  lm::data_table t;
  t.add_column("y", s.y);
  labels levels;
  for (int g = 0; g < s.n_groups; ++g) levels.push_back("level " + std::to_string(g));
  t.add_factor("g", s.group, levels);
  for (const le::design_entries& d : s.design)
    if (d.width == 1 && std::ranges::all_of(d.coefficient, [&](int c) { return c == x; })) t.add_column("x", d.value);
  return t;
}

// Predictor `p` becomes `place[p]`, coordinate `j` without a grouping `coordinate[j]`, and the design follows the
// predictors, the effects of the grouping last.
inline void reorder(le::row_model_spec& s, const std::vector<int>& place, const std::vector<int>& coordinate) {
  REQUIRE(static_cast<int>(place.size()) == s.n_predictors);
  renumber(s, coordinate);
  const auto move = [&](int& v) {
    if (v < s.n_predictors) v = place[static_cast<std::size_t>(v)];
  };
  for (le::design_entries& d : s.design) move(d.predictor);
  for (le::pointwise_node& n : s.nodes) move(n.input[0]);
  std::ranges::for_each(s.param_value, move);
  std::ranges::stable_sort(s.design, {}, [&](const le::design_entries& d) {
    return std::pair(d.coefficient.front() >= s.n_global, d.predictor);
  });
}

// the model of the engine is the hand-written one, whose law is compiled, and the engine takes it
inline void check_same_model(const lm::lowered_model& m, le::row_model_spec expected) {
  expected.distrib_instance = {};
  check_same_spec(m.spec, expected);
  check_same_recursion(m.spec, expected);
  CHECK_NOTHROW(le::build_row_model(m.spec, static_cast<int>(m.spec.param_value.size())));
}

// 1 + x with coefficients for each component, and effects of `g` that all of them share
inline lm::model_description shared_effects(const lm::distrib_description& law, bool slope = true) {
  lm::model_description m;
  m.response("y", law);
  const lm::term_sum u = m.value("u", lm::random_term("g"));
  m.parameter("mu").per_component() =
      slope ? lm::intercept_term() + lm::linear_term("x") + u : lm::intercept_term() + u;
  return m;
}

// "name component to" of every parameter
inline labels parameter_lines(const lm::lowered_model& m) {
  labels lines;
  for (const lm::lowered_parameter& p : m.parameters)
    lines.push_back(p.name + " " + std::to_string(p.component) + " " + std::to_string(p.to));
  return lines;
}

}  // namespace lower_test
