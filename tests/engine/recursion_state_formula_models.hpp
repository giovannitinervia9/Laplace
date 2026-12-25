// The models of tools/reference/engine_recursive_state_formula.py: a filtered level that enters a formula of several
// inputs (Student t, nu = 5).
#pragma once

#include "recursion_reference_checks.hpp"

namespace state_formula_test {

namespace le = laplace::engine;
using namespace engine_test;
using namespace recursion_reference;

inline constexpr const char* reference_file = "engine_recursive_state_formula.csv";

// gas(1, 1): mu = a + exp(g) tanh(a) with a the filtered predictor, and a second formula, xi = 0.95 tanh(c), feeding
// the persistence. Coordinates b0, b1, g0, g1, kappa, c, then r_s.
inline le::row_model_spec gas_formula_spec(double d, bool crossed) {
  le::row_model_spec s = gas_reference_spec(false);
  const le::row_model_spec data = gaspq_reference_spec("p2q1_free", d);  // the data of the script
  s.y = data.y;
  s.group = data.group;
  s.reduction.recursion.series = data.reduction.recursion.series;
  s.reduction.recursion.order = data.reduction.recursion.order;
  std::vector<double> z, w;
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_score_data.csv");
  REQUIRE(f.good());
  std::string line;
  std::getline(f, line);
  while (std::getline(f, line)) {
    const auto c = detail::split_csv(line);
    if (c.size() < 5) continue;
    z.push_back(detail::parse_hex(c[2]));
    w.push_back(detail::parse_hex(c[3]));
  }
  const std::vector<double> one(z.size(), 1.0);
  s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
              le::design_column(1, w, 3),   le::design_column(2, one, 4), le::design_column(3, one, 5)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  const int mu = le::add_formula_node(s, "a + exp(g) * tanh(a)", {{"a", 0}, {"g", 1}});
  const int xi = le::add_formula_node(s, "0.95 * tanh(c)", {{"c", 3}});
  s.param_value = {mu, 4};
  s.reduction.recursion.step_value = {2, xi};
  s.reduction.recursion.score_power = d;
  s.reduction.recursion.force_union = crossed;
  return s;
}

// gas_joint with two levels, both read by one formula: mu = a + log(1 + exp(a - b)) / 2, sigma = exp(b).
inline le::row_model_spec joint_formula_spec(bool crossed) {
  le::row_model_spec s = joint_reference_spec("j1_cross_stationary", crossed);
  constexpr auto lvl = le::row_recursion_source::level;
  constexpr auto scr = le::row_recursion_source::score;
  s.n_global = 9;
  s.reduction.recursion.terms = {
      {0, scr, 0, 1, 4}, {0, lvl, 0, 1, 5}, {1, scr, 1, 1, 6}, {1, lvl, 1, 1, 7}, {0, scr, 1, 1, 8}};
  s.param_value[0] = le::add_formula_node(s, "a + log(1 + exp(a - b)) / 2", {{"a", 0}, {"b", 1}});
  return s;
}

}  // namespace state_formula_test
