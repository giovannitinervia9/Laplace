// Hidden Markov chains with explanatory variables and random effects on their transitions
// (row_recursion::coefficient_terms): the model regime of tools/reference/engine_recursive_coef.py and a chain of two
// states written with coefficient terms and with predictors.
#pragma once

#include "recursion_coef_models.hpp"
#include "regime_k_common.hpp"

#include <utility>
#include <vector>

namespace recursion_coef_test {

// Three states: x on gamma_01 and gamma_12, a random effect per series on gamma_21. Coordinates b (6), gamma (6),
// d1, d2, then (r_s, h_s) per series.
inline le::row_model_spec regime3_coef_spec(bool crossed) {
  const regime_k_test::regime_data d = regime_k_test::read_data("engine_regime_k3_inner_data.csv");
  le::row_model_spec s = regime_k_test::regime_k_spec(3, d);
  s.n_global = 14;
  s.group_width = 2;
  const std::vector<double> one(d.y.size(), 1.0);
  s.design.resize(6);
  for (int k = 0; k < 3; ++k) s.design.push_back(le::design_group_effect(s, k, one, 0));
  auto& r = s.reduction.recursion;
  r.force_union = crossed;
  r.n_coefficient_covariates = 1;
  r.coefficient_covariates = d.x;
  r.coefficient_terms = {{0, 0, 12}, {3, 0, 13}, {5, -1, 15}};
  return s;
}

// Two states, both transitions gamma + d x + h_s: the vector route with coefficient terms that share their slots, and
// regime2 with one predictor on both. Coordinates b00, b01, b10, b11, gamma, d, then (r_s, h_s) per series.
inline std::pair<le::row_model_spec, le::row_model_spec> regime2_twin_specs() {
  const regime_k_test::regime_data d = regime_k_test::read_data("engine_regime_inner_data.csv");
  const std::vector<double> one(d.y.size(), 1.0);
  le::row_model_spec v = regime_k_test::regime2_vector_spec();
  le::row_model_spec g = regime_test::regime_spec(d.series, d.t, d.x, d.y);
  for (le::row_model_spec* s : {&v, &g}) {
    s->n_global = 6;
    s->group_width = 2;
    s->design.resize(4);
    s->design.push_back(le::design_group_effect(*s, 0, one, 0));
    s->design.push_back(le::design_group_effect(*s, 1, one, 0));
  }
  g.design.push_back(le::design_column(3, one, 4));
  g.design.push_back(le::design_column(3, d.x, 5));
  g.design.push_back(le::design_group_effect(g, 3, one, 1));
  auto& r = v.reduction.recursion;
  r.n_coefficient_covariates = 1;
  r.coefficient_covariates = d.x;
  r.coefficient_terms = {{0, 0, 5}, {1, 0, 5}, {0, -1, 7}, {1, -1, 7}};
  return {v, g};
}

}  // namespace recursion_coef_test
