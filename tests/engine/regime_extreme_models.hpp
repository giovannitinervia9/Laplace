// Models of tools/reference/engine_regime_extreme.py: K-state Poisson hidden Markov chains (K = 2, 3) with
// intercept-only state means exp(b_k + r_s), uniform initial law, and constant transition coordinates gamma.
#pragma once

#include "recursion_reference_checks.hpp"
#include "regime_k_common.hpp"

#include <algorithm>
#include <string>
#include <vector>

namespace regime_extreme_test {

namespace le = laplace::engine;
using namespace recursion_reference;

inline constexpr const char* reference_file = "engine_regime_extreme.csv";

// K-state Poisson chain (K = 2 or 3) on engine_regime_extreme_data.csv: coordinates b_0 .. b_{K-1},
// gamma (K * (K - 1) moves at slots K + e), then r_s (one per series).
inline le::row_model_spec extreme_spec(int K, bool union_route) {
  const regime_k_test::regime_data d = regime_k_test::read_data("engine_regime_extreme_data.csv");
  const int n = static_cast<int>(d.y.size()), S = K - 1;
  int n_series = 0;
  for (int s : d.series) n_series = std::max(n_series, s + 1);
  const std::vector<double> one(n, 1.0);
  le::row_model_spec m;
  m.n_predictors = K + S;
  m.y = d.y;
  m.n_global = K + K * S;
  m.group = d.series, m.n_groups = n_series, m.group_width = 1;
  for (int k = 0; k < K; ++k) m.design.push_back(le::design_column(k, one, k));
  for (int k = 0; k < K; ++k) m.design.push_back(le::design_group_effect(m, k, one, 0));
  for (int k = 0; k < K; ++k) m.nodes.push_back(engine_test::link_node(k));  // values K + S + k
  if (K == 2) m.distrib_instance = le::make_row_distrib_instance(regime_test::poisson_mixture{});
  else m.distrib_instance = le::make_row_distrib_instance(regime_k_test::poisson_mixture3{});
  m.param_value.clear();
  for (int k = 0; k < K; ++k) m.param_value.push_back(K + S + k);  // the means
  for (int k = 0; k < S; ++k) m.param_value.push_back(K + k);      // the log-ratio coordinates, fed by the state
  m.reduction.kind = le::row_reduction_kind::recursion;
  auto& r = m.reduction.recursion;
  r.series = d.series;
  r.order = d.t;
  r.step = static_cast<int>(le::recursion_step_kind::regime);
  r.state_predictor = K;
  for (int k = 0; k < S; ++k) r.filtered_predictors.push_back(K + k);
  for (int e = 0; e < K * S; ++e) r.step_slot.push_back(K + e);
  r.force_union = union_route;
  return m;
}

// Symmetric two-state Poisson chain (regime2) on engine_regime_extreme_data.csv: 4 predictors (log mu_0, log mu_1,
// state, gamma) and coordinates b_0, b_1, gamma, then r_s (one per series).
inline le::row_model_spec extreme_scalar_spec(bool union_route) {
  const regime_k_test::regime_data d = regime_k_test::read_data("engine_regime_extreme_data.csv");
  const int n = static_cast<int>(d.y.size());
  int n_series = 0;
  for (int s : d.series) n_series = std::max(n_series, s + 1);
  const std::vector<double> one(n, 1.0);
  le::row_model_spec m;
  m.n_predictors = 4;
  m.y = d.y;
  m.n_global = 3;
  m.group = d.series, m.n_groups = n_series, m.group_width = 1;
  m.design = {le::design_column(0, one, 0), le::design_column(1, one, 1), le::design_column(3, one, 2)};
  m.design.push_back(le::design_group_effect(m, 0, one, 0));
  m.design.push_back(le::design_group_effect(m, 1, one, 0));
  m.nodes = {engine_test::link_node(0), engine_test::link_node(1)};  // values 4, 5
  m.distrib_instance = le::make_row_distrib_instance(regime_test::poisson_mixture{});
  m.param_value = {4, 5, 2};  // mu_0, mu_1, the log-ratio coordinate fed by the state's predictor
  m.reduction.kind = le::row_reduction_kind::recursion;
  auto& r = m.reduction.recursion;
  r.series = d.series;
  r.order = d.t;
  r.step = static_cast<int>(le::recursion_step_kind::regime2);
  r.state_predictor = 2;
  r.step_value = {3, 3};  // gamma_0 = gamma_1: a symmetric chain
  r.force_union = union_route;
  return m;
}

}  // namespace regime_extreme_test
