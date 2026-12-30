// The models of tools/reference/engine_recursive_value.py: gas_pq and gas_joint recursions whose step coefficients are
// values of the model (row_recursion::step_value).
#pragma once

#include "recursion_coef_models.hpp"

#include <vector>

namespace recursion_value_test {

using namespace recursion_coef_test;

inline constexpr const char* value_reference_file = "engine_recursive_value.csv";

// column c (0 z, 1 w) of the two-series data
inline std::vector<double> data_column(int c) {
  const std::vector<double> both = data_covariates();
  std::vector<double> a(both.size() / 2);
  for (std::size_t i = 0; i < a.size(); ++i) a[i] = both[2 * i + static_cast<std::size_t>(c)];
  return a;
}

inline le::pointwise_node link_of(int value, const laplace::bijector::scalar_bijector& link) {
  le::pointwise_node node;
  node.kind = le::pointwise_node_kind::link;
  node.input[0] = value;
  node.link = link;
  return node;
}
inline laplace::bijector::scalar_bijector atanh_map() {
  return laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::atanh};
}

// gas_pq(2, 2): kappa_1 = exp(predictor 2), xi_1 = tanh(predictor 3), kappa_2 and xi_2 on slots
inline le::row_model_spec pq_value_spec(double d, bool crossed) {
  le::row_model_spec s = gaspq_reference_spec("p2q1_free", d, crossed);
  const std::vector<double> z = data_column(0), w = data_column(1), one(z.size(), 1.0);
  s.n_predictors = 4;
  s.n_global = 10;
  s.group = s.reduction.recursion.series;
  s.n_groups = 2;
  s.group_width = 1;
  s.design.push_back(le::design_column(2, one, 4));
  s.design.push_back(le::design_column(2, w, 5));
  s.design.push_back(le::design_column(3, one, 6));
  s.design.push_back(le::design_column(3, z, 7));
  s.nodes = {link_of(1, log_link()), link_of(2, log_link()), link_of(3, atanh_map())};  // values 4, 5, 6
  s.param_value = {0, 4};
  auto& r = s.reduction.recursion;
  r.score_lags = r.state_lags = 2;
  r.step_slot = {-1, 8, -1, 9};
  r.step_value = {5, -1, 6, -1};
  r.start_slot = 10;
  return s;
}

// gas_joint with two levels: the persistence of level 0 is tanh of the predictor of the location, which holds the
// level, the cross term of lag 2 is exp(predictor 2), the score coefficient of level 1 has an explanatory variable
inline le::row_model_spec joint_value_spec(bool crossed) {
  le::row_model_spec s = joint_reference_spec("j1_cross_stationary", crossed);
  constexpr auto lvl = le::row_recursion_source::level;
  constexpr auto scr = le::row_recursion_source::score;
  const std::vector<double> w = data_column(1), one(w.size(), 1.0);
  s.n_predictors = 3;
  s.n_global = 10;
  s.design.push_back(le::design_column(2, one, 4));
  s.design.push_back(le::design_column(2, w, 5));
  s.nodes = {link_of(1, log_link()), link_of(0, atanh_map()), link_of(2, log_link())};  // values 3, 4, 5
  s.param_value = {0, 3};
  auto& r = s.reduction.recursion;
  r.terms = {{0, scr, 0, 1, 6}, {0, lvl, 0, 1, -1}, {1, scr, 1, 1, 7}, {1, lvl, 1, 1, 9}, {0, scr, 1, 2, -1}};
  r.step_value = {-1, 4, -1, -1, 5};
  r.n_coefficient_covariates = 2;
  r.coefficient_covariates = data_covariates();
  r.coefficient_terms = {{2, 1, 8}};
  return s;
}

// A gas model as gas_pq(1, 1), whose two coefficients are the same values
inline le::row_model_spec gas_as_gas_pq(le::row_model_spec s) {
  auto& r = s.reduction.recursion;
  r.step = 1;
  r.score_lags = r.state_lags = 1;
  r.step_slot = {-1, -1};
  return s;
}

}  // namespace recursion_value_test
