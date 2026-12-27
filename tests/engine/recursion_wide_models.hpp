// The models of tools/reference/engine_recursive_wide.py: vector-route recursions with 5 or 6 linear predictors
// (Student t gas_pq and gas_joint with formula locations, and a two-state Poisson hidden Markov chain).
#pragma once

#include "recursion_reference_checks.hpp"
#include "regime_k_common.hpp"

#include <algorithm>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace recursion_wide_test {

namespace le = laplace::engine;
namespace ld = laplace::distrib;
using namespace engine_test;
using namespace recursion_reference;

inline constexpr const char* reference_file = "engine_recursive_wide.csv";

inline std::pair<std::vector<double>, std::vector<double>> read_score_covariates() {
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
  return {z, w};
}

// gas_pq(1, 1) with Student t and 6 linear predictors: mu = A (1 + exp(h) exp(-(t - m) / exp(s)))^(-exp(-h)),
// sigma = exp(e4), nu = exp(e5). Coordinates: b0, b1, b2, b3, b4, c4, b5, kappa, xi, r_0, r_1.
inline le::row_model_spec gaspq_wide_spec(double d, bool crossed) {
  const le::row_model_spec data = gaspq_reference_spec("p1q1_free", d);
  const auto [z, w] = read_score_covariates();
  const std::vector<double> one(z.size(), 1.0);
  le::row_model_spec s;
  s.n_predictors = 6;
  s.y = data.y;
  s.n_global = 9;
  s.group = data.reduction.recursion.series;
  s.n_groups = *std::max_element(s.group.begin(), s.group.end()) + 1;
  s.group_width = 1;
  s.design = {le::design_column(0, one, 0), le::design_column(1, one, 1), le::design_column(2, one, 2),
              le::design_column(3, one, 3), le::design_column(4, one, 4), le::design_column(4, w, 5),
              le::design_column(5, one, 6)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.nodes = {link_node(4), link_node(5)};  // values 6 and 7
  s.data_column = {z};
  const int location = le::add_formula_node(
      s, "A * (1 + exp(h) * exp(-(t - m) / exp(s)))^(-exp(-h))", {{"A", 0}, {"m", 1}, {"s", 2}, {"h", 3}}, {{"t", 0}});
  s.param_value = {location, 6, 7};
  s.distrib_instance = le::make_row_distrib_instance(ld::student_t1_distrib{0, 1, 5});
  s.reduction.kind = le::row_reduction_kind::recursion;
  auto& r = s.reduction.recursion;
  r.series = data.reduction.recursion.series;
  r.order = data.reduction.recursion.order;
  r.step = static_cast<int>(le::recursion_step_kind::gas_pq);
  r.state_predictor = 0;
  r.score_lags = 1;
  r.state_lags = 1;
  r.step_slot = {7, 8};
  r.start = le::row_recursion_start::stationary;
  r.score_power = d;
  r.force_union = crossed;
  return s;
}

// gas_joint with Student t and 5 linear predictors: mu = A * plogis((t - m) / exp(s)), sigma = exp(e3), nu = exp(e4),
// two filtered levels on predictors 0 and 3. Coordinates: b0, b1, b2, b3, b4, a00, p0, a11, p1, a01, r_0, r_1.
inline le::row_model_spec joint_wide_spec(double d, bool crossed) {
  const le::row_model_spec data = gaspq_reference_spec("p1q1_free", d);
  const auto [z, w] = read_score_covariates();
  (void)w;
  const std::vector<double> one(z.size(), 1.0);
  le::row_model_spec s;
  s.n_predictors = 5;
  s.y = data.y;
  s.n_global = 10;
  s.group = data.reduction.recursion.series;
  s.n_groups = *std::max_element(s.group.begin(), s.group.end()) + 1;
  s.group_width = 1;
  s.design = {le::design_column(0, one, 0), le::design_column(1, one, 1), le::design_column(2, one, 2),
              le::design_column(3, one, 3), le::design_column(4, one, 4)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.nodes = {link_node(3), link_node(4)};  // values 5 and 6
  s.data_column = {z};
  const int location =
      le::add_formula_node(s, "A * plogis((t - m) / exp(s))", {{"A", 0}, {"m", 1}, {"s", 2}}, {{"t", 0}});
  s.param_value = {location, 5, 6};
  s.distrib_instance = le::make_row_distrib_instance(ld::student_t1_distrib{0, 1, 5});
  s.reduction.kind = le::row_reduction_kind::recursion;
  auto& r = s.reduction.recursion;
  r.series = data.reduction.recursion.series;
  r.order = data.reduction.recursion.order;
  r.step = static_cast<int>(le::recursion_step_kind::gas_joint);
  r.state_predictor = 0;
  r.filtered_predictors = {0, 3};
  constexpr auto lvl = le::row_recursion_source::level;
  constexpr auto scr = le::row_recursion_source::score;
  r.terms = {{0, scr, 0, 1, 5}, {0, lvl, 0, 1, 6}, {1, scr, 1, 1, 7}, {1, lvl, 1, 1, 8}, {0, scr, 1, 1, 9}};
  r.start = le::row_recursion_start::stationary;
  r.score_power = d;
  r.force_union = crossed;
  return s;
}

// Two-state Poisson hidden Markov chain with 5 linear predictors: two formula means exp(a) * plogis(t - m) and the
// state on predictor 4. Coordinates: b0, b1, b2, b3, g01, g10, r_0, r_1, r_2.
inline le::row_model_spec regime_wide_spec(bool crossed) {
  const regime_k_test::regime_data d = regime_k_test::read_data("engine_regime_inner_data.csv");
  const std::vector<double> one(d.y.size(), 1.0);
  le::row_model_spec s;
  s.n_predictors = 5;
  s.y = d.y;
  s.n_global = 6;
  s.group = d.series;
  s.n_groups = *std::max_element(s.group.begin(), s.group.end()) + 1;
  s.group_width = 1;
  s.design = {le::design_column(0, one, 0), le::design_column(1, one, 1), le::design_column(2, one, 2),
              le::design_column(3, one, 3)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.design.push_back(le::design_group_effect(s, 2, one, 0));
  s.data_column = {d.x};
  const int first = le::add_formula_node(s, "exp(a) * plogis(t - m)", {{"a", 0}, {"m", 1}}, {{"t", 0}});
  const int second = le::add_formula_node(s, "exp(a) * plogis(t - m)", {{"a", 2}, {"m", 3}}, {{"t", 0}});
  s.param_value = {first, second, 4};
  s.distrib_instance = le::make_row_distrib_instance(regime_test::poisson_mixture{});
  s.reduction.kind = le::row_reduction_kind::recursion;
  auto& r = s.reduction.recursion;
  r.series = d.series;
  r.order = d.t;
  r.step = static_cast<int>(le::recursion_step_kind::regime);
  r.state_predictor = 4;
  r.filtered_predictors = {4};
  r.step_slot = {4, 5};
  r.force_union = crossed;
  return s;
}

}  // namespace recursion_wide_test
