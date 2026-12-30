// Shared models and host helpers for the tests of recursive row models (gas(1, 1) with Student t).
#pragma once

#include <laplace/bijector/scalar.hpp>
#include <laplace/distrib/fixed.hpp>
#include <laplace/distrib/gamma1.hpp>
#include <laplace/distrib/negbin2.hpp>
#include <laplace/distrib/poisson.hpp>
#include <laplace/distrib/skewnormal.hpp>
#include <laplace/distrib/student_t1.hpp>
#include <laplace/engine/row_kernels.hpp>

#include "engine_models.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifndef LAPLACE_REFERENCE_DIR
#error "LAPLACE_REFERENCE_DIR must point to tests/data/reference"
#endif

namespace engine_test {

namespace ld = laplace::distrib;

using held_student =
    decltype(ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0));
using recursive_distribs = le::recursive_distrib_list<held_student>;

namespace detail {

inline std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string token;
  while (std::getline(ss, token, ',')) out.push_back(token);
  return out;
}

inline double parse_hex(const std::string& s) { return std::strtod(s.c_str(), nullptr); }

inline std::vector<double> read_gas_reference_x0() {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_gas.csv");
  if (!f.good()) throw std::runtime_error("cannot read engine_recursive_gas.csv");
  std::string line;
  std::getline(f, line);
  std::vector<double> x0(8, 0.0);
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = split_csv(line);
    if (c[1] == "x0") x0[std::stoi(c[2])] = parse_hex(c[4]) + parse_hex(c[5]);
  }
  return x0;
}

}  // namespace detail

// Reference gas(1, 1) Student t (nu = 5) specification on the two-series dataset.
inline le::row_model_spec gas_reference_spec(bool atanh) {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_gas_data.csv");
  if (!f.good()) throw std::runtime_error("cannot read engine_recursive_gas_data.csv");
  std::string line;
  std::getline(f, line);
  std::vector<int> ser;
  std::vector<double> t, y, z, w;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = detail::split_csv(line);
    ser.push_back(std::stoi(c[0]));
    t.push_back(std::stod(c[1]));
    y.push_back(detail::parse_hex(c[2]));
    z.push_back(detail::parse_hex(c[3]));
    w.push_back(detail::parse_hex(c[4]));
  }
  const int n = static_cast<int>(y.size());
  const std::vector<double> one(n, 1.0);
  le::row_model_spec s;
  s.n_predictors = 4;
  s.y = y;
  s.n_global = 6;
  s.group = ser;
  s.n_groups = 2;
  s.group_width = 1;
  s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
              le::design_column(1, w, 3),   le::design_column(2, one, 4), le::design_column(3, one, 5)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  le::pointwise_node sig;
  sig.kind = le::pointwise_node_kind::link;
  sig.input[0] = 1;
  sig.link = log_link();
  s.nodes = {sig};  // value 4
  int xi = 3;
  if (atanh) {
    le::pointwise_node ch;
    ch.kind = le::pointwise_node_kind::link;
    ch.input[0] = 3;
    ch.link = laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::atanh};
    s.nodes.push_back(ch);  // value 5
    xi = 5;
  }
  s.param_value = {0, 4};
  s.distrib_instance = le::make_row_distrib_instance(
      ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0));
  s.reduction.kind = le::row_reduction_kind::recursion;
  s.reduction.recursion.series = ser;
  s.reduction.recursion.order = t;
  s.reduction.recursion.state_predictor = 0;
  s.reduction.recursion.step_value = {2, xi};
  return s;
}

// Simulated gas(1, 1) Student t (nu = 5) specification (atanh chart for xi when xi_atanh is true, identity otherwise).
// When truth is non-null, writes the true parameter vector (six globals, then u_g when group_effect is true).
inline le::row_model_spec gas_simulated_spec(int n_series, int T, bool group_effect, std::uint64_t seed,
                                             std::vector<double>* truth = nullptr, bool xi_atanh = true) {
  constexpr double b0 = 0.3;
  constexpr double b1 = -0.4;
  constexpr double g0 = -0.2;
  constexpr double g1 = 0.25;
  constexpr double kappa = 0.6;
  constexpr double xi = 0.7;

  rng r(seed);
  std::vector<double> u_group;
  if (group_effect) {
    u_group.resize(n_series);
    for (int g = 0; g < n_series; ++g) u_group[g] = 0.3 * r.norm();
  }
  if (truth != nullptr) {
    *truth = {b0, b1, g0, g1, kappa, xi_atanh ? std::atanh(xi) : xi};
    if (group_effect) truth->insert(truth->end(), u_group.begin(), u_group.end());
  }

  const int n = n_series * T;
  std::vector<int> ser;
  std::vector<double> ord, y, z, w;
  ser.reserve(n);
  ord.reserve(n);
  y.reserve(n);
  z.reserve(n);
  w.reserve(n);

  for (int s_idx = 0; s_idx < n_series; ++s_idx) {
    double f = 0.0;
    const double ug = group_effect ? u_group[s_idx] : 0.0;
    for (int t = 0; t < T; ++t) {
      const double zv = r.norm();
      const double wv = r.norm();
      const double mu = b0 + b1 * zv + ug + f;
      const double sigma = std::exp(g0 + g1 * wv);
      const double e = r.norm() / std::sqrt(2.0 * r.gamma(2.5) / 5.0);
      const double yv = mu + sigma * e;
      const double res = yv - mu;
      const double score = 6.0 * res / (5.0 * sigma * sigma + res * res);
      f = kappa * score + xi * f;
      ser.push_back(s_idx);
      ord.push_back(static_cast<double>(t));
      y.push_back(yv);
      z.push_back(zv);
      w.push_back(wv);
    }
  }

  const std::vector<double> one(n, 1.0);
  le::row_model_spec s;
  s.n_predictors = 4;
  s.y = y;
  s.n_global = 6;
  if (group_effect) {
    s.group = ser;
    s.n_groups = n_series;
    s.group_width = 1;
  }
  s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
              le::design_column(1, w, 3),   le::design_column(2, one, 4), le::design_column(3, one, 5)};
  if (group_effect) s.design.push_back(le::design_group_effect(s, 0, one, 0));
  le::pointwise_node sig;
  sig.kind = le::pointwise_node_kind::link;
  sig.input[0] = 1;
  sig.link = log_link();
  s.nodes = {sig};  // value 4
  int xi_val = 3;
  if (xi_atanh) {
    le::pointwise_node ch;
    ch.kind = le::pointwise_node_kind::link;
    ch.input[0] = 3;
    ch.link = laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::atanh};
    s.nodes.push_back(ch);  // value 5
    xi_val = 5;
  }
  s.param_value = {0, 4};
  s.distrib_instance = le::make_row_distrib_instance(
      ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0));
  s.reduction.kind = le::row_reduction_kind::recursion;
  s.reduction.recursion.series = ser;
  s.reduction.recursion.order = ord;
  s.reduction.recursion.state_predictor = 0;
  s.reduction.recursion.step_value = {2, xi_val};
  return s;
}

namespace detail {

inline std::vector<double> read_gas_crossed_x0() {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_gas_crossed.csv");
  if (!f.good()) throw std::runtime_error("cannot read engine_recursive_gas_crossed.csv");
  std::string line;
  std::getline(f, line);
  std::vector<double> x0(14, 0.0);
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = split_csv(line);
    if (c[0] == "x0") x0[std::stoi(c[1])] = parse_hex(c[3]) + parse_hex(c[4]);
  }
  return x0;
}

}  // namespace detail

// Reference gas(1, 1) Student t (nu = 5) specification on the crossed three-firm, five-year panel.
inline le::row_model_spec gas_crossed_reference_spec() {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_gas_crossed_data.csv");
  if (!f.good()) throw std::runtime_error("cannot read engine_recursive_gas_crossed_data.csv");
  std::string line;
  std::getline(f, line);
  std::vector<int> firm, year;
  std::vector<double> ord, y, z, w;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = detail::split_csv(line);
    firm.push_back(std::stoi(c[0]));
    const int yr = std::stoi(c[1]);
    year.push_back(yr);
    ord.push_back(static_cast<double>(yr));
    y.push_back(detail::parse_hex(c[2]));
    z.push_back(detail::parse_hex(c[3]));
    w.push_back(detail::parse_hex(c[4]));
  }
  const int n = static_cast<int>(y.size());
  const std::vector<double> one(n, 1.0);
  le::row_model_spec s;
  s.n_predictors = 4;
  s.y = y;
  s.n_global = 6;
  s.group = year;
  s.n_groups = 5;
  s.group_width = 1;
  s.crossed.resize(1);
  s.crossed[0].group = firm;
  s.crossed[0].n_groups = 3;
  s.crossed[0].width = 1;
  s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
              le::design_column(1, w, 3),   le::design_column(2, one, 4), le::design_column(3, one, 5)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  s.design.push_back(le::design_crossed_effect(s, 1, 0, one, 0));
  le::pointwise_node sig;
  sig.kind = le::pointwise_node_kind::link;
  sig.input[0] = 1;
  sig.link = log_link();
  s.nodes = {sig};  // value 4
  s.param_value = {0, 4};
  s.distrib_instance = le::make_row_distrib_instance(
      ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0));
  s.reduction.kind = le::row_reduction_kind::recursion;
  s.reduction.recursion.series = firm;
  s.reduction.recursion.order = ord;
  s.reduction.recursion.state_predictor = 0;
  s.reduction.recursion.step_value = {2, 3};
  return s;
}

// Simulated crossed-panel gas(1, 1) Student t (nu = 5) specification (atanh chart for xi when xi_atanh is true, identity otherwise).
// Firms are the series, years are the first grouping, and firm effects are an optional crossed grouping.
// When truth is non-null, writes the true parameter vector (six globals, years year effects, and firms firm effects when firm_effect is true).
inline le::row_model_spec gas_crossed_spec(int firms, int years, int run_min, int run_max, bool firm_effect,
                                           std::uint64_t seed, std::vector<double>* truth = nullptr,
                                           bool xi_atanh = true) {
  if (run_min < 1 || run_min > run_max || run_max > years)
    throw std::invalid_argument("gas_crossed_spec: require 1 <= run_min <= run_max <= years");

  constexpr double b0 = 0.3;
  constexpr double b1 = -0.4;
  constexpr double g0 = -0.2;
  constexpr double g1 = 0.25;
  constexpr double kappa = 0.6;
  constexpr double xi = 0.7;

  rng r(seed);
  std::vector<double> a_year(years);
  for (int yr = 0; yr < years; ++yr) a_year[yr] = 0.3 * r.norm();
  std::vector<double> u_firm;
  if (firm_effect) {
    u_firm.resize(firms);
    for (int f_idx = 0; f_idx < firms; ++f_idx) u_firm[f_idx] = 0.3 * r.norm();
  }
  if (truth != nullptr) {
    *truth = {b0, b1, g0, g1, kappa, xi_atanh ? std::atanh(xi) : xi};
    truth->insert(truth->end(), a_year.begin(), a_year.end());
    if (firm_effect) truth->insert(truth->end(), u_firm.begin(), u_firm.end());
  }

  std::vector<int> firm, year;
  std::vector<double> ord, y, z, w;
  for (int f_idx = 0; f_idx < firms; ++f_idx) {
    const int T_f = run_min + static_cast<int>(r.next() % static_cast<std::uint64_t>(run_max - run_min + 1));
    const int start = static_cast<int>(r.next() % static_cast<std::uint64_t>(years - T_f + 1));
    double state = 0.0;
    const double uf = firm_effect ? u_firm[f_idx] : 0.0;
    for (int yr = start; yr < start + T_f; ++yr) {
      const double zv = r.norm();
      const double wv = r.norm();
      const double mu = b0 + b1 * zv + a_year[yr] + uf + state;
      const double sigma = std::exp(g0 + g1 * wv);
      const double e = r.norm() / std::sqrt(2.0 * r.gamma(2.5) / 5.0);
      const double yv = mu + sigma * e;
      const double res = yv - mu;
      const double score = 6.0 * res / (5.0 * sigma * sigma + res * res);
      state = kappa * score + xi * state;
      firm.push_back(f_idx);
      year.push_back(yr);
      ord.push_back(static_cast<double>(yr));
      y.push_back(yv);
      z.push_back(zv);
      w.push_back(wv);
    }
  }

  const int n = static_cast<int>(y.size());
  const std::vector<double> one(n, 1.0);
  le::row_model_spec s;
  s.n_predictors = 4;
  s.y = y;
  s.n_global = 6;
  s.group = year;
  s.n_groups = years;
  s.group_width = 1;
  if (firm_effect) {
    s.crossed.resize(1);
    s.crossed[0].group = firm;
    s.crossed[0].n_groups = firms;
    s.crossed[0].width = 1;
  }
  s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
              le::design_column(1, w, 3),   le::design_column(2, one, 4), le::design_column(3, one, 5)};
  s.design.push_back(le::design_group_effect(s, 0, one, 0));
  if (firm_effect) s.design.push_back(le::design_crossed_effect(s, 1, 0, one, 0));
  le::pointwise_node sig;
  sig.kind = le::pointwise_node_kind::link;
  sig.input[0] = 1;
  sig.link = log_link();
  s.nodes = {sig};  // value 4
  int xi_val = 3;
  if (xi_atanh) {
    le::pointwise_node ch;
    ch.kind = le::pointwise_node_kind::link;
    ch.input[0] = 3;
    ch.link = laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::atanh};
    s.nodes.push_back(ch);  // value 5
    xi_val = 5;
  }
  s.param_value = {0, 4};
  s.distrib_instance = le::make_row_distrib_instance(
      ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0));
  s.reduction.kind = le::row_reduction_kind::recursion;
  s.reduction.recursion.series = firm;
  s.reduction.recursion.order = ord;
  s.reduction.recursion.state_predictor = 0;
  s.reduction.recursion.step_value = {2, xi_val};
  return s;
}

using score_distribs = le::recursive_distrib_list<held_student, ld::gamma1_distrib, ld::poisson_distrib>;
using held_skewnormal = decltype(ld::fixed<ld::coord_of<ld::skewnormal_distrib>("gamma")>(ld::skewnormal_distrib{0, 1, 0.5}, 0.5));
using generic_score_distribs = le::recursive_distrib_list<held_skewnormal>;

inline std::vector<double> read_score_x0(const std::string& model) {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_score.csv");
  if (!f.good()) throw std::runtime_error("cannot read engine_recursive_score.csv");
  std::string line;
  std::getline(f, line);
  const int n_coords = model == "poisson" ? 4 : (model == "t" || model == "gamma" ? 6 : -1);
  if (n_coords < 0) throw std::invalid_argument("read_score_x0: unknown model " + model);
  std::vector<double> x0(static_cast<std::size_t>(n_coords), 0.0);
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = detail::split_csv(line);
    if (c[0] == model && c[2] == "x0") {
      x0[static_cast<std::size_t>(std::stoi(c[3]))] = detail::parse_hex(c[5]) + detail::parse_hex(c[6]);
    }
  }
  return x0;
}

// Reference scaled-score GAS(1, 1) specification (t, gamma, or poisson) on the two-series dataset.
inline le::row_model_spec score_reference_spec(const std::string& model, double d) {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_score_data.csv");
  if (!f.good()) throw std::runtime_error("cannot read engine_recursive_score_data.csv");
  std::string line;
  std::getline(f, line);
  std::vector<int> ser;
  std::vector<double> ord, z, w, y_t, y_gamma, y_poisson;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = detail::split_csv(line);
    ser.push_back(std::stoi(c[0]));
    ord.push_back(std::stod(c[1]));
    z.push_back(detail::parse_hex(c[2]));
    w.push_back(detail::parse_hex(c[3]));
    y_t.push_back(detail::parse_hex(c[4]));
    y_gamma.push_back(detail::parse_hex(c[5]));
    y_poisson.push_back(detail::parse_hex(c[6]));
  }
  const int n = static_cast<int>(ser.size());
  const std::vector<double> one(n, 1.0);
  le::row_model_spec s;
  s.reduction.kind = le::row_reduction_kind::recursion;
  s.reduction.recursion.series = ser;
  s.reduction.recursion.order = ord;
  s.reduction.recursion.state_predictor = 0;
  s.reduction.recursion.score_power = d;
  if (model == "t") {
    s.distrib = 0;
    s.n_predictors = 4;
    s.y = y_t;
    s.n_global = 6;
    s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
                le::design_column(1, w, 3),   le::design_column(2, one, 4), le::design_column(3, one, 5)};
    le::pointwise_node sig;
    sig.kind = le::pointwise_node_kind::link;
    sig.input[0] = 1;
    sig.link = log_link();
    s.nodes = {sig};  // value 4
    s.param_value = {0, 4};
    s.distrib_instance = le::make_row_distrib_instance(
        ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0));
    s.reduction.recursion.step_value = {2, 3};
  } else if (model == "gamma") {
    s.distrib = 1;
    s.n_predictors = 4;
    s.y = y_gamma;
    s.n_global = 6;
    s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
                le::design_column(1, w, 3),   le::design_column(2, one, 4), le::design_column(3, one, 5)};
    le::pointwise_node mu_node;
    mu_node.kind = le::pointwise_node_kind::link;
    mu_node.input[0] = 0;
    mu_node.link = log_link();
    le::pointwise_node phi_node;
    phi_node.kind = le::pointwise_node_kind::link;
    phi_node.input[0] = 1;
    phi_node.link = log_link();
    s.nodes = {mu_node, phi_node};  // values 4, 5
    s.param_value = {4, 5};
    s.reduction.recursion.step_value = {2, 3};
  } else if (model == "poisson") {
    s.distrib = 2;
    s.n_predictors = 3;
    s.y = y_poisson;
    s.n_global = 4;
    s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
                le::design_column(2, one, 3)};
    le::pointwise_node mu_node;
    mu_node.kind = le::pointwise_node_kind::link;
    mu_node.input[0] = 0;
    mu_node.link = log_link();
    s.nodes = {mu_node};  // value 3
    s.param_value = {3};
    s.reduction.recursion.step_value = {1, 2};
  } else {
    throw std::invalid_argument("score_reference_spec: unknown model " + model);
  }
  return s;
}

// Simulated scaled-score GAS(1, 1) specification (t, gamma, or poisson) without a group effect.
inline le::row_model_spec score_simulated_spec(const std::string& model, int n_series, int T, double d,
                                               std::uint64_t seed, std::vector<double>* truth = nullptr,
                                               bool xi_atanh = true) {
  rng r(seed);
  std::mt19937_64 mt(seed);
  const int n = n_series * T;
  std::vector<int> ser;
  std::vector<double> ord, y, z, w;
  ser.reserve(n);
  ord.reserve(n);
  y.reserve(n);
  z.reserve(n);
  w.reserve(n);

  if (model == "t") {
    constexpr double b0 = 0.3, b1 = -0.4, g0 = -0.2, g1 = 0.25, kappa = 0.3, xi = 0.8;
    if (truth != nullptr) *truth = {b0, b1, g0, g1, kappa, xi_atanh ? std::atanh(xi) : xi};
    for (int s_idx = 0; s_idx < n_series; ++s_idx) {
      double f = 0.0;
      for (int t = 0; t < T; ++t) {
        const double zv = r.norm();
        const double wv = r.norm();
        const double mu = b0 + b1 * zv + f;
        const double sigma = std::exp(g0 + g1 * wv);
        const double e = r.norm() / std::sqrt(2.0 * r.gamma(2.5) / 5.0);
        const double yv = mu + sigma * e;
        const double res = yv - mu;
        const double score = 6.0 * res / (5.0 * sigma * sigma + res * res);
        const double K = 6.0 / (8.0 * sigma * sigma);
        const double u = (d == 0.0) ? score : std::pow(K, -d) * score;
        f = kappa * u + xi * f;
        ser.push_back(s_idx);
        ord.push_back(static_cast<double>(t));
        y.push_back(yv);
        z.push_back(zv);
        w.push_back(wv);
      }
    }
  } else if (model == "gamma") {
    constexpr double b0 = 0.2, b1 = 0.3, g0 = -0.5, g1 = 0.2, kappa = 0.2, xi = 0.8;
    if (truth != nullptr) *truth = {b0, b1, g0, g1, kappa, xi_atanh ? std::atanh(xi) : xi};
    for (int s_idx = 0; s_idx < n_series; ++s_idx) {
      double f = 0.0;
      for (int t = 0; t < T; ++t) {
        const double zv = r.norm();
        const double wv = r.norm();
        const double mu = std::exp(b0 + b1 * zv + f);
        const double phi = std::exp(g0 + g1 * wv);
        std::gamma_distribution<double> gdist(1.0 / phi, mu * phi);
        const double yv = gdist(mt);
        const double score = (yv / mu - 1.0) / phi;
        const double K = 1.0 / phi;
        const double u = (d == 0.0) ? score : std::pow(K, -d) * score;
        f = kappa * u + xi * f;
        ser.push_back(s_idx);
        ord.push_back(static_cast<double>(t));
        y.push_back(yv);
        z.push_back(zv);
        w.push_back(wv);
      }
    }
  } else if (model == "poisson") {
    constexpr double b0 = 0.4, b1 = 0.3, kappa = 0.15, xi = 0.8;
    if (truth != nullptr) *truth = {b0, b1, kappa, xi_atanh ? std::atanh(xi) : xi};
    for (int s_idx = 0; s_idx < n_series; ++s_idx) {
      double f = 0.0;
      for (int t = 0; t < T; ++t) {
        const double zv = r.norm();
        const double wv = r.norm();
        const double mu = std::exp(b0 + b1 * zv + f);
        std::poisson_distribution<int> pdist(mu);
        const double yv = static_cast<double>(pdist(mt));
        const double score = yv - mu;
        const double K = mu;
        const double u = (d == 0.0) ? score : std::pow(K, -d) * score;
        f = kappa * u + xi * f;
        ser.push_back(s_idx);
        ord.push_back(static_cast<double>(t));
        y.push_back(yv);
        z.push_back(zv);
        w.push_back(wv);
      }
    }
  } else {
    throw std::invalid_argument("score_simulated_spec: unknown model " + model);
  }

  const std::vector<double> one(n, 1.0);
  le::row_model_spec s;
  s.y = y;
  s.reduction.kind = le::row_reduction_kind::recursion;
  s.reduction.recursion.series = ser;
  s.reduction.recursion.order = ord;
  s.reduction.recursion.state_predictor = 0;
  s.reduction.recursion.score_power = d;
  if (model == "t") {
    s.distrib = 0;
    s.n_predictors = 4;
    s.n_global = 6;
    s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
                le::design_column(1, w, 3),   le::design_column(2, one, 4), le::design_column(3, one, 5)};
    le::pointwise_node sig;
    sig.kind = le::pointwise_node_kind::link;
    sig.input[0] = 1;
    sig.link = log_link();
    s.nodes = {sig};  // value 4
    int xi_val = 3;
    if (xi_atanh) {
      le::pointwise_node ch;
      ch.kind = le::pointwise_node_kind::link;
      ch.input[0] = 3;
      ch.link = laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::atanh};
      s.nodes.push_back(ch);  // value 5
      xi_val = 5;
    }
    s.param_value = {0, 4};
    s.distrib_instance = le::make_row_distrib_instance(
        ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0));
    s.reduction.recursion.step_value = {2, xi_val};
  } else if (model == "gamma") {
    s.distrib = 1;
    s.n_predictors = 4;
    s.n_global = 6;
    s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
                le::design_column(1, w, 3),   le::design_column(2, one, 4), le::design_column(3, one, 5)};
    le::pointwise_node mu_node;
    mu_node.kind = le::pointwise_node_kind::link;
    mu_node.input[0] = 0;
    mu_node.link = log_link();
    le::pointwise_node phi_node;
    phi_node.kind = le::pointwise_node_kind::link;
    phi_node.input[0] = 1;
    phi_node.link = log_link();
    s.nodes = {mu_node, phi_node};  // values 4, 5
    int xi_val = 3;
    if (xi_atanh) {
      le::pointwise_node ch;
      ch.kind = le::pointwise_node_kind::link;
      ch.input[0] = 3;
      ch.link = laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::atanh};
      s.nodes.push_back(ch);  // value 6
      xi_val = 6;
    }
    s.param_value = {4, 5};
    s.reduction.recursion.step_value = {2, xi_val};
  } else {
    s.distrib = 2;
    s.n_predictors = 3;
    s.n_global = 4;
    s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
                le::design_column(2, one, 3)};
    le::pointwise_node mu_node;
    mu_node.kind = le::pointwise_node_kind::link;
    mu_node.input[0] = 0;
    mu_node.link = log_link();
    s.nodes = {mu_node};  // value 3
    int xi_val = 2;
    if (xi_atanh) {
      le::pointwise_node ch;
      ch.kind = le::pointwise_node_kind::link;
      ch.input[0] = 2;
      ch.link = laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::atanh};
      s.nodes.push_back(ch);  // value 4
      xi_val = 4;
    }
    s.param_value = {3};
    s.reduction.recursion.step_value = {1, xi_val};
  }
  return s;
}

// Reference scaled-score GAS(1, 1) specification with skewnormal_distrib (generic expected information).
inline le::row_model_spec score_generic_spec(double d) {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_score_data.csv");
  if (!f.good()) throw std::runtime_error("cannot read engine_recursive_score_data.csv");
  std::string line;
  std::getline(f, line);
  std::vector<int> ser;
  std::vector<double> ord, z, w, y_t;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = detail::split_csv(line);
    ser.push_back(std::stoi(c[0]));
    ord.push_back(std::stod(c[1]));
    z.push_back(detail::parse_hex(c[2]));
    w.push_back(detail::parse_hex(c[3]));
    y_t.push_back(detail::parse_hex(c[4]));
  }
  const int n = static_cast<int>(ser.size());
  const std::vector<double> one(n, 1.0);
  le::row_model_spec s;
  s.distrib = 0;
  s.n_predictors = 4;
  s.y = y_t;
  s.n_global = 6;
  s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
              le::design_column(1, w, 3),   le::design_column(2, one, 4), le::design_column(3, one, 5)};
  le::pointwise_node sig;
  sig.kind = le::pointwise_node_kind::link;
  sig.input[0] = 1;
  sig.link = log_link();
  s.nodes = {sig};  // value 4
  s.param_value = {0, 4};
  s.distrib_instance = le::make_row_distrib_instance(
      ld::fixed<ld::coord_of<ld::skewnormal_distrib>("gamma")>(ld::skewnormal_distrib{0, 1, 0.5}, 0.5));
  s.reduction.kind = le::row_reduction_kind::recursion;
  s.reduction.recursion.series = ser;
  s.reduction.recursion.order = ord;
  s.reduction.recursion.state_predictor = 0;
  s.reduction.recursion.step_value = {2, 3};
  s.reduction.recursion.score_power = d;
  return s;
}

// Evaluates a recursive row model at host coordinates x for the requested quantity. A template, although the list is always
// this one: nvcc compiles the kernels of an inline function that nobody calls.
template <class List = recursive_distribs>
le::row_assembly run(const le::row_model& m, const std::vector<double>& x, le::row_quantity q) {
  Kokkos::View<double*, le::row_model_view::mem> xd("x", x.size());
  auto h = Kokkos::create_mirror_view(xd);
  for (std::size_t k = 0; k < x.size(); ++k) h(k) = x[k];
  Kokkos::deep_copy(xd, h);
  le::row_assembly a;
  le::assemble_row_model<List>(m, xd, q, a);
  return a;
}

// Scatters the packed lower triangle of assembly.information into an N x N row-major symmetric matrix.
inline std::vector<double> dense_information(const le::row_model& m, const le::row_assembly& assembly) {
  const int N = m.n_coordinates();
  std::vector<double> H(static_cast<std::size_t>(N) * N, 0.0);
  for (std::size_t q = 0; q < m.information_row.size(); ++q) {
    const int r = m.information_row[q], c = m.information_column[q];
    H[static_cast<std::size_t>(r) * N + c] += assembly.information[q];
    if (r != c) H[static_cast<std::size_t>(c) * N + r] += assembly.information[q];
  }
  return H;
}

// The start of a recursion in the start tests: 0 stationary, 1 free per series (a grouping of the series,
// width 1, its slot the start), 2 given (start_given), 3 free and shared by every series (a global slot).
// Reference gas(1, 1) Student t (nu = 5) specification on the two-series dataset of engine_recursive_starts.csv:
// model is "free", "given_level" or "shared_level" (the coordinates of the script, in its order).
inline le::row_model_spec start_reference_spec(const std::string& model, double d) {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_score_data.csv");
  if (!f.good()) throw std::runtime_error("cannot read engine_recursive_score_data.csv");
  std::string line;
  std::getline(f, line);
  std::vector<int> ser;
  std::vector<double> ord, z, w, y_t;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = detail::split_csv(line);
    ser.push_back(std::stoi(c[0]));
    ord.push_back(std::stod(c[1]));
    z.push_back(detail::parse_hex(c[2]));
    w.push_back(detail::parse_hex(c[3]));
    y_t.push_back(detail::parse_hex(c[4]));
  }
  const int n = static_cast<int>(ser.size());
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec s;
  s.distrib = 0;
  s.n_predictors = 4;
  s.y = y_t;
  le::pointwise_node sig;
  sig.kind = le::pointwise_node_kind::link;
  sig.input[0] = 1;
  sig.link = log_link();
  s.nodes = {sig};  // value 4
  s.param_value = {0, 4};
  s.distrib_instance = le::make_row_distrib_instance(
      ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0));
  s.reduction.kind = le::row_reduction_kind::recursion;
  s.reduction.recursion.series = ser;
  s.reduction.recursion.order = ord;
  s.reduction.recursion.state_predictor = 0;
  s.reduction.recursion.step_value = {2, 3};
  s.reduction.recursion.score_power = d;
  if (model == "free") {
    s.n_global = 6;
    s.group = ser;
    s.n_groups = 2;
    s.group_width = 1;
    s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
                le::design_column(1, w, 3),   le::design_column(2, one, 4), le::design_column(3, one, 5)};
    s.reduction.recursion.start = le::row_recursion_start::free;
    s.reduction.recursion.start_slot = 6;
  } else if (model == "given_level") {
    s.n_global = 6;
    s.design = {le::design_column(0, z, 0), le::design_column(1, one, 1), le::design_column(1, w, 2),
                le::design_column(2, one, 3), le::design_column(3, one, 4)};
    s.reduction.recursion.start = le::row_recursion_start::given;
    s.reduction.recursion.start_given = {0.3, -0.2};
    s.reduction.recursion.level_slot = 5;
  } else if (model == "shared_level") {
    s.n_global = 7;
    s.design = {le::design_column(0, z, 0), le::design_column(1, one, 1), le::design_column(1, w, 2),
                le::design_column(2, one, 3), le::design_column(3, one, 4)};
    s.reduction.recursion.start = le::row_recursion_start::free;
    s.reduction.recursion.start_slot = 6;
    s.reduction.recursion.level_slot = 5;
  } else {
    throw std::invalid_argument("start_reference_spec: unknown model " + model);
  }
  return s;
}

// Simulated gas(1, 1) Student t (nu = 5), atanh chart for xi, with the given start kind (0 to 3) and, when level is
// true, a level omega and no intercept on mu. Coordinates: b0 (only without level), b1, g0, g1, kappa, eta_xi, then
// omega (with level), then c (start 3); the grouping of the series with width 1 (start 1) comes after the globals.
// When truth is non-null, writes the true coordinates in that order.
inline le::row_model_spec start_simulated_spec(int n_series, int T, int start, bool level, std::uint64_t seed,
                                               std::vector<double>* truth = nullptr) {
  if (start < 0 || start > 3) throw std::invalid_argument("start_simulated_spec: start must be 0 to 3");
  constexpr double b0 = 0.3;
  constexpr double b1 = -0.4;
  constexpr double g0 = -0.2;
  constexpr double g1 = 0.25;
  constexpr double kappa = 0.6;
  constexpr double xi = 0.7;
  const double omega = level ? 0.1 : 0.0;
  constexpr double c_shared = 0.25;

  rng r(seed);
  const int n = n_series * T;
  std::vector<int> ser;
  std::vector<double> ord, y, z, w;
  ser.reserve(static_cast<std::size_t>(n));
  ord.reserve(static_cast<std::size_t>(n));
  y.reserve(static_cast<std::size_t>(n));
  z.reserve(static_cast<std::size_t>(n));
  w.reserve(static_cast<std::size_t>(n));

  std::vector<double> c_series;
  if (start == 1 || start == 2) c_series.resize(static_cast<std::size_t>(n_series), 0.0);

  for (int s_idx = 0; s_idx < n_series; ++s_idx) {
    double f = 0.0;
    if (start == 1 || start == 2) {
      c_series[static_cast<std::size_t>(s_idx)] = 0.4 * r.norm();
      f = c_series[static_cast<std::size_t>(s_idx)];
    } else if (start == 3) {
      f = c_shared;
    }
    for (int t = 0; t < T; ++t) {
      const double zv = r.norm();
      const double wv = r.norm();
      const double mu = (level ? 0.0 : b0) + b1 * zv + f;
      const double sigma = std::exp(g0 + g1 * wv);
      const double e = r.norm() / std::sqrt(2.0 * r.gamma(2.5) / 5.0);
      const double yv = mu + sigma * e;
      const double res = yv - mu;
      const double score = 6.0 * res / (5.0 * sigma * sigma + res * res);
      f = kappa * score + xi * f + omega;
      ser.push_back(s_idx);
      ord.push_back(static_cast<double>(t));
      y.push_back(yv);
      z.push_back(zv);
      w.push_back(wv);
    }
  }

  if (truth != nullptr) {
    truth->clear();
    if (!level) truth->push_back(b0);
    truth->push_back(b1);
    truth->push_back(g0);
    truth->push_back(g1);
    truth->push_back(kappa);
    truth->push_back(std::atanh(xi));
    if (level) truth->push_back(omega);
    if (start == 3) truth->push_back(c_shared);
    if (start == 1) truth->insert(truth->end(), c_series.begin(), c_series.end());
  }

  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec s;
  s.n_predictors = 4;
  s.y = y;
  int next_g = 0;
  if (!level) s.design.push_back(le::design_column(0, one, next_g++));
  s.design.push_back(le::design_column(0, z, next_g++));
  s.design.push_back(le::design_column(1, one, next_g++));
  s.design.push_back(le::design_column(1, w, next_g++));
  s.design.push_back(le::design_column(2, one, next_g++));
  s.design.push_back(le::design_column(3, one, next_g++));
  int level_slot = -1;
  if (level) level_slot = next_g++;
  int c_slot = -1;
  if (start == 3) c_slot = next_g++;
  s.n_global = next_g;
  if (start == 1) {
    s.group = ser;
    s.n_groups = n_series;
    s.group_width = 1;
  }

  le::pointwise_node sig;
  sig.kind = le::pointwise_node_kind::link;
  sig.input[0] = 1;
  sig.link = log_link();
  le::pointwise_node ch;
  ch.kind = le::pointwise_node_kind::link;
  ch.input[0] = 3;
  ch.link = laplace::bijector::scalar_bijector{laplace::bijector::scalar_bijector_map::atanh};
  s.nodes = {sig, ch};  // values 4, 5
  s.param_value = {0, 4};
  s.distrib_instance = le::make_row_distrib_instance(
      ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0));
  s.reduction.kind = le::row_reduction_kind::recursion;
  s.reduction.recursion.series = ser;
  s.reduction.recursion.order = ord;
  s.reduction.recursion.state_predictor = 0;
  s.reduction.recursion.step_value = {2, 5};
  s.reduction.recursion.level_slot = level_slot;
  if (start == 0) {
    s.reduction.recursion.start = le::row_recursion_start::stationary;
  } else if (start == 1) {
    s.reduction.recursion.start = le::row_recursion_start::free;
    s.reduction.recursion.start_slot = s.n_global;
  } else if (start == 2) {
    s.reduction.recursion.start = le::row_recursion_start::given;
    s.reduction.recursion.start_given = c_series;
  } else {
    s.reduction.recursion.start = le::row_recursion_start::free;
    s.reduction.recursion.start_slot = c_slot;
  }
  return s;
}

// Reference gas_pq Student t (nu = 5) specification on the two-series dataset of engine_recursive_gaspq.csv: model
// is one of the script's models, its coordinates in the script's order; nested route unless force_union.
inline le::row_model_spec gaspq_reference_spec(const std::string& model, double d, bool force_union = false) {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_score_data.csv");
  if (!f.good()) throw std::runtime_error("cannot read engine_recursive_score_data.csv");
  std::string line;
  std::getline(f, line);
  std::vector<int> ser;
  std::vector<double> ord, z, w, y_t;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = detail::split_csv(line);
    ser.push_back(std::stoi(c[0]));
    ord.push_back(std::stod(c[1]));
    z.push_back(detail::parse_hex(c[2]));
    w.push_back(detail::parse_hex(c[3]));
    y_t.push_back(detail::parse_hex(c[4]));
  }
  const int n = static_cast<int>(ser.size());
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);

  int p = 0, q = 0;
  bool has_level = false;
  int start_kind = 0;  // 0 stationary, 1 free per series, 2 given, 3 shared
  if (model == "p2q1_free") {
    p = 2, q = 1, start_kind = 1, has_level = false;
  } else if (model == "p1q2_given_level") {
    p = 1, q = 2, start_kind = 2, has_level = true;
  } else if (model == "p2q2_shared_level") {
    p = 2, q = 2, start_kind = 3, has_level = true;
  } else if (model == "p3q2_stationary") {
    p = 3, q = 2, start_kind = 0, has_level = false;
  } else if (model == "p4q4_free") {
    p = 4, q = 4, start_kind = 1, has_level = false;
  } else if (model == "p1q1_free") {
    p = 1, q = 1, start_kind = 1, has_level = false;
  } else {
    throw std::invalid_argument("gaspq_reference_spec: unknown model " + model);
  }

  le::row_model_spec s;
  s.distrib = 0;
  s.n_predictors = 2;
  s.y = y_t;
  int next_g = 0;
  if (!has_level) s.design.push_back(le::design_column(0, one, next_g++));
  s.design.push_back(le::design_column(0, z, next_g++));
  s.design.push_back(le::design_column(1, one, next_g++));
  s.design.push_back(le::design_column(1, w, next_g++));
  std::vector<int> step_slot;
  for (int i = 0; i < p + q; ++i) step_slot.push_back(next_g++);
  int level_slot = -1;
  if (has_level) level_slot = next_g++;
  int c_slot = -1;
  if (start_kind == 3) c_slot = next_g++;
  s.n_global = next_g;
  if (start_kind == 1) {
    s.group = ser;
    s.n_groups = 2;
    s.group_width = 1;
  }

  le::pointwise_node sig;
  sig.kind = le::pointwise_node_kind::link;
  sig.input[0] = 1;
  sig.link = log_link();
  s.nodes = {sig};  // value 2
  s.param_value = {0, 2};
  s.distrib_instance = le::make_row_distrib_instance(
      ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0));

  s.reduction.kind = le::row_reduction_kind::recursion;
  s.reduction.recursion.series = ser;
  s.reduction.recursion.order = ord;
  s.reduction.recursion.step = 1;
  s.reduction.recursion.score_lags = p;
  s.reduction.recursion.state_lags = q;
  s.reduction.recursion.step_slot = step_slot;
  s.reduction.recursion.state_predictor = 0;
  s.reduction.recursion.score_power = d;
  s.reduction.recursion.force_union = force_union;
  s.reduction.recursion.level_slot = level_slot;
  if (start_kind == 0) {
    s.reduction.recursion.start = le::row_recursion_start::stationary;
  } else if (start_kind == 1) {
    s.reduction.recursion.start = le::row_recursion_start::free;
    s.reduction.recursion.start_slot = s.n_global;
  } else if (start_kind == 2) {
    s.reduction.recursion.start = le::row_recursion_start::given;
    s.reduction.recursion.start_given = {0.3, -0.2};
  } else {
    s.reduction.recursion.start = le::row_recursion_start::free;
    s.reduction.recursion.start_slot = c_slot;
  }
  return s;
}

// Simulated gas_pq Student t (nu = 5): coordinates b0 (without level), b1, g0, g1, kappa_1 .. kappa_p,
// xi_1 .. xi_q, then omega (level); start 0 stationary, 1 free per series (a grouping of the series, width 1, after
// the globals). When truth is non-null, writes the true coordinates in that order.
inline le::row_model_spec gaspq_simulated_spec(int n_series, int T, int p, int q, int start, bool level,
                                               std::uint64_t seed, std::vector<double>* truth = nullptr) {
  if (start != 0 && start != 1) throw std::invalid_argument("gaspq_simulated_spec: start must be 0 or 1");
  if (level && start == 0) throw std::invalid_argument("gaspq_simulated_spec: level requires start 1");
  if (p < 1 || p > 4 || q < 1 || q > 4) throw std::invalid_argument("gaspq_simulated_spec: p and q must be 1 to 4");

  constexpr double b0 = 0.3;
  constexpr double b1 = -0.4;
  constexpr double g0 = -0.2;
  constexpr double g1 = 0.25;
  constexpr double kappa_all[4] = {0.4, 0.15, -0.05, 0.03};
  constexpr double xi_all[4] = {0.5, 0.2, -0.1, 0.05};
  const double omega = level ? 0.1 : 0.0;

  rng r(seed);
  const int n = n_series * T;
  std::vector<int> ser;
  std::vector<double> ord, y, z, w;
  ser.reserve(static_cast<std::size_t>(n));
  ord.reserve(static_cast<std::size_t>(n));
  y.reserve(static_cast<std::size_t>(n));
  z.reserve(static_cast<std::size_t>(n));
  w.reserve(static_cast<std::size_t>(n));

  std::vector<double> c_series;
  if (start == 1) c_series.resize(static_cast<std::size_t>(n_series), 0.0);

  for (int s_idx = 0; s_idx < n_series; ++s_idx) {
    std::vector<double> f_hist;
    std::vector<double> u_hist;
    f_hist.reserve(static_cast<std::size_t>(T + 1));
    u_hist.reserve(static_cast<std::size_t>(T));
    if (start == 1) {
      c_series[static_cast<std::size_t>(s_idx)] = 0.4 * r.norm();
      f_hist.push_back(c_series[static_cast<std::size_t>(s_idx)]);
    } else {
      f_hist.push_back(0.0);
    }
    for (int t = 0; t < T; ++t) {
      const double zv = r.norm();
      const double wv = r.norm();
      const double ft = f_hist.back();
      const double mu = (level ? 0.0 : b0) + b1 * zv + ft;
      const double sigma = std::exp(g0 + g1 * wv);
      const double e = r.norm() / std::sqrt(2.0 * r.gamma(2.5) / 5.0);
      const double yv = mu + sigma * e;
      const double res = yv - mu;
      const double score = 6.0 * res / (5.0 * sigma * sigma + res * res);
      u_hist.push_back(score);
      double f_next = omega;
      for (int j = 1; j <= q; ++j)
        if (j <= static_cast<int>(f_hist.size()))
          f_next += xi_all[j - 1] * f_hist[f_hist.size() - static_cast<std::size_t>(j)];
      for (int i = 1; i <= p; ++i)
        if (i <= static_cast<int>(u_hist.size()))
          f_next += kappa_all[i - 1] * u_hist[u_hist.size() - static_cast<std::size_t>(i)];
      f_hist.push_back(f_next);
      ser.push_back(s_idx);
      ord.push_back(static_cast<double>(t));
      y.push_back(yv);
      z.push_back(zv);
      w.push_back(wv);
    }
  }

  if (truth != nullptr) {
    truth->clear();
    if (!level) truth->push_back(b0);
    truth->push_back(b1);
    truth->push_back(g0);
    truth->push_back(g1);
    for (int i = 0; i < p; ++i) truth->push_back(kappa_all[i]);
    for (int j = 0; j < q; ++j) truth->push_back(xi_all[j]);
    if (level) truth->push_back(omega);
    if (start == 1) truth->insert(truth->end(), c_series.begin(), c_series.end());
  }

  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);
  le::row_model_spec s;
  s.n_predictors = 2;
  s.y = y;
  int next_g = 0;
  if (!level) s.design.push_back(le::design_column(0, one, next_g++));
  s.design.push_back(le::design_column(0, z, next_g++));
  s.design.push_back(le::design_column(1, one, next_g++));
  s.design.push_back(le::design_column(1, w, next_g++));
  std::vector<int> step_slot;
  for (int i = 0; i < p + q; ++i) step_slot.push_back(next_g++);
  int level_slot = -1;
  if (level) level_slot = next_g++;
  s.n_global = next_g;
  if (start == 1) {
    s.group = ser;
    s.n_groups = n_series;
    s.group_width = 1;
  }

  le::pointwise_node sig;
  sig.kind = le::pointwise_node_kind::link;
  sig.input[0] = 1;
  sig.link = log_link();
  s.nodes = {sig};  // value 2
  s.param_value = {0, 2};
  s.distrib_instance = le::make_row_distrib_instance(
      ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0));

  s.reduction.kind = le::row_reduction_kind::recursion;
  s.reduction.recursion.series = ser;
  s.reduction.recursion.order = ord;
  s.reduction.recursion.step = 1;
  s.reduction.recursion.score_lags = p;
  s.reduction.recursion.state_lags = q;
  s.reduction.recursion.step_slot = step_slot;
  s.reduction.recursion.state_predictor = 0;
  s.reduction.recursion.level_slot = level_slot;
  if (start == 0) {
    s.reduction.recursion.start = le::row_recursion_start::stationary;
  } else {
    s.reduction.recursion.start = le::row_recursion_start::free;
    s.reduction.recursion.start_slot = s.n_global;
  }
  return s;
}

using joint_distribs = le::recursive_distrib_list<held_student, ld::negbin2_distrib, ld::student_t1_distrib>;

// A recursive list that names one distrib D at each of the three indices the test models use (the score and joint
// models name 0 to 2): a test unit that runs the models of one distrib compiles that distrib's kernels once, since the
// instantiations of a repeated type are shared. Used to split the heavy test units by distrib.
template <class D>
using only_distrib = le::recursive_distrib_list<D, D, D>;

// Reference gas_joint specification on the two-series dataset of engine_recursive_joint_data.csv: model is one of
// j1_cross_stationary, j2_lags_free_level, j3_driver_given, j4_exog_free, j5_cross_persistence, or j6_negbin2, with
// coordinates in the reference script's order; nested route unless force_union.
inline le::row_model_spec joint_reference_spec(const std::string& model, bool force_union = false) {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/engine_recursive_joint_data.csv");
  if (!f.good()) throw std::runtime_error("cannot read engine_recursive_joint_data.csv");
  std::string line;
  std::getline(f, line);
  std::vector<int> ser;
  std::vector<double> ord, z, w, y, x0, x1, count;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = detail::split_csv(line);
    ser.push_back(std::stoi(c[0]));
    ord.push_back(std::stod(c[1]));
    z.push_back(detail::parse_hex(c[2]));
    w.push_back(detail::parse_hex(c[3]));
    y.push_back(detail::parse_hex(c[4]));
    x0.push_back(detail::parse_hex(c[5]));
    x1.push_back(detail::parse_hex(c[6]));
    count.push_back(std::stod(c[7]));
  }
  const int n = static_cast<int>(ser.size());
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);

  constexpr auto lvl = le::row_recursion_source::level;
  constexpr auto scr = le::row_recursion_source::score;

  le::row_model_spec s;
  s.n_predictors = 2;
  s.reduction.kind = le::row_reduction_kind::recursion;
  s.reduction.recursion.series = ser;
  s.reduction.recursion.order = ord;
  s.reduction.recursion.step = 2;
  s.reduction.recursion.state_predictor = 0;
  s.reduction.recursion.force_union = force_union;

  auto attach_student_t = [&]() {
    s.distrib = 0;
    s.y = y;
    le::pointwise_node sig;
    sig.kind = le::pointwise_node_kind::link;
    sig.input[0] = 1;
    sig.link = log_link();
    s.nodes = {sig};  // value 2
    s.param_value = {0, 2};
    s.distrib_instance = le::make_row_distrib_instance(
        ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0));
  };

  if (model == "j1_cross_stationary") {
    attach_student_t();
    s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
                le::design_column(1, w, 3)};
    s.n_global = 10;
    s.reduction.recursion.filtered_predictors = {0, 1};
    s.reduction.recursion.terms = {
        {0, scr, 0, 1, 4}, {0, lvl, 0, 1, 5}, {1, scr, 1, 1, 6},
        {1, lvl, 1, 1, 7}, {0, scr, 1, 1, 8}, {1, scr, 0, 1, 9},
    };
    s.reduction.recursion.start = le::row_recursion_start::stationary;
  } else if (model == "j2_lags_free_level") {
    attach_student_t();
    s.design = {le::design_column(0, z, 0), le::design_column(1, w, 1)};
    s.n_global = 11;
    s.group = ser;
    s.n_groups = 2;
    s.group_width = 2;
    s.reduction.recursion.filtered_predictors = {0, 1};
    s.reduction.recursion.terms = {
        {0, scr, 0, 1, 2}, {0, scr, 0, 2, 3}, {0, lvl, 0, 1, 4}, {1, scr, 1, 1, 5},
        {1, lvl, 1, 1, 6}, {1, lvl, 1, 2, 7}, {0, scr, 1, 3, 8},
    };
    s.reduction.recursion.level_slots = {9, 10};
    s.reduction.recursion.start = le::row_recursion_start::free;
    s.reduction.recursion.start_slots = {11, 12};
  } else if (model == "j3_driver_given") {
    attach_student_t();
    s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
                le::design_column(1, w, 3)};
    s.n_global = 8;
    s.reduction.recursion.filtered_predictors = {0};
    s.reduction.recursion.driver_predictors = {1};
    s.reduction.recursion.terms = {
        {0, scr, 0, 1, 4}, {0, lvl, 0, 1, 5}, {0, scr, 1, 1, 6}, {0, scr, 1, 2, 7},
    };
    s.reduction.recursion.start = le::row_recursion_start::given;
    s.reduction.recursion.start_given = {0.3, -0.2};
  } else if (model == "j4_exog_free") {
    attach_student_t();
    s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
                le::design_column(1, w, 3)};
    s.n_global = 13;
    s.group = ser;
    s.n_groups = 2;
    s.group_width = 2;
    s.reduction.recursion.filtered_predictors = {0, 1};
    s.reduction.recursion.terms = {
        {0, scr, 0, 1, 4}, {0, lvl, 0, 1, 5}, {1, scr, 1, 1, 6},
        {1, lvl, 1, 1, 7}, {0, scr, 1, 1, 8}, {1, scr, 0, 1, 9},
    };
    s.reduction.recursion.n_exog = 2;
    s.reduction.recursion.exog.resize(static_cast<std::size_t>(2 * n));
    for (int i = 0; i < n; ++i) {
      s.reduction.recursion.exog[static_cast<std::size_t>(2 * i)] = x0[static_cast<std::size_t>(i)];
      s.reduction.recursion.exog[static_cast<std::size_t>(2 * i + 1)] = x1[static_cast<std::size_t>(i)];
    }
    s.reduction.recursion.exog_terms = {{0, 0, 10}, {0, 1, 11}, {1, 0, 12}};
    s.reduction.recursion.start = le::row_recursion_start::free;
    s.reduction.recursion.start_slots = {13, 14};
  } else if (model == "j5_cross_persistence") {
    attach_student_t();
    s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
                le::design_column(1, w, 3)};
    s.n_global = 11;
    s.reduction.recursion.filtered_predictors = {0, 1};
    s.reduction.recursion.terms = {
        {0, scr, 0, 1, 4}, {0, lvl, 0, 1, 5}, {1, scr, 1, 1, 6}, {1, lvl, 1, 1, 7},
        {0, scr, 1, 1, 8}, {1, scr, 0, 1, 9}, {0, lvl, 1, 1, 10},
    };
    s.reduction.recursion.start = le::row_recursion_start::stationary;
  } else if (model == "j6_negbin2") {
    s.distrib = 1;
    s.y = count;
    s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
                le::design_column(1, w, 3)};
    s.n_global = 9;
    le::pointwise_node mu_node;
    mu_node.kind = le::pointwise_node_kind::link;
    mu_node.input[0] = 0;
    mu_node.link = log_link();
    le::pointwise_node th_node;
    th_node.kind = le::pointwise_node_kind::link;
    th_node.input[0] = 1;
    th_node.link = log_link();
    s.nodes = {mu_node, th_node};  // values 2, 3
    s.param_value = {2, 3};
    s.distrib_instance = le::make_row_distrib_instance(ld::negbin2_distrib{1.0, 1.0});
    s.reduction.recursion.filtered_predictors = {0, 1};
    s.reduction.recursion.terms = {
        {0, scr, 0, 1, 4}, {0, lvl, 0, 1, 5}, {1, scr, 1, 1, 6}, {1, lvl, 1, 1, 7}, {0, scr, 1, 1, 8},
    };
    s.reduction.recursion.start = le::row_recursion_start::stationary;
  } else {
    throw std::invalid_argument("joint_reference_spec: unknown model " + model);
  }
  return s;
}

// Simulated gas_joint Student t (nu = 5) specification: shape 0 is J1's model, shape 1 is J4's model with
// N(0, 1) exogenous covariates, and shape 2 is J3's model. Data are simulated forward at truth with starts 0.
inline le::row_model_spec joint_simulated_spec(int n_series, int T, int shape, std::uint64_t seed,
                                               std::vector<double>* truth = nullptr) {
  if (shape < 0 || shape > 2) throw std::invalid_argument("joint_simulated_spec: shape must be 0 to 2");

  constexpr double b0 = 0.3;
  constexpr double b1 = -0.4;
  constexpr double g0 = -0.2;
  constexpr double g1 = 0.25;
  constexpr double c01[6] = {0.5, 0.6, 0.1, 0.5, 0.2, 0.05};
  constexpr double gm0 = 0.3;
  constexpr double gm1 = -0.2;
  constexpr double gs0 = 0.1;
  constexpr double c2[4] = {0.5, 0.6, 0.2, -0.1};

  rng r(seed);
  const int n = n_series * T;
  std::vector<int> ser;
  std::vector<double> ord, y, z, w, exog;
  ser.reserve(static_cast<std::size_t>(n));
  ord.reserve(static_cast<std::size_t>(n));
  y.reserve(static_cast<std::size_t>(n));
  z.reserve(static_cast<std::size_t>(n));
  w.reserve(static_cast<std::size_t>(n));
  if (shape == 1) exog.reserve(static_cast<std::size_t>(2 * n));

  for (int s_idx = 0; s_idx < n_series; ++s_idx) {
    double f0 = 0.0;
    double f1 = 0.0;
    double u1_prev = 0.0;
    for (int t = 0; t < T; ++t) {
      const double zv = r.norm();
      const double wv = r.norm();
      const double x0v = shape == 1 ? r.norm() : 0.0;
      const double x1v = shape == 1 ? r.norm() : 0.0;
      const double mu = b0 + b1 * zv + f0;
      const double log_sig = g0 + g1 * wv + (shape == 2 ? 0.0 : f1);
      const double sigma = std::exp(log_sig);
      const double e = r.norm() / std::sqrt(2.0 * r.gamma(2.5) / 5.0);
      const double yv = mu + sigma * e;
      const double res = yv - mu;
      const double denom = 5.0 * sigma * sigma + res * res;
      const double u0 = 6.0 * res / denom;
      const double u1 = 6.0 * res * res / denom - 1.0;

      if (shape == 0) {
        const double f0_next = c01[0] * u0 + c01[1] * f0 + c01[4] * u1;
        const double f1_next = c01[2] * u1 + c01[3] * f1 + c01[5] * u0;
        f0 = f0_next;
        f1 = f1_next;
      } else if (shape == 1) {
        const double f0_next = c01[0] * u0 + c01[1] * f0 + c01[4] * u1 + gm0 * x0v + gm1 * x1v;
        const double f1_next = c01[2] * u1 + c01[3] * f1 + c01[5] * u0 + gs0 * x0v;
        f0 = f0_next;
        f1 = f1_next;
      } else {
        const double f0_next = c2[0] * u0 + c2[1] * f0 + c2[2] * u1 + c2[3] * u1_prev;
        u1_prev = u1;
        f0 = f0_next;
      }

      ser.push_back(s_idx);
      ord.push_back(static_cast<double>(t));
      y.push_back(yv);
      z.push_back(zv);
      w.push_back(wv);
      if (shape == 1) {
        exog.push_back(x0v);
        exog.push_back(x1v);
      }
    }
  }

  if (truth != nullptr) {
    if (shape == 0) {
      *truth = {b0, b1, g0, g1, c01[0], c01[1], c01[2], c01[3], c01[4], c01[5]};
    } else if (shape == 1) {
      *truth = {b0, b1, g0, g1, c01[0], c01[1], c01[2], c01[3], c01[4], c01[5], gm0, gm1, gs0};
      truth->insert(truth->end(), static_cast<std::size_t>(2 * n_series), 0.0);
    } else {
      *truth = {b0, b1, g0, g1, c2[0], c2[1], c2[2], c2[3]};
    }
  }

  constexpr auto lvl = le::row_recursion_source::level;
  constexpr auto scr = le::row_recursion_source::score;
  const std::vector<double> one(static_cast<std::size_t>(n), 1.0);

  le::row_model_spec s;
  s.distrib = 0;
  s.n_predictors = 2;
  s.y = y;
  s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
              le::design_column(1, w, 3)};

  le::pointwise_node sig;
  sig.kind = le::pointwise_node_kind::link;
  sig.input[0] = 1;
  sig.link = log_link();
  s.nodes = {sig};  // value 2
  s.param_value = {0, 2};
  s.distrib_instance = le::make_row_distrib_instance(
      ld::fixed<ld::coord_of<ld::student_t1_distrib>("nu")>(ld::student_t1_distrib{0, 1, 5}, 5.0));

  s.reduction.kind = le::row_reduction_kind::recursion;
  s.reduction.recursion.series = ser;
  s.reduction.recursion.order = ord;
  s.reduction.recursion.step = 2;
  s.reduction.recursion.state_predictor = 0;

  if (shape == 0) {
    s.n_global = 10;
    s.reduction.recursion.filtered_predictors = {0, 1};
    s.reduction.recursion.terms = {
        {0, scr, 0, 1, 4}, {0, lvl, 0, 1, 5}, {1, scr, 1, 1, 6},
        {1, lvl, 1, 1, 7}, {0, scr, 1, 1, 8}, {1, scr, 0, 1, 9},
    };
    s.reduction.recursion.start = le::row_recursion_start::stationary;
  } else if (shape == 1) {
    s.n_global = 13;
    s.group = ser;
    s.n_groups = n_series;
    s.group_width = 2;
    s.reduction.recursion.filtered_predictors = {0, 1};
    s.reduction.recursion.terms = {
        {0, scr, 0, 1, 4}, {0, lvl, 0, 1, 5}, {1, scr, 1, 1, 6},
        {1, lvl, 1, 1, 7}, {0, scr, 1, 1, 8}, {1, scr, 0, 1, 9},
    };
    s.reduction.recursion.n_exog = 2;
    s.reduction.recursion.exog = exog;
    s.reduction.recursion.exog_terms = {{0, 0, 10}, {0, 1, 11}, {1, 0, 12}};
    s.reduction.recursion.start = le::row_recursion_start::free;
    s.reduction.recursion.start_slots = {13, 14};
  } else {
    s.n_global = 8;
    s.reduction.recursion.filtered_predictors = {0};
    s.reduction.recursion.driver_predictors = {1};
    s.reduction.recursion.terms = {
        {0, scr, 0, 1, 4}, {0, lvl, 0, 1, 5}, {0, scr, 1, 1, 6}, {0, scr, 1, 2, 7},
    };
    s.reduction.recursion.start = le::row_recursion_start::given;
    s.reduction.recursion.start_given.assign(static_cast<std::size_t>(n_series), 0.0);
  }
  return s;
}

// The DAX-shaped gas_joint model of engine_recursive_joint_scaled.py on the two-series data: Student t with mu, sigma
// and nu free (distrib 2 of joint_distribs), eta_0 = b0 + b1 z, eta_1 = g0 + g1 w + f^(0), eta_2 = c0 + f^(1),
// sigma = exp(eta_1), nu = exp(eta_2); levels on log sigma and log nu, own and cross loadings of the joint score
// I^(-d) s over (eta_1, eta_2), own persistence, stationary start; x = (b0, b1, g0, g1, c0, a00, p00, a11, p11, a01,
// a10), then a random intercept per series on eta_0 when group_effect; data names a file of the reference directory.
inline le::row_model_spec dax_reference_spec(double d, bool force_union = false, bool group_effect = false,
                                             const std::string& data = "engine_recursive_joint_data.csv",
                                             int copies = 1) {
  std::ifstream f(std::string(LAPLACE_REFERENCE_DIR) + "/" + data);
  if (!f.good()) throw std::runtime_error("cannot read " + data);
  std::string line;
  std::getline(f, line);
  std::vector<int> ser;
  std::vector<double> ord, z, w, y;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const auto c = detail::split_csv(line);
    ser.push_back(std::stoi(c[0]));
    ord.push_back(std::stod(c[1]));
    z.push_back(detail::parse_hex(c[2]));
    w.push_back(detail::parse_hex(c[3]));
    y.push_back(detail::parse_hex(c[4]));
  }
  // copies > 1 repeats the panel as further series (for the benchmark)
  const std::size_t n1 = y.size();
  const int s1 = *std::max_element(ser.begin(), ser.end()) + 1;
  for (int k = 1; k < copies; ++k) {
    for (std::size_t i = 0; i < n1; ++i) {
      ser.push_back(ser[i] + k * s1);
      ord.push_back(ord[i]);
      z.push_back(z[i]);
      w.push_back(w[i]);
      y.push_back(y[i]);
    }
  }
  const std::vector<double> one(y.size(), 1.0);
  constexpr auto lvl = le::row_recursion_source::level;
  constexpr auto scr = le::row_recursion_source::score;
  le::row_model_spec s;
  s.distrib = 2;
  s.n_predictors = 3;
  s.y = y;
  s.design = {le::design_column(0, one, 0), le::design_column(0, z, 1), le::design_column(1, one, 2),
              le::design_column(1, w, 3), le::design_column(2, one, 4)};
  s.n_global = 11;
  le::pointwise_node sig, nu;
  sig.kind = nu.kind = le::pointwise_node_kind::link;
  sig.input[0] = 1;
  nu.input[0] = 2;
  sig.link = nu.link = log_link();
  s.nodes = {sig, nu};  // values 3 and 4
  s.param_value = {0, 3, 4};
  s.distrib_instance = le::make_row_distrib_instance(ld::student_t1_distrib{0, 1, 5});
  s.reduction.kind = le::row_reduction_kind::recursion;
  s.reduction.recursion.series = ser;
  s.reduction.recursion.order = ord;
  s.reduction.recursion.step = 2;
  s.reduction.recursion.state_predictor = 1;
  s.reduction.recursion.force_union = force_union;
  s.reduction.recursion.filtered_predictors = {1, 2};
  s.reduction.recursion.terms = {
      {0, scr, 0, 1, 5}, {0, lvl, 0, 1, 6}, {1, scr, 1, 1, 7}, {1, lvl, 1, 1, 8}, {0, scr, 1, 1, 9}, {1, scr, 0, 1, 10},
  };
  s.reduction.recursion.start = le::row_recursion_start::stationary;
  s.reduction.recursion.score_power = d;
  if (group_effect) {
    s.group = ser;
    s.n_groups = *std::max_element(ser.begin(), ser.end()) + 1;
    s.group_width = 1;
    s.design.push_back(le::design_group_effect(s, 0, one, 0));
  }
  return s;
}

}  // namespace engine_test

// a program that does not link the explicit-instantiation units of the tests (the benchmarks) defines
// LAPLACE_TEST_NO_EXTERN_INSTANCES and compiles these kernels itself
#ifndef LAPLACE_TEST_NO_EXTERN_INSTANCES
#include "recursion_instances.hpp"
#endif
