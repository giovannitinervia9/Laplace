// Shared by the tests of fit() with adaptive_quadrature: sample tables, tight quadrature options, and table lookups.
#pragma once

#include "fit_common.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace quadrature_fit_test {

using namespace fit_test;

struct count_data {
  static constexpr int n_groups = 30;
  static constexpr int per_group = 4;
  static constexpr int n_rows = n_groups * per_group;

  numbers x{
      -0.84, 1.38,  -1.26, 0.07,  1.71,  -0.6,  -0.47, -0.64, -0.29, 0.14,
      1.23,  -0.8,  -1.08, -0.16, -1.07, -0.14, -0.6,  -2.18, 0.24,  -0.26,
      0.9,   0.94,  1.47,  0.71,  0.82,  -0.29, 1.42,  1.5,   -0.66, -0.85,
      0.32,  1.11,  2.22,  1.22,  1.48,  0.95,  -1.01, -2,    -1.76, -0.14,
      1.55,  -0.8,  -0.07, 1.9,   -0.46, 0.56,  -0.89, -0.46, -0.72, -0.07,
      1.46,  0.19,  1.02,  -0.59, -0.11, -0.92, 0.75,  -0.11, -0.06, 0.23,
      -1.14, 0.85,  -0.58, 0.5,   -0.76, -0.34, -2.1,  -0.3,  -1.27, -0.28,
      -0.2,  -0.23, 0.35,  0.03,  0.41,  -0.16, 0.97,  0.12,  0.19,  -0.56,
      0.5,   -1.74, 0.98,  -0.02, 0.68,  -0.71, 2.39,  -0.47, -0.08, -0.52,
      0.93,  -1.06, 0.56,  0.9,   0.99,  0.38,  -0.35, -0.54, -0.18, -0.06,
      -2,    1.14,  0.68,  0.21,  -0.06, 0.89,  -0.23, -1.97, -0.75, 1.28,
      -0.95, 1.62,  2.6,   0.14,  -1.35, 0.8,   -1.55, 0.46,  0.05,  -0.2};
  numbers yb{
      0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 1,
      1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0,
      1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1,
      1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1,
      1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0,
      0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1};
  numbers yp{
      5, 6, 3, 2, 7, 1, 1, 3, 1, 0, 0, 0,  0, 0, 1, 1, 3, 2, 5, 2,
      3, 3, 3, 1, 4, 0, 1, 0, 1, 0, 4, 10, 0, 0, 0, 0, 0, 0, 0, 0,
      7, 0, 6, 11, 0, 2, 0, 0, 0, 2, 3, 2,  4, 2, 0, 1, 3, 2, 4, 4,
      1, 0, 1, 4,  1, 1, 2, 2, 0, 0, 0, 0,  3, 4, 2, 2, 1, 4, 2, 1,
      0, 0, 1, 1,  2, 0, 3, 1, 3, 10, 6, 4, 2, 3, 6, 1, 1, 0, 0, 1,
      0, 2, 2, 1,  1, 1, 1, 1, 3, 4,  1, 2, 0, 0, 0, 1, 0, 1, 0, 0};
  std::vector<int> g, row;
  labels groups, rows;
  lm::data_table table;

  count_data() {
    for (int k = 0; k < n_groups; ++k) groups.push_back("g" + std::to_string(k));
    for (int i = 0; i < n_rows; ++i) {
      g.push_back(i / per_group);
      row.push_back(i);
      rows.push_back("r" + std::to_string(i));
    }
    table.add_column("x", x);
    table.add_column("yb", yb);
    table.add_column("yp", yp);
    table.add_factor("g", g, groups);
    table.add_factor("row", row, rows);
  }
  count_data(const count_data&) = delete;
  count_data& operator=(const count_data&) = delete;
};

struct two_effect_data {
  static constexpr int n_groups = 60;
  static constexpr int per_group = 5;
  static constexpr int n_rows = n_groups * per_group;

  numbers yp, yg, x;
  std::vector<int> g;
  labels groups;
  lm::data_table table;

  two_effect_data() {
    et::rng r(41);
    yp.reserve(n_rows);
    yg.reserve(n_rows);
    x.reserve(n_rows);
    g.reserve(n_rows);
    groups.reserve(n_groups);
    for (int k = 0; k < n_groups; ++k) {
      groups.push_back("g" + std::to_string(k));
      const double n1 = r.norm();
      const double n2 = r.norm();
      const double a = 0.7 * n1;
      const double b = 0.3 * n1 + 0.4 * n2;
      for (int m = 0; m < per_group; ++m) {
        const double xi = r.norm();
        const double u = 0.5 * std::erfc(-r.norm() / std::sqrt(2.0));
        const double mean = std::exp(0.5 + a + (0.3 + b) * xi);
        double p = std::exp(-mean);
        double cdf = p;
        int count = 0;
        while (cdf < u && count < 100000) {
          ++count;
          p *= mean / static_cast<double>(count);
          cdf += p;
        }
        const double ygi = 1.0 + a + (0.5 + b) * xi + 0.6 * std::exp(0.3 * n2) * r.norm();
        yp.push_back(static_cast<double>(count));
        yg.push_back(ygi);
        x.push_back(xi);
        g.push_back(k);
      }
    }
    table.add_column("yp", yp);
    table.add_column("yg", yg);
    table.add_column("x", x);
    table.add_factor("g", g, groups);
  }
  two_effect_data(const two_effect_data&) = delete;
  two_effect_data& operator=(const two_effect_data&) = delete;
};

inline lm::fit_options quad_options(int points) {
  return {.integral = lm::adaptive_quadrature{.points = points}, .inner_tolerance = 1e-12, .outer_tolerance = 1e-9};
}

inline double hyper(const lm::fitted_model& f, const std::string& name, const std::string& column = "estimate") {
  const auto& t = f.hyper_table();
  return t.numbers(column)[row_of(t, {{"name", name}})];
}

inline bool has_event(const lm::fitted_model& f, const std::string& name) {
  return std::ranges::any_of(f.certificate().events, [&](const lm::certificate_event& e) { return e.name == name; });
}

}  // namespace quadrature_fit_test
