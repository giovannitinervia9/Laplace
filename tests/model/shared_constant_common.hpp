// Shared by the tests of a smooth that several equations read: its basis and its penalty written here, and data with one
// response or two.
#pragma once

#include "fit_common.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace shared_constant_test {

using namespace fit_test;

inline constexpr int functions = 7;  // of the basis, cubic, with equally spaced knots on [0, 1] and beyond

inline lm::term_sum curve(const std::string& column) {
  return lm::smooth_term(column, {.dimension = functions, .penalty = lm::difference_penalty(2), .range = lm::value_range{0.0, 1.0}});
}

// the values of the basis by rows, from the recursion that defines a B-spline
inline numbers basis_at(const numbers& x) {
  constexpr double step = 1.0 / (functions - 3);
  numbers out;
  for (const double v : x) {
    std::array<double, functions + 3> b{};
    for (int j = 0; j < functions + 3; ++j) {
      const double from = (j - 3) * step;
      b[static_cast<std::size_t>(j)] = from <= v && v < from + step ? 1.0 : 0.0;
    }
    for (int degree = 1; degree <= 3; ++degree)
      for (int j = 0; j < functions + 3 - degree; ++j) {
        const double at = (v - (j - 3) * step) / (degree * step);
        const auto k = static_cast<std::size_t>(j);
        b[k] = at * b[k] + ((degree + 1) / static_cast<double>(degree) - at) * b[k + 1];
      }
    out.insert(out.end(), b.begin(), b.begin() + functions);
  }
  return out;
}

// D' D, with D the second differences
inline numbers penalty_matrix() {
  constexpr std::size_t k = functions;
  numbers s(k * k, 0.0);
  constexpr double d[3] = {1.0, -2.0, 1.0};
  for (std::size_t r = 0; r + 2 < k; ++r)
    for (std::size_t i = 0; i < 3; ++i)
      for (std::size_t j = 0; j < 3; ++j) s[(r + i) * k + r + j] += d[i] * d[j];
  return s;
}

struct curve_data {
  numbers x, mirrored, y, a, b;        // the tables read these vectors where they are
  numbers both, twice, turned, second;
  lm::data_table table;                // y with a scale that moves with the curve; a and b with two constants
  lm::data_table stacked;              // a and b in one column, `second` being 1 for b
  curve_data(const curve_data&) = delete;
  explicit curve_data(int n) {
    et::rng r(93);
    for (int i = 0; i < n; ++i) {
      x.push_back(0.999 * r.unif()), mirrored.push_back(1.0 - x.back());
      const double f = 0.6 * std::sin(5.0 * x.back());
      y.push_back(f + std::exp(-1.0 + f) * r.norm());
      a.push_back(f + 0.4 * r.norm()), b.push_back(1.5 + f + 0.4 * r.norm());
    }
    table.add_column("x", x), table.add_column("m", mirrored);
    table.add_column("y", y), table.add_column("a", a), table.add_column("b", b);
    both = a, twice = x, turned = mirrored, second.assign(a.size(), 0.0);
    both.insert(both.end(), b.begin(), b.end());
    twice.insert(twice.end(), x.begin(), x.end());
    turned.insert(turned.end(), mirrored.begin(), mirrored.end());
    second.resize(both.size(), 1.0);
    stacked.add_column("y", both), stacked.add_column("x", twice), stacked.add_column("m", turned);
    stacked.add_column("second", second);
  }
};

inline double lambda_of(const lm::fitted_model& f) { return f.hyper_table().numbers("estimate").at(0); }

}  // namespace shared_constant_test
