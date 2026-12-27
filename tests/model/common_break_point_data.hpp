// Shared by the tests of break-points at places common to all the rows: data, least squares written here, and the columns of a
// change at a known place.
#pragma once

#include "fit_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace common_break_point_test {

using namespace fit_test;

struct least_squares {
  numbers beta, inverse;  // of the matrix of the products, by rows
  double rss = 0.0;
};

// Gauss-Jordan with row exchanges on the normal equations: for a few well separated columns.
inline least_squares regress(const std::vector<numbers>& columns, const numbers& y) {
  const std::size_t p = columns.size(), w = 2 * p;
  const auto dot = [&](const numbers& a, const numbers& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < y.size(); ++i) s += a[i] * b[i];
    return s;
  };
  numbers a(p * w, 0.0);
  for (std::size_t r = 0; r < p; ++r) {
    for (std::size_t c = 0; c < p; ++c) a[r * w + c] = dot(columns[r], columns[c]);
    a[r * w + p + r] = 1.0;
  }
  for (std::size_t k = 0; k < p; ++k) {
    std::size_t pivot = k;
    for (std::size_t r = k + 1; r < p; ++r)
      if (std::fabs(a[r * w + k]) > std::fabs(a[pivot * w + k])) pivot = r;
    for (std::size_t c = 0; c < w; ++c) std::swap(a[k * w + c], a[pivot * w + c]);
    const double by = a[k * w + k];
    for (std::size_t c = 0; c < w; ++c) a[k * w + c] /= by;
    for (std::size_t r = 0; r < p; ++r) {
      if (r == k) continue;
      const double times = a[r * w + k];
      for (std::size_t c = 0; c < w; ++c) a[r * w + c] -= times * a[k * w + c];
    }
  }
  least_squares out{numbers(p, 0.0), numbers(p * p, 0.0)};
  for (std::size_t r = 0; r < p; ++r)
    for (std::size_t c = 0; c < p; ++c) {
      out.inverse[r * p + c] = a[r * w + p + c];
      out.beta[r] += a[r * w + p + c] * dot(columns[c], y);
    }
  for (std::size_t i = 0; i < y.size(); ++i) {
    double e = y[i];
    for (std::size_t r = 0; r < p; ++r) e -= out.beta[r] * columns[r][i];
    out.rss += e * e;
  }
  return out;
}

inline numbers map(const numbers& z, const std::function<double(double)>& f) {
  numbers out;
  for (const double v : z) out.push_back(f(v));
  return out;
}
inline numbers after(const numbers& z, double place) { return map(z, [=](double v) { return v > place ? 1.0 : 0.0; }); }
inline numbers beyond(const numbers& z, double place) { return map(z, [=](double v) { return std::max(v - place, 0.0); }); }

inline numbers distinct(numbers z) {
  std::ranges::sort(z);
  z.erase(std::ranges::unique(z).begin(), z.end());
  return z;
}

// One change of slope in a line: the best place by least squares in each cell of the column, where the place is a ratio of two
// coefficients, and at each value of it, among the places that leave three values on each side.
struct best_slope {
  double place = 0.0, rss = std::numeric_limits<double>::infinity();
  bool inside = false;  // the place is between two values
};
inline best_slope search_slope(const numbers& z, const numbers& y) {
  const numbers one(z.size(), 1.0), v = distinct(z);
  best_slope best;
  const auto keep = [&](double place, bool inside) {
    const double rss = regress({one, z, beyond(z, place)}, y).rss;
    if (rss < best.rss) best = {place, rss, inside};
  };
  for (std::size_t k = 2; k + 3 < v.size(); ++k) {  // k + 1 values up to v[k], at least three beyond
    keep(v[k], false);
    const double middle = 0.5 * (v[k] + v[k + 1]);
    const numbers beta = regress({one, z, beyond(z, middle), after(z, middle)}, y).beta;
    const double place = middle - beta[3] / beta[2];
    if (place > v[k] && place < v[k + 1]) keep(place, true);
  }
  return best;
}

inline lm::term_sum one() { return lm::intercept_term(); }
inline lm::break_point_model_term breaks(lm::break_point_change kind = lm::slope_change, int count = 1) {
  return lm::break_point_term("z", {.kind = kind, .count = count});
}
inline lm::model_description model_of(lm::term_sum mean, const std::string& law = "gaussian1") {
  lm::model_description m;
  m.response("y", lm::named_distrib(law));
  m.parameter("mu") = std::move(mean);
  return m;
}

// a line with a change of slope of -1.1 at 6.2, and a second one of 1.6 at 13.1 when `two`
struct slope_data {
  numbers y, z;
  lm::data_table table;
  explicit slope_data(int n = 80, bool two = false, double sd = 0.35, unsigned seed = 77) {
    et::rng r(seed);
    for (int i = 0; i < n; ++i) {
      z.push_back(20.0 * (i + r.unif()) / n);
      y.push_back(1.0 + 0.5 * z.back() - 1.1 * std::max(z.back() - 6.2, 0.0) + (two ? 1.6 * std::max(z.back() - 13.1, 0.0) : 0.0) +
                  sd * r.norm());
    }
    table.add_column("y", y), table.add_column("z", z);
  }
};

inline lm::fit_options likelihood_options() {
  return {.method = lm::fit_method::penalized_likelihood, .inner_tolerance = 1e-12};
}

inline double criterion_number(const lm::fitted_model& f, const std::string& criterion, const std::string& column) {
  const lm::result_table t = f.information_criterion_table();
  return t.numbers(column)[row_of(t, {{"criterion", criterion}})];
}

}  // namespace common_break_point_test
