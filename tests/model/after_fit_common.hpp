// Shared by the tests of what follows a fit: a covariance times the matrix that it is the inverse of.
#pragma once

#include "fit_common.hpp"

#include "../../src/model/fitted_model_data.hpp"

namespace after_fit_test {

using namespace fit_test;

// The information of the log-likelihood plus the curvature of the penalties, over the coordinates `j`, by rows.
inline numbers curvature_of(const lm::fitted_model& f, const std::vector<int>& j) {
  const std::size_t n = j.size();
  numbers a(n * n, 0.0);
  const auto place = [&](int c) { return static_cast<std::size_t>(std::ranges::find(j, c) - j.begin()); };
  for (const le::symmetric_entries* e : {&f.data().information, &f.data().penalty_curvature})
    for (std::size_t q = 0; q < e->value.size(); ++q) {
      const std::size_t r = place(e->row[q]), c = place(e->column[q]);
      if (r == n || c == n) continue;
      a[r * n + c] += e->value[q];
      if (r != c) a[c * n + r] += e->value[q];
    }
  return a;
}

// The largest entry of a b - 1, two matrices of dimension n by rows.
inline double distance_from_inverse(const numbers& a, const numbers& b, std::size_t n) {
  double worst = 0.0;
  for (std::size_t r = 0; r < n; ++r)
    for (std::size_t c = 0; c < n; ++c) {
      double v = r == c ? -1.0 : 0.0;
      for (std::size_t k = 0; k < n; ++k) v += a[r * n + k] * b[k * n + c];
      worst = std::fmax(worst, std::fabs(v));
    }
  return worst;
}

}  // namespace after_fit_test
