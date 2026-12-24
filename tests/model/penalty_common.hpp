// Shared by the tests of lower_penalties(): the sum of the penalty terms of a model as the engine computes it, with the
// gradient in the coefficients, against the same sum written by hand.
#pragma once

#include "lower_common.hpp"

#include <laplace/model/penalty_lowering.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace penalty_test {

using namespace lower_test;

inline lm::lowered_penalties penalties_of(const lm::model_description& m, const lm::data_table& data = small_table()) {
  return lm::lower_penalties(m, data, lowered(m, data));
}

struct penalty_sum {
  double value = 0.0;
  numbers gradient;
};
using penalty_function = std::function<penalty_sum(const numbers&)>;

// terms whose hyperparameters are all held
inline penalty_sum sum_of(const std::vector<le::penalty_term>& terms, const numbers& x) {
  penalty_sum s{0.0, numbers(x.size(), 0.0)};
  for (const le::penalty_term& t : terms) {
    for (const int source : t.theta_source) REQUIRE(source < 0);
    const auto e = t.penalty->clone();
    e->set_theta(t.theta_value.data());
    for (const std::vector<int>& r : t.replicates) {
      REQUIRE(static_cast<int>(r.size()) == e->dim());
      numbers beta, g(r.size(), 0.0);
      for (const int c : r) beta.push_back(x.at(static_cast<std::size_t>(c)));
      s.value += e->value(beta.data());
      if (e->beta_regularity() >= 1) e->derivative(1, 0, nullptr, beta.data(), g.data());
      for (std::size_t k = 0; k < r.size(); ++k) s.gradient[static_cast<std::size_t>(r[k])] += g[k];
    }
  }
  return s;
}

// The terms of the model when its estimated hyperparameters have these natural values.
inline std::vector<le::penalty_term> terms_at(lm::lowered_penalties p, const numbers& natural) {
  REQUIRE(natural.size() == p.coordinates.size());
  for (lm::penalized_block& b : p.blocks)
    for (lm::hyperparameter_source& s : b.sources)
      if (s.coordinate >= 0) s = {-1, natural[static_cast<std::size_t>(s.coordinate)]};
  return lm::make_lowered_penalty_terms(p, 0);
}

inline double relative(double a, double b) { return std::fabs(a - b) / std::fmax(1.0, std::fabs(b)); }

// At three points of `size` coordinates. The errors, which LAPLACE_PRINT_ERRORS prints, are at most 6e-16.
inline void check_same_penalty(const std::string& what, const std::vector<le::penalty_term>& terms, std::size_t size,
                               const penalty_function& by_hand, double bound = 1e-14) {
  CAPTURE(what);
  double worst = 0.0;
  for (int point = 0; point < 3; ++point) {
    numbers x(size);
    for (std::size_t k = 0; k < size; ++k) x[k] = 0.8 * std::sin(1.3 * static_cast<double>(k) + point + 0.4);
    const penalty_sum a = sum_of(terms, x), b = by_hand(x);
    REQUIRE(std::isfinite(b.value));
    worst = std::fmax(worst, relative(a.value, b.value));
    for (std::size_t k = 0; k < size; ++k) worst = std::fmax(worst, relative(a.gradient[k], b.gradient[k]));
  }
  if (std::getenv("LAPLACE_PRINT_ERRORS") != nullptr) std::printf("%-60s %.3g\n", what.c_str(), worst);
  CHECK(worst <= bound);
}
inline void check_same_penalty(const std::string& what, const std::vector<le::penalty_term>& terms, std::size_t size,
                               const std::vector<le::penalty_term>& by_hand) {
  check_same_penalty(what, terms, size, [&](const numbers& x) { return sum_of(by_hand, x); });
}

// The log-determinant of a positive definite matrix by rows: elimination without exchanges, whose pivots multiply to it.
inline double log_determinant(numbers a, std::size_t n) {
  double s = 0.0;
  for (std::size_t k = 0; k < n; ++k) {
    REQUIRE(a[k * n + k] > 0.0);
    s += std::log(a[k * n + k]);
    for (std::size_t i = k + 1; i < n; ++i)
      for (std::size_t j = n; j-- > k;) a[i * n + j] -= a[i * n + k] / a[k * n + k] * a[k * n + j];
  }
  return s;
}

// Adds minus the log-density of a Gaussian of mean zero and precision `q`, by rows, on some coordinates.
inline void add_gaussian(penalty_sum& s, const numbers& x, const std::vector<int>& coordinates, const numbers& q) {
  const std::size_t n = coordinates.size();
  REQUIRE(q.size() == n * n);
  const auto at = [&](std::size_t i) { return static_cast<std::size_t>(coordinates[i]); };
  for (std::size_t i = 0; i < n; ++i) {
    double qx = 0.0;
    for (std::size_t j = 0; j < n; ++j) qx += q[i * n + j] * x[at(j)];
    s.gradient[at(i)] += qx;
    s.value += 0.5 * x[at(i)] * qx + 0.5 * std::log(2.0 * std::acos(-1.0));
  }
  s.value -= 0.5 * log_determinant(q, n);
}

// D D' for the matrix D of the first differences of n numbers, whose row k is -1 in place k and 1 in place k + 1
inline numbers difference_gram(std::size_t n) {
  numbers d((n - 1) * n, 0.0), gram((n - 1) * (n - 1), 0.0);
  for (std::size_t k = 0; k + 1 < n; ++k) d[k * n + k] = -1.0, d[k * n + k + 1] = 1.0;
  for (std::size_t i = 0; i + 1 < n; ++i)
    for (std::size_t j = 0; j + 1 < n; ++j)
      for (std::size_t k = 0; k < n; ++k) gram[i * (n - 1) + j] += d[i * n + k] * d[j * n + k];
  return gram;
}

// Adds minus the log-density of coefficients whose first differences u = D x are independent Gaussians. It is a density
// on the coefficients that sum to zero: with z their coordinates in an orthonormal basis, du = det(D D')^(1/2) dz, so the
// density of z is that of u times det(D D')^(1/2).
inline void add_gaussian_differences(penalty_sum& s, const numbers& x, const std::vector<int>& coordinates, double sd) {
  const std::size_t n = coordinates.size();
  for (std::size_t k = 1; k < n; ++k) {
    const auto a = static_cast<std::size_t>(coordinates[k - 1]), b = static_cast<std::size_t>(coordinates[k]);
    const double r = (x[b] - x[a]) / sd;
    s.value += 0.5 * r * r + std::log(sd) + 0.5 * std::log(2.0 * std::acos(-1.0));
    s.gradient[b] += r / sd, s.gradient[a] -= r / sd;
  }
  s.value -= 0.5 * log_determinant(difference_gram(n), n - 1);
}

// the precision of two coordinates with these standard deviations and this correlation
inline numbers pair_precision(double s1, double s2, double r) {
  const double d = 1.0 - r * r;
  return {1.0 / (s1 * s1 * d), -r / (s1 * s2 * d), -r / (s1 * s2 * d), 1.0 / (s2 * s2 * d)};
}

inline labels coordinate_names(const lm::lowered_penalties& p) {
  labels names;
  for (const lm::penalty_coordinate& c : p.coordinates) names.push_back(c.name);
  return names;
}

inline bool decided(const lm::lowered_penalties& p, const std::string& text) {
  return std::ranges::any_of(p.decisions, [&](const lm::lowering_decision& d) { return d.text == text; });
}

// The model is valid and can be lowered, and its penalties are refused with this code and this text.
inline void check_penalties_refused(const lm::model_description& m, code expected, const std::string& text,
                                    const lm::data_table& data = small_table()) {
  const lm::lowered_model low = lowered(m, data);
  try {
    lm::lower_penalties(m, data, low);
  } catch (const lm::model_error& error) {
    CHECK(static_cast<int>(error.code()) == static_cast<int>(expected));
    CHECK(std::string(error.what()) == text);
    return;
  }
  FAIL_CHECK("nothing was refused; expected: " << text);
}

}  // namespace penalty_test
