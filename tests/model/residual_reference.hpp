// Reference tails of the laws of a vector, by Simpson's rule on their densities, for the tests of the residuals.
#pragma once

#include "copula_reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <string>

namespace residual_reference_test {

using namespace copula_reference_test;

template <class F>
inline double simpson(double a, double b, int panels, F&& f) {
  const double h = (b - a) / (2.0 * panels);
  double sum = f(a) + f(b);
  for (int i = 1; i < 2 * panels; ++i) sum += (i % 2 ? 4.0 : 2.0) * f(a + i * h);
  return sum * h / 3.0;
}

// P(T > t), t >= 0, T a Student t with nu degrees of freedom: t = sqrt(nu) tan(h), and h = pi/2 - w^4
inline double student_tail(double t, double nu) {
  const auto f = [&](double w) { return std::pow(std::sin(w * w * w * w), nu - 1.0) * 4.0 * w * w * w; };
  const auto area = [&](double top) { return simpson(0.0, std::pow(top, 0.25), 1500, [&](double w) { return w == 0.0 ? 0.0 : f(w); }); };
  return 0.5 * area(std::atan2(std::sqrt(nu), t)) / area(0.5 * std::numbers::pi);
}

// The number z with P(T > |z|) = tail, of the sign asked for
inline double student_score(double tail, double nu, bool negative) {
  double lo = 0.0, hi = 1.0;
  while (student_tail(hi, nu) > tail) hi *= 2.0;
  for (int i = 0; i < 60; ++i) (student_tail(0.5 * (lo + hi), nu) > tail ? lo : hi) = 0.5 * (lo + hi);
  return negative ? -0.5 * (lo + hi) : 0.5 * (lo + hi);
}

inline double signed_score(double tail, double z) { return std::copysign(score(1.0 - tail, tail), z); }

// The largest distance between the distribution function of the values, NaN left out, and the standard Gaussian one, times
// the square root of their number: above 1.95 with probability 0.001 for a sample from it.
inline double kolmogorov(numbers y) {
  std::erase_if(y, [](double v) { return std::isnan(v); });
  std::ranges::sort(y);
  const double n = static_cast<double>(y.size());
  double worst = 0.0;
  for (std::size_t i = 0; i < y.size(); ++i) {
    const double F = Phi(y[i]), k = static_cast<double>(i);
    worst = std::max({worst, F - k / n, (k + 1.0) / n - F});
  }
  return worst * std::sqrt(n);
}

}  // namespace residual_reference_test
