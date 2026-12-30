// Numerical helpers for checking a user-written distribution law. Private to src/model.
#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace laplace::model::detail_check_law {

// Formats a number with up to 10 significant digits, or "NaN", "Inf", "-Inf".
inline std::string number_text(double v) {
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return v > 0.0 ? "Inf" : "-Inf";
  char buffer[48];
  const auto r = std::to_chars(buffer, buffer + sizeof buffer, v == 0.0 ? 0.0 : v, std::chars_format::general, 10);
  return {buffer, r.ptr};
}

// Four-point central difference at step h and at h / 2, with the largest magnitude read per component.
struct central_difference {
  std::vector<double> value;
  std::vector<double> half;
  std::vector<double> largest;
  double step = 0.0;
  bool usable = false;
};

// Computes the four-point central difference of f at 0 with step h = 1e-3 * reach and at h / 2.
inline central_difference difference_of(const std::function<std::vector<double>(double)>& f, double reach) {
  central_difference d;
  if (!(reach > 0.0) || !std::isfinite(reach)) return d;
  const double h = 1e-3 * reach;
  const std::vector<double> fm2 = f(-2.0 * h);
  const std::vector<double> fm1 = f(-h);
  const std::vector<double> fmh = f(-0.5 * h);
  const std::vector<double> fph = f(0.5 * h);
  const std::vector<double> fp1 = f(h);
  const std::vector<double> fp2 = f(2.0 * h);
  const std::size_t n = fm2.size();
  if (n == 0 || fm1.size() != n || fmh.size() != n || fph.size() != n || fp1.size() != n || fp2.size() != n) return d;
  d.value.resize(n);
  d.half.resize(n);
  d.largest.resize(n);
  d.step = h;
  for (std::size_t i = 0; i < n; ++i) {
    const double a = fm2[i], b = fm1[i], c = fmh[i], e = fph[i], g = fp1[i], k = fp2[i];
    if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c) || !std::isfinite(e) || !std::isfinite(g) ||
        !std::isfinite(k))
      return {};
    d.value[i] = (a - 8.0 * b + 8.0 * g - k) / (12.0 * h);
    d.half[i] = (b - 8.0 * c + 8.0 * e - g) / (6.0 * h);
    d.largest[i] = std::max({std::abs(a), std::abs(b), std::abs(c), std::abs(e), std::abs(g), std::abs(k)});
    if (!std::isfinite(d.value[i]) || !std::isfinite(d.half[i])) return {};
  }
  d.usable = true;
  return d;
}

// Tolerance for comparing an exact derivative against a central difference estimate; `size` is the largest of the
// derivatives of the same order. The points of the check have numbers near 1, so what is far below 1 is rounding.
inline double tolerance_of(double exact, const central_difference& d, std::size_t i, double size) {
  return 1e-6 * std::abs(exact) + 20.0 * std::abs(d.value[i] - d.half[i]) + 0x1p-40 * d.largest[i] / d.step +
         0x1p-36 * std::max(1.0, size);
}

// The largest magnitude among some numbers.
inline double largest_of(const std::vector<double>& v) {
  double m = 0.0;
  for (double x : v) m = std::max(m, std::abs(x));
  return m;
}

// All sorted multi-indices i_1 <= ... <= i_K in [0, P), in lexicographic order.
inline std::vector<std::vector<int>> sorted_indices(int P, int K) {
  std::vector<std::vector<int>> out;
  if (K == 0) {
    out.emplace_back();
    return out;
  }
  if (P <= 0 || K < 0) return out;
  std::vector<int> cur(static_cast<std::size_t>(K), 0);
  for (;;) {
    out.push_back(cur);
    int pos = K - 1;
    while (pos >= 0 && cur[static_cast<std::size_t>(pos)] == P - 1) --pos;
    if (pos < 0) break;
    const int next = cur[static_cast<std::size_t>(pos)] + 1;
    for (int j = pos; j < K; ++j) cur[static_cast<std::size_t>(j)] = next;
  }
  return out;
}

// Maps a real number t strictly into the open domain (lower, upper).
inline double value_inside(double lower, double upper, double t) {
  const bool lo = std::isfinite(lower);
  const bool hi = std::isfinite(upper);
  if (!lo && !hi) return t;
  if (lo && !hi) return lower + std::exp(t);
  if (!lo && hi) return upper - std::exp(-t);
  return lower + (upper - lower) / (1.0 + std::exp(-t));
}

}  // namespace laplace::model::detail_check_law
