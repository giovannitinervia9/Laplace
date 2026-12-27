// A model whose likelihood has a closed form: one jump at a random position, and nothing else by subject. Along the column the
// likelihood of the rows changes only where the position crosses a value of it, so the integral is a sum of normal probabilities.
#pragma once

#include <doctest/doctest.h>

#include <laplace/model/data_table.hpp>
#include <laplace/model/description.hpp>

#include "../engine/engine_models.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace break_point_exact {

using numbers = std::vector<double>;
// log f(y | eta, other), the density written with the standard library alone
using row_log_density = std::function<double(double y, double eta, double other)>;

struct jump_data {           // subject by subject, z increasing within each
  int subjects, rows;        // rows of each subject
  numbers y, z;              // subjects * rows
  std::vector<int> subject;
};

inline double normal_probability(double a, double b) {
  if (!(a < b)) return 0.0;
  constexpr double inv_sqrt2 = 0.70710678118654752440;
  if (a >= 0.0) return 0.5 * (std::erfc(a * inv_sqrt2) - std::erfc(b * inv_sqrt2));
  if (b <= 0.0) return 0.5 * (std::erfc(-b * inv_sqrt2) - std::erfc(-a * inv_sqrt2));
  return 0.5 * (std::erf(b * inv_sqrt2) + std::erf(-a * inv_sqrt2));
}

struct subject_answer {
  double log_likelihood, position_mean, position_deviation;
};

inline subject_answer exact_subject(const jump_data& d, int g, const numbers& p, const row_log_density& f) {
  constexpr double inf = std::numeric_limits<double>::infinity();
  constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  constexpr double inv_sqrt_2pi = 0.39894228040143267794;
  const double s = std::exp(p[0]), base = p[1], change = p[2], pos = p[3], other = p[4];
  const int J = d.rows;
  const std::size_t offset = static_cast<std::size_t>(g) * static_cast<std::size_t>(J);

  numbers before(static_cast<std::size_t>(J)), after(static_cast<std::size_t>(J));
  for (int j = 0; j < J; ++j) {
    const double y = d.y[offset + static_cast<std::size_t>(j)];
    before[static_cast<std::size_t>(j)] = f(y, base, other);
    after[static_cast<std::size_t>(j)] = f(y, base + change, other);
  }

  const int pieces = J + 1;
  numbers a_end(static_cast<std::size_t>(pieces)), b_end(static_cast<std::size_t>(pieces));
  numbers w(static_cast<std::size_t>(pieces)), lw(static_cast<std::size_t>(pieces), -inf);
  double max_lw = -inf;
  for (int m = 0; m < pieces; ++m) {
    const auto um = static_cast<std::size_t>(m);
    a_end[um] = m == 0 ? -inf : (d.z[offset + static_cast<std::size_t>(m - 1)] - pos) / s;
    b_end[um] = m == J ? inf : (d.z[offset + static_cast<std::size_t>(m)] - pos) / s;
    w[um] = normal_probability(a_end[um], b_end[um]);
    if (w[um] == 0.0) continue;
    double l_m = 0.0;
    for (int j = 0; j < m; ++j) l_m += before[static_cast<std::size_t>(j)];
    for (int j = m; j < J; ++j) l_m += after[static_cast<std::size_t>(j)];
    lw[um] = l_m + std::log(w[um]);
    if (lw[um] > max_lw) max_lw = lw[um];
  }
  if (!std::isfinite(max_lw)) return {-inf, nan, nan};

  const auto phi = [](double x) { return std::isfinite(x) ? inv_sqrt_2pi * std::exp(-0.5 * x * x) : 0.0; };
  const auto x_phi = [&](double x) { return std::isfinite(x) ? x * phi(x) : 0.0; };

  double sum_w = 0.0, sum_z1 = 0.0, sum_z2 = 0.0;
  for (int m = 0; m < pieces; ++m) {
    const auto um = static_cast<std::size_t>(m);
    if (w[um] == 0.0 || !std::isfinite(lw[um])) continue;
    const double weight = std::exp(lw[um] - max_lw);
    const double a = a_end[um], b = b_end[um];
    const double e1 = (phi(a) - phi(b)) / w[um];
    const double e2 = 1.0 + (x_phi(a) - x_phi(b)) / w[um];
    sum_w += weight;
    sum_z1 += weight * e1;
    sum_z2 += weight * e2;
  }
  const double mean_z = sum_z1 / sum_w;
  const double var_z = std::max(0.0, sum_z2 / sum_w - mean_z * mean_z);
  return {max_lw + std::log(sum_w), pos + s * mean_z, s * std::sqrt(var_z)};
}

inline double exact_log_likelihood(const jump_data& d, const numbers& p, const row_log_density& f) {
  double total = 0.0;
  for (int g = 0; g < d.subjects; ++g) total += exact_subject(d, g, p, f).log_likelihood;
  return total;
}

struct exact_maximum {
  numbers p;
  numbers standard_error;
  double log_likelihood;
};

namespace detail {

inline bool invert_matrix(const numbers& a, std::size_t n, numbers& inv) {
  numbers aug(n * 2 * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) aug[i * 2 * n + j] = a[i * n + j];
    aug[i * 2 * n + n + i] = 1.0;
  }
  for (std::size_t col = 0; col < n; ++col) {
    std::size_t pivot = col;
    double best = std::fabs(aug[col * 2 * n + col]);
    for (std::size_t row = col + 1; row < n; ++row) {
      const double v = std::fabs(aug[row * 2 * n + col]);
      if (v > best) best = v, pivot = row;
    }
    if (!(best > 0.0) || !std::isfinite(best)) return false;
    if (pivot != col)
      for (std::size_t j = 0; j < 2 * n; ++j) std::swap(aug[col * 2 * n + j], aug[pivot * 2 * n + j]);
    const double diag = aug[col * 2 * n + col];
    for (std::size_t j = 0; j < 2 * n; ++j) aug[col * 2 * n + j] /= diag;
    for (std::size_t row = 0; row < n; ++row) {
      if (row == col) continue;
      const double factor = aug[row * 2 * n + col];
      for (std::size_t j = 0; j < 2 * n; ++j) aug[row * 2 * n + j] -= factor * aug[col * 2 * n + j];
    }
  }
  inv.assign(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) inv[i * n + j] = aug[i * 2 * n + n + j];
  return true;
}

}  // namespace detail

inline exact_maximum maximize_exact(const jump_data& d, numbers p, const std::vector<int>& held, const row_log_density& f) {
  constexpr double h = 1e-4;
  constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<int> free;
  for (int i = 0; i < static_cast<int>(p.size()); ++i)
    if (std::ranges::find(held, i) == held.end()) free.push_back(i);
  const std::size_t k = free.size();
  const auto eval = [&](const numbers& q) { return exact_log_likelihood(d, q, f); };

  const auto derivatives = [&](const numbers& at, double center, numbers& g, numbers& neg_h) {
    g.assign(k, 0.0);
    neg_h.assign(k * k, 0.0);
    for (std::size_t a = 0; a < k; ++a) {
      const auto ia = static_cast<std::size_t>(free[a]);
      numbers q = at;
      q[ia] = at[ia] + h;
      const double fp = eval(q);
      q[ia] = at[ia] - h;
      const double fm = eval(q);
      g[a] = (fp - fm) / (2.0 * h);
      neg_h[a * k + a] = -(fp - 2.0 * center + fm) / (h * h);
      for (std::size_t b = a + 1; b < k; ++b) {
        const auto ib = static_cast<std::size_t>(free[b]);
        q = at;
        q[ia] = at[ia] + h, q[ib] = at[ib] + h;
        const double fpp = eval(q);
        q[ib] = at[ib] - h;
        const double fpm = eval(q);
        q[ia] = at[ia] - h;
        const double fmm = eval(q);
        q[ib] = at[ib] + h;
        const double fmp = eval(q);
        const double mixed = -(fpp - fpm - fmp + fmm) / (4.0 * h * h);
        neg_h[a * k + b] = neg_h[b * k + a] = mixed;
      }
    }
  };

  double val = eval(p);
  numbers g, neg_h, inv;
  bool stopped = false;
  for (int iter = 0; iter < 30; ++iter) {
    derivatives(p, val, g, neg_h);
    REQUIRE(detail::invert_matrix(neg_h, k, inv));
    numbers step(k, 0.0);
    double max_step = 0.0, dot = 0.0;
    for (std::size_t a = 0; a < k; ++a) {
      for (std::size_t b = 0; b < k; ++b) step[a] += inv[a * k + b] * g[b];
      max_step = std::max(max_step, std::fabs(step[a]));
      dot += g[a] * step[a];
    }
    if (max_step < 1e-8) {
      stopped = true;
      break;
    }
    if (dot < 0.0) {
      step = g;
      max_step = 0.0;
      for (std::size_t a = 0; a < k; ++a) max_step = std::max(max_step, std::fabs(step[a]));
    }
    double alpha = 1.0;
    bool accepted = false;
    for (int halve = 0; halve <= 20; ++halve, alpha *= 0.5) {
      numbers q = p;
      for (std::size_t a = 0; a < k; ++a) q[static_cast<std::size_t>(free[a])] += alpha * step[a];
      const double next = eval(q);
      if (std::isfinite(next) && next >= val) {
        p = std::move(q);
        val = next;
        accepted = true;
        break;
      }
    }
    if (max_step * alpha < 1e-8) {
      stopped = true;
      break;
    }
    if (!accepted) break;
  }
  REQUIRE(stopped);

  derivatives(p, val, g, neg_h);
  REQUIRE(detail::invert_matrix(neg_h, k, inv));
  numbers se(p.size(), nan);
  for (std::size_t a = 0; a < k; ++a) {
    const double v = inv[a * k + a];
    se[static_cast<std::size_t>(free[a])] = v > 0.0 ? std::sqrt(v) : nan;
  }
  return {std::move(p), std::move(se), val};
}

inline jump_data simulate_jumps(int subjects, int rows, std::uint64_t seed,
                                const std::function<double(engine_test::rng&, double eta)>& draw, double base, double change,
                                double position, double s) {
  engine_test::rng r(seed);
  jump_data d{subjects, rows, {}, {}, {}};
  const auto total = static_cast<std::size_t>(subjects) * static_cast<std::size_t>(rows);
  d.y.reserve(total);
  d.z.reserve(total);
  d.subject.reserve(total);
  for (int g = 0; g < subjects; ++g) {
    const double psi = position + s * r.norm();
    for (int j = 0; j < rows; ++j) {
      const double z = 10.0 * (static_cast<double>(j) + r.unif()) / static_cast<double>(rows);
      const double eta = z > psi ? base + change : base;
      d.z.push_back(z);
      d.y.push_back(draw(r, eta));
      d.subject.push_back(g);
    }
  }
  return d;
}

inline laplace::model::data_table table_of(const jump_data& d) {
  laplace::model::data_table t;
  numbers y = d.y, z = d.z;
  std::vector<int> subject = d.subject;
  std::vector<std::string> names;
  names.reserve(static_cast<std::size_t>(d.subjects));
  for (int g = 1; g <= d.subjects; ++g) names.push_back("s" + std::to_string(g));
  t.add_column("y", std::move(y));
  t.add_column("z", std::move(z));
  t.add_factor("id", std::move(subject), std::move(names));
  return t;
}

inline laplace::model::model_description jump_model(const laplace::model::distrib_description& law) {
  namespace lm = laplace::model;
  lm::model_description m;
  m.response("y", law);
  m.parameter("mu") =
      lm::intercept_term() +
      lm::break_point_term("z", {.kind = lm::jump_change}).position(lm::intercept_term() + lm::random_term("id"));
  return m;
}

}  // namespace break_point_exact
