// Independent reference probabilities and synthetic data for Gaussian copulas with discrete margins.
#pragma once

#include "fit_vector_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>

namespace copula_reference_test {

using namespace fit_test;

inline double Phi(double x) { return 0.5 * std::erfc(-x / std::numbers::sqrt2); }

inline double phi(double x) { return std::exp(-0.5 * x * x) / std::sqrt(2.0 * std::numbers::pi); }

inline double between(double a, double b) { return a > 0.0 ? Phi(-a) - Phi(-b) : Phi(b) - Phi(a); }

inline double score(double below, double above) {
  constexpr double inf = std::numeric_limits<double>::infinity();
  if (below <= 0.0) return -inf;
  if (above <= 0.0) return inf;
  double lo = -40.0, hi = 40.0;
  for (int step = 0; step < 200; ++step) {
    const double m = 0.5 * (lo + hi);
    const bool too_low = below <= 0.5 ? Phi(m) < below : Phi(-m) > above;
    (too_low ? lo : hi) = m;
  }
  return 0.5 * (lo + hi);
}

struct ends {
  double lower;
  double upper;
};

inline ends poisson_ends(double y, double mu) {
  const int iy = static_cast<int>(y);
  double mass = std::exp(-mu);
  double sum_prev = 0.0;
  for (int j = 0; j < iy; ++j) {
    sum_prev += mass;
    mass *= mu / static_cast<double>(j + 1);
  }
  const double sum_y = sum_prev + mass;
  double above_y = 0.0;
  double tail = mass;
  for (int j = iy + 1;; ++j) {
    tail *= mu / static_cast<double>(j);
    above_y += tail;
    if (static_cast<double>(j) > mu && tail <= 1e-20 * above_y) break;
  }
  const double above_prev = above_y + mass;
  return {score(sum_prev, above_prev), score(sum_y, above_y)};
}

inline ends bernoulli_ends(double y, double p) {
  constexpr double inf = std::numeric_limits<double>::infinity();
  const double cut = score(1.0 - p, p);
  return y == 0.0 ? ends{-inf, cut} : ends{cut, inf};
}

template <class F>
inline double integrate_panels(double lo, double hi, F&& f) {
  const double a = std::max(lo, -9.0);
  const double b = std::min(hi, 9.0);
  if (!(a < b)) return 0.0;
  const double s70 = std::sqrt(70.0);
  const double r1 = std::sqrt(5.0 - 2.0 * std::sqrt(10.0 / 7.0)) / 3.0;
  const double r2 = std::sqrt(5.0 + 2.0 * std::sqrt(10.0 / 7.0)) / 3.0;
  const double w1 = (322.0 + 13.0 * s70) / 900.0;
  const double w2 = (322.0 - 13.0 * s70) / 900.0;
  const double nodes[5] = {-r2, -r1, 0.0, r1, r2};
  const double weights[5] = {w2, w1, 128.0 / 225.0, w1, w2};
  constexpr int panels = 32;
  const double step = (b - a) / static_cast<double>(panels);
  const double half = 0.5 * step;
  double total = 0.0;
  for (int p = 0; p < panels; ++p) {
    const double mid = a + (static_cast<double>(p) + 0.5) * step;
    double panel = 0.0;
    for (int k = 0; k < 5; ++k) panel += weights[k] * f(mid + half * nodes[k]);
    total += half * panel;
  }
  return total;
}

inline double two_events(ends a, ends b, double r) {
  const double s = std::sqrt(1.0 - r * r);
  return integrate_panels(a.lower, a.upper, [&](double t) {
    return phi(t) * between((b.lower - r * t) / s, (b.upper - r * t) / s);
  });
}

inline double three_events(const ends (&e)[3], double r12, double r13, double r23) {
  const double s12 = std::sqrt(1.0 - r12 * r12);
  const double s13 = std::sqrt(1.0 - r13 * r13);
  const double r23_1 = (r23 - r12 * r13) / (s12 * s13);
  return integrate_panels(e[0].lower, e[0].upper, [&](double t) {
    const ends b{(e[1].lower - r12 * t) / s12, (e[1].upper - r12 * t) / s12};
    const ends c{(e[2].lower - r13 * t) / s13, (e[2].upper - r13 * t) / s13};
    return phi(t) * two_events(b, c, r23_1);
  });
}

struct count_data {
  numbers x, g, p, q, b;
  lm::data_table table;

  count_data(int n, std::uint64_t seed) {
    et::rng r(seed);
    const double s75 = std::sqrt(0.75);
    const double s80 = std::sqrt(0.80);
    const double mu_q = std::exp(1.0);
    for (int i = 0; i < n; ++i) {
      const double xi = 2.0 * r.unif() - 1.0;
      const double w0 = r.norm(), w1 = r.norm(), w2 = r.norm(), w3 = r.norm();
      const double z0 = w0;
      const double z1 = 0.5 * w0 + s75 * w1;
      const double z2 = 0.3 * w0 + 0.4 * w1 + s75 * w2;
      const double z3 = -0.4 * w0 + 0.2 * w1 + s80 * w3;
      const double mu_p = std::exp(0.5 + 0.4 * xi);
      int yi = 0;
      while (poisson_ends(static_cast<double>(yi), mu_p).upper < z1) ++yi;
      int qi = 0;
      while (poisson_ends(static_cast<double>(qi), mu_q).upper < z2) ++qi;
      x.push_back(xi);
      g.push_back(1.0 + 0.5 * xi + 0.8 * z0);
      p.push_back(static_cast<double>(yi));
      q.push_back(static_cast<double>(qi));
      b.push_back(z3 > 0.2 ? 1.0 : 0.0);
    }
    table.add_column("x", numbers(x));
    table.add_column("g", numbers(g));
    table.add_column("p", numbers(p));
    table.add_column("q", numbers(q));
    table.add_column("b", numbers(b));
  }
};

inline lm::fitted_model fitted_columns(const lm::model_description& m, const lm::data_table& t,
                                       lm::missing_rule missing = lm::missing_rule::refuse) {
  lm::fitted_model f = lm::fit(m, t, {.method = lm::fit_method::penalized_likelihood, .missing = missing});
  REQUIRE(f.certificate().state == lm::certificate_state::converged);
  return f;
}

}  // namespace copula_reference_test
