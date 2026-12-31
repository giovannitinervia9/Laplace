// Shared data and host reference recursion for fit() tests of coefficient equations on Poisson counts.
#pragma once

#include "fit_common.hpp"

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace fit_test {

namespace detail {

inline double poisson_draw(et::rng& r, double mean) {
  const double u = r.unif();
  double count = 0.0, p = std::exp(-mean), below = p;
  while (below < u && p > 0.0) count += 1.0, p *= mean / count, below += p;
  return count;
}

}  // namespace detail

// Coefficients xi by row from the equations' values eta_1 .. eta_q, for q = 1, 2, 3.
inline std::vector<numbers> from_partial(const std::vector<numbers>& eta) {
  const std::size_t q = eta.size();
  REQUIRE((q >= 1 && q <= 3));
  const std::size_t n = eta[0].size();
  std::vector<numbers> xi(q, numbers(n, 0.0));
  for (std::size_t i = 0; i < n; ++i) {
    const double r1 = std::tanh(eta[0][i]);
    if (q == 1) {
      xi[0][i] = r1;
    } else if (q == 2) {
      const double r2 = std::tanh(eta[1][i]);
      xi[0][i] = r1 * (1.0 - r2);
      xi[1][i] = r2;
    } else {
      const double r2 = std::tanh(eta[1][i]);
      const double r3 = std::tanh(eta[2][i]);
      xi[0][i] = r1 * (1.0 - r2) - r3 * r2;
      xi[1][i] = r2 - r3 * r1 * (1.0 - r2);
      xi[2][i] = r3;
    }
  }
  return xi;
}

struct count_series {
  static constexpr std::size_t n_series = 40, n_steps = 40;
  numbers y, day, w, u, z, z2;
  std::vector<int> g, arm;
  lm::data_table table;

  count_series() {
    et::rng r(137);
    const std::size_t n = n_series * n_steps;
    y.reserve(n), day.reserve(n), w.reserve(n), u.reserve(n), z.reserve(n), z2.reserve(n);
    g.reserve(n), arm.reserve(n);
    for (std::size_t k = 0; k < n_series; ++k) {
      const double b = 0.4 * r.norm();
      numbers st(n_steps, 0.0), sc(n_steps, 0.0), k1(n_steps, 0.0), xi1(n_steps, 0.0), xi2(n_steps, 0.0);
      for (std::size_t t = 0; t < n_steps; ++t) {
        const std::size_t row = k * n_steps + t;
        const double wt = 2.0 * r.unif() - 1.0;
        const double ut = 2.0 + wt;
        const double zt = r.norm();
        const double z2t = r.norm();
        if (t >= 1) {
          st[t] = k1[t - 1] * sc[t - 1] + xi1[t - 1] * st[t - 1];
          if (t >= 2) st[t] += xi2[t - 2] * st[t - 2];
        }
        const double mean = std::exp(0.8 + st[t]);
        const double yt = detail::poisson_draw(r, mean);
        sc[t] = yt - mean;
        k1[t] = 0.12 + 0.05 * wt;
        const double r1 = std::tanh(0.5 + 0.4 * wt + b);
        const double r2 = std::tanh(0.3);
        xi1[t] = r1 * (1.0 - r2);
        xi2[t] = r2;
        y.push_back(yt);
        day.push_back(static_cast<double>(t + 1));
        w.push_back(wt);
        u.push_back(ut);
        z.push_back(zt);
        z2.push_back(z2t);
        g.push_back(static_cast<int>(k));
        arm.push_back(static_cast<int>(row % 3));
      }
    }
    labels g_labels;
    g_labels.reserve(n_series);
    for (std::size_t k = 0; k < n_series; ++k) g_labels.push_back("s" + std::to_string(k));
    table.add_column("y", y);
    table.add_column("day", day);
    table.add_column("w", w);
    table.add_column("u", u);
    table.add_column("z", z);
    table.add_column("z2", z2);
    table.add_factor("g", g, g_labels);
    table.add_factor("arm", arm, labels{"a", "b", "c"});
  }
  count_series(const count_series&) = delete;
  count_series& operator=(const count_series&) = delete;
};

struct count_recursion {
  double omega = 0.0;
  std::vector<numbers> kappa, xi;
  numbers inside;
  numbers extra;
};

inline numbers states(const count_series& d, const count_recursion& rec, numbers* by_series = nullptr) {
  const std::size_t n = d.y.size();
  numbers log_mean(n, 0.0);
  if (by_series != nullptr) by_series->assign(count_series::n_series, 0.0);
  for (std::size_t s = 0; s < count_series::n_series; ++s) {
    const std::size_t first = s * count_series::n_steps;
    numbers st(count_series::n_steps, 0.0), sc(count_series::n_steps, 0.0);
    double ll = 0.0;
    for (std::size_t t = 0; t < count_series::n_steps; ++t) {
      const std::size_t row = first + t;
      const double lm = rec.omega + st[t] + (rec.extra.empty() ? 0.0 : rec.extra[row]);
      log_mean[row] = lm;
      const double mean = std::exp(lm);
      const double yt = d.y[row];
      ll += yt * lm - mean - std::lgamma(yt + 1.0);
      sc[t] = yt - mean;
      if (t + 1 < count_series::n_steps) {
        double next = rec.inside.empty() ? 0.0 : rec.inside[row];
        for (std::size_t j = 0; j < rec.kappa.size(); ++j)
          if (t >= j) next += rec.kappa[j][row - j] * sc[t - j];
        for (std::size_t j = 0; j < rec.xi.size(); ++j)
          if (t >= j) next += rec.xi[j][row - j] * st[t - j];
        st[t + 1] = next;
      }
    }
    if (by_series != nullptr) (*by_series)[s] = ll;
  }
  return log_mean;
}

}  // namespace fit_test
