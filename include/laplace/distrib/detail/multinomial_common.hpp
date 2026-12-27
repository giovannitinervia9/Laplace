// What the laws of counts over categories share (multinomial_distrib, ordinal_distrib): the
// log-mass of the counts given the log-probabilities of the categories, in the saddle-point
// form of the comment of multinomial.hpp, and the draw by conditional binomials. Neither
// depends on how a law forms its probabilities.
#pragma once

#include <laplace/core/config.hpp>
#include <laplace/distrib/binomial.hpp>
#include <laplace/distrib/generic_quantile.hpp>
#include <laplace/distrib/generic_rng.hpp>
#include <laplace/math/elementary.hpp>
#include <laplace/math/stirling.hpp>

#include <cstdint>

namespace laplace::distrib::detail_simplex {

// The log-mass of the counts y[0..d) of n > 0 trials; log_probability(j) gives log mu_j.
template <class LogProbability>
LAPLACE_HD double multinomial_log_mass(const double* y, int d, double n, const LogProbability& log_probability) {
  constexpr double two_pi = 6.28318530717958647693;
  double v = 0.5 * math::log(two_pi * n) + math::stirling_error(n), zero_mass = 0.0;
  for (int j = 0; j < d; ++j) {
    const double lm = log_probability(j);
    const double np = n * math::exp(lm);
    if (y[j] == 0.0) {
      zero_mass += np;
      continue;
    }
    // where y / (n mu) overflows the deviance, or n mu has underflowed to 0: its form in log mu
    if (np * detail_binomial::deviance_overflow <= y[j]) {
      v -= 0.5 * math::log(two_pi * y[j]) + math::stirling_error(y[j]) + y[j] * (math::log(y[j] / n) - lm - 1.0) + np;
      continue;
    }
    const double e = y[j] - np;
    v -= 0.5 * math::log(two_pi * y[j]) + math::stirling_error(y[j]) + np * detail_binomial::deviance_unit(e / np);
  }
  return v - zero_mass;
}

// Replaces the probabilities y[0..d) by one draw of the counts of n trials: conditional
// binomials by inversion, the uniform of category j the j-th of counter_uniform_source{seed, unit};
// the last category takes the rest.
LAPLACE_HD void draw_multinomial_counts(double* y, int d, double n, std::uint64_t seed, std::uint64_t unit) {
  counter_uniform_source src{seed, unit};
  double left = n;
  for (int j = 0; j + 1 < d; ++j) {
    const double u = open_unit_uniform(src);
    double r = 0.0;
    for (int i = j; i < d; ++i) r += y[i];  // the remaining mass as a sum
    if (left > 0.0) {
      const double p = y[j] / r;
      y[j] = p >= 1.0 ? left : distrib_quantile(binomial_distrib{p, left}, u);
    } else {
      y[j] = 0.0;
    }
    left -= y[j];
  }
  y[d - 1] = left;
}

}  // namespace laplace::distrib::detail_simplex
