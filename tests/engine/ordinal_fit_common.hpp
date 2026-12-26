// Shared aliases, extern kernel declarations, and count sampler for the engine
// ordinal distribution tests.
#pragma once

#include "vector_fit_common.hpp"

#include <laplace/distrib/ordinal.hpp>
#include <laplace/engine/marginal_criterion.hpp>

#include <cstddef>
#include <vector>

LAPLACE_TEST_VECTOR_ALL(extern, laplace::distrib::ordinal_distrib)

namespace ordinal_fit_test {

using namespace vector_fit_test;

using ord_t = ld::ordinal_distrib;
using ord_distribs = le::distrib_list<ord_t>;

// Draws `trials` category counts from `law` at predictors `eta` by inversion.
inline std::vector<double> draw_counts(const std::vector<double>& eta, int K, ord_t law, int trials,
                                       engine_test::rng& r) {
  std::vector<double> p(static_cast<std::size_t>(K), 0.0);
  law.probabilities(eta.data(), p.data());
  std::vector<double> counts(static_cast<std::size_t>(K), 0.0);
  for (int t = 0; t < trials; ++t) {
    const double u = r.unif();
    double cdf = 0.0;
    int cat = K - 1;
    for (int c = 0; c < K - 1; ++c) {
      cdf += p[static_cast<std::size_t>(c)];
      if (u < cdf) {
        cat = c;
        break;
      }
    }
    counts[static_cast<std::size_t>(cat)] += 1.0;
  }
  return counts;
}

}  // namespace ordinal_fit_test
